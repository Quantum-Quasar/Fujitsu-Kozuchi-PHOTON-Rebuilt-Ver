"""Fit only the PHOTON sidecar on labelled text with a frozen GGUF backbone."""
import hashlib
import math
import numpy as np
try:
    import torch
    from torch import nn
    from torch.nn import functional as F
    from transformers import AutoModelForCausalLM
    _HAS_TORCH = True
except ImportError:
    torch = None
    nn = None
    F = None
    AutoModelForCausalLM = None
    _HAS_TORCH = False
try:
    from calibration_data import TorchBackendUnavailable, examples, tokenize, write_sidecar
except ImportError:
    class TorchBackendUnavailable(RuntimeError):
        pass
    examples = tokenize = write_sidecar = None

_ModuleBase = nn.Module if _HAS_TORCH else object


class Hierarchy(_ModuleBase):
    def __init__(self,width,chunk,prefix,rank,scale,mtp_steps=0,mtp_rank=None,
                 salience_heads=1,nonlinear_mlp=False):
        if not _HAS_TORCH:
            raise TorchBackendUnavailable("torch is required to instantiate Hierarchy")
        super().__init__()
        if not (1<=salience_heads<=8 and width%salience_heads==0):
            raise ValueError("invalid salience_heads")
        self.width,self.chunk,self.prefix=width,chunk,prefix
        self.salience_heads=salience_heads
        self.nonlinear_mlp=nonlinear_mlp
        self.mtp_steps=mtp_steps
        self.mtp_rank=mtp_rank or rank
        self.register_buffer("scale",torch.tensor(scale))
        self.chunk_weights=nn.Parameter(torch.linspace(-.5,.5,chunk))
        sal_shape=(width,) if salience_heads==1 else (salience_heads,width)
        self.salience=nn.Parameter(torch.zeros(sal_shape))
        self.chunk_down=nn.Linear(4*width,rank,bias=False)
        self.chunk_up=nn.Linear(rank,width,bias=False)
        self.converter_down=nn.Linear(width,rank,bias=False)
        self.converter_up=nn.Linear(rank,prefix*width,bias=False)
        self.converter_gate=nn.Parameter(torch.ones(prefix,width))
        self.converter_bias=nn.Parameter(torch.zeros(prefix,width))
        nn.init.zeros_(self.chunk_up.weight)
        nn.init.zeros_(self.converter_up.weight)
        if mtp_steps>0:
            self.mtp_down=nn.Linear(2*width,self.mtp_rank,bias=False)
            self.mtp_up=nn.Linear(self.mtp_rank,mtp_steps*width,bias=False)
            nn.init.normal_(self.mtp_up.weight,mean=0.0,std=0.02/(self.mtp_rank**0.5))

    @staticmethod
    def unit(x):
        x=x.float()
        return x*x.square().mean(-1,keepdim=True).clamp_min(1e-12).rsqrt()

    def summarize(self,chunks,partial):
        chunks=chunks.float()
        if self.salience_heads==1:
            logits=self.chunk_weights+chunks@self.salience/(self.scale*self.width**.5)
            if partial:
                logits=logits.clone()
                logits[0,:self.chunk-partial]=-torch.inf
            mean=(logits.softmax(-1).unsqueeze(-1)*chunks).sum(-2)
        else:
            # Multi-head split-pooling: each head scores tokens and pools its own embedding slice.
            h=self.salience_heads
            slice_w=self.width//h
            scores=torch.einsum("ncd,hd->nhc",chunks,self.salience)/(self.scale*self.width**.5)
            logits=self.chunk_weights[None,None,:]+scores
            if partial:
                logits=logits.clone()
                logits[0,:,:self.chunk-partial]=-torch.inf
            weights=logits.softmax(-1)
            sliced=chunks.reshape(chunks.shape[0],self.chunk,h,slice_w)
            mean=torch.einsum("nhc,nchs->nhs",weights,sliced).reshape(chunks.shape[0],self.width)
        pooled=chunks.reshape(-1,4,self.chunk//4,self.width).mean(-2).flatten(-2)
        hidden=self.chunk_down(pooled)
        if self.nonlinear_mlp:
            hidden=F.silu(hidden)
        return self.scale*self.unit(mean+self.chunk_up(hidden))

    def condition(self,parent):
        parent=self.unit(parent)
        hidden=self.converter_down(parent)
        if self.nonlinear_mlp:
            hidden=F.silu(hidden)
        correction=self.converter_up(hidden).reshape(self.prefix,self.width)
        return self.scale*(parent.unsqueeze(0)*self.converter_gate+correction+self.converter_bias)

    def predict_mtp(self,hidden,token_emb):
        h=hidden.float()
        e=token_emb.float()
        h_rms=h.square().mean(-1,keepdim=True).clamp_min(1e-12).sqrt()
        z=torch.cat((h/h_rms,self.unit(e)),dim=-1)
        out=self.mtp_up(F.silu(self.mtp_down(z)))
        return h_rms.unsqueeze(-2)*out.reshape(*h.shape[:-1],self.mtp_steps,self.width)


def teacher_targets(model,rows,chunk,tail,device,max_cache_bytes=256<<20):
    output=model.get_output_embeddings()
    vocab=output.weight.shape[0] if output is not None else model.get_input_embeddings().weight.shape[0]
    needed=sum((len(r["ids"])-(r["prompt_tokens"]-(tail if tail else r["prompt_tokens"]%chunk)))*vocab*2 for r in rows)
    if needed>max_cache_bytes:
        return None
    targets=[]
    with torch.no_grad():
        for row in rows:
            ids=torch.tensor(row["ids"],device=device)
            offset=row["prompt_tokens"]
            archived=offset-(tail if tail else offset%chunk)
            logits=model(input_ids=ids[:-1][None],use_cache=False).logits[0,archived-1:]
            targets.append(logits.detach().clamp(-65000,65000).to("cpu",dtype=torch.float16))
    return targets


def nll(model,hierarchy,row,tail,device,teacher=None):
    ids=torch.tensor(row["ids"],device=device)
    with torch.no_grad():
        embeddings=model.get_input_embeddings()(ids)
    offset=row["prompt_tokens"]
    chunk=hierarchy.chunk
    initial_tail=tail if tail else offset%chunk
    start_archived=offset-initial_tail
    archived=start_archived
    partial=archived%chunk
    current=embeddings[archived:offset]
    position=offset
    if teacher is not None and not isinstance(teacher,torch.Tensor):
        with torch.no_grad():
            teacher=model(input_ids=ids[:-1][None],use_cache=False).logits[0,start_archived-1:].detach()
    loss=embeddings.new_zeros((),dtype=torch.float32)
    kl=embeddings.new_zeros((),dtype=torch.float32)
    kl_tokens=0
    while position<len(ids):
        archive=embeddings[:archived]
        if partial:
            archive=F.pad(archive,(0,0,chunk-partial,0))
        summary=hierarchy.summarize(archive.reshape(-1,chunk,hierarchy.width),partial).to(embeddings.dtype)
        parent=model.base_model(inputs_embeds=summary[None],use_cache=False).last_hidden_state[0,-1]
        local=hierarchy.condition(parent).to(embeddings.dtype)
        room=chunk+tail-len(current)
        count=min(len(ids)-position,room)
        inputs=torch.cat((local,current,embeddings[position:position+count-1]),dim=0)
        all_logits=model(inputs_embeds=inputs[None],use_cache=False).logits[0]
        predictions=all_logits[-count:]
        loss=loss+F.cross_entropy(predictions.float(),ids[position:position+count],reduction="sum")
        if teacher is not None:
            student=all_logits[hierarchy.prefix-1:].float()
            ref=teacher[archived-start_archived:position+count-start_archived].to(device=device,dtype=torch.float32)
            kl=kl+F.kl_div(F.log_softmax(student,dim=-1),F.log_softmax(ref,dim=-1),log_target=True,reduction="sum")
            kl_tokens+=student.shape[0]
        position+=count
        if position<len(ids):
            archived+=chunk
            current=embeddings[archived:position]
    ce=loss/(len(ids)-offset)
    return ce+kl/kl_tokens if teacher is not None else ce


def evaluate(model,hierarchy,rows,tail,device):
    with torch.no_grad():
        return sum(nll(model,hierarchy,row,tail,device).item() for row in rows)/len(rows)


def project_output_logits(model,states):
    head=model.get_output_embeddings()
    if head is None:
        weight=model.get_input_embeddings().weight.float()
        logits=F.linear(states.float(),weight)
    else:
        weight=head.weight.float()
        bias=head.bias.float() if getattr(head,"bias",None) is not None else None
        logits=F.linear(states.float(),weight,bias)
    cap=getattr(model.config,"final_logit_softcap",None)
    if cap is not None and cap>0:
        logits=torch.tanh(logits/cap)*cap
    return logits


def collect_mtp_samples(model,hierarchy,rows,tail,device):
    k=hierarchy.mtp_steps
    h_list,e_list,th_list,tid_list,mask_list=[],[],[],[],[]
    with torch.no_grad():
        for row in rows:
            ids=torch.tensor(row["ids"],device=device)
            embeddings=model.get_input_embeddings()(ids)
            offset=row["prompt_tokens"]
            chunk=hierarchy.chunk
            initial_tail=tail if tail else offset%chunk
            archived=offset-initial_tail
            partial=archived%chunk
            current=embeddings[archived:offset]
            position=offset
            while position<len(ids):
                archive=embeddings[:archived]
                if partial:
                    archive=F.pad(archive,(0,0,chunk-partial,0))
                summary=hierarchy.summarize(archive.reshape(-1,chunk,hierarchy.width),partial).to(embeddings.dtype)
                parent=model.base_model(inputs_embeds=summary[None],use_cache=False).last_hidden_state[0,-1]
                local=hierarchy.condition(parent).to(embeddings.dtype)
                room=chunk+tail-len(current)
                count=min(len(ids)-position,room)
                inputs=torch.cat((local,current,embeddings[position:position+count-1]),dim=0)
                hidden=model.base_model(inputs_embeds=inputs[None],use_cache=False).last_hidden_state[0]
                local_hidden=hidden[hierarchy.prefix-1:].float()
                local_ids=ids[archived:position+count]
                local_emb=embeddings[archived:position+count].float()
                span=len(local_ids)
                if span>1:
                    # Vectorized packing of the (span-1) next-token windows.
                    # Identical to the previous per-token loop, but issued as
                    # batched index/mask ops instead of N Python iterations.
                    count_idx=torch.arange(span-1,device=device)[:,None]+1+torch.arange(k,device=device)[None,:]
                    valid=count_idx<span
                    clipped=count_idx.clamp_max(span-1)
                    th_window=local_hidden[clipped].masked_fill(~valid.unsqueeze(-1),0)
                    tid_window=local_ids[clipped].masked_fill(~valid,-100)
                    h_list.append(local_hidden[:-1])
                    e_list.append(local_emb[:-1])
                    th_list.append(th_window)
                    tid_list.append(tid_window)
                    mask_list.append(valid)
                position+=count
                if position<len(ids):
                    archived+=chunk
                    current=embeddings[archived:position]
    if not h_list:
        raise ValueError("calibration rows contain too few in-chunk tokens for MTP training")
    return (torch.cat(h_list),torch.cat(e_list),torch.cat(th_list),
            torch.cat(tid_list),torch.cat(mask_list))


def cache_mtp_teacher_logits(model,target_h,mask,max_cache_bytes=256<<20):
    """Precompute frozen teacher output logits once if they fit within max_cache_bytes."""
    head=model.get_output_embeddings()
    vocab=head.weight.shape[0] if head is not None else model.get_input_embeddings().weight.shape[0]
    n_rows,k,_=target_h.shape
    needed=n_rows*k*vocab*2
    if needed>max_cache_bytes:
        return None
    cached=torch.empty((n_rows,k,vocab),dtype=torch.float16,device="cpu")
    with torch.no_grad():
        for start in range(0,n_rows,32):
            end=min(n_rows,start+32)
            sub_mask=mask[start:end].reshape(-1)
            if not sub_mask.any():
                continue
            flat_h=target_h[start:end].reshape(-1,target_h.shape[-1])[sub_mask]
            proj=project_output_logits(model,flat_h).clamp(-65000,65000).to("cpu",dtype=torch.float16)
            buf=torch.zeros((end-start)*k,vocab,dtype=torch.float16,device="cpu")
            buf[sub_mask.cpu()]=proj
            cached[start:end]=buf.reshape(end-start,k,vocab)
    return cached


def mtp_batch_loss(model,hierarchy,h,e,target_h,target_ids,mask,cached_teacher=None):
    draft_h=hierarchy.predict_mtp(h,e)
    # The output head acts independently on each row. Select valid states
    # before projection to avoid materializing vocabulary-sized padded rows.
    valid=mask.reshape(-1)
    d_flat=project_output_logits(model,draft_h.reshape(-1,draft_h.shape[-1])[valid])
    with torch.no_grad():
        if cached_teacher is not None:
            t_flat=cached_teacher.reshape(-1,cached_teacher.shape[-1])[valid.cpu()].to(
                device=d_flat.device,dtype=torch.float32)
        else:
            t_flat=project_output_logits(model,target_h.reshape(-1,target_h.shape[-1])[valid])
    y_flat=target_ids.reshape(-1)[valid]
    kl=F.kl_div(F.log_softmax(d_flat,dim=-1),F.log_softmax(t_flat,dim=-1),
                log_target=True,reduction="batchmean")
    ce=F.cross_entropy(d_flat,y_flat)
    with torch.no_grad():
        teacher_top1=t_flat.argmax(-1)
        acc=(d_flat.argmax(-1)==teacher_top1).float().mean().item()
    return kl+0.1*ce,acc


def evaluate_mtp(model,hierarchy,samples,batch_size=64,cached_teacher=None):
    h,e,th,tid,mask=samples
    total_loss,total_acc,total_count=0.0,0.0,0
    with torch.no_grad():
        for start in range(0,len(h),batch_size):
            end=min(len(h),start+batch_size)
            weight=int(mask[start:end].sum().item())
            t_slice=cached_teacher[start:end] if cached_teacher is not None else None
            loss,acc=mtp_batch_loss(model,hierarchy,h[start:end],e[start:end],
                                    th[start:end],tid[start:end],mask[start:end],
                                    cached_teacher=t_slice)
            total_loss+=loss.item()*weight
            total_acc+=acc*weight
            total_count+=weight
    return total_loss/total_count,total_acc/total_count


def train_mtp(model,hierarchy,training,validation,tail,steps,lr,device):
    train_samples=collect_mtp_samples(model,hierarchy,training,tail,device)
    val_samples=collect_mtp_samples(model,hierarchy,validation,tail,device)
    train_teacher=cache_mtp_teacher_logits(model,train_samples[2],train_samples[4])
    val_teacher=cache_mtp_teacher_logits(model,val_samples[2],val_samples[4])
    initial_loss,initial_acc=evaluate_mtp(model,hierarchy,val_samples,cached_teacher=val_teacher)
    if not np.isfinite(initial_loss):
        raise ValueError("non-finite initial MTP validation loss")
    mtp_params=[hierarchy.mtp_down.weight,hierarchy.mtp_up.weight]
    best_loss,best_acc=initial_loss,initial_acc
    best_weights={k:v.detach().cpu().clone() for k,v in hierarchy.state_dict().items()
                  if k.startswith("mtp_")}
    mtp_steps_total=max(32,steps*4)
    mtp_lr=max(lr*10.0,3e-3)
    optimizer=torch.optim.AdamW(mtp_params,lr=mtp_lr,weight_decay=0.0)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=mtp_steps_total,eta_min=0.1*mtp_lr)
    h,e,th,tid,mask=train_samples
    batch_size=min(64,len(h))
    eval_every=max(1,mtp_steps_total//4)
    for step in range(mtp_steps_total):
        optimizer.zero_grad()
        if batch_size<len(h):
            indices=torch.randint(0,len(h),(batch_size,),device=device)
            t_batch=train_teacher[indices.cpu()] if train_teacher is not None else None
            loss,_=mtp_batch_loss(model,hierarchy,h[indices],e[indices],
                                  th[indices],tid[indices],mask[indices],
                                  cached_teacher=t_batch)
        else:
            loss,_=mtp_batch_loss(model,hierarchy,h,e,th,tid,mask,
                                  cached_teacher=train_teacher)
        if not torch.isfinite(loss):
            raise ValueError("non-finite MTP calibration loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mtp_params,1.0)
        optimizer.step()
        scheduler.step()
        if (step+1)%eval_every==0 or step+1==mtp_steps_total:
            val_loss,val_acc=evaluate_mtp(model,hierarchy,val_samples,cached_teacher=val_teacher)
            if np.isfinite(val_loss) and val_loss<best_loss:
                best_loss,best_acc=val_loss,val_acc
                best_weights={k:v.detach().cpu().clone() for k,v in hierarchy.state_dict().items()
                              if k.startswith("mtp_")}
    state=hierarchy.state_dict()
    for key,value in best_weights.items():
        state[key]=value.to(device)
    hierarchy.load_state_dict(state)
    return {
        "mtp_steps":hierarchy.mtp_steps,
        "mtp_rank":hierarchy.mtp_rank,
        "mtp_val_loss_initial":initial_loss,
        "mtp_val_loss_final":best_loss,
        "mtp_val_top1_acc":best_acc,
    }


def export(module,path,source,config,audit):
    tensors={}
    for key,value in module.state_dict().items():
        if key=="scale":
            tensors["embedding_rms"]=value.detach().cpu().float().numpy().reshape(1)
        else:
            value=value.softmax(-1) if key=="chunk_weights" else value
            tensors[key.removesuffix(".weight")]=value.detach().cpu().float().numpy()
    write_sidecar(path,source,config,audit,tensors)


def train(args,source,source_sha,path):
    mtp_steps=getattr(args,"mtp_steps",0)
    mtp_rank=getattr(args,"mtp_rank",None) or args.rank
    salience_heads=getattr(args,"salience_heads",None) or 1
    nonlinear_mlp=bool(getattr(args,"nonlinear_mlp",False))
    names=("chunk_size","prefix_tokens","rank","prompt_tail_tokens","training_steps")
    config=dict(zip(names,(args.chunk,args.prefix,args.rank,args.tail,args.steps),strict=True))
    if not (4<=args.chunk<=2048 and args.chunk%4==0 and 2<=args.prefix<=32 and
            1<=args.rank<=256 and 0<=args.tail<args.chunk and 1<=args.steps and args.lr>0 and
            0<=mtp_steps<=4 and 1<=mtp_rank<=256):
        raise ValueError("invalid calibration dimensions or optimizer settings")
    if mtp_steps>0:
        config["mtp_steps"]=mtp_steps
        config["mtp_rank"]=mtp_rank
    if salience_heads>1:
        config["salience_heads"]=salience_heads
    if nonlinear_mlp:
        config["nonlinear_mlp"]=1
    torch.set_num_threads(min(4,torch.get_num_threads()))
    torch.manual_seed(42)
    train_raw,eval_raw=examples(args.train),examples(args.validation)
    if {r["prompt"] for r in train_raw}&{r["prompt"] for r in eval_raw}:
        raise ValueError("the calibration and validation prompts must be distinct")
    training=tokenize(args.worker,source,train_raw,args.calibration_max_tokens,args.chunk)
    validation=tokenize(args.worker,source,eval_raw,args.calibration_max_tokens,args.chunk)
    try:
        model=AutoModelForCausalLM.from_pretrained(str(source.parent),
            gguf_file=source.name,local_files_only=True,dtype=torch.float32)
    except (OSError,ValueError,NotImplementedError,KeyError) as error:
        raise TorchBackendUnavailable(f"the installed training backend cannot load {source.name}: {error}") from error
    device=torch.device(args.calibration_device)
    model=model.to(device).requires_grad_(False).eval()
    embeddings=model.get_input_embeddings().weight
    indices=torch.linspace(0,len(embeddings)-1,min(512,len(embeddings)),device=embeddings.device).long()
    scale=embeddings[indices].float().square().mean().sqrt().item()
    if not np.isfinite(scale) or scale<=0:raise ValueError("invalid input embedding scale")
    hierarchy=Hierarchy(embeddings.shape[1],args.chunk,args.prefix,args.rank,scale,
                        mtp_steps=mtp_steps,mtp_rank=mtp_rank,
                        salience_heads=salience_heads,nonlinear_mlp=nonlinear_mlp).to(device)
    before=evaluate(model,hierarchy,validation,args.tail,device)
    if not np.isfinite(before):raise ValueError("non-finite held-out calibration metric")
    best_nll,best_gain=before,1.0
    best_state={k:v.detach().cpu().clone() for k,v in hierarchy.state_dict().items()}
    for gain in (0.1,0.3):
        with torch.no_grad():
            hierarchy.converter_gate.fill_(gain)
        score=evaluate(model,hierarchy,validation,args.tail,device)
        if np.isfinite(score) and score<best_nll:
            best_nll,best_gain=score,gain
            best_state={k:v.detach().cpu().clone() for k,v in hierarchy.state_dict().items()}
    with torch.no_grad():
        hierarchy.converter_gate.fill_(best_gain)
    teachers=teacher_targets(model,training,args.chunk,args.tail,device)
    base_params=[p for name,p in hierarchy.named_parameters() if not name.startswith("mtp_")]
    optimizer=torch.optim.AdamW(base_params,lr=args.lr,weight_decay=0.0)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.steps,eta_min=0.1*args.lr)
    eval_every=max(1,args.steps//4)
    for index in range(args.steps):
        optimizer.zero_grad()
        row=training[index%len(training)]
        target=True if teachers is None else teachers[index%len(training)]
        loss=nll(model,hierarchy,row,args.tail,device,teacher=target)
        if not torch.isfinite(loss):raise ValueError("non-finite calibration loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(base_params,1.0)
        optimizer.step()
        scheduler.step()
        if (index+1)%eval_every==0 or index+1==args.steps:
            score=evaluate(model,hierarchy,validation,args.tail,device)
            if np.isfinite(score) and score<best_nll:
                best_nll=score
                best_state={k:v.detach().cpu().clone() for k,v in hierarchy.state_dict().items()}
    hierarchy.load_state_dict({k:v.to(device) for k,v in best_state.items()})
    after=best_nll
    audit={"validation_nll_initial":before,"validation_nll_final":after,
           "train_examples":len(training),"validation_examples":len(validation),"seed":42}
    if not np.isfinite(after):
        raise ValueError("non-finite held-out calibration metric")
    if mtp_steps>0:
        audit.update(train_mtp(model,hierarchy,training,validation,args.tail,args.steps,args.lr,device))
    for label,file in (("train",args.train),("validation",args.validation)):
        with file.open("rb") as stream:audit[label+"_sha256"]=hashlib.file_digest(stream,"sha256").hexdigest()
    export(hierarchy,path,source_sha,config,audit)
    return audit


# ============================================================================
# FlatQuant Kronecker-Factored Affine Outlier Smoothing
# Reference: Sun et al., "FlatQuant: Flatness Matters for LLM Quantization",
# ICML 2025 (arXiv:2410.09426).
# Pure NumPy implementation with optional PyTorch tensor interoperability.
# ============================================================================

def _factor_kronecker_dim(dim):
    """Factor dim = d_l * d_r with d_l <= d_r as close to sqrt(dim) as possible."""
    if dim <= 0:
        raise ValueError(f"FlatQuant dimension must be positive, got {dim}")
    root = int(math.isqrt(dim))
    for d_l in range(root, 0, -1):
        if dim % d_l == 0:
            return d_l, dim // d_l
    return 1, dim


def _orthogonal_mixer(d):
    """Build an exact d x d orthogonal mixing matrix (Hadamard for powers of 2, DCT-II otherwise)."""
    if d <= 0:
        raise ValueError(f"invalid mixer dimension {d}")
    if (d & (d - 1)) == 0:
        h = np.array([[1.0]], dtype=np.float64)
        while h.shape[0] < d:
            h = np.block([[h, h], [h, -h]])
        return h / math.sqrt(float(d))
    n = np.arange(d, dtype=np.float64)[None, :]
    k = np.arange(d, dtype=np.float64)[:, None]
    c = np.cos(math.pi * (n + 0.5) * k / float(d))
    c[0, :] *= math.sqrt(1.0 / float(d))
    if d > 1:
        c[1:, :] *= math.sqrt(2.0 / float(d))
    return c


def fit_flatquant_kronecker(activations, weights=None, d_l=None, d_r=None,
                            alpha=0.5, max_cond=32.0):
    """Fit exact Kronecker-factored smoothing matrices (P_L, P_R) and their inverses.

    Constructs P_L = diag(1 / s_L) @ Q_L and P_R = diag(1 / s_R) @ Q_R where
    Q_L, Q_R are orthogonal Hadamard/DCT mixers and (s_L, s_R) is the optimal
    rank-1 log-space Kronecker diagonal smoothing factor balancing activation
    (and optional row-major weight) channel magnitudes.

    Preserves exact matmul invariance: (X P)(P^{-1} W^T) = X W^T, where
      X_tilde = apply_flatquant_kronecker(X, P_L, P_R, is_weight_row=False)
      W_tilde = apply_flatquant_kronecker(W, P_L_inv, P_R_inv, is_weight_row=True)
    """
    is_torch = _HAS_TORCH and isinstance(activations, torch.Tensor)
    orig_dtype = activations.dtype if is_torch else np.asarray(activations).dtype
    orig_device = activations.device if is_torch else None

    x_np = activations.detach().cpu().numpy().astype(np.float64, copy=False) if is_torch else np.asarray(activations, dtype=np.float64)
    if x_np.ndim < 1:
        raise ValueError("activations must have at least 1 dimension")
    dim = x_np.shape[-1]
    x_2d = x_np.reshape(-1, dim)

    if d_l is None or d_r is None:
        d_l, d_r = _factor_kronecker_dim(dim)
    elif d_l * d_r != dim:
        raise ValueError(f"d_l * d_r ({d_l} * {d_r}) must equal activation dim ({dim})")

    act_scale = np.maximum(np.max(np.abs(x_2d), axis=0), 1e-6)
    if weights is not None:
        w_is_torch = _HAS_TORCH and isinstance(weights, torch.Tensor)
        w_np = weights.detach().cpu().numpy().astype(np.float64, copy=False) if w_is_torch else np.asarray(weights, dtype=np.float64)
        if w_np.shape[-1] != dim:
            raise ValueError(f"weights last dim ({w_np.shape[-1]}) must match activation dim ({dim})")
        w_2d = w_np.reshape(-1, dim)
        w_scale = np.maximum(np.max(np.abs(w_2d), axis=0), 1e-6)
        target = np.power(act_scale, alpha) / np.power(w_scale, 1.0 - alpha)
    else:
        target = act_scale

    log_t = np.log(np.maximum(target, 1e-12)).reshape(d_l, d_r)
    mean_log = float(np.mean(log_t))
    log_sl = np.mean(log_t, axis=1) - 0.5 * mean_log
    log_sr = np.mean(log_t, axis=0) - 0.5 * mean_log

    # Bound per-factor condition number for numerical stability in FP32.
    half_span = 0.5 * math.log(max(float(max_cond), 1.0))
    log_sl = np.clip(log_sl - np.mean(log_sl), -half_span, half_span)
    log_sr = np.clip(log_sr - np.mean(log_sr), -half_span, half_span)
    s_l = np.exp(log_sl)
    s_r = np.exp(log_sr)

    q_l = _orthogonal_mixer(d_l)
    q_r = _orthogonal_mixer(d_r)

    p_l = (1.0 / s_l)[:, None] * q_l
    p_r = (1.0 / s_r)[:, None] * q_r
    p_l_inv = q_l.T * s_l[None, :]
    p_r_inv = q_r.T * s_r[None, :]

    if is_torch:
        out_dtype = orig_dtype if orig_dtype in (torch.float32, torch.float64) else torch.float32
        return {
            "P_L": torch.from_numpy(p_l).to(device=orig_device, dtype=out_dtype),
            "P_R": torch.from_numpy(p_r).to(device=orig_device, dtype=out_dtype),
            "P_L_inv": torch.from_numpy(p_l_inv).to(device=orig_device, dtype=out_dtype),
            "P_R_inv": torch.from_numpy(p_r_inv).to(device=orig_device, dtype=out_dtype),
            "d_l": d_l,
            "d_r": d_r,
        }
    out_np_dtype = np.float64 if orig_dtype == np.float64 else np.float32
    return {
        "P_L": p_l.astype(out_np_dtype),
        "P_R": p_r.astype(out_np_dtype),
        "P_L_inv": p_l_inv.astype(out_np_dtype),
        "P_R_inv": p_r_inv.astype(out_np_dtype),
        "d_l": d_l,
        "d_r": d_r,
    }


def apply_flatquant_kronecker(tensor, p_l, p_r, is_weight_row=False):
    """Apply Kronecker transform (P_L \otimes P_R) to activations or row-major weights.

    - For activations (is_weight_row=False): mat(out) = P_L^T @ mat(x) @ P_R
    - For weight rows (is_weight_row=True):  mat(out) = P_L_inv @ mat(w) @ P_R_inv^T
    """
    is_torch = _HAS_TORCH and isinstance(tensor, torch.Tensor)
    if is_torch:
        d_l, d_r = int(p_l.shape[0]), int(p_r.shape[0])
        lead = tensor.shape[:-1]
        mat = tensor.reshape(*lead, d_l, d_r)
        if not is_weight_row:
            out = torch.einsum("...ab,ai,bj->...ij", mat, p_l, p_r)
        else:
            out = torch.einsum("...ab,ia,jb->...ij", mat, p_l, p_r)
        return out.reshape(*lead, d_l * d_r)

    arr = np.asarray(tensor)
    p_l_arr = np.asarray(p_l)
    p_r_arr = np.asarray(p_r)
    d_l, d_r = int(p_l_arr.shape[0]), int(p_r_arr.shape[0])
    lead = arr.shape[:-1]
    mat = arr.reshape(*lead, d_l, d_r)
    if not is_weight_row:
        out = np.einsum("...ab,ai,bj->...ij", mat, p_l_arr, p_r_arr)
    else:
        out = np.einsum("...ab,ia,jb->...ij", mat, p_l_arr, p_r_arr)
    return out.reshape(*lead, d_l * d_r)
