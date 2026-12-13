// Experimental row-split buffer. Applies to ordinary two-dimensional weights;
// experts, embeddings, and scaled or transformed matmuls retain their normal placement.
struct photon_row_type {
    std::array<double, GGML_CUDA_MAX_DEVICES + 1> boundary{};
    std::string name;
    int devices = 0;
};
struct photon_row_parts {
    std::array<void *, GGML_CUDA_MAX_DEVICES> ptr{};
    ~photon_row_parts() {
        for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
            if (ptr[d]) { ggml_cuda_set_device(d); cudaFree(ptr[d]); }
        }
    }
};
struct photon_row_buffer {
    std::vector<std::unique_ptr<photon_row_parts>> parts;
};
static const char * photon_row_name(ggml_backend_buffer_type_t type) {
    return static_cast<photon_row_type *>(type->context)->name.c_str();
}
static bool photon_row_is(ggml_backend_buffer_type_t b) {
    return b && b->iface.get_name == photon_row_name;
}
static bool photon_row_tensor(const ggml_tensor * t) {
    return t && t->buffer && photon_row_is(t->buffer->buft);
}
static std::pair<int64_t, int64_t> photon_row_span(const photon_row_type & type, const ggml_tensor * t, int d) {
    const auto n = t->ne[1];
    return {int64_t(n * type.boundary[d]), d + 1 == type.devices ? n : int64_t(n * type.boundary[d+1])};
}
static void photon_row_free(ggml_backend_buffer_t b) {
    delete static_cast<photon_row_buffer *>(b->context);
}
static void * photon_row_base(ggml_backend_buffer_t) {
    // Allocation bookkeeping only; tensor storage resides in per-device parts.
    return reinterpret_cast<void *>(uintptr_t(4096));
}
static ggml_status photon_row_init(ggml_backend_buffer_t b, ggml_tensor * t) {
    if (t->view_src || !ggml_is_contiguous(t) || t->ne[2] != 1 || t->ne[3] != 1) {
        return GGML_STATUS_FAILED;
    }
    auto & ty = *static_cast<photon_row_type *>(b->buft->context);
    auto parts = std::make_unique<photon_row_parts>();
    for (int d=0; d<ty.devices; ++d) {
        const auto [lo, hi] = photon_row_span(ty, t, d);
        if (lo == hi) continue;
        ggml_cuda_set_device(d);
        if (cudaMalloc(&parts->ptr[d], (hi-lo)*t->nb[1]) != cudaSuccess) {
            (void) cudaGetLastError();
            return GGML_STATUS_ALLOC_FAILED;
        }
    }
    t->extra = parts.get();
    static_cast<photon_row_buffer *>(b->context)->parts.push_back(std::move(parts));
    return GGML_STATUS_SUCCESS;
}
static void photon_row_transfer(ggml_backend_buffer_t b, const ggml_tensor * t,
                                void * host, size_t offset, size_t size, bool upload) {
    const auto & ty = *static_cast<photon_row_type *>(b->buft->context);
    const auto & parts = *static_cast<photon_row_parts *>(t->extra);
    for (int d=0; d<ty.devices; ++d) {
        const auto [lo, hi] = photon_row_span(ty, t, d);
        const size_t begin = std::max(offset, size_t(lo)*t->nb[1]);
        const size_t end = std::min(offset+size, size_t(hi)*t->nb[1]);
        if (begin >= end) continue;
        ggml_cuda_set_device(d);
        auto * gpu = static_cast<char *>(parts.ptr[d]) + begin-size_t(lo)*t->nb[1];
        auto * mem = static_cast<char *>(host) + begin-offset;
        CUDA_CHECK(cudaMemcpy(upload ? gpu : mem, upload ? mem : gpu, end-begin,
                              upload ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost));
        if (upload) CUDA_CHECK(cudaDeviceSynchronize());
    }
}
static void photon_row_set(ggml_backend_buffer_t b, ggml_tensor * t, const void * p, size_t o, size_t n) {
    photon_row_transfer(b,t,const_cast<void *>(p),o,n,true);
}
static void photon_row_get(ggml_backend_buffer_t b, const ggml_tensor * t, void * p, size_t o, size_t n) {
    photon_row_transfer(b,t,p,o,n,false);
}
static void photon_row_clear(ggml_backend_buffer_t b, uint8_t value) {
    // Only immutable model tensors are placed in this buffer, not graph temporaries.
    GGML_UNUSED(b);
    GGML_UNUSED(value);
}
static ggml_backend_buffer_t photon_row_alloc(ggml_backend_buffer_type_t ty, size_t n) {
    ggml_backend_buffer_i iface{};
    iface.free_buffer=photon_row_free;
    iface.get_base=photon_row_base;
    iface.init_tensor=photon_row_init;
    iface.set_tensor=photon_row_set;
    iface.get_tensor=photon_row_get;
    iface.clear=photon_row_clear;
    return ggml_backend_buffer_init(ty,iface,new photon_row_buffer,n);
}
static size_t photon_row_alignment(ggml_backend_buffer_type_t) { return 128; }
static bool photon_row_is_host(ggml_backend_buffer_type_t) { return false; }
static ggml_backend_buffer_type_t photon_row_type_for(int owner, const float * proportions) {
    static std::mutex m;
    using key = std::pair<int,std::array<double,GGML_CUDA_MAX_DEVICES+1>>;
    static std::map<key,std::unique_ptr<photon_row_type>> types;
    static std::map<key,ggml_backend_buffer_type> buffers;
    std::lock_guard<std::mutex> lock(m);
    auto ty=std::make_unique<photon_row_type>();
    ty->devices=ggml_backend_cuda_get_device_count();
    ty->name=GGML_CUDA_NAME+std::to_string(owner)+"_PHOTON_ROW";
    double total=0;
    for(int i=0;i<ty->devices;++i) total+=proportions ? proportions[i] : 0;
    for(int i=0;i<ty->devices;++i) {
        ty->boundary[i+1]=total>0 ? ty->boundary[i]+proportions[i]/total : double(i+1)/ty->devices;
        ty->boundary[i+1]=std::min(ty->boundary[i+1],1.0);
    }
    ty->boundary[ty->devices]=1;
    key k={owner,ty->boundary};
    auto it=buffers.find(k);
    if(it!=buffers.end()) return &it->second;
    auto * context=ty.get();
    types.emplace(k,std::move(ty));
    ggml_backend_buffer_type_i iface{};
    iface.get_name=photon_row_name;
    iface.alloc_buffer=photon_row_alloc;
    iface.get_alignment=photon_row_alignment;
    iface.is_host=photon_row_is_host;
    return &buffers.emplace(k,ggml_backend_buffer_type{
        iface,ggml_backend_reg_dev_get(ggml_backend_cuda_reg(),owner),context}).first->second;
}
static bool photon_row_supported(const ggml_tensor * op) {
    if (op->op!=GGML_OP_MUL_MAT || !photon_row_tensor(op->src[0])) return false;
    auto * a=op->src[0];
    auto * b=op->src[1];
    const bool simple_weight=a->type==GGML_TYPE_F32 || a->type==GGML_TYPE_F16 ||
                             a->type==GGML_TYPE_BF16 || a->type==GGML_TYPE_Q8_0;
    return simple_weight && a->ne[1]>=64 && a->ne[2]==1 && a->ne[3]==1 &&
           b->type==GGML_TYPE_F32 && b->ne[2]==1 && b->ne[3]==1 &&
           ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_is_contiguous(op) &&
           op->type==GGML_TYPE_F32 && !op->src[2] && !op->src[3];
}
static bool photon_row_graph(const ggml_cgraph * graph) {
    for(int i=0;i<graph->n_nodes;++i) {
        if (photon_row_tensor(graph->nodes[i]->src[0])) return true;
    }
    return false;
}
