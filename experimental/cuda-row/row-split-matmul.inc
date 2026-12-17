// Peer-to-peer capability cache (lazily probes cudaDeviceCanAccessPeer and
// enables direct peer access once per device pair).
struct photon_row_p2p_state {
    std::mutex mu;
    bool initialized = false;
    bool disabled = false;
    std::array<std::array<bool, GGML_CUDA_MAX_DEVICES>, GGML_CUDA_MAX_DEVICES> access{};

    bool can_peer(int src, int dst, int n_devices) {
        if (src == dst || src < 0 || dst < 0 ||
            src >= GGML_CUDA_MAX_DEVICES || dst >= GGML_CUDA_MAX_DEVICES) {
            return false;
        }
        std::lock_guard<std::mutex> lock(mu);
        if (!initialized) {
            const char * dis = std::getenv("PHOTON_ROW_DISABLE_P2P");
            disabled = dis && (photon_row_ieq(dis, "1") || photon_row_ieq(dis, "true"));
            if (!disabled) {
                const int count = std::min(n_devices, GGML_CUDA_MAX_DEVICES);
                for (int i = 0; i < count; ++i) {
                    for (int j = 0; j < count; ++j) {
                        if (i == j) continue;
                        int can = 0;
                        if (cudaDeviceCanAccessPeer(&can, i, j) == cudaSuccess && can) {
                            ggml_cuda_set_device(i);
                            const cudaError_t err = cudaDeviceEnablePeerAccess(j, 0);
                            if (err == cudaSuccess || err == cudaErrorPeerAccessAlreadyEnabled) {
                                access[i][j] = true;
                            }
                            (void) cudaGetLastError();
                        }
                    }
                }
            }
            initialized = true;
        }
        return !disabled && access[src][dst];
    }

    static photon_row_p2p_state & instance() {
        static photon_row_p2p_state state;
        return state;
    }
};

// Reusable portable pinned host staging buffer (fallback when P2P is unavailable).
struct photon_row_pinned_buf {
    void * ptr = nullptr;
    size_t cap = 0;

    void * ensure(size_t bytes, cudaStream_t drain_stream = nullptr) {
        if (bytes == 0) return ptr;
        if (bytes > cap) {
            if (ptr) {
                if (drain_stream) {
                    CUDA_CHECK(cudaStreamSynchronize(drain_stream));
                }
                (void) cudaFreeHost(ptr);
                ptr = nullptr;
                cap = 0;
            }
            const size_t alloc_bytes = std::max(bytes, cap * 2);
            CUDA_CHECK(cudaHostAlloc(&ptr, alloc_bytes, cudaHostAllocPortable));
            cap = alloc_bytes;
        }
        return ptr;
    }

    ~photon_row_pinned_buf() {
        if (ptr) {
            (void) cudaFreeHost(ptr);
            ptr = nullptr;
            cap = 0;
        }
    }
};

// Thread-local per-device execution contexts, CUDA events, and pinned staging buffers.
struct photon_row_exec_state {
    std::array<std::unique_ptr<ggml_backend_cuda_context>, GGML_CUDA_MAX_DEVICES> devices;
    std::array<cudaEvent_t, GGML_CUDA_MAX_DEVICES> input_ready{};
    std::array<cudaEvent_t, GGML_CUDA_MAX_DEVICES> peer_done{};
    std::array<cudaEvent_t, GGML_CUDA_MAX_DEVICES> pinned_consumed{};
    std::array<bool, GGML_CUDA_MAX_DEVICES> pinned_consumed_recorded{};
    photon_row_pinned_buf pinned_in;
    std::array<photon_row_pinned_buf, GGML_CUDA_MAX_DEVICES> pinned_out;

    ggml_backend_cuda_context & device_ctx(int d) {
        if (!devices[d]) {
            devices[d] = std::make_unique<ggml_backend_cuda_context>(d);
        }
        return *devices[d];
    }

    cudaEvent_t ensure_event(cudaEvent_t & ev, int dev) {
        if (!ev) {
            ggml_cuda_set_device(dev);
            CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
        }
        return ev;
    }

    ~photon_row_exec_state() {
        for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
            if (input_ready[d]) {
                ggml_cuda_set_device(d);
                (void) cudaEventDestroy(input_ready[d]);
            }
            if (peer_done[d]) {
                ggml_cuda_set_device(d);
                (void) cudaEventDestroy(peer_done[d]);
            }
            if (pinned_consumed[d]) {
                ggml_cuda_set_device(d);
                (void) cudaEventDestroy(pinned_consumed[d]);
            }
        }
    }
};

// Fast quantized/floating matmul dispatch: routes Q8_0 and k-quants through
// MMVQ / MMQ-few / MMQ instead of slow dequantize + cuBLAS GEMV.
static void photon_row_dispatch_matmul(ggml_backend_cuda_context & ctx,
                                       const ggml_tensor * src0,
                                       const ggml_tensor * src1,
                                       ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    const int64_t ne11 = src1->ne[1];
    const bool use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, nullptr, dst, cc);

    if (!use_mmq_few && ggml_cuda_should_use_mmvf(src0, src1->type, cc, warp_size, ne11, /*mul_mat_id =*/ false)) {
        ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (src1->type == GGML_TYPE_F32 &&
        ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) {
        ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (!use_mmq_few && ggml_cuda_should_use_mmvq(src0->type, cc, ne11)) {
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst, nullptr);
        return;
    }
    if (use_mmq_few) {
        ggml_cuda_mul_mat_q_few(ctx, src0, src1, nullptr, dst, nullptr);
        return;
    }
    if (ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)) {
        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst, nullptr);
        return;
    }
    ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
}

static void photon_row_matmul(ggml_backend_cuda_context & owner, ggml_tensor * out) {
    GGML_ASSERT(photon_row_supported(out));
    const auto * w = out->src[0];
    const auto * x = out->src[1];
    const auto & ty = *static_cast<photon_row_type *>(w->buffer->buft->context);
    const auto & parts = *static_cast<photon_row_parts *>(w->extra);

    static thread_local photon_row_exec_state state;
    auto & p2p = photon_row_p2p_state::instance();

    const int64_t n_x = ggml_nelements(x);
    const int64_t batch = out->ne[1];

    // Resolve opt-in wire compression (PHOTON_ROW_WIRE_FP16 / PHOTON_ROW_WIRE_DTYPE),
    // cleanly falling back to FP32 if conversion kernels are unavailable.
    photon_row_wire_dtype wire = photon_row_wire_mode();
    to_fp16_cuda_t to_fp16 = nullptr;
    to_bf16_cuda_t to_bf16 = nullptr;
    to_fp32_cuda_t from_wire = nullptr;
    if (wire == photon_row_wire_dtype::FP16) {
        to_fp16 = ggml_get_to_fp16_cuda(GGML_TYPE_F32);
        from_wire = ggml_get_to_fp32_cuda(GGML_TYPE_F16);
        if (!to_fp16 || !from_wire) {
            wire = photon_row_wire_dtype::FP32;
        }
    } else if (wire == photon_row_wire_dtype::BF16) {
        to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
        from_wire = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);
        if (!to_bf16 || !from_wire) {
            wire = photon_row_wire_dtype::FP32;
        }
    }
    const size_t wire_elem_bytes = (wire == photon_row_wire_dtype::FP32) ? sizeof(float) : sizeof(uint16_t);
    const size_t wire_x_bytes = size_t(n_x) * wire_elem_bytes;

    // Classify active peers and P2P vs pinned-host fallback per peer.
    std::array<bool, GGML_CUDA_MAX_DEVICES> active{};
    std::array<bool, GGML_CUDA_MAX_DEVICES> peer_p2p{};
    bool has_peers = false;
    bool needs_host_in = false;
    for (int d = 0; d < ty.devices; ++d) {
        const auto [lo, hi] = photon_row_span(ty, w, d);
        if (lo == hi) continue;
        active[d] = true;
        if (d != owner.device) {
            has_peers = true;
            const bool ok_in = p2p.can_peer(d, owner.device, ty.devices);
            const bool ok_out = p2p.can_peer(owner.device, d, ty.devices);
            peer_p2p[d] = ok_in && ok_out;
            if (!peer_p2p[d]) {
                needs_host_in = true;
            }
        }
    }

    using FloatAlloc = ggml_cuda_pool_alloc<float>;
    using ByteAlloc  = ggml_cuda_pool_alloc<uint8_t>;

    ggml_cuda_set_device(owner.device);
    std::unique_ptr<ByteAlloc> owner_wire_x;
    std::array<std::unique_ptr<ByteAlloc>, GGML_CUDA_MAX_DEVICES> owner_peer_stage;
    const void * owner_x_src = x->data;
    cudaEvent_t input_ready_ev = nullptr;

    if (has_peers) {
        if (wire == photon_row_wire_dtype::FP16) {
            owner_wire_x = std::make_unique<ByteAlloc>(owner.pool(), wire_x_bytes);
            to_fp16(x->data, reinterpret_cast<half *>(owner_wire_x->get()), n_x, owner.stream());
            owner_x_src = owner_wire_x->get();
        } else if (wire == photon_row_wire_dtype::BF16) {
            owner_wire_x = std::make_unique<ByteAlloc>(owner.pool(), wire_x_bytes);
            to_bf16(x->data, reinterpret_cast<nv_bfloat16 *>(owner_wire_x->get()), n_x, owner.stream());
            owner_x_src = owner_wire_x->get();
        }

        if (needs_host_in) {
            void * host_in = state.pinned_in.ensure(wire_x_bytes, owner.stream());
            CUDA_CHECK(cudaMemcpyAsync(host_in, owner_x_src, wire_x_bytes,
                                       cudaMemcpyDeviceToHost, owner.stream()));
        }

        for (int d = 0; d < ty.devices; ++d) {
            if (!active[d] || d == owner.device) continue;
            if (wire != photon_row_wire_dtype::FP32 || batch > 1) {
                const auto [lo, hi] = photon_row_span(ty, w, d);
                const size_t shard_bytes = size_t(hi - lo) * size_t(batch) * wire_elem_bytes;
                owner_peer_stage[d] = std::make_unique<ByteAlloc>(owner.pool(), shard_bytes);
            }
        }

        input_ready_ev = state.ensure_event(state.input_ready[owner.device], owner.device);
        CUDA_CHECK(cudaEventRecord(input_ready_ev, owner.stream()));
    }

    // Launch peer devices asynchronously first so they overlap with owner compute.
    std::array<std::unique_ptr<FloatAlloc>, GGML_CUDA_MAX_DEVICES> local_x, local_out;
    std::array<std::unique_ptr<ByteAlloc>,  GGML_CUDA_MAX_DEVICES> peer_wire_x, peer_wire_out;

    for (int d = 0; d < ty.devices; ++d) {
        if (!active[d] || d == owner.device) continue;
        const auto [lo, hi] = photon_row_span(ty, w, d);
        const int64_t rows = hi - lo;
        const size_t shard_elems = size_t(rows) * size_t(batch);
        const size_t wire_out_bytes = shard_elems * wire_elem_bytes;

        ggml_cuda_set_device(d);
        auto & ctx = state.device_ctx(d);
        CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), input_ready_ev, 0));

        local_x[d] = std::make_unique<FloatAlloc>(ctx.pool(), size_t(n_x));
        local_out[d] = std::make_unique<FloatAlloc>(ctx.pool(), shard_elems);

        if (wire == photon_row_wire_dtype::FP32) {
            if (peer_p2p[d]) {
                CUDA_CHECK(cudaMemcpyPeerAsync(local_x[d]->get(), d, owner_x_src, owner.device,
                                               wire_x_bytes, ctx.stream()));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(local_x[d]->get(), state.pinned_in.ptr,
                                           wire_x_bytes, cudaMemcpyHostToDevice, ctx.stream()));
            }
        } else {
            peer_wire_x[d] = std::make_unique<ByteAlloc>(ctx.pool(), wire_x_bytes);
            if (peer_p2p[d]) {
                CUDA_CHECK(cudaMemcpyPeerAsync(peer_wire_x[d]->get(), d, owner_x_src, owner.device,
                                               wire_x_bytes, ctx.stream()));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(peer_wire_x[d]->get(), state.pinned_in.ptr,
                                           wire_x_bytes, cudaMemcpyHostToDevice, ctx.stream()));
            }
            from_wire(peer_wire_x[d]->get(), local_x[d]->get(), n_x, ctx.stream());
        }

        ggml_tensor wd = *w, xd = *x, yd = *out;
        wd.ne[1] = rows;
        wd.nb[2] = wd.nb[3] = wd.nb[1] * size_t(rows);
        wd.data = parts.ptr[d];
        wd.extra = nullptr;
        xd.data = local_x[d]->get();
        yd.ne[0] = rows;
        yd.nb[1] = size_t(rows) * sizeof(float);
        yd.nb[2] = yd.nb[3] = yd.nb[1] * size_t(yd.ne[1]);
        yd.data = local_out[d]->get();
        yd.src[0] = &wd;
        yd.src[1] = &xd;

        photon_row_dispatch_matmul(ctx, &wd, &xd, &yd);

        const void * peer_out_src = local_out[d]->get();
        if (wire == photon_row_wire_dtype::FP16) {
            peer_wire_out[d] = std::make_unique<ByteAlloc>(ctx.pool(), wire_out_bytes);
            to_fp16(local_out[d]->get(), reinterpret_cast<half *>(peer_wire_out[d]->get()),
                    int64_t(shard_elems), ctx.stream());
            peer_out_src = peer_wire_out[d]->get();
        } else if (wire == photon_row_wire_dtype::BF16) {
            peer_wire_out[d] = std::make_unique<ByteAlloc>(ctx.pool(), wire_out_bytes);
            to_bf16(local_out[d]->get(), reinterpret_cast<nv_bfloat16 *>(peer_wire_out[d]->get()),
                    int64_t(shard_elems), ctx.stream());
            peer_out_src = peer_wire_out[d]->get();
        }

        if (peer_p2p[d]) {
            void * dst_ptr = (wire == photon_row_wire_dtype::FP32 && batch == 1)
                ? static_cast<void *>(static_cast<float *>(out->data) + lo)
                : static_cast<void *>(owner_peer_stage[d]->get());
            CUDA_CHECK(cudaMemcpyPeerAsync(dst_ptr, owner.device, peer_out_src, d,
                                           wire_out_bytes, ctx.stream()));
        } else {
            if (state.pinned_consumed_recorded[d]) {
                CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), state.pinned_consumed[d], 0));
            }
            void * host_out = state.pinned_out[d].ensure(wire_out_bytes, owner.stream());
            CUDA_CHECK(cudaMemcpyAsync(host_out, peer_out_src, wire_out_bytes,
                                       cudaMemcpyDeviceToHost, ctx.stream()));
        }

        cudaEvent_t done_ev = state.ensure_event(state.peer_done[d], d);
        CUDA_CHECK(cudaEventRecord(done_ev, ctx.stream()));

        static thread_local int trace[GGML_CUDA_MAX_DEVICES]{};
        if (std::getenv("PHOTON_ROW_TRACE") && trace[d]++ < 3) {
            GGML_LOG_INFO("PHOTON row matmul: weight=%s CUDA%d rows=[%lld,%lld) batch=%lld p2p=%d wire=%d\n",
                          w->name, d, (long long) lo, (long long) hi, (long long) batch,
                          peer_p2p[d] ? 1 : 0, int(wire));
        }

        // Pool allocations are stream-ordered on ctx.stream(); release on device d.
        peer_wire_out[d].reset();
        peer_wire_x[d].reset();
        local_out[d].reset();
        local_x[d].reset();
    }

    // Execute owner device shard directly on owner.stream() with zero host bounce.
    ggml_cuda_set_device(owner.device);
    if (active[owner.device]) {
        const auto [lo, hi] = photon_row_span(ty, w, owner.device);
        const int64_t rows = hi - lo;
        ggml_tensor wd = *w, xd = *x, yd = *out;
        wd.ne[1] = rows;
        wd.nb[2] = wd.nb[3] = wd.nb[1] * size_t(rows);
        wd.data = parts.ptr[owner.device];
        wd.extra = nullptr;
        yd.ne[0] = rows;
        yd.nb[1] = size_t(rows) * sizeof(float);
        yd.nb[2] = yd.nb[3] = yd.nb[1] * size_t(yd.ne[1]);
        yd.src[0] = &wd;
        yd.src[1] = &xd;

        if (batch == 1) {
            yd.data = static_cast<float *>(out->data) + lo;
            photon_row_dispatch_matmul(owner, &wd, &xd, &yd);
        } else {
            FloatAlloc owner_out_buf(owner.pool(), size_t(rows) * size_t(batch));
            yd.data = owner_out_buf.get();
            photon_row_dispatch_matmul(owner, &wd, &xd, &yd);
            const size_t width = size_t(rows) * sizeof(float);
            CUDA_CHECK(cudaMemcpy2DAsync(static_cast<float *>(out->data) + lo, out->nb[1],
                                         owner_out_buf.get(), width, width, size_t(batch),
                                         cudaMemcpyDeviceToDevice, owner.stream()));
        }

        static thread_local int owner_trace = 0;
        if (std::getenv("PHOTON_ROW_TRACE") && owner_trace++ < 3) {
            GGML_LOG_INFO("PHOTON row matmul: weight=%s CUDA%d(owner) rows=[%lld,%lld) batch=%lld\n",
                          w->name, owner.device, (long long) lo, (long long) hi, (long long) batch);
        }
    }

    // Gather peer outputs on owner.stream() via non-blocking stream waits.
    for (int d = 0; d < ty.devices; ++d) {
        if (!active[d] || d == owner.device) continue;
        const auto [lo, hi] = photon_row_span(ty, w, d);
        const int64_t rows = hi - lo;
        const size_t shard_elems = size_t(rows) * size_t(batch);
        const size_t wire_out_bytes = shard_elems * wire_elem_bytes;

        CUDA_CHECK(cudaStreamWaitEvent(owner.stream(), state.peer_done[d], 0));

        if (!peer_p2p[d]) {
            void * dst_ptr = (wire == photon_row_wire_dtype::FP32 && batch == 1)
                ? static_cast<void *>(static_cast<float *>(out->data) + lo)
                : static_cast<void *>(owner_peer_stage[d]->get());
            CUDA_CHECK(cudaMemcpyAsync(dst_ptr, state.pinned_out[d].ptr, wire_out_bytes,
                                       cudaMemcpyHostToDevice, owner.stream()));
            cudaEvent_t consumed_ev = state.ensure_event(state.pinned_consumed[d], owner.device);
            CUDA_CHECK(cudaEventRecord(consumed_ev, owner.stream()));
            state.pinned_consumed_recorded[d] = true;
        }

        if (wire != photon_row_wire_dtype::FP32) {
            if (batch == 1) {
                from_wire(owner_peer_stage[d]->get(), static_cast<float *>(out->data) + lo,
                          int64_t(shard_elems), owner.stream());
            } else {
                FloatAlloc fp32_stage(owner.pool(), shard_elems);
                from_wire(owner_peer_stage[d]->get(), fp32_stage.get(),
                          int64_t(shard_elems), owner.stream());
                const size_t width = size_t(rows) * sizeof(float);
                CUDA_CHECK(cudaMemcpy2DAsync(static_cast<float *>(out->data) + lo, out->nb[1],
                                             fp32_stage.get(), width, width, size_t(batch),
                                             cudaMemcpyDeviceToDevice, owner.stream()));
            }
        } else if (batch > 1) {
            const size_t width = size_t(rows) * sizeof(float);
            CUDA_CHECK(cudaMemcpy2DAsync(static_cast<float *>(out->data) + lo, out->nb[1],
                                         owner_peer_stage[d]->get(), width, width, size_t(batch),
                                         cudaMemcpyDeviceToDevice, owner.stream()));
        }
    }
}
