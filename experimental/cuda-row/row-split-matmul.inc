static void photon_row_matmul(ggml_backend_cuda_context & owner, ggml_tensor * out) {
    GGML_ASSERT(photon_row_supported(out));
    const auto * w=out->src[0];
    const auto * x=out->src[1];
    const auto & ty=*static_cast<photon_row_type *>(w->buffer->buft->context);
    const auto & parts=*static_cast<photon_row_parts *>(w->extra);
    static const bool trace_enabled = std::getenv("PHOTON_ROW_TRACE") != nullptr;
    static thread_local std::array<std::unique_ptr<ggml_backend_cuda_context>,GGML_CUDA_MAX_DEVICES> devices;
    static thread_local std::vector<float> input_buf, result_buf;
    static thread_local int trace[GGML_CUDA_MAX_DEVICES]{};

    bool has_remote = false;
    for (int d=0; d<ty.devices; ++d) {
        if (d == owner.device) continue;
        const auto [lo, hi] = photon_row_span(ty, w, d);
        if (lo < hi) {
            has_remote = true;
            break;
        }
    }

    using Alloc=ggml_cuda_pool_alloc<float>;
    std::array<std::unique_ptr<Alloc>,GGML_CUDA_MAX_DEVICES> local_x, local_out;

    if (has_remote) {
        input_buf.resize(ggml_nelements(x));
        result_buf.resize(ggml_nelements(out));
        ggml_cuda_set_device(owner.device);
        CUDA_CHECK(cudaStreamSynchronize(owner.stream()));
        CUDA_CHECK(cudaMemcpy(input_buf.data(), x->data, ggml_nbytes(x), cudaMemcpyDeviceToHost));
    }

    for (int d=0; d<ty.devices; ++d) {
        const auto [lo, hi] = photon_row_span(ty, w, d);
        if (lo == hi) continue;
        const bool is_owner = (d == owner.device);
        ggml_cuda_set_device(d);
        ggml_backend_cuda_context * ctx_ptr = &owner;
        if (!is_owner) {
            if (!devices[d]) devices[d] = std::make_unique<ggml_backend_cuda_context>(d);
            ctx_ptr = devices[d].get();
            local_x[d] = std::make_unique<Alloc>(ctx_ptr->pool(), input_buf.size());
            CUDA_CHECK(cudaMemcpyAsync(local_x[d]->get(), input_buf.data(), ggml_nbytes(x),
                                       cudaMemcpyHostToDevice, ctx_ptr->stream()));
        }
        auto & ctx = *ctx_ptr;
        local_out[d] = std::make_unique<Alloc>(ctx.pool(), size_t(hi - lo) * out->ne[1]);
        ggml_tensor wd = *w, xd = *x, yd = *out;
        wd.ne[1] = hi - lo;
        wd.nb[2] = wd.nb[3] = wd.nb[1] * (hi - lo);
        wd.data = parts.ptr[d];
        xd.data = is_owner ? x->data : local_x[d]->get();
        yd.ne[0] = hi - lo;
        yd.nb[1] = (hi - lo) * sizeof(float);
        yd.nb[2] = yd.nb[3] = yd.nb[1] * yd.ne[1];
        yd.data = local_out[d]->get();
        yd.src[0] = &wd;
        yd.src[1] = &xd;
        ggml_cuda_mul_mat_cublas(ctx, &wd, &xd, &yd);
        if (trace_enabled && trace[d]++ < 3) {
            GGML_LOG_INFO("PHOTON row matmul: weight=%s CUDA%d rows=[%lld,%lld) batch=%lld\n",
                          w->name, d, (long long)lo, (long long)hi, (long long)out->ne[1]);
        }
    }

    // Queue all remote D2H gathers first so multi-GPU transfers overlap, then synchronize.
    if (has_remote) {
        for (int d=0; d<ty.devices; ++d) {
            if (d == owner.device || !local_out[d]) continue;
            const auto [lo, hi] = photon_row_span(ty, w, d);
            const size_t width = (hi - lo) * sizeof(float);
            ggml_cuda_set_device(d);
            CUDA_CHECK(cudaMemcpy2DAsync(result_buf.data() + lo, out->nb[1], local_out[d]->get(),
                                         width, width, out->ne[1], cudaMemcpyDeviceToHost,
                                         devices[d]->stream()));
        }
        for (int d=0; d<ty.devices; ++d) {
            if (d == owner.device || !local_out[d]) continue;
            ggml_cuda_set_device(d);
            CUDA_CHECK(cudaStreamSynchronize(devices[d]->stream()));
            local_out[d].reset();
            local_x[d].reset();
        }
    }

    ggml_cuda_set_device(owner.device);
    if (has_remote) {
        for (int d=0; d<ty.devices; ++d) {
            if (d == owner.device) continue;
            const auto [lo, hi] = photon_row_span(ty, w, d);
            if (lo == hi) continue;
            const size_t width = (hi - lo) * sizeof(float);
            CUDA_CHECK(cudaMemcpy2DAsync(static_cast<float *>(out->data) + lo, out->nb[1],
                                         result_buf.data() + lo, out->nb[1], width, out->ne[1],
                                         cudaMemcpyHostToDevice, owner.stream()));
        }
    }
    if (local_out[owner.device]) {
        const auto [lo, hi] = photon_row_span(ty, w, owner.device);
        const size_t width = (hi - lo) * sizeof(float);
        CUDA_CHECK(cudaMemcpy2DAsync(static_cast<float *>(out->data) + lo, out->nb[1],
                                     local_out[owner.device]->get(), width, width, out->ne[1],
                                     cudaMemcpyDeviceToDevice, owner.stream()));
        local_out[owner.device].reset();
    }
    if (has_remote) {
        CUDA_CHECK(cudaStreamSynchronize(owner.stream()));
    }
}
