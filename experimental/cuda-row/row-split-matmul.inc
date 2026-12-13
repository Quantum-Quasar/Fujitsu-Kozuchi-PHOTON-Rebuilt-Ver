static void photon_row_matmul(ggml_backend_cuda_context & owner, ggml_tensor * out) {
    GGML_ASSERT(photon_row_supported(out));
    const auto * w=out->src[0];
    const auto * x=out->src[1];
    const auto & ty=*static_cast<photon_row_type *>(w->buffer->buft->context);
    const auto & parts=*static_cast<photon_row_parts *>(w->extra);
    // Host staging is intentional in this correctness-first route: it makes no
    // PCIe peer-access or identical-device assumptions.
    std::vector<float> input(ggml_nelements(x)), result(ggml_nelements(out));
    ggml_cuda_set_device(owner.device);
    CUDA_CHECK(cudaStreamSynchronize(owner.stream()));
    CUDA_CHECK(cudaMemcpy(input.data(),x->data,ggml_nbytes(x),cudaMemcpyDeviceToHost));
    static thread_local std::array<std::unique_ptr<ggml_backend_cuda_context>,GGML_CUDA_MAX_DEVICES> devices;
    using Alloc=ggml_cuda_pool_alloc<float>;
    std::array<std::unique_ptr<Alloc>,GGML_CUDA_MAX_DEVICES> local_x, local_out;
    for (int d=0;d<ty.devices;++d) {
        const auto [lo,hi]=photon_row_span(ty,w,d);
        if (lo==hi) continue;
        ggml_cuda_set_device(d);
        if (!devices[d]) devices[d]=std::make_unique<ggml_backend_cuda_context>(d);
        auto & ctx=*devices[d];
        local_x[d]=std::make_unique<Alloc>(ctx.pool(),input.size());
        local_out[d]=std::make_unique<Alloc>(ctx.pool(),size_t(hi-lo)*out->ne[1]);
        CUDA_CHECK(cudaMemcpyAsync(local_x[d]->get(),input.data(),ggml_nbytes(x),cudaMemcpyHostToDevice,ctx.stream()));
        ggml_tensor wd=*w,xd=*x,yd=*out;
        wd.ne[1]=hi-lo;
        wd.nb[2]=wd.nb[3]=wd.nb[1]*(hi-lo);
        wd.data=parts.ptr[d];
        xd.data=local_x[d]->get();
        yd.ne[0]=hi-lo;
        yd.nb[1]=(hi-lo)*sizeof(float);
        yd.nb[2]=yd.nb[3]=yd.nb[1]*yd.ne[1];
        yd.data=local_out[d]->get();
        yd.src[0]=&wd;
        yd.src[1]=&xd;
        ggml_cuda_mul_mat_cublas(ctx,&wd,&xd,&yd);
        static thread_local int trace[GGML_CUDA_MAX_DEVICES]{};
        if (std::getenv("PHOTON_ROW_TRACE") && trace[d]++ < 3) {
            GGML_LOG_INFO("PHOTON row matmul: weight=%s CUDA%d rows=[%lld,%lld) batch=%lld\n",
                          w->name, d, (long long)lo, (long long)hi, (long long)out->ne[1]);
        }
    }
    for (int d=0;d<ty.devices;++d) {
        if (!local_out[d]) continue;
        const auto [lo,hi]=photon_row_span(ty,w,d);
        const size_t width=(hi-lo)*sizeof(float);
        ggml_cuda_set_device(d);
        CUDA_CHECK(cudaMemcpy2DAsync(result.data()+lo,out->nb[1],local_out[d]->get(),width,width,
                                    out->ne[1],cudaMemcpyDeviceToHost,devices[d]->stream()));
        CUDA_CHECK(cudaStreamSynchronize(devices[d]->stream()));
        local_out[d].reset();
        local_x[d].reset();
    }
    ggml_cuda_set_device(owner.device);
    CUDA_CHECK(cudaMemcpyAsync(out->data,result.data(),ggml_nbytes(out),cudaMemcpyHostToDevice,owner.stream()));
    CUDA_CHECK(cudaStreamSynchronize(owner.stream()));
}
