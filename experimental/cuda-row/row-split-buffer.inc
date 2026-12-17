// Experimental row-split buffer. Applies to ordinary two-dimensional weights;
// experts, embeddings, and scaled or transformed matmuls retain their normal placement.
static constexpr int64_t PHOTON_ROW_ALIGN = 64;

enum class photon_row_wire_dtype {
    FP32 = 0,
    FP16 = 1,
    BF16 = 2,
};

struct photon_row_type {
    std::array<double, GGML_CUDA_MAX_DEVICES + 1> boundary{};
    std::string name;
    int devices = 0;
};

struct photon_row_parts {
    std::array<void *, GGML_CUDA_MAX_DEVICES> ptr{};
    ~photon_row_parts() {
        for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
            if (ptr[d]) {
                ggml_cuda_set_device(d);
                cudaFree(ptr[d]);
            }
        }
    }
};

struct photon_row_buffer {
    std::vector<std::unique_ptr<photon_row_parts>> parts;
};

struct photon_row_xfer_streams {
    std::mutex mu;
    std::array<cudaStream_t, GGML_CUDA_MAX_DEVICES> streams{};

    cudaStream_t get(int d) {
        std::lock_guard<std::mutex> lock(mu);
        if (!streams[d]) {
            ggml_cuda_set_device(d);
            CUDA_CHECK(cudaStreamCreateWithFlags(&streams[d], cudaStreamNonBlocking));
        }
        return streams[d];
    }

    ~photon_row_xfer_streams() {
        for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
            if (streams[d]) {
                ggml_cuda_set_device(d);
                (void) cudaStreamDestroy(streams[d]);
                streams[d] = nullptr;
            }
        }
    }

    static photon_row_xfer_streams & instance() {
        static photon_row_xfer_streams pool;
        return pool;
    }
};

static bool photon_row_ieq(const char * a, const char * b) {
    if (!a || !b) return false;
    while (*a && *b) {
        char ca = (*a >= 'A' && *a <= 'Z') ? char(*a - 'A' + 'a') : *a;
        char cb = (*b >= 'A' && *b <= 'Z') ? char(*b - 'A' + 'a') : *b;
        if (ca != cb) return false;
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

static photon_row_wire_dtype photon_row_wire_mode() {
    if (const char * dt = std::getenv("PHOTON_ROW_WIRE_DTYPE")) {
        if (photon_row_ieq(dt, "bf16")) return photon_row_wire_dtype::BF16;
        if (photon_row_ieq(dt, "fp16") || photon_row_ieq(dt, "f16") || photon_row_ieq(dt, "1")) {
            return photon_row_wire_dtype::FP16;
        }
        return photon_row_wire_dtype::FP32;
    }
    if (const char * fp16 = std::getenv("PHOTON_ROW_WIRE_FP16")) {
        if (photon_row_ieq(fp16, "bf16")) return photon_row_wire_dtype::BF16;
        if (photon_row_ieq(fp16, "1") || photon_row_ieq(fp16, "true") ||
            photon_row_ieq(fp16, "on") || photon_row_ieq(fp16, "fp16") ||
            photon_row_ieq(fp16, "f16")) {
            return photon_row_wire_dtype::FP16;
        }
    }
    return photon_row_wire_dtype::FP32;
}

static const char * photon_row_name(ggml_backend_buffer_type_t type) {
    return static_cast<photon_row_type *>(type->context)->name.c_str();
}

static bool photon_row_is(ggml_backend_buffer_type_t b) {
    return b && b->iface.get_name == photon_row_name;
}

static bool photon_row_tensor(const ggml_tensor * t) {
    return t && t->buffer && photon_row_is(t->buffer->buft);
}

static bool photon_row_node(const ggml_tensor * node) {
    if (!node) return false;
    if (photon_row_tensor(node)) return true;
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        if (photon_row_tensor(node->src[j])) return true;
    }
    return false;
}

// Per-node fusion guard: only bypass CUDA fusion when the current node or a
// bounded multi-op fusion window that can swallow a MUL_MAT actually touches a
// row-split tensor, leaving all non-split ops (RMS_NORM+MUL, ROPE, ADD, etc.)
// free to fuse.
static bool photon_row_blocks_fusion(const ggml_cgraph * cgraph, int i) {
    if (!cgraph || i < 0 || i >= cgraph->n_nodes) return false;
    const ggml_tensor * node = cgraph->nodes[i];
    if (photon_row_node(node)) return true;

    int lookahead = 1;
    if (node->op == GGML_OP_MUL_MAT) {
        lookahead = 5;  // mul_mat + [add] + mul_mat + [add] + glu
    } else if (node->op == GGML_OP_MUL_MAT_ID) {
        lookahead = 6;  // shared-expert routed + shared gate/up/glu
    } else if (node->op == GGML_OP_CONCAT) {
        lookahead = 12; // loop_ctrl / depth_mix multi-op patterns
    } else if (node->op == GGML_OP_RMS_NORM &&
               i + 1 < cgraph->n_nodes &&
               cgraph->nodes[i + 1]->op == GGML_OP_CONCAT) {
        lookahead = 8;  // depth_mix starting at RMS_NORM -> CONCAT
    }

    const int end = std::min(cgraph->n_nodes, i + lookahead);
    for (int k = i + 1; k < end; ++k) {
        if (photon_row_node(cgraph->nodes[k])) return true;
    }
    return false;
}

static int64_t photon_row_align_boundary(int64_t n, double frac) {
    if (n <= 0 || frac <= 0.0) return 0;
    if (frac >= 1.0) return n;
    const int64_t raw = int64_t(double(n) * frac + 0.5);
    if (n < PHOTON_ROW_ALIGN) {
        return std::max<int64_t>(0, std::min<int64_t>(n, raw));
    }
    const int64_t max_aligned = (n / PHOTON_ROW_ALIGN) * PHOTON_ROW_ALIGN;
    int64_t aligned = ((raw + PHOTON_ROW_ALIGN / 2) / PHOTON_ROW_ALIGN) * PHOTON_ROW_ALIGN;
    aligned = std::min<int64_t>(aligned, max_aligned);
    if (n >= 2 * PHOTON_ROW_ALIGN) {
        if (aligned == 0) {
            aligned = PHOTON_ROW_ALIGN;
        } else if (aligned == n) {
            aligned = ((n - 1) / PHOTON_ROW_ALIGN) * PHOTON_ROW_ALIGN;
        }
    }
    return aligned;
}

static std::pair<int64_t, int64_t> photon_row_span(const photon_row_type & type, const ggml_tensor * t, int d) {
    const int64_t n = t->ne[1];
    const int64_t lo = (d == 0) ? 0 : photon_row_align_boundary(n, type.boundary[d]);
    const int64_t hi = (d + 1 == type.devices) ? n : photon_row_align_boundary(n, type.boundary[d + 1]);
    return {lo, std::max<int64_t>(lo, hi)};
}

static double photon_row_device_bw_weight(int d) {
    int mem_clk_khz = 0;
    int bus_width_bits = 0;
    const cudaError_t e1 = cudaDeviceGetAttribute(&mem_clk_khz, cudaDevAttrMemoryClockRate, d);
    const cudaError_t e2 = cudaDeviceGetAttribute(&bus_width_bits, cudaDevAttrGlobalMemoryBusWidth, d);
    if (e1 == cudaSuccess && e2 == cudaSuccess && mem_clk_khz > 0 && bus_width_bits > 0) {
        return double(mem_clk_khz) * double(bus_width_bits);
    }
    (void) cudaGetLastError();
    return 1.0;
}

static bool photon_row_parse_bw_weights(const char * env, int devices,
                                        std::array<double, GGML_CUDA_MAX_DEVICES> & weights) {
    if (!env || !*env || devices <= 0) return false;
    const char * p = env;
    double total = 0.0;
    for (int i = 0; i < devices; ++i) {
        char * end = nullptr;
        const double v = std::strtod(p, &end);
        if (end == p || v < 0.0) return false;
        weights[i] = v;
        total += v;
        while (*end == ' ' || *end == '\t') ++end;
        if (i + 1 < devices) {
            if (*end != ',' && *end != ':') return false;
            p = end + 1;
        }
    }
    return total > 0.0;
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
    for (int d = 0; d < ty.devices; ++d) {
        const auto [lo, hi] = photon_row_span(ty, t, d);
        if (lo == hi) continue;
        ggml_cuda_set_device(d);
        if (cudaMalloc(&parts->ptr[d], size_t(hi - lo) * t->nb[1]) != cudaSuccess) {
            (void) cudaGetLastError();
            return GGML_STATUS_ALLOC_FAILED;
        }
    }
    t->extra = parts.get();
    static_cast<photon_row_buffer *>(b->context)->parts.push_back(std::move(parts));
    return GGML_STATUS_SUCCESS;
}

// Asynchronous overlapped H2D/D2H weight transfer across devices using
// per-device non-blocking CUDA streams (eliminating serial cudaDeviceSynchronize).
static void photon_row_transfer(ggml_backend_buffer_t b, const ggml_tensor * t,
                                void * host, size_t offset, size_t size, bool upload) {
    const auto & ty = *static_cast<photon_row_type *>(b->buft->context);
    const auto & parts = *static_cast<photon_row_parts *>(t->extra);
    auto & xfer = photon_row_xfer_streams::instance();
    std::array<bool, GGML_CUDA_MAX_DEVICES> touched{};

    for (int d = 0; d < ty.devices; ++d) {
        const auto [lo, hi] = photon_row_span(ty, t, d);
        const size_t begin = std::max(offset, size_t(lo) * t->nb[1]);
        const size_t end = std::min(offset + size, size_t(hi) * t->nb[1]);
        if (begin >= end) continue;
        ggml_cuda_set_device(d);
        cudaStream_t stream = xfer.get(d);
        auto * gpu = static_cast<char *>(parts.ptr[d]) + (begin - size_t(lo) * t->nb[1]);
        auto * mem = static_cast<char *>(host) + (begin - offset);
        CUDA_CHECK(cudaMemcpyAsync(upload ? gpu : mem, upload ? mem : gpu, end - begin,
                                   upload ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost,
                                   stream));
        touched[d] = true;
    }

    for (int d = 0; d < ty.devices; ++d) {
        if (!touched[d]) continue;
        ggml_cuda_set_device(d);
        CUDA_CHECK(cudaStreamSynchronize(xfer.get(d)));
    }
}

static void photon_row_set(ggml_backend_buffer_t b, ggml_tensor * t, const void * p, size_t o, size_t n) {
    photon_row_transfer(b, t, const_cast<void *>(p), o, n, true);
}

static void photon_row_get(ggml_backend_buffer_t b, const ggml_tensor * t, void * p, size_t o, size_t n) {
    photon_row_transfer(b, t, p, o, n, false);
}

static void photon_row_clear(ggml_backend_buffer_t b, uint8_t value) {
    // Only immutable model tensors are placed in this buffer, not graph temporaries.
    GGML_UNUSED(b);
    GGML_UNUSED(value);
}

static ggml_backend_buffer_t photon_row_alloc(ggml_backend_buffer_type_t ty, size_t n) {
    ggml_backend_buffer_i iface{};
    iface.free_buffer = photon_row_free;
    iface.get_base = photon_row_base;
    iface.init_tensor = photon_row_init;
    iface.set_tensor = photon_row_set;
    iface.get_tensor = photon_row_get;
    iface.clear = photon_row_clear;
    return ggml_backend_buffer_init(ty, iface, new photon_row_buffer, n);
}

static size_t photon_row_alignment(ggml_backend_buffer_type_t) { return 128; }
static bool photon_row_is_host(ggml_backend_buffer_type_t) { return false; }

static ggml_backend_buffer_type_t photon_row_type_for(int owner, const float * proportions) {
    static std::mutex m;
    using key = std::pair<int, std::array<double, GGML_CUDA_MAX_DEVICES + 1>>;
    static std::map<key, std::unique_ptr<photon_row_type>> types;
    static std::map<key, ggml_backend_buffer_type> buffers;
    std::lock_guard<std::mutex> lock(m);
    auto ty = std::make_unique<photon_row_type>();
    ty->devices = ggml_backend_cuda_get_device_count();
    ty->name = GGML_CUDA_NAME + std::to_string(owner) + "_PHOTON_ROW";

    std::array<double, GGML_CUDA_MAX_DEVICES> weights{};
    double total = 0.0;
    if (proportions) {
        for (int i = 0; i < ty->devices; ++i) {
            weights[i] = proportions[i] > 0.0f ? double(proportions[i]) : 0.0;
            total += weights[i];
        }
    }
    if (total <= 0.0) {
        if (photon_row_parse_bw_weights(std::getenv("PHOTON_ROW_BW_WEIGHTS"), ty->devices, weights)) {
            for (int i = 0; i < ty->devices; ++i) total += weights[i];
        }
    }
    if (total <= 0.0) {
        // Default to peak memory bandwidth weighting across heterogeneous GPUs.
        for (int i = 0; i < ty->devices; ++i) {
            weights[i] = photon_row_device_bw_weight(i);
            total += weights[i];
        }
    }

    ty->boundary[0] = 0.0;
    for (int i = 0; i < ty->devices; ++i) {
        ty->boundary[i + 1] = total > 0.0
            ? ty->boundary[i] + weights[i] / total
            : double(i + 1) / ty->devices;
        ty->boundary[i + 1] = std::min(ty->boundary[i + 1], 1.0);
    }
    ty->boundary[ty->devices] = 1.0;

    key k = {owner, ty->boundary};
    auto it = buffers.find(k);
    if (it != buffers.end()) return &it->second;
    auto * context = ty.get();
    types.emplace(k, std::move(ty));
    ggml_backend_buffer_type_i iface{};
    iface.get_name = photon_row_name;
    iface.alloc_buffer = photon_row_alloc;
    iface.get_alignment = photon_row_alignment;
    iface.is_host = photon_row_is_host;
    return &buffers.emplace(k, ggml_backend_buffer_type{
        iface, ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), owner), context}).first->second;
}

static bool photon_row_supported(const ggml_tensor * op) {
    if (op->op != GGML_OP_MUL_MAT || !photon_row_tensor(op->src[0])) return false;
    auto * a = op->src[0];
    auto * b = op->src[1];
    const bool supported_weight =
        a->type == GGML_TYPE_F32  || a->type == GGML_TYPE_F16  ||
        a->type == GGML_TYPE_BF16 || a->type == GGML_TYPE_Q8_0 ||
        a->type == GGML_TYPE_Q4_0 || a->type == GGML_TYPE_Q4_1 ||
        a->type == GGML_TYPE_Q5_0 || a->type == GGML_TYPE_Q5_1 ||
        a->type == GGML_TYPE_Q2_K || a->type == GGML_TYPE_Q3_K ||
        a->type == GGML_TYPE_Q4_K || a->type == GGML_TYPE_Q5_K ||
        a->type == GGML_TYPE_Q6_K;
    return supported_weight && a->ne[1] >= 64 && a->ne[2] == 1 && a->ne[3] == 1 &&
           b->type == GGML_TYPE_F32 && b->ne[2] == 1 && b->ne[3] == 1 &&
           ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_is_contiguous(op) &&
           op->type == GGML_TYPE_F32 && !op->src[2] && !op->src[3];
}

static bool photon_row_graph(const ggml_cgraph * graph) {
    for (int i = 0; i < graph->n_nodes; ++i) {
        if (photon_row_tensor(graph->nodes[i]->src[0])) return true;
    }
    return false;
}
