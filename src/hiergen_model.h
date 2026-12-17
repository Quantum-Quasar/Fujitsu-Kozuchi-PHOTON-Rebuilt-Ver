#pragma once

template <typename T>
struct MatrixView {
    T * ptr = nullptr;
    int rows = 0;
    int cols = 0;

    T * row(int r) { return ptr + static_cast<size_t>(r) * cols; }
    const T * row(int r) const { return ptr + static_cast<size_t>(r) * cols; }
    size_t size() const { return static_cast<size_t>(rows) * cols; }
    bool empty() const { return rows == 0 || cols == 0; }
};

// Reusable flat scratchpad arena eliminating per-chunk, per-rollover, and
// per-MTP-step heap allocations in LearnedHierarchy::summarize/condition/predict_mtp.
struct HierarchyScratch {
    std::vector<float> pooled;       // groups * width
    std::vector<float> flat_rows;    // chunk * width
    std::vector<float> row_buf;      // width (zero-MLP streaming)
    std::vector<float> logits;       // chunk
    std::vector<float> mean;         // width
    std::vector<float> hidden;       // max(rank, mtp_rank)
    std::vector<float> delta;        // width
    std::vector<float> parent_norm;  // width
    std::vector<float> expanded;     // prefix * width
    std::vector<float> prefix_flat;  // prefix * width
    std::vector<float> mtp_input;    // 2 * width
    std::vector<float> mtp_latent;   // mtp_rank
    std::vector<float> mtp_states;   // mtp_steps * width
    std::vector<float> token_emb;    // width

    void reserve(int width, int chunk, int groups, int rank, int prefix, int mtp_steps, int mtp_rank) {
        pooled.resize(static_cast<size_t>(groups) * width);
        flat_rows.resize(static_cast<size_t>(chunk) * width);
        row_buf.resize(static_cast<size_t>(width));
        logits.resize(static_cast<size_t>(chunk));
        mean.resize(static_cast<size_t>(width));
        hidden.resize(static_cast<size_t>(std::max(1, std::max(rank, mtp_rank))));
        delta.resize(static_cast<size_t>(width));
        parent_norm.resize(static_cast<size_t>(width));
        expanded.resize(static_cast<size_t>(prefix) * width);
        prefix_flat.resize(static_cast<size_t>(prefix) * width);
        mtp_input.resize(static_cast<size_t>(2) * width);
        mtp_latent.resize(static_cast<size_t>(std::max(1, mtp_rank)));
        mtp_states.resize(static_cast<size_t>(std::max(1, mtp_steps)) * width);
        token_emb.resize(static_cast<size_t>(width));
    }
};

// Exact Rank-r Orthogonal-Cone Branch-and-Bound Argmax Index.
// For a collapsed matrix M = W_out * U_j in R^{V x r} and optional bias b in R^V,
// partitions rows into B spherical clusters with unit centroids c_b and exact bounds
// (alpha_min, alpha_max, R_b, bias_max). At query time, evaluates clusters in
// descending upper-bound order:
//   U_b(z) = max(alpha_max * beta_b, alpha_min * beta_b) + R_b * ||z_perp,b||_2 + bias_max
// stopping immediately when U_b(z) <= tau (100% mathematically exact argmax).
class ConeBnBArgmaxIndex {
public:
    struct QueryStats {
        int rows_evaluated = 0;
        int clusters_evaluated = 0;
        int total_rows = 0;
        int total_clusters = 0;
    };

    bool empty() const { return total_rows_ == 0 || rank_ == 0; }
    int num_rows() const { return total_rows_; }
    int rank() const { return rank_; }
    int num_clusters() const { return num_clusters_; }

    void build(const float * M, int V, int r, const float * bias = nullptr, int requested_clusters = 0) {
        total_rows_ = V;
        rank_ = r;
        has_bias_ = (bias != nullptr);
        if (V <= 0 || r <= 0) {
            num_clusters_ = 0;
            return;
        }
        int B = requested_clusters > 0
            ? std::min(V, requested_clusters)
            : std::min(V, std::max(64, std::min(1024, static_cast<int>(std::round(std::sqrt(static_cast<double>(V)) * 2.0)))));
        if (B < 1) B = 1;

        // Normalize rows for spherical k-means direction clustering.
        std::vector<float> unit_rows(static_cast<size_t>(V) * r, 0.0f);
        std::vector<float> row_norms(static_cast<size_t>(V), 0.0f);
        for (int i = 0; i < V; ++i) {
            const float * src = M + static_cast<size_t>(i) * r;
            float * dst = unit_rows.data() + static_cast<size_t>(i) * r;
            const float n2 = photon_simd::sum_sq_f32(src, r);
            const float n = std::sqrt(n2);
            row_norms[i] = n;
            if (n > 1.0e-12f) {
                const float inv_n = 1.0f / n;
                for (int k = 0; k < r; ++k) dst[k] = src[k] * inv_n;
            } else {
                dst[0] = 1.0f;
            }
        }

        // Deterministic strided seeding across V.
        std::vector<float> tmp_centroids(static_cast<size_t>(B) * r, 0.0f);
        for (int b = 0; b < B; ++b) {
            const int seed_idx = static_cast<int>((static_cast<int64_t>(b) * V) / B);
            std::memcpy(tmp_centroids.data() + static_cast<size_t>(b) * r,
                        unit_rows.data() + static_cast<size_t>(seed_idx) * r,
                        static_cast<size_t>(r) * sizeof(float));
        }

        std::vector<int> assign(static_cast<size_t>(V), 0);
        std::vector<float> accum(static_cast<size_t>(B) * r, 0.0f);
        std::vector<int> counts(static_cast<size_t>(B), 0);
        std::vector<float> sims(static_cast<size_t>(B), 0.0f);

        constexpr int kLloydIters = 10;
        for (int iter = 0; iter < kLloydIters; ++iter) {
            std::fill(accum.begin(), accum.end(), 0.0f);
            std::fill(counts.begin(), counts.end(), 0);
            for (int i = 0; i < V; ++i) {
                const float * u = unit_rows.data() + static_cast<size_t>(i) * r;
                photon_simd::matvec_4row_f32(tmp_centroids.data(), u, sims.data(), B, r);
                int best_b = 0;
                float best_sim = sims[0];
                for (int b = 1; b < B; ++b) {
                    if (sims[b] > best_sim) {
                        best_sim = sims[b];
                        best_b = b;
                    }
                }
                assign[i] = best_b;
                ++counts[best_b];
                // Weight centroid accumulation by row norm so large-norm directions get tighter cones.
                const float w = std::max(row_norms[i], 1.0e-6f);
                photon_simd::axpy_f32(accum.data() + static_cast<size_t>(best_b) * r, u, w, r);
            }
            for (int b = 0; b < B; ++b) {
                if (counts[b] > 0) {
                    float * c = tmp_centroids.data() + static_cast<size_t>(b) * r;
                    const float * a = accum.data() + static_cast<size_t>(b) * r;
                    const float n = std::sqrt(photon_simd::sum_sq_f32(a, r));
                    if (n > 1.0e-12f) {
                        const float inv_n = 1.0f / n;
                        for (int k = 0; k < r; ++k) c[k] = a[k] * inv_n;
                    }
                }
            }
        }

        // Compact non-empty clusters and pack rows contiguously in memory.
        std::vector<int> cluster_map(static_cast<size_t>(B), -1);
        int active = 0;
        for (int b = 0; b < B; ++b) {
            if (counts[b] > 0) {
                cluster_map[b] = active++;
            }
        }
        num_clusters_ = active;
        centroids_.assign(static_cast<size_t>(active) * r, 0.0f);
        offsets_.assign(static_cast<size_t>(active) + 1, 0);
        alpha_min_.assign(static_cast<size_t>(active), std::numeric_limits<float>::infinity());
        alpha_max_.assign(static_cast<size_t>(active), -std::numeric_limits<float>::infinity());
        radius_.assign(static_cast<size_t>(active), 0.0f);
        bias_max_.assign(static_cast<size_t>(active), 0.0f);

        for (int b = 0; b < B; ++b) {
            const int cb = cluster_map[b];
            if (cb < 0) continue;
            std::memcpy(centroids_.data() + static_cast<size_t>(cb) * r,
                        tmp_centroids.data() + static_cast<size_t>(b) * r,
                        static_cast<size_t>(r) * sizeof(float));
            offsets_[cb + 1] = counts[b];
        }
        for (int cb = 0; cb < active; ++cb) {
            offsets_[cb + 1] += offsets_[cb];
        }

        packed_M_.resize(static_cast<size_t>(V) * r);
        packed_ids_.resize(static_cast<size_t>(V));
        if (has_bias_) {
            packed_bias_.resize(static_cast<size_t>(V));
            std::fill(bias_max_.begin(), bias_max_.end(), -std::numeric_limits<float>::infinity());
        } else {
            packed_bias_.clear();
        }

        std::vector<int> cursor(offsets_.begin(), offsets_.begin() + active);
        std::vector<float> residual(static_cast<size_t>(r));
        for (int i = 0; i < V; ++i) {
            const int cb = cluster_map[assign[i]];
            const int pos = cursor[cb]++;
            const float * row = M + static_cast<size_t>(i) * r;
            const float * c = centroids_.data() + static_cast<size_t>(cb) * r;
            std::memcpy(packed_M_.data() + static_cast<size_t>(pos) * r, row, static_cast<size_t>(r) * sizeof(float));
            packed_ids_[pos] = static_cast<llama_token>(i);
            const float alpha = photon_simd::dot_f32(row, c, r);
            if (alpha < alpha_min_[cb]) alpha_min_[cb] = alpha;
            if (alpha > alpha_max_[cb]) alpha_max_[cb] = alpha;
            double r2 = 0.0;
            for (int k = 0; k < r; ++k) {
                const double diff = static_cast<double>(row[k]) - static_cast<double>(alpha) * static_cast<double>(c[k]);
                r2 += diff * diff;
            }
            const float rad = static_cast<float>(std::sqrt(r2));
            if (rad > radius_[cb]) radius_[cb] = rad;
            if (has_bias_) {
                packed_bias_[pos] = bias[i];
                if (bias[i] > bias_max_[cb]) bias_max_[cb] = bias[i];
            }
        }
    }

    llama_token argmax(const float * z, QueryStats * stats = nullptr) const {
        require(!empty(), "ConeBnBArgmaxIndex is empty");
        const int B = num_clusters_;
        const int r = rank_;

        thread_local std::vector<float> betas;
        thread_local std::vector<float> ubs;
        thread_local std::vector<int> order;
        thread_local std::vector<float> scores;
        betas.resize(static_cast<size_t>(B));
        ubs.resize(static_cast<size_t>(B));
        order.resize(static_cast<size_t>(B));

        const double z_norm_sq = static_cast<double>(photon_simd::sum_sq_f32(z, r));
        const double z_norm = std::sqrt(z_norm_sq);
        photon_simd::matvec_4row_f32(centroids_.data(), z, betas.data(), B, r);

        for (int b = 0; b < B; ++b) {
            const double beta = static_cast<double>(betas[b]);
            const double perp_sq = std::max(0.0, z_norm_sq - beta * beta);
            const double z_perp = std::sqrt(perp_sq);
            const double parallel = std::max(static_cast<double>(alpha_max_[b]) * beta,
                                             static_cast<double>(alpha_min_[b]) * beta);
            const double cone_ub = parallel + static_cast<double>(radius_[b]) * z_perp +
                                   static_cast<double>(bias_max_[b]);
            // Conservative floating-point safety margin guarantees 0.000% false pruning.
            const double eps_guard = 1.0e-5 * (std::abs(cone_ub) + z_norm * (static_cast<double>(radius_[b]) +
                std::max(std::abs(static_cast<double>(alpha_max_[b])), std::abs(static_cast<double>(alpha_min_[b])))) + 1.0);
            ubs[b] = static_cast<float>(cone_ub + eps_guard);
            order[b] = b;
        }

        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return ubs[a] > ubs[b];
        });

        float tau = -std::numeric_limits<float>::infinity();
        llama_token best_id = 0;
        int rows_eval = 0;
        int clusters_eval = 0;

        for (int idx = 0; idx < B; ++idx) {
            const int b = order[idx];
            if (ubs[b] <= tau) {
                break;
            }
            ++clusters_eval;
            const int begin = offsets_[b];
            const int end = offsets_[b + 1];
            const int cnt = end - begin;
            rows_eval += cnt;
            if (static_cast<int>(scores.size()) < cnt) {
                scores.resize(static_cast<size_t>(cnt));
            }
            photon_simd::matvec_4row_f32(
                packed_M_.data() + static_cast<size_t>(begin) * r,
                z, scores.data(), cnt, r);
            if (has_bias_) {
                const float * bptr = packed_bias_.data() + begin;
                for (int i = 0; i < cnt; ++i) {
                    const float s = scores[i] + bptr[i];
                    const llama_token id = packed_ids_[begin + i];
                    if (s > tau || (s == tau && id < best_id)) {
                        tau = s;
                        best_id = id;
                    }
                }
            } else {
                for (int i = 0; i < cnt; ++i) {
                    const float s = scores[i];
                    const llama_token id = packed_ids_[begin + i];
                    if (s > tau || (s == tau && id < best_id)) {
                        tau = s;
                        best_id = id;
                    }
                }
            }
        }

        if (stats) {
            stats->rows_evaluated = rows_eval;
            stats->clusters_evaluated = clusters_eval;
            stats->total_rows = total_rows_;
            stats->total_clusters = B;
        }
        return best_id;
    }

private:
    int total_rows_ = 0;
    int rank_ = 0;
    int num_clusters_ = 0;
    bool has_bias_ = false;
    std::vector<float> centroids_;
    std::vector<int> offsets_;
    std::vector<float> alpha_min_;
    std::vector<float> alpha_max_;
    std::vector<float> radius_;
    std::vector<float> bias_max_;
    std::vector<float> packed_M_;
    std::vector<llama_token> packed_ids_;
    std::vector<float> packed_bias_;
};

// Learned PHOTON hierarchy. The encoder and local decoder share the original
// weights, while their KV states and their attention spans are independent.
class LearnedHierarchy {
public:
    LearnedHierarchy(const fs::path & path, int width, const json & description) : width(width) {
        std::ifstream file(path, std::ios::binary);
        require(bool(file), "could not open the learned PHOTON weights");
        std::unique_ptr<gguf_context, decltype(&gguf_free)> header(
            gguf_init_from_file(path.u8string().c_str(), {true, nullptr}), gguf_free);
        require(bool(header), "could not read learned PHOTON weights");
        const auto uint_value = [&](const char * name) {
            const auto key = gguf_find_key(header.get(), name);
            require(key >= 0 && gguf_get_kv_type(header.get(), key) == GGUF_TYPE_UINT32,
                    "invalid PHOTON integer metadata");
            return gguf_get_val_u32(header.get(), key);
        };
        const auto optional_uint_value = [&](const char * name, uint32_t fallback) {
            const auto key = gguf_find_key(header.get(), name);
            if (key < 0) {
                return fallback;
            }
            require(gguf_get_kv_type(header.get(), key) == GGUF_TYPE_UINT32,
                    "invalid PHOTON integer metadata");
            return gguf_get_val_u32(header.get(), key);
        };
        const auto string_value = [&](const char * name) {
            const auto key = gguf_find_key(header.get(), name);
            require(key >= 0 && gguf_get_kv_type(header.get(), key) == GGUF_TYPE_STRING,
                    "invalid PHOTON string metadata");
            return std::string(gguf_get_val_str(header.get(), key));
        };
        chunk = uint_value("photon.chunk_size");
        prefix = uint_value("photon.prefix_tokens");
        rank = uint_value("photon.rank");
        prompt_tail = description.value("prompt_tail_tokens", 0);
        retrieval_tokens = description.value("retrieval_tokens", 0);
        tool_context_tokens = description.value("tool_context_tokens", 0);
        active_turn_tokens = description.value("active_turn_tokens", 0);
        require(retrieval_tokens >= 0 && retrieval_tokens <= 64 &&
                    tool_context_tokens >= 0 && tool_context_tokens <= 768 &&
                    active_turn_tokens >= 0 && active_turn_tokens <= 512,
                "invalid bounded PHOTON context support");
        if (prompt_tail != 0) {
            require(prompt_tail >= 1 && prompt_tail < chunk && uint_value("photon.prompt_tail_tokens") == static_cast<uint32_t>(prompt_tail),
                    "invalid learned PHOTON prompt alignment");
        }
        const auto sidecar_architecture = string_value("general.architecture");
        require((sidecar_architecture == "inkling2_photon" || sidecar_architecture == "photon_hiergen") &&
                    string_value("photon.source_sha256") == description.at("source_sha256") &&
                    uint_value("photon.training_steps") == description.at("training_steps") &&
                    uint_value("photon.training_steps") > 0 &&
                    chunk >= groups && chunk <= 2048 && chunk % groups == 0 &&
                    prefix >= 2 && prefix <= 32 && rank >= 1 && rank <= 256 &&
                    chunk == description.at("chunk_size") && prefix == description.at("prefix_tokens"),
                "learned PHOTON metadata does not match the manifest");
        // Single-pass tensor reader that checks finiteness and non-zero presence together.
        const auto read = [&](const char * name, int columns, int rows = 1, bool * out_nz = nullptr) {
            const auto index = gguf_find_tensor(header.get(), name);
            require(index >= 0 && gguf_get_tensor_type(header.get(), index) == GGML_TYPE_F32,
                    "missing learned PHOTON tensor");
            const auto * shape = gguf_get_tensor_ne(header.get(), index);
            require(shape[0] == columns && shape[1] == rows && shape[2] == 1 && shape[3] == 1,
                    "invalid learned PHOTON tensor shape");
            std::vector<float> values(static_cast<size_t>(columns) * rows);
            file.seekg(gguf_get_data_offset(header.get()) + gguf_get_tensor_offset(header.get(), index));
            require(bool(file.read(reinterpret_cast<char *>(values.data()), values.size() * sizeof(float))),
                    "invalid learned PHOTON tensor data");
            bool nz = false;
            for (float value : values) {
                require(std::isfinite(value), "invalid learned PHOTON tensor data");
                if (value != 0.0f) {
                    nz = true;
                }
            }
            if (out_nz) {
                *out_nz = nz;
            }
            return values;
        };
        bool chunk_down_nz = false, chunk_up_nz = false;
        bool converter_down_nz = false, converter_up_nz = false;
        bool converter_gate_nz = false, converter_bias_nz = false;
        chunk_weights = read("photon.chunk_weights", chunk);
        chunk_down = read("photon.chunk_down", groups * width, rank, &chunk_down_nz);
        chunk_up = read("photon.chunk_up", rank, width, &chunk_up_nz);
        converter_down = read("photon.converter_down", width, rank, &converter_down_nz);
        converter_up = read("photon.converter_up", rank, prefix * width, &converter_up_nz);
        converter_gate = read("photon.converter_gate", width, prefix, &converter_gate_nz);
        converter_bias = read("photon.converter_bias", width, prefix, &converter_bias_nz);
        nonlinear_mlp = optional_uint_value("photon.nonlinear_mlp", 0) != 0;
        salience_heads = static_cast<int>(optional_uint_value("photon.salience_heads", 1));
        require(salience_heads >= 1 && salience_heads <= 8 && width % salience_heads == 0,
                "invalid learned PHOTON salience head count");
        if (gguf_find_tensor(header.get(), "photon.salience") >= 0) {
            salience = read("photon.salience", width, salience_heads);
        }
        mtp_steps = static_cast<int>(optional_uint_value("photon.mtp_steps", 0));
        mtp_rank = static_cast<int>(optional_uint_value("photon.mtp_rank", static_cast<uint32_t>(rank)));
        require(mtp_steps >= 0 && mtp_steps <= 4, "invalid learned PHOTON MTP step count");
        if (description.contains("mtp_steps")) {
            require(description.at("mtp_steps") == mtp_steps,
                    "learned PHOTON MTP metadata does not match the manifest");
        }
        if (mtp_steps > 0) {
            require(mtp_rank >= 1 && mtp_rank <= 256, "invalid learned PHOTON MTP rank");
            mtp_down = read("photon.mtp_down", 2 * width, mtp_rank);
            mtp_up = read("photon.mtp_up", mtp_rank, mtp_steps * width);
        }
        scale = read("photon.embedding_rms", 1).front();
        require(scale > 0 &&
                    std::abs(std::accumulate(chunk_weights.begin(), chunk_weights.end(), 0.0) - 1.0) < 1e-4 &&
                    std::all_of(chunk_weights.begin(), chunk_weights.end(), [](float value) { return value >= 0; }),
                "invalid learned PHOTON chunk normalization");
        log_chunk_weights.resize(chunk_weights.size());
        clamped_chunk_weights.resize(chunk_weights.size());
        for (size_t i = 0; i < chunk_weights.size(); ++i) {
            const float w = std::max(chunk_weights[i], 1.0e-20f);
            clamped_chunk_weights[i] = w;
            log_chunk_weights[i] = std::log(w);
        }
        salience_scale = scale * std::sqrt(static_cast<float>(width));

        learned_converter = chunk_down_nz || chunk_up_nz ||
                            converter_down_nz || converter_up_nz || converter_bias_nz;
        has_chunk_mlp = chunk_down_nz && chunk_up_nz;
        has_converter_mlp = converter_down_nz && converter_up_nz;
        any_prefix = has_converter_mlp || converter_gate_nz || converter_bias_nz;

        // Load-time algebraic scale folding (exact even with SiLU):
        // 1) Fold 1/group_size into chunk_down (eliminates per-element division in summarize).
        const float inv_group_size = 1.0f / static_cast<float>(chunk / groups);
        if (has_chunk_mlp) {
            for (float & v : chunk_down) {
                v *= inv_group_size;
            }
            chunk_up_t = photon_simd::transpose_f32(chunk_up.data(), width, rank);
        }
        // 2) Fold 1/salience_scale into salience.
        if (!salience.empty()) {
            const float inv_sal_scale = 1.0f / salience_scale;
            for (float & v : salience) {
                v *= inv_sal_scale;
            }
        }
        // 3) Fold scale into converter_gate, converter_bias, and converter_up (post-SiLU, exact).
        for (float & v : converter_gate) {
            v *= scale;
        }
        for (float & v : converter_bias) {
            v *= scale;
        }
        if (has_converter_mlp) {
            for (float & v : converter_up) {
                v *= scale;
            }
            converter_up_t = photon_simd::transpose_f32(converter_up.data(), prefix * width, rank);
        }
        // 4) Pre-transpose each MTP step's U_s [width, mtp_rank] -> U_s^T [mtp_rank, width] for L1d-tiled AXPY.
        if (mtp_steps > 0) {
            mtp_up_t.resize(static_cast<size_t>(mtp_steps) * mtp_rank * width);
            for (int s = 0; s < mtp_steps; ++s) {
                const float * src = mtp_up.data() + static_cast<size_t>(s) * width * mtp_rank;
                auto transposed = photon_simd::transpose_f32(src, width, mtp_rank);
                std::memcpy(mtp_up_t.data() + static_cast<size_t>(s) * mtp_rank * width,
                            transposed.data(), transposed.size() * sizeof(float));
            }
        }
    }

    void init_scratch(HierarchyScratch & scratch) const {
        scratch.reserve(width, chunk, groups, rank, prefix, mtp_steps, mtp_rank);
    }

    void summarize_into(Weights & weights, const llama_token * tokens, int count,
                        HierarchyScratch & scratch, float * dst) const {
        require(count > 0 && count <= chunk, "invalid learned PHOTON input chunk");
        const int pad = chunk - count;
        const int group_size = chunk / groups;
        std::fill_n(dst, width, 0.0f);

        // Zero-MLP + no-salience fast path: stream each token into a single width buffer,
        // skip flat_rows, pooled, exp(log(w)), and both matmuls.
        if (!has_chunk_mlp && salience.empty()) {
            if (static_cast<int>(scratch.row_buf.size()) < width) {
                scratch.row_buf.resize(static_cast<size_t>(width));
            }
            float * row = scratch.row_buf.data();
            float sum = 0.0f;
            for (int i = 0; i < count; ++i) {
                weights.normalized_embedding_into(tokens[i], row);
                const float w = clamped_chunk_weights[pad + i];
                sum += w;
                photon_simd::axpy_f32(dst, row, w, width);
            }
            const float inv_sum = 1.0f / sum;
            photon_simd::scale_f32(dst, inv_sum, width);
            normalize_inplace(dst, width, scale);
            return;
        }

        if (static_cast<int>(scratch.flat_rows.size()) < count * width) {
            scratch.flat_rows.resize(static_cast<size_t>(count) * width);
        }
        if (has_chunk_mlp) {
            scratch.pooled.assign(static_cast<size_t>(groups) * width, 0.0f);
        }
        for (int i = 0; i < count; ++i) {
            float * row = scratch.flat_rows.data() + static_cast<size_t>(i) * width;
            weights.normalized_embedding_into(tokens[i], row);
            if (has_chunk_mlp) {
                // 1/group_size is already folded into chunk_down at load time.
                float * group = scratch.pooled.data() + static_cast<size_t>((pad + i) / group_size) * width;
                photon_simd::axpy_f32(group, row, 1.0f, width);
            }
        }

        if (salience.empty()) {
            float sum = 0.0f;
            for (int i = 0; i < count; ++i) {
                const float w = clamped_chunk_weights[pad + i];
                sum += w;
                const float * row = scratch.flat_rows.data() + static_cast<size_t>(i) * width;
                photon_simd::axpy_f32(dst, row, w, width);
            }
            photon_simd::scale_f32(dst, 1.0f / sum, width);
        } else {
            if (static_cast<int>(scratch.logits.size()) < count) {
                scratch.logits.resize(static_cast<size_t>(count));
            }
            const int heads = salience_heads;
            const int slice = width / heads;
            for (int h = 0; h < heads; ++h) {
                const float * sal = salience.data() + static_cast<size_t>(h) * width;
                float maximum = -std::numeric_limits<float>::infinity();
                for (int i = 0; i < count; ++i) {
                    const float * row = scratch.flat_rows.data() + static_cast<size_t>(i) * width;
                    // 1/salience_scale is already folded into salience at load time.
                    const float dot = photon_simd::dot_f32(sal, row, width);
                    const float logit = log_chunk_weights[pad + i] + dot;
                    scratch.logits[i] = logit;
                    if (logit > maximum) {
                        maximum = logit;
                    }
                }
                float sum = 0.0f;
                const int col_offset = h * slice;
                for (int i = 0; i < count; ++i) {
                    const float weight = std::exp(scratch.logits[i] - maximum);
                    sum += weight;
                    const float * row = scratch.flat_rows.data() + static_cast<size_t>(i) * width;
                    photon_simd::axpy_f32(dst + col_offset, row + col_offset, weight, slice);
                }
                photon_simd::scale_f32(dst + col_offset, 1.0f / sum, slice);
            }
        }

        if (has_chunk_mlp) {
            if (static_cast<int>(scratch.hidden.size()) < rank) {
                scratch.hidden.resize(static_cast<size_t>(rank));
            }
            if (static_cast<int>(scratch.delta.size()) < width) {
                scratch.delta.resize(static_cast<size_t>(width));
            }
            photon_simd::matvec_4row_f32(chunk_down.data(), scratch.pooled.data(),
                                         scratch.hidden.data(), rank, groups * width);
            if (nonlinear_mlp) {
                for (int i = 0; i < rank; ++i) {
                    scratch.hidden[i] = silu(scratch.hidden[i]);
                }
            }
            photon_simd::matvec_transposed_tiled_f32(chunk_up_t.data(), scratch.hidden.data(),
                                                     scratch.delta.data(), width, rank);
            photon_simd::axpy_f32(dst, scratch.delta.data(), 1.0f, width);
        }
        normalize_inplace(dst, width, scale);
    }

    std::vector<float> summarize(Weights & weights, const llama_token * tokens, int count) const {
        HierarchyScratch local_scratch;
        std::vector<float> out(static_cast<size_t>(width));
        summarize_into(weights, tokens, count, local_scratch, out.data());
        return out;
    }

    MatrixView<const float> condition_into(const float * parent, HierarchyScratch & scratch) const {
        if (static_cast<int>(scratch.parent_norm.size()) < width) {
            scratch.parent_norm.resize(static_cast<size_t>(width));
        }
        if (static_cast<int>(scratch.prefix_flat.size()) < prefix * width) {
            scratch.prefix_flat.resize(static_cast<size_t>(prefix) * width);
        }
        std::memcpy(scratch.parent_norm.data(), parent, static_cast<size_t>(width) * sizeof(float));
        normalize_inplace(scratch.parent_norm.data(), width, 1.0f);

        const float * p = scratch.parent_norm.data();
        float * out = scratch.prefix_flat.data();

        // scale is already folded into converter_gate, converter_bias, and converter_up.
        if (!has_converter_mlp) {
            for (int i = 0; i < prefix; ++i) {
                const size_t off = static_cast<size_t>(i) * width;
                photon_simd::fma_gate_bias_f32(out + off, p,
                                               converter_gate.data() + off,
                                               converter_bias.data() + off, width);
            }
            return {out, prefix, width};
        }

        if (static_cast<int>(scratch.hidden.size()) < rank) {
            scratch.hidden.resize(static_cast<size_t>(rank));
        }
        if (static_cast<int>(scratch.expanded.size()) < prefix * width) {
            scratch.expanded.resize(static_cast<size_t>(prefix) * width);
        }
        photon_simd::matvec_4row_f32(converter_down.data(), p, scratch.hidden.data(), rank, width);
        if (nonlinear_mlp) {
            for (int i = 0; i < rank; ++i) {
                scratch.hidden[i] = silu(scratch.hidden[i]);
            }
        }
        photon_simd::matvec_transposed_tiled_f32(converter_up_t.data(), scratch.hidden.data(),
                                                 scratch.expanded.data(), prefix * width, rank);
        for (int i = 0; i < prefix; ++i) {
            const size_t off = static_cast<size_t>(i) * width;
            photon_simd::fma_gate_exp_bias_f32(out + off, p,
                                               converter_gate.data() + off,
                                               scratch.expanded.data() + off,
                                               converter_bias.data() + off, width);
        }
        return {out, prefix, width};
    }

    std::vector<std::vector<float>> condition(std::vector<float> parent) const {
        HierarchyScratch local_scratch;
        const auto view = condition_into(parent.data(), local_scratch);
        std::vector<std::vector<float>> rows(prefix, std::vector<float>(width));
        for (int i = 0; i < prefix; ++i) {
            std::memcpy(rows[i].data(), view.row(i), static_cast<size_t>(width) * sizeof(float));
        }
        return rows;
    }

    bool has_learned_converter() const {
        return learned_converter;
    }

    bool has_any_prefix() const {
        return any_prefix;
    }

    bool has_mtp() const {
        return mtp_steps > 0;
    }

    int get_width() const { return width; }
    const std::vector<float> & get_mtp_up() const { return mtp_up; }

    // Computes scaled MTP latent z = hidden_rms * silu(mtp_down * [h/rms_h, e/rms_e]) in R^{mtp_rank}.
    float predict_mtp_latent_into(const float * hidden, const float * token_emb,
                                  HierarchyScratch & scratch) const {
        if (static_cast<int>(scratch.mtp_input.size()) < 2 * width) {
            scratch.mtp_input.resize(static_cast<size_t>(2) * width);
        }
        if (static_cast<int>(scratch.mtp_latent.size()) < mtp_rank) {
            scratch.mtp_latent.resize(static_cast<size_t>(mtp_rank));
        }
        const float hidden_rms = std::max(photon_simd::rms_f32(hidden, width), 1.0e-6f);
        const float emb_rms = std::max(photon_simd::rms_f32(token_emb, width), 1.0e-6f);
        const float inv_h = 1.0f / hidden_rms;
        const float inv_e = 1.0f / emb_rms;
        float * inp = scratch.mtp_input.data();
        for (int i = 0; i < width; ++i) {
            inp[i] = hidden[i] * inv_h;
            inp[width + i] = token_emb[i] * inv_e;
        }
        photon_simd::matvec_4row_f32(mtp_down.data(), inp, scratch.mtp_latent.data(), mtp_rank, 2 * width);
        for (int i = 0; i < mtp_rank; ++i) {
            scratch.mtp_latent[i] = hidden_rms * silu(scratch.mtp_latent[i]);
        }
        return hidden_rms;
    }

    void predict_mtp_into(const float * hidden, const float * token_emb,
                          int steps, HierarchyScratch & scratch) const {
        require(steps > 0 && steps <= mtp_steps, "invalid MTP draft step count");
        if (static_cast<int>(scratch.mtp_states.size()) < steps * width) {
            scratch.mtp_states.resize(static_cast<size_t>(steps) * width);
        }
        predict_mtp_latent_into(hidden, token_emb, scratch);
        // hidden_rms is already folded into scratch.mtp_latent; run L1d-tiled transposed AXPY per step.
        for (int s = 0; s < steps; ++s) {
            const float * u_t = mtp_up_t.data() + static_cast<size_t>(s) * mtp_rank * width;
            float * dst = scratch.mtp_states.data() + static_cast<size_t>(s) * width;
            photon_simd::matvec_transposed_tiled_f32(u_t, scratch.mtp_latent.data(), dst, width, mtp_rank);
        }
    }

    std::vector<float> predict_mtp(const std::vector<float> & hidden,
                                   const std::vector<float> & token_emb,
                                   int steps) const {
        require(steps > 0 && steps <= mtp_steps, "invalid MTP draft step count");
        require(static_cast<int>(hidden.size()) == width &&
                    static_cast<int>(token_emb.size()) == width,
                "invalid MTP input state width");
        HierarchyScratch local_scratch;
        predict_mtp_into(hidden.data(), token_emb.data(), steps, local_scratch);
        return std::vector<float>(local_scratch.mtp_states.begin(),
                                  local_scratch.mtp_states.begin() + static_cast<size_t>(steps) * width);
    }

    int chunk = 0;
    int prefix = 0;
    int prompt_tail = 0;
    int retrieval_tokens = 0;
    int tool_context_tokens = 0;
    int active_turn_tokens = 0;
    int mtp_steps = 0;
    int mtp_rank = 0;

private:
    static float silu(float x) {
        return x >= 0.0f ? x / (1.0f + std::exp(-x))
                         : (x * std::exp(x)) / (1.0f + std::exp(x));
    }

    static void normalize_inplace(float * row, int n, float target_scale) {
        const float factor = target_scale / std::max(photon_simd::rms_f32(row, n), 1.0e-6f);
        photon_simd::scale_f32(row, factor, n);
    }

    static constexpr int groups = 4;
    int width;
    int rank = 0;
    int salience_heads = 1;
    bool nonlinear_mlp = false;
    float scale = 0.0f;
    float salience_scale = 1.0f;
    bool learned_converter = false;
    bool has_chunk_mlp = false;
    bool has_converter_mlp = false;
    bool any_prefix = false;
    std::vector<float> chunk_weights, clamped_chunk_weights, log_chunk_weights;
    std::vector<float> chunk_down, chunk_up, chunk_up_t, salience;
    std::vector<float> converter_down, converter_up, converter_up_t, converter_gate, converter_bias;
    std::vector<float> mtp_down, mtp_up, mtp_up_t;
};

// Per-vocab cached control token markers to avoid repeated llama_tokenize calls
// on every prompt in photon_tool_prefix and photon_turn_state.
struct TemplateMarkers {
    const llama_vocab * vocab = nullptr;
    std::array<llama_token, 16> tool_decl{};
    int tool_decl_count = 0;
    llama_token end_message = LLAMA_TOKEN_NULL;
    llama_token msg_user = LLAMA_TOKEN_NULL;
    llama_token msg_model = LLAMA_TOKEN_NULL;
    llama_token msg_tool = LLAMA_TOKEN_NULL;
    llama_token im_start = LLAMA_TOKEN_NULL;
    llama_token im_end = LLAMA_TOKEN_NULL;
    llama_token llama3_start_hdr = LLAMA_TOKEN_NULL;
    llama_token llama3_end_hdr = LLAMA_TOKEN_NULL;
    llama_token llama3_eot = LLAMA_TOKEN_NULL;
    llama_token gemma_start = LLAMA_TOKEN_NULL;
    llama_token gemma_end = LLAMA_TOKEN_NULL;
};

static const TemplateMarkers & get_template_markers(const llama_vocab * vocab) {
    thread_local TemplateMarkers cache;
    if (cache.vocab == vocab && vocab != nullptr) {
        return cache;
    }
    cache = TemplateMarkers{};
    cache.vocab = vocab;
    if (vocab == nullptr) {
        return cache;
    }
    const auto single = [&](std::string_view text) -> llama_token {
        llama_token token = LLAMA_TOKEN_NULL;
        if (llama_tokenize(vocab, text.data(), text.size(), &token, 1, false, true) != 1) {
            return LLAMA_TOKEN_NULL;
        }
        return token;
    };
    constexpr std::string_view declaration = "<|message_system|>tool_declare<|content_xml|>";
    const int count = llama_tokenize(vocab, declaration.data(), declaration.size(),
                                     cache.tool_decl.data(), static_cast<int>(cache.tool_decl.size()),
                                     false, true);
    cache.tool_decl_count = count > 0 ? count : 0;
    cache.end_message = single("<|end_message|>");
    cache.msg_user = single("<|message_user|>");
    cache.msg_model = single("<|message_model|>");
    cache.msg_tool = single("<|message_tool|>");
    cache.im_start = single("<|im_start|>");
    cache.im_end = single("<|im_end|>");
    cache.llama3_start_hdr = single("<|start_header_id|>");
    cache.llama3_end_hdr = single("<|end_header_id|>");
    cache.llama3_eot = single("<|eot_id|>");
    cache.gemma_start = single("<start_of_turn>");
    cache.gemma_end = single("<end_of_turn>");
    return cache;
}

// Tool schemas belong to the control plane. When explicitly enabled, keep
// the declaration as a small fixed prefix so the locally decoded tool call
// is conditioned on its exact name and argument schema.
static std::vector<llama_token> photon_tool_prefix(const llama_vocab * vocab,
                                                   const std::vector<llama_token> & prompt,
                                                   int archived, int limit) {
    if (archived == 0 || limit == 0) {
        return {};
    }
    const auto & markers = get_template_markers(vocab);
    const int count = markers.tool_decl_count;
    const llama_token stop = markers.end_message;
    if (count <= 0 || stop == LLAMA_TOKEN_NULL) {
        return {};
    }
    const auto header_end = prompt.begin() + std::min(archived, count + 2);
    const auto first = std::search(prompt.begin(), header_end,
                                   markers.tool_decl.data(), markers.tool_decl.data() + count);
    if (first == header_end) {
        return {};
    }
    const auto maximum = std::min(prompt.begin() + archived, first + std::min(limit, archived - int(first - prompt.begin())));
    if (maximum - first <= count) {
        return {};
    }
    const auto last = std::find(first + count, maximum, stop);
    return last == maximum ? std::vector<llama_token>{} : std::vector<llama_token>(first, last + 1);
}

struct PhotonTurnState {
    int tail;
    std::vector<llama_token> prefix;
};

// Preserve the active request and latest complete call/result pair when they
// would otherwise be cut by compression. These are original framed tokens,
// with a hard budget. The volatile tool result itself is never fabricated.
static PhotonTurnState photon_turn_state(const llama_vocab * vocab, const std::vector<llama_token> & prompt,
                                          int tail, int chunk, int limit) {
    PhotonTurnState result{tail, {}};
    const int length = static_cast<int>(prompt.size());
    if (limit == 0 || length <= chunk) {
        return result;
    }
    const auto & markers = get_template_markers(vocab);
    const auto user = markers.msg_user;
    const auto model = markers.msg_model;
    const auto tool = markers.msg_tool;
    const auto end = markers.end_message;
    const auto user_it = user != LLAMA_TOKEN_NULL
        ? std::find(prompt.rbegin(), prompt.rend(), user) : prompt.rend();
    if (user_it != prompt.rend()) {
        const auto request_first = user_it.base() - 1;
        const auto result_it = tool != LLAMA_TOKEN_NULL
            ? std::find(prompt.rbegin(), user_it, tool) : user_it;
        if (result_it == user_it) {
            // Keep the whole latest request when it fits a short local tail.
            const int from_request = static_cast<int>(prompt.end() - request_first);
            if (from_request <= chunk / 2) {
                result.tail = std::max(tail, from_request);
            }
            return result;
        }
        const auto tool_first = result_it.base() - 1;
        const auto call_it = model != LLAMA_TOKEN_NULL
            ? std::find(std::make_reverse_iterator(tool_first),
                        std::make_reverse_iterator(request_first), model)
            : std::make_reverse_iterator(request_first);
        const auto call_first = call_it == std::make_reverse_iterator(request_first) ? tool_first : call_it.base() - 1;
        const auto tool_end = end != LLAMA_TOKEN_NULL
            ? std::find(tool_first, prompt.end(), end) : prompt.end();
        if (tool_end == prompt.end()) {
            return result;
        }
        const int from_call = static_cast<int>(prompt.end() - call_first);
        if (from_call <= chunk / 2) {
            result.tail = from_call;
        }
        const auto archive_end = prompt.end() - result.tail;
        const auto request_end = end != LLAMA_TOKEN_NULL
            ? std::find(request_first, tool_first, end) : tool_first;
        if (request_end != tool_first && request_end < archive_end && request_end + 1 - request_first <= limit / 2) {
            result.prefix.insert(result.prefix.end(), request_first, request_end + 1);
        }
        if (call_first < archive_end && tool_end < archive_end &&
                tool_end + 1 - call_first <= limit - static_cast<int>(result.prefix.size())) {
            result.prefix.insert(result.prefix.end(), call_first, tool_end + 1);
        }
        return result;
    }

    // Generalized reverse-scan turn-state preservation for ChatML, Llama-3, and Gemma templates.
    // Scans backwards from the end of prompt and stops immediately at the last "user" turn.
    const auto piece = [&](llama_token tok) {
        char bytes[256];
        const int size = llama_token_to_piece(vocab, tok, bytes, sizeof(bytes), 0, false);
        return size > 0 ? std::string(bytes, size) : std::string{};
    };
    const auto trim_role = [](std::string_view text) {
        while (!text.empty() && (text.front() == ' ' || text.front() == '\t' || text.front() == '\r')) {
            text.remove_prefix(1);
        }
        while (!text.empty() && (text.back() == ' ' || text.back() == '\t' || text.back() == '\r')) {
            text.remove_suffix(1);
        }
        return text;
    };
    struct Turn {
        int start;
        int end;
        std::string role;
    };
    std::vector<Turn> rev_turns;
    const auto scan_newline_turns_rev = [&](llama_token start_tok, llama_token end_tok) {
        if (start_tok == LLAMA_TOKEN_NULL) return false;
        rev_turns.clear();
        int next_start = length;
        for (int i = length - 1; i >= 0; --i) {
            if (prompt[i] != start_tok) continue;
            const int upper_bound = next_start;
            next_start = i;
            std::string header;
            std::string role;
            for (int j = i + 1; j < upper_bound && header.size() < 24; ++j) {
                if (llama_vocab_is_control(vocab, prompt[j])) break;
                header += piece(prompt[j]);
                const auto nl = header.find('\n');
                if (nl != std::string::npos) {
                    role = std::string(trim_role(std::string_view(header.data(), nl)));
                    break;
                }
            }
            if (role.empty()) continue;
            int stop = upper_bound;
            if (end_tok != LLAMA_TOKEN_NULL) {
                for (int k = i + 1; k < upper_bound; ++k) {
                    if (prompt[k] == end_tok) {
                        stop = k + 1;
                        break;
                    }
                }
            }
            const bool is_user = (role == "user");
            rev_turns.push_back({i, stop, std::move(role)});
            if (is_user) break;
        }
        return !rev_turns.empty();
    };
    const auto scan_llama3_turns_rev = [&]() {
        const auto start_tok = markers.llama3_start_hdr;
        const auto end_hdr = markers.llama3_end_hdr;
        if (start_tok == LLAMA_TOKEN_NULL || end_hdr == LLAMA_TOKEN_NULL) return false;
        const auto eot = markers.llama3_eot;
        rev_turns.clear();
        int next_start = length;
        for (int i = length - 1; i >= 0; --i) {
            if (prompt[i] != start_tok) continue;
            const int upper_bound = next_start;
            next_start = i;
            std::string role;
            int header_end = -1;
            for (int j = i + 1; j < std::min(upper_bound, i + 16); ++j) {
                if (prompt[j] == end_hdr) {
                    header_end = j;
                    break;
                }
                if (llama_vocab_is_control(vocab, prompt[j])) break;
                role += piece(prompt[j]);
            }
            if (header_end < 0) continue;
            int stop = upper_bound;
            if (eot != LLAMA_TOKEN_NULL) {
                for (int k = header_end + 1; k < upper_bound; ++k) {
                    if (prompt[k] == eot) {
                        stop = k + 1;
                        break;
                    }
                }
            }
            std::string trimmed(trim_role(role));
            const bool is_user = (trimmed == "user");
            rev_turns.push_back({i, stop, std::move(trimmed)});
            if (is_user) break;
        }
        return !rev_turns.empty();
    };

    if (!scan_newline_turns_rev(markers.im_start, markers.im_end) &&
        !scan_llama3_turns_rev() &&
        !scan_newline_turns_rev(markers.gemma_start, markers.gemma_end)) {
        return result;
    }
    if (rev_turns.back().role != "user") {
        return result;
    }
    // rev_turns is ordered newest-to-oldest, with rev_turns.back() == last "user" turn.
    const auto & req = rev_turns.back();
    int tool_rev_idx = -1;
    for (int i = 0; i + 1 < static_cast<int>(rev_turns.size()); ++i) {
        if (rev_turns[i].role == "tool" || rev_turns[i].role == "ipython") {
            tool_rev_idx = i;
            break;
        }
    }
    if (tool_rev_idx < 0) {
        const int from_request = length - req.start;
        if (from_request <= chunk / 2) {
            result.tail = std::max(tail, from_request);
        }
        return result;
    }
    int call_start = rev_turns[tool_rev_idx].start;
    for (int i = tool_rev_idx + 1; i + 1 < static_cast<int>(rev_turns.size()); ++i) {
        if (rev_turns[i].role == "assistant" || rev_turns[i].role == "model") {
            call_start = rev_turns[i].start;
            break;
        }
    }
    const int tool_end = rev_turns[tool_rev_idx].end;
    const int from_call = length - call_start;
    if (from_call <= chunk / 2) {
        result.tail = from_call;
    }
    const int archive_end = length - result.tail;
    if (req.end <= rev_turns[tool_rev_idx].start && req.end <= archive_end && req.end - req.start <= limit / 2) {
        result.prefix.insert(result.prefix.end(), prompt.begin() + req.start, prompt.begin() + req.end);
    }
    if (call_start < archive_end && tool_end <= archive_end &&
        tool_end - call_start <= limit - static_cast<int>(result.prefix.size())) {
        result.prefix.insert(result.prefix.end(), prompt.begin() + call_start, prompt.begin() + tool_end);
    }
    return result;
}

static std::vector<double> softmax_top_p(const std::vector<float> & logits, float temperature, float top_p) {
    require(!logits.empty() && temperature > 0.0f && top_p > 0.0f && top_p <= 1.0f,
            "invalid stochastic sampling distribution parameters");
    const float peak = *std::max_element(logits.begin(), logits.end());
    require(std::isfinite(peak), "model returned a non-finite logit");
    const double inv_temp = 1.0 / static_cast<double>(temperature);
    std::vector<double> probs(logits.size(), 0.0);
    double sum = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        if (std::isfinite(logits[i])) {
            const double weight = std::exp((static_cast<double>(logits[i]) - peak) * inv_temp);
            probs[i] = weight;
            sum += weight;
        }
    }
    require(std::isfinite(sum) && sum > 0.0, "invalid softmax normalizer");
    const double inv_sum = 1.0 / sum;
    for (double & p : probs) {
        p *= inv_sum;
    }
    if (top_p < 1.0f) {
        // Filter negligible tail entries before sorting to avoid O(V log V) sort
        // on large vocabularies; fall back to full sort only if mass is insufficient.
        const double threshold = std::exp(-18.0) * inv_sum;
        std::vector<size_t> order;
        order.reserve(256);
        double filtered_mass = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
            if (probs[i] >= threshold) {
                order.push_back(i);
                filtered_mass += probs[i];
            }
        }
        if (filtered_mass < static_cast<double>(top_p)) {
            order.resize(probs.size());
            std::iota(order.begin(), order.end(), 0);
        }
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return probs[a] > probs[b];
        });
        double kept_sum = 0.0;
        size_t cutoff = 0;
        for (; cutoff < order.size(); ++cutoff) {
            kept_sum += probs[order[cutoff]];
            if (kept_sum >= static_cast<double>(top_p)) {
                ++cutoff;
                break;
            }
        }
        std::vector<double> filtered(probs.size(), 0.0);
        const double inv_kept = 1.0 / kept_sum;
        for (size_t i = 0; i < cutoff; ++i) {
            const size_t idx = order[i];
            filtered[idx] = probs[idx] * inv_kept;
        }
        probs.swap(filtered);
    }
    return probs;
}

static llama_token sample_categorical(const std::vector<double> & probs, std::mt19937_64 & rng) {
    const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    double cumulative = 0.0;
    llama_token fallback = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0) {
            fallback = static_cast<llama_token>(i);
            cumulative += probs[i];
            if (u < cumulative) {
                return fallback;
            }
        }
    }
    return fallback;
}

static llama_token sample_residual(const std::vector<double> & target,
                                   const std::vector<double> & draft,
                                   std::mt19937_64 & rng) {
    std::vector<double> residual(target.size(), 0.0);
    double sum = 0.0;
    for (size_t i = 0; i < target.size(); ++i) {
        const double diff = target[i] - draft[i];
        if (diff > 0.0) {
            residual[i] = diff;
            sum += diff;
        }
    }
    if (!(sum > 0.0)) {
        return sample_categorical(target, rng);
    }
    const double inv_sum = 1.0 / sum;
    for (double & p : residual) {
        p *= inv_sum;
    }
    return sample_categorical(residual, rng);
}

static json hiergen(const LearnedHierarchy & hierarchy, Weights & weights, llama_model * model,
                    const std::vector<llama_token> & prompt, int budget, int threads,
                    llama_sampler * sampler, const TextBoundary & boundary,
                    const TokenObserver & observe, ResponseStarts starts,
                    const std::vector<llama_token> * teacher = nullptr,
                    SamplingParams sampling = {}, RenderedUserSpan rendered = {},
                    bool header_first = false, int inkling_header_begin = -1,
                    bool allow_experimental_teacher_prefix = true, bool compact_kv = false,
                    bool fast_prefill = false) {
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    const int chunk = hierarchy.chunk;
    const int width = hierarchy.get_width();
    const int length = static_cast<int>(prompt.size());
    const auto * vocab = llama_model_get_vocab(model);
    const int ordinary_tail = hierarchy.prompt_tail > 0 ? (length < chunk ? length : hierarchy.prompt_tail)
                                                         : length % chunk;
    const auto tools = photon_tool_prefix(vocab, prompt, length - ordinary_tail, hierarchy.tool_context_tokens);
    const auto turn = photon_turn_state(vocab, prompt, ordinary_tail, chunk,
                                        tools.empty() ? 0 : hierarchy.active_turn_tokens);
    const int tail = turn.tail;
    const int archive = length - tail;
    const int partial = archive % chunk;
    const int complete = (archive + chunk - 1) / chunk;
    // A short prompt can enter compressed mode while the answer is being written.
    // Its first archived block then has the same alignment as a fresh prefill.
    const int transition_tail = complete == 0 && tail + budget >= chunk ? hierarchy.prompt_tail : 0;
    const int rolling_tail = tools.empty() ? hierarchy.prompt_tail : 0;
    // Both sessions request only the last output row, including during batched prefill.
    Session coarse(model, std::max(1, complete + (tail + budget + transition_tail) / chunk),
                   threads, true, 1, 0, compact_kv);
    const int legacy_bound = chunk + hierarchy.prefix + hierarchy.retrieval_tokens
                             + hierarchy.tool_context_tokens + hierarchy.active_turn_tokens;
    const int instruction_budget = rolling_tail ? std::max(rolling_tail, chunk / 2) : 0;
    const int bound = std::max(legacy_bound, chunk + rolling_tail + hierarchy.prefix +
                                          instruction_budget + 16 + 4 * hierarchy.retrieval_tokens);
    const bool use_mtp = hierarchy.has_mtp() && !teacher && (sampler == nullptr || sampling.temperature > 0.0f);
    Session local(model, bound, threads, use_mtp,
                  use_mtp ? static_cast<uint32_t>(hierarchy.mtp_steps + 1) : 1,
                  use_mtp ? hierarchy.mtp_steps : 0, compact_kv);
    coarse.fast_prefill = local.fast_prefill = fast_prefill;
    const auto before_prefill = Clock::now();
    ResponsePrefix response(std::move(starts));
    PromptRecall recall(vocab, prompt, tools.empty() ? hierarchy.retrieval_tokens : 0, rendered);
    const int instruction_start = instruction_budget ? recall.last_instruction_start(instruction_budget) : length;
    const auto user_header = recall.user_header_range();
    const int user_hdr_begin = user_header.first;
    const int user_hdr_end = user_header.second;
    const bool use_latent_prefix = hierarchy.has_learned_converter() ||
                                   (teacher && allow_experimental_teacher_prefix);
    HierarchyScratch scratch;
    hierarchy.init_scratch(scratch);
    int archived = archive;
    int copied = 0;
    size_t teacher_latent_rows_peak = 0;
    int header_first_rebuilds = 0;
    std::vector<llama_token> header_first_ids;
    int cached_tools_len = 0;
    const auto apply_parent = [&](bool rollover) {
        // Preserve static tools KV prefix across chunk rollovers instead of wiping & re-prefilling.
        if (rollover && cached_tools_len > 0 && local.discard_after(cached_tools_len)) {
            // Static tools prefix [0, cached_tools_len) remains warm in KV cache.
        } else {
            local.reset();
            cached_tools_len = 0;
            if (!tools.empty()) {
                local.append(tools.data(), tools.size());
                cached_tools_len = static_cast<int>(tools.size());
            }
        }
        const int hdr_stop = std::min(user_hdr_end, archived);
        const bool has_header = hdr_stop > user_hdr_begin;
        bool moved_header = false;
        if (use_latent_prefix && hierarchy.has_any_prefix()) {
            const auto coarse_h = coarse.hidden();
            const auto prefix_view = hierarchy.condition_into(coarse_h.data(), scratch);
            const bool non_zero_prefix = std::any_of(
                prefix_view.ptr, prefix_view.ptr + prefix_view.size(),
                [](float v) { return v != 0.0f; });
            if (non_zero_prefix) {
                if (header_first && tools.empty() && turn.prefix.empty()) {
                    if (has_header && hdr_stop == user_hdr_end && rendered.end > rendered.begin) {
                        local.append(prompt.data() + user_hdr_begin, hdr_stop - user_hdr_begin);
                        moved_header = true;
                        header_first_ids.assign(prompt.begin() + user_hdr_begin, prompt.begin() + hdr_stop);
                        ++header_first_rebuilds;
                    } else if (inkling_header_begin >= 0 &&
                               inkling_header_begin + 2 <= std::min(archived, instruction_start)) {
                        local.append(prompt.data() + inkling_header_begin, 2);
                        header_first_ids.assign(prompt.begin() + inkling_header_begin,
                                                prompt.begin() + inkling_header_begin + 2);
                        ++header_first_rebuilds;
                    }
                }
                local.prefill_latents_flat(prefix_view.ptr, prefix_view.rows, true, use_mtp);
                if (teacher) teacher_latent_rows_peak = std::max(teacher_latent_rows_peak, static_cast<size_t>(prefix_view.rows));
            }
        }
        if (!turn.prefix.empty()) {
            local.append(turn.prefix.data(), turn.prefix.size());
        }
        if (has_header && !moved_header) {
            local.append(prompt.data() + user_hdr_begin, hdr_stop - user_hdr_begin);
        }
        const int search_end = std::min(archived, instruction_start);
        const auto recovered = recall.retrieve_records(search_end);
        if (!recovered.empty()) {
            local.append(recovered.data(), recovered.size());
        }
        const int inst_copy_start = std::max(instruction_start, user_hdr_end);
        if (archived > inst_copy_start) {
            local.append(prompt.data() + inst_copy_start, archived - inst_copy_start);
        }
        copied = std::max(copied, static_cast<int>(recovered.size()));
    };

    constexpr int prefill_batch = 128;
    std::vector<float> latents_flat(static_cast<size_t>(std::min(complete, prefill_batch)) * width);
    int batched_count = 0;
    for (int offset = 0, i = 0; offset < archive; ++i) {
        const int count = (i == 0 && partial) ? partial : chunk;
        hierarchy.summarize_into(weights, prompt.data() + offset, count, scratch,
                                 latents_flat.data() + static_cast<size_t>(batched_count) * width);
        ++batched_count;
        offset += count;
        if (i + 1 == complete || batched_count == prefill_batch) {
            coarse.prefill_latents_flat(latents_flat.data(), batched_count, i + 1 == complete);
            batched_count = 0;
        }
    }
    if (complete > 0) {
        apply_parent(false);
    }
    // The first chunk has no preceding context. It starts directly from the
    // original token embeddings. Later chunks receive only P(prefix) and
    // their own tokens, including during generation.
    std::vector<llama_token> current(prompt.begin() + archive, prompt.end());
    if (!current.empty()) {
        local.append(current.data(), current.size());
    }
    local.synchronize();
    const auto prefilled = Clock::now();
    std::vector<llama_token> tokens;
    bool in_text = true;
    bool stopped = false;
    double teacher_nll = 0;
    int local_peak = local.position;
    int mtp_drafted = 0;
    int mtp_accepted = 0;
    int mtp_verify_batches = 0;
    auto sampled_first = started, sampled_last = started;
    if (!use_mtp) {
        for (int i = 0; i < budget; ++i) {
            const auto vocabulary = llama_vocab_n_tokens(vocab);
            llama_token token;
            if (teacher) {
                token = teacher->at(i);
                const auto logits = local.logits(vocabulary);
                require(token >= 0 && token < vocabulary, "invalid teacher token");
                const double peak = *std::max_element(logits.begin(), logits.end());
                const double mass = std::accumulate(logits.begin(), logits.end(), 0.0,
                    [peak](double sum, float logit) { return sum + std::exp(double(logit) - peak); });
                teacher_nll += peak + std::log(mass) - logits[token];
            } else {
                token = response.sample(local, sampler, vocabulary);
            }
            sampled_last = Clock::now();
            if (!i) {
                sampled_first = sampled_last;
            }
            tokens.push_back(token);
            if (!teacher && (boundary.ends(vocab, token, in_text) || (observe && !observe(tokens)))) {
                stopped = true;
                break;
            }
            if (i + 1 == budget) {
                break;
            }
            current.push_back(token);
            const bool first_transition = coarse.position == 0;
            const int threshold = chunk + (first_transition ? 0 : rolling_tail);
            if (static_cast<int>(current.size()) == threshold) {
                const int consumed = first_transition ? chunk - transition_tail : chunk;
                hierarchy.summarize_into(weights, current.data(), consumed, scratch, scratch.mean.data());
                coarse.step(scratch.mean.data(), width);
                current.erase(current.begin(), current.begin() + consumed);
                archived = std::min(length, archived + consumed);
                apply_parent(true);
                if (!current.empty()) {
                    local.append(current.data(), static_cast<int>(current.size()));
                }
            } else {
                local.step(token);
            }
            local_peak = std::max(local_peak, static_cast<int>(local.position));
        }
    } else {
        const int vocabulary = llama_vocab_n_tokens(vocab);
        const bool stochastic = sampling.temperature > 0.0f;
        std::mt19937_64 rng(sampling.seed);
        bool has_rolled_over = false;

        // Opt-in/auto-built Rank-r Bilinear Collapse + Cone-B&B exact argmax for greedy MTP.
        std::vector<ConeBnBArgmaxIndex> cone_indices;
        const char * cone_env = std::getenv("PHOTON_CONE_BNB");
        const bool enable_cone_bnb = !stochastic && (cone_env == nullptr || std::strcmp(cone_env, "0") != 0);
        if (enable_cone_bnb && hierarchy.mtp_steps > 0 && hierarchy.mtp_rank > 0 && !weights.prefer_gpu_projection) {
            std::vector<float> collapsed;
            std::vector<float> out_bias_vec;
            if (weights.compute_collapsed_mtp(hierarchy.get_mtp_up(), hierarchy.mtp_steps,
                                              hierarchy.mtp_rank, vocabulary, threads,
                                              collapsed, out_bias_vec)) {
                cone_indices.resize(static_cast<size_t>(hierarchy.mtp_steps));
                const float * bias_ptr = out_bias_vec.empty() ? nullptr : out_bias_vec.data();
                for (int s = 0; s < hierarchy.mtp_steps; ++s) {
                    const float * M_s = collapsed.data() + static_cast<size_t>(s) * vocabulary * hierarchy.mtp_rank;
                    cone_indices[s].build(M_s, vocabulary, hierarchy.mtp_rank, bias_ptr);
                }
            }
        }

        const auto sample_next = [&]() -> llama_token {
            if (response.active()) {
                return response.sample(local, sampler, vocabulary);
            }
            if (stochastic) {
                const auto p = softmax_top_p(local.logits(vocabulary), sampling.temperature, sampling.top_p);
                return sample_categorical(p, rng);
            }
            return local.sample(nullptr, vocabulary, {});
        };
        const auto greedy_argmax = [](const std::vector<float> & row) -> llama_token {
            const auto best = std::max_element(row.begin(), row.end());
            require(std::isfinite(*best), "model returned a non-finite logit");
            return static_cast<llama_token>(best - row.begin());
        };

        llama_token token = sample_next();
        std::vector<float> pending_hidden = local.hidden();
        sampled_first = sampled_last = Clock::now();
        tokens.push_back(token);
        if (boundary.ends(vocab, token, in_text) || (observe && !observe(tokens))) {
            stopped = true;
        }
        std::vector<llama_token> verify_tokens;
        verify_tokens.reserve(static_cast<size_t>(hierarchy.mtp_steps) + 1);
        while (!stopped && static_cast<int>(tokens.size()) < budget) {
            current.push_back(token);
            const bool first_transition = coarse.position == 0;
            const int threshold = chunk + (first_transition ? 0 : rolling_tail);
            if (static_cast<int>(current.size()) == threshold) {
                const int consumed = first_transition ? chunk - transition_tail : chunk;
                hierarchy.summarize_into(weights, current.data(), consumed, scratch, scratch.mean.data());
                coarse.step(scratch.mean.data(), width);
                current.erase(current.begin(), current.begin() + consumed);
                archived = std::min(length, archived + consumed);
                has_rolled_over = true;
                apply_parent(true);
                if (!current.empty()) {
                    local.append(current.data(), static_cast<int>(current.size()));
                }
                local_peak = std::max(local_peak, static_cast<int>(local.position));
                token = sample_next();
                pending_hidden = local.hidden();
                sampled_last = Clock::now();
                tokens.push_back(token);
                if (boundary.ends(vocab, token, in_text) || (observe && !observe(tokens))) {
                    stopped = true;
                }
                continue;
            }
            const int remaining_budget = budget - static_cast<int>(tokens.size());
            const int room_before_rollover = threshold - 1 - static_cast<int>(current.size());
            const int room_in_bound = bound - static_cast<int>(local.position) - 1;
            const int k = response.active()
                ? 0
                : std::min({hierarchy.mtp_steps, remaining_budget - 1, room_before_rollover, room_in_bound});
            if (k <= 0) {
                local.step(token);
                local_peak = std::max(local_peak, static_cast<int>(local.position));
                token = sample_next();
                pending_hidden = local.hidden();
                sampled_last = Clock::now();
                tokens.push_back(token);
                if (boundary.ends(vocab, token, in_text) || (observe && !observe(tokens))) {
                    stopped = true;
                }
                continue;
            }

            weights.normalized_embedding_into(token, scratch.token_emb.data());
            verify_tokens.clear();
            verify_tokens.push_back(token);
            std::vector<std::vector<double>> draft_probs;
            if (!cone_indices.empty()) {
                hierarchy.predict_mtp_latent_into(pending_hidden.data(), scratch.token_emb.data(), scratch);
                for (int j = 0; j < k; ++j) {
                    verify_tokens.push_back(cone_indices[j].argmax(scratch.mtp_latent.data()));
                }
            } else {
                hierarchy.predict_mtp_into(pending_hidden.data(), scratch.token_emb.data(), k, scratch);
                const auto draft_logits = weights.project_logits_ptr(
                    scratch.mtp_states.data(), k, vocabulary, threads);
                if (stochastic) {
                    draft_probs.reserve(k);
                }
                for (int j = 0; j < k; ++j) {
                    if (stochastic) {
                        auto q = softmax_top_p(draft_logits[j], sampling.temperature, sampling.top_p);
                        verify_tokens.push_back(sample_categorical(q, rng));
                        draft_probs.push_back(std::move(q));
                    } else {
                        verify_tokens.push_back(greedy_argmax(draft_logits[j]));
                    }
                }
            }

            const llama_pos pos_before = local.position;
            const auto target_logits = local.verify_batch(verify_tokens.data(), k + 1, vocabulary);
            local_peak = std::max(local_peak, static_cast<int>(local.position));
            ++mtp_verify_batches;
            mtp_drafted += k;

            int accepted = 0;
            bool rejected = false;
            llama_token next_token = LLAMA_TOKEN_NULL;
            int next_hidden_index = k;
            for (int j = 0; j < k; ++j) {
                const llama_token draft_tok = verify_tokens[j + 1];
                llama_token verified_tok = LLAMA_TOKEN_NULL;
                bool match = false;
                if (stochastic) {
                    const auto p = softmax_top_p(target_logits[j], sampling.temperature, sampling.top_p);
                    const auto & q = draft_probs[j];
                    const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
                    if (q[draft_tok] > 0.0 && u * q[draft_tok] <= p[draft_tok]) {
                        verified_tok = draft_tok;
                        match = true;
                    } else {
                        verified_tok = sample_residual(p, q, rng);
                        match = false;
                    }
                } else {
                    verified_tok = greedy_argmax(target_logits[j]);
                    match = (verified_tok == draft_tok);
                }
                sampled_last = Clock::now();
                tokens.push_back(verified_tok);
                if (match) {
                    ++accepted;
                    ++mtp_accepted;
                }
                if (boundary.ends(vocab, verified_tok, in_text) || (observe && !observe(tokens))) {
                    stopped = true;
                    break;
                }
                if (match) {
                    current.push_back(verified_tok);
                } else {
                    rejected = true;
                    next_token = verified_tok;
                    next_hidden_index = j;
                    break;
                }
            }
            if (stopped) {
                break;
            }
            if (rejected) {
                pending_hidden = local.hidden(next_hidden_index);
                const llama_pos keep_pos = pos_before + accepted + 1;
                if (!local.truncate(keep_pos)) {
                    if (coarse.position > 0) {
                        apply_parent(has_rolled_over);
                    } else {
                        local.reset();
                    }
                    if (!current.empty()) {
                        local.append(current.data(), static_cast<int>(current.size()));
                    }
                }
                token = next_token;
            } else {
                if (stochastic) {
                    const auto p = softmax_top_p(target_logits[k], sampling.temperature, sampling.top_p);
                    next_token = sample_categorical(p, rng);
                } else {
                    next_token = greedy_argmax(target_logits[k]);
                }
                sampled_last = Clock::now();
                tokens.push_back(next_token);
                if (boundary.ends(vocab, next_token, in_text) || (observe && !observe(tokens))) {
                    stopped = true;
                    break;
                }
                pending_hidden = local.hidden(k);
                token = next_token;
            }
        }
    }
    require(local_peak <= bound, "PHOTON local span exceeded its configured bound");
    json result = {{"mode", "hiergen"}, {"tokens", tokens}, {"text", detokenize(vocab, tokens)},
            {"prompt_tokens", prompt.size()}, {"stopped", stopped}, {"prefill_chunks", complete},
            {"prefill_seconds", std::chrono::duration<double>(prefilled - before_prefill).count()},
            {"first_seconds", std::chrono::duration<double>(sampled_first - started).count()},
            {"decode_seconds", std::chrono::duration<double>(sampled_last - sampled_first).count()},
            {"total_seconds", std::chrono::duration<double>(Clock::now() - started).count()},
            {"global_positions", coarse.position}, {"max_local_positions", local_peak},
            {"copied_archive_tokens", copied}, {"tool_context_tokens", tools.size()},
            {"active_turn_tokens", turn.prefix.size()}, {"kv_type", compact_kv ? "q8_0" : "f16"}};
    if (use_mtp) {
        result["mtp_drafted"] = mtp_drafted;
        result["mtp_accepted"] = mtp_accepted;
        result["mtp_verify_batches"] = mtp_verify_batches;
    }
    if (rendered.end > rendered.begin)
        result["rendered_user_span_tokens"] = rendered.end - rendered.begin;
    if (header_first) {
        result["header_first_rebuilds"] = header_first_rebuilds;
        result["header_first_ids"] = header_first_ids;
    }
    if (teacher) {
        result["teacher_nll"] = teacher_nll;
        result["teacher_latent_rows_peak"] = teacher_latent_rows_peak;
    }
    return result;
}
