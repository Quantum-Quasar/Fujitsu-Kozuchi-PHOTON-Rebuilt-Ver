#pragma once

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
        const auto read = [&](const char * name, int columns, int rows = 1) {
            const auto index = gguf_find_tensor(header.get(), name);
            require(index >= 0 && gguf_get_tensor_type(header.get(), index) == GGML_TYPE_F32,
                    "missing learned PHOTON tensor");
            const auto * shape = gguf_get_tensor_ne(header.get(), index);
            require(shape[0] == columns && shape[1] == rows && shape[2] == 1 && shape[3] == 1,
                    "invalid learned PHOTON tensor shape");
            std::vector<float> values(static_cast<size_t>(columns) * rows);
            file.seekg(gguf_get_data_offset(header.get()) + gguf_get_tensor_offset(header.get(), index));
            require(bool(file.read(reinterpret_cast<char *>(values.data()), values.size() * sizeof(float))) &&
                        std::all_of(values.begin(), values.end(), [](float value) { return std::isfinite(value); }),
                    "invalid learned PHOTON tensor data");
            return values;
        };
        chunk_weights = read("photon.chunk_weights", chunk);
        chunk_down = read("photon.chunk_down", groups * width, rank);
        chunk_up = read("photon.chunk_up", rank, width);
        converter_down = read("photon.converter_down", width, rank);
        converter_up = read("photon.converter_up", rank, prefix * width);
        converter_gate = read("photon.converter_gate", width, prefix);
        converter_bias = read("photon.converter_bias", width, prefix);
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
        for (size_t i = 0; i < chunk_weights.size(); ++i) {
            log_chunk_weights[i] = std::log(std::max(chunk_weights[i], 1.0e-20f));
        }
        salience_scale = scale * std::sqrt(static_cast<float>(width));
        const auto any_nz = [](const std::vector<float> & v) {
            return std::any_of(v.begin(), v.end(), [](float x) { return x != 0.0f; });
        };
        has_chunk_mlp = any_nz(chunk_down) && any_nz(chunk_up);
        learned_converter = any_nz(chunk_down) || any_nz(chunk_up) ||
                            any_nz(converter_down) || any_nz(converter_up) || any_nz(converter_bias);
    }

    std::vector<float> summarize(Weights & weights, const llama_token * tokens, int count) const {
        require(count > 0 && count <= chunk, "invalid learned PHOTON input chunk");
        const int pad = chunk - count;
        const int group_size = chunk / groups;
        const bool has_salience = !salience.empty();
        const int heads = has_salience ? salience_heads : 1;
        const int slice = width / heads;
        const float inv_salience_scale = 1.0f / salience_scale;
        // Single-pass L1d-resident streaming accumulation (no count * width flat_rows allocation).
        std::vector<float> row(static_cast<size_t>(width));
        std::vector<float> mean(static_cast<size_t>(width), 0.0f);
        std::vector<float> pooled;
        if (has_chunk_mlp) {
            pooled.assign(static_cast<size_t>(groups) * width, 0.0f);
        }
        std::array<float, 8> head_max{};
        std::array<float, 8> head_sum{};
        for (int h = 0; h < heads; ++h) {
            head_max[static_cast<size_t>(h)] = -std::numeric_limits<float>::infinity();
            head_sum[static_cast<size_t>(h)] = 0.0f;
        }
        for (int i = 0; i < count; ++i) {
            weights.normalized_embedding_into(tokens[i], row.data());
            if (has_chunk_mlp) {
                float * group = pooled.data() + static_cast<size_t>((pad + i) / group_size) * width;
                for (int j = 0; j < width; ++j) {
                    group[j] += row[static_cast<size_t>(j)];
                }
            }
            const float base_logit = log_chunk_weights[static_cast<size_t>(pad + i)];
            for (int h = 0; h < heads; ++h) {
                const float * sal = has_salience ? salience.data() + static_cast<size_t>(h) * width : nullptr;
                const float logit = base_logit +
                    (sal ? dot_f32(sal, row.data(), static_cast<size_t>(width)) * inv_salience_scale : 0.0f);
                const size_t hs = static_cast<size_t>(h);
                const int j0 = h * slice;
                const int j1 = j0 + slice;
                float weight = 1.0f;
                if (logit > head_max[hs]) {
                    const float rescale = head_sum[hs] > 0.0f ? std::exp(head_max[hs] - logit) : 0.0f;
                    if (rescale != 0.0f) {
                        for (int j = j0; j < j1; ++j) {
                            mean[static_cast<size_t>(j)] *= rescale;
                        }
                    }
                    head_sum[hs] = head_sum[hs] * rescale + 1.0f;
                    head_max[hs] = logit;
                } else {
                    weight = std::exp(logit - head_max[hs]);
                    head_sum[hs] += weight;
                }
                for (int j = j0; j < j1; ++j) {
                    mean[static_cast<size_t>(j)] += row[static_cast<size_t>(j)] * weight;
                }
            }
        }
        for (int h = 0; h < heads; ++h) {
            const float inv_sum = 1.0f / head_sum[static_cast<size_t>(h)];
            const int j0 = h * slice;
            const int j1 = j0 + slice;
            for (int j = j0; j < j1; ++j) {
                mean[static_cast<size_t>(j)] *= inv_sum;
            }
        }
        // Zero-weight fast-path: skip chunk MLP entirely when chunk_down or chunk_up is all zeros.
        if (has_chunk_mlp) {
            const float inv_group = 1.0f / static_cast<float>(group_size);
            for (float & v : pooled) {
                v *= inv_group;
            }
            auto hidden = multiply(chunk_down, pooled);
            if (nonlinear_mlp) {
                for (float & v : hidden) {
                    v = silu(v);
                }
            }
            const auto delta = multiply(chunk_up, hidden);
            for (int i = 0; i < width; ++i) {
                mean[static_cast<size_t>(i)] += delta[static_cast<size_t>(i)];
            }
        }
        return normalize(std::move(mean), scale);
    }

    std::vector<std::vector<float>> condition(std::vector<float> parent) const {
        parent = normalize(std::move(parent), 1.0f);
        auto hidden = multiply(converter_down, parent);
        if (nonlinear_mlp) {
            for (float & v : hidden) {
                v = silu(v);
            }
        }
        const auto expanded = multiply(converter_up, hidden);
        std::vector<std::vector<float>> rows(prefix, std::vector<float>(width));
        for (int i = 0; i < prefix; ++i) {
            for (int j = 0; j < width; ++j) {
                const int k = i * width + j;
                rows[i][j] = scale * (parent[j] * converter_gate[k] + expanded[k] + converter_bias[k]);
            }
        }
        return rows;
    }

    bool has_learned_converter() const {
        return learned_converter;
    }

    bool has_mtp() const {
        return mtp_steps > 0;
    }

    struct MtpLatent {
        float hidden_rms = 1.0f;
        std::vector<float> latent;
    };

    MtpLatent predict_mtp_latent(const std::vector<float> & hidden,
                                 const std::vector<float> & token_emb) const {
        require(mtp_steps > 0, "MTP weights are not present");
        require(static_cast<int>(hidden.size()) == width &&
                    static_cast<int>(token_emb.size()) == width,
                "invalid MTP input state width");
        const float hidden_rms = std::max(rms(hidden), 1.0e-6f);
        const float emb_rms = std::max(rms(token_emb), 1.0e-6f);
        const float inv_hidden = 1.0f / hidden_rms;
        const float inv_emb = 1.0f / emb_rms;
        std::vector<float> input(static_cast<size_t>(2) * width);
        for (int i = 0; i < width; ++i) {
            input[static_cast<size_t>(i)] = hidden[static_cast<size_t>(i)] * inv_hidden;
            input[static_cast<size_t>(width + i)] = token_emb[static_cast<size_t>(i)] * inv_emb;
        }
        auto latent = multiply(mtp_down, input);
        for (float & value : latent) {
            value = silu(value);
        }
        return {hidden_rms, std::move(latent)};
    }

    const std::vector<float> & mtp_up_weights() const {
        return mtp_up;
    }

    std::vector<float> predict_mtp(const std::vector<float> & hidden,
                                   const std::vector<float> & token_emb,
                                   int steps) const {
        require(steps > 0 && steps <= mtp_steps, "invalid MTP draft step count");
        const auto pred = predict_mtp_latent(hidden, token_emb);
        std::vector<float> states(static_cast<size_t>(steps) * width);
        const size_t r = static_cast<size_t>(mtp_rank);
        for (int row = 0; row < steps * width; ++row) {
            states[static_cast<size_t>(row)] = pred.hidden_rms * dot_f32(
                pred.latent.data(), mtp_up.data() + static_cast<size_t>(row) * r, r);
        }
        return states;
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

    static std::vector<float> multiply(const std::vector<float> & matrix, const std::vector<float> & input) {
        const size_t cols = input.size();
        std::vector<float> output(matrix.size() / cols);
        for (size_t i = 0; i < output.size(); ++i) {
            output[i] = dot_f32(input.data(), matrix.data() + i * cols, cols);
        }
        return output;
    }

    static std::vector<float> normalize(std::vector<float> row, float scale) {
        const float factor = scale / std::max(rms(row), 1.0e-6f);
        for (float & value : row) {
            value *= factor;
        }
        return row;
    }

    static constexpr int groups = 4;
    int width;
    int rank = 0;
    int salience_heads = 1;
    bool nonlinear_mlp = false;
    float scale = 0.0f;
    float salience_scale = 1.0f;
    bool has_chunk_mlp = false;
    bool learned_converter = false;
    std::vector<float> chunk_weights, log_chunk_weights, chunk_down, chunk_up, salience;
    std::vector<float> converter_down, converter_up, converter_gate, converter_bias;
    std::vector<float> mtp_down, mtp_up;
};

// Tool schemas belong to the control plane. When explicitly enabled, keep
// the declaration as a small fixed prefix so the locally decoded tool call
// is conditioned on its exact name and argument schema.
static std::vector<llama_token> photon_tool_prefix(const llama_vocab * vocab,
                                                   const std::vector<llama_token> & prompt,
                                                   int archived, int limit) {
    if (archived == 0 || limit == 0) {
        return {};
    }
    constexpr std::string_view declaration = "<|message_system|>tool_declare<|content_xml|>";
    constexpr std::string_view end = "<|end_message|>";
    llama_token start[16], stop;
    const int count = llama_tokenize(vocab, declaration.data(), declaration.size(), start, 16, false, true);
    if (count <= 0 || llama_tokenize(vocab, end.data(), end.size(), &stop, 1, false, true) != 1) {
        return {};
    }
    const auto header_end = prompt.begin() + std::min(archived, count + 2);
    const auto first = std::search(prompt.begin(), header_end, start, start + count);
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
    const auto boundary = [&](std::string_view text) {
        llama_token token = LLAMA_TOKEN_NULL;
        if (llama_tokenize(vocab, text.data(), text.size(), &token, 1, false, true) != 1) {
            return LLAMA_TOKEN_NULL;
        }
        return token;
    };
    const auto user = boundary("<|message_user|>");
    const auto model = boundary("<|message_model|>");
    const auto tool = boundary("<|message_tool|>");
    const auto end = boundary("<|end_message|>");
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

    // Generalized turn-state preservation for ChatML, Llama-3, and Gemma templates.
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
    std::vector<Turn> turns;
    const auto collect_newline_turns = [&](std::string_view start_text, std::string_view end_text) {
        const auto start_tok = boundary(start_text);
        if (start_tok == LLAMA_TOKEN_NULL) return false;
        const auto end_tok = boundary(end_text);
        for (int i = 0; i < length; ++i) {
            if (prompt[i] != start_tok) continue;
            std::string header;
            std::string role;
            for (int j = i + 1; j < length && header.size() < 24; ++j) {
                if (llama_vocab_is_control(vocab, prompt[j])) break;
                header += piece(prompt[j]);
                const auto nl = header.find('\n');
                if (nl != std::string::npos) {
                    role = std::string(trim_role(std::string_view(header.data(), nl)));
                    break;
                }
            }
            if (role.empty()) continue;
            int stop = length;
            for (int k = i + 1; k < length; ++k) {
                if (end_tok != LLAMA_TOKEN_NULL && prompt[k] == end_tok) {
                    stop = k + 1;
                    break;
                }
                if (prompt[k] == start_tok) {
                    stop = k;
                    break;
                }
            }
            turns.push_back({i, stop, std::move(role)});
        }
        return !turns.empty();
    };
    const auto collect_llama3_turns = [&]() {
        const auto start_tok = boundary("<|start_header_id|>");
        const auto end_hdr = boundary("<|end_header_id|>");
        if (start_tok == LLAMA_TOKEN_NULL || end_hdr == LLAMA_TOKEN_NULL) return false;
        const auto eot = boundary("<|eot_id|>");
        for (int i = 0; i < length; ++i) {
            if (prompt[i] != start_tok) continue;
            std::string role;
            int header_end = -1;
            for (int j = i + 1; j < std::min(length, i + 16); ++j) {
                if (prompt[j] == end_hdr) {
                    header_end = j;
                    break;
                }
                if (llama_vocab_is_control(vocab, prompt[j])) break;
                role += piece(prompt[j]);
            }
            if (header_end < 0) continue;
            int stop = length;
            for (int k = header_end + 1; k < length; ++k) {
                if (eot != LLAMA_TOKEN_NULL && prompt[k] == eot) {
                    stop = k + 1;
                    break;
                }
                if (prompt[k] == start_tok) {
                    stop = k;
                    break;
                }
            }
            turns.push_back({i, stop, std::string(trim_role(role))});
        }
        return !turns.empty();
    };

    if (!collect_newline_turns("<|im_start|>", "<|im_end|>") &&
        !collect_llama3_turns() &&
        !collect_newline_turns("<start_of_turn>", "<end_of_turn>")) {
        return result;
    }
    int user_idx = -1;
    for (int i = static_cast<int>(turns.size()) - 1; i >= 0; --i) {
        if (turns[i].role == "user") {
            user_idx = i;
            break;
        }
    }
    if (user_idx < 0) {
        return result;
    }
    int tool_idx = -1;
    for (int i = static_cast<int>(turns.size()) - 1; i > user_idx; --i) {
        if (turns[i].role == "tool" || turns[i].role == "ipython") {
            tool_idx = i;
            break;
        }
    }
    if (tool_idx < 0) {
        const int from_request = length - turns[user_idx].start;
        if (from_request <= chunk / 2) {
            result.tail = std::max(tail, from_request);
        }
        return result;
    }
    int call_start = turns[tool_idx].start;
    for (int i = tool_idx - 1; i > user_idx; --i) {
        if (turns[i].role == "assistant" || turns[i].role == "model") {
            call_start = turns[i].start;
            break;
        }
    }
    const int tool_end = turns[tool_idx].end;
    const int from_call = length - call_start;
    if (from_call <= chunk / 2) {
        result.tail = from_call;
    }
    const int archive_end = length - result.tail;
    const auto & req = turns[user_idx];
    if (req.end <= turns[tool_idx].start && req.end <= archive_end && req.end - req.start <= limit / 2) {
        result.prefix.insert(result.prefix.end(), prompt.begin() + req.start, prompt.begin() + req.end);
    }
    if (call_start < archive_end && tool_end <= archive_end &&
        tool_end - call_start <= limit - static_cast<int>(result.prefix.size())) {
        result.prefix.insert(result.prefix.end(), prompt.begin() + call_start, prompt.begin() + tool_end);
    }
    return result;
}

struct SparseProbs {
    std::vector<std::pair<llama_token, double>> entries;

    double prob(llama_token tok) const {
        for (const auto & kv : entries) {
            if (kv.first == tok) {
                return kv.second;
            }
        }
        return 0.0;
    }
};

// Zero-sort logit-threshold Min-p + O(V) weighted quickselect Top-p returning a sparse distribution.
// Avoids exp() on tokens strictly below z_max + T * ln(min_p) and avoids O(V log V) full sort.
static SparseProbs softmax_top_p_sparse(const std::vector<float> & logits, float temperature,
                                        float top_p, float min_p = 0.0f) {
    require(!logits.empty() && temperature > 0.0f && top_p > 0.0f && top_p <= 1.0f &&
                min_p >= 0.0f && min_p <= 1.0f,
            "invalid stochastic sampling distribution parameters");
    const float peak = *std::max_element(logits.begin(), logits.end());
    require(std::isfinite(peak), "model returned a non-finite logit");
    const double inv_temp = 1.0 / static_cast<double>(temperature);
    const bool use_min_p = min_p > 0.0f;
    // Logit-space threshold before exp(): p_i >= min_p * p_max <=> z_i >= z_max + T * ln(min_p).
    // When min_p == 0 and top_p < 1, pre-filter negligible tail entries below z_max - 18 * T
    // (exp(-18) ~ 1.5e-8) and fall back to full vocab only if remaining mass is insufficient.
    const float prefilter_cutoff = use_min_p
        ? static_cast<float>(static_cast<double>(peak) + static_cast<double>(temperature) * std::log(static_cast<double>(min_p)))
        : (top_p < 1.0f ? static_cast<float>(static_cast<double>(peak) - 18.0 * static_cast<double>(temperature))
                        : -std::numeric_limits<float>::infinity());

    std::vector<std::pair<llama_token, double>> cand;
    cand.reserve(std::min<size_t>(logits.size(), 512));
    double kept_sum = 0.0;
    double tail_sum = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        const float z = logits[i];
        if (!std::isfinite(z)) {
            continue;
        }
        if (z >= prefilter_cutoff) {
            const double w = std::exp((static_cast<double>(z) - peak) * inv_temp);
            cand.emplace_back(static_cast<llama_token>(i), w);
            kept_sum += w;
        } else if (!use_min_p) {
            // Only accumulate tail weight if we aren't hard-dropping via min_p.
            if (static_cast<double>(z) >= static_cast<double>(peak) - 36.0 * static_cast<double>(temperature)) {
                tail_sum += std::exp((static_cast<double>(z) - peak) * inv_temp);
            }
        }
    }
    double total_sum = use_min_p ? kept_sum : (kept_sum + tail_sum);
    require(std::isfinite(total_sum) && total_sum > 0.0 && !cand.empty(), "invalid softmax normalizer");

    if (!use_min_p && top_p < 1.0f && kept_sum < static_cast<double>(top_p) * total_sum) {
        // Rare flat-distribution fallback: include all finite tokens.
        cand.clear();
        cand.reserve(logits.size());
        total_sum = 0.0;
        for (size_t i = 0; i < logits.size(); ++i) {
            if (std::isfinite(logits[i])) {
                const double w = std::exp((static_cast<double>(logits[i]) - peak) * inv_temp);
                cand.emplace_back(static_cast<llama_token>(i), w);
                total_sum += w;
            }
        }
        kept_sum = total_sum;
    }

    if (top_p < 1.0f && cand.size() > 1) {
        // O(N) weighted quickselect to find exact nucleus cutoff without full O(N log N) sort.
        const double target_mass = static_cast<double>(top_p) * (use_min_p ? kept_sum : total_sum);
        size_t lo = 0;
        size_t hi = cand.size();
        double acc = 0.0;
        size_t cutoff = cand.size();
        while (lo < hi) {
            const size_t mid = lo + (hi - lo) / 2;
            std::nth_element(cand.begin() + static_cast<std::ptrdiff_t>(lo),
                             cand.begin() + static_cast<std::ptrdiff_t>(mid),
                             cand.begin() + static_cast<std::ptrdiff_t>(hi),
                             [](const auto & a, const auto & b) {
                                 return a.second > b.second || (a.second == b.second && a.first < b.first);
                             });
            double left_sum = 0.0;
            for (size_t i = lo; i <= mid; ++i) {
                left_sum += cand[i].second;
            }
            if (acc + left_sum >= target_mass) {
                if (acc + left_sum - cand[mid].second < target_mass) {
                    cutoff = mid + 1;
                    kept_sum = acc + left_sum;
                    break;
                }
                hi = mid;
            } else {
                acc += left_sum;
                lo = mid + 1;
            }
        }
        if (cutoff < cand.size()) {
            cand.resize(cutoff);
        }
    }

    const double inv_norm = 1.0 / kept_sum;
    for (auto & kv : cand) {
        kv.second *= inv_norm;
    }
    return {std::move(cand)};
}

inline std::vector<double> softmax_top_p(const std::vector<float> & logits, float temperature,
                                         float top_p, float min_p = 0.0f) {
    const auto sparse = softmax_top_p_sparse(logits, temperature, top_p, min_p);
    std::vector<double> probs(logits.size(), 0.0);
    for (const auto & kv : sparse.entries) {
        probs[static_cast<size_t>(kv.first)] = kv.second;
    }
    return probs;
}

static llama_token sample_categorical_sparse(const SparseProbs & probs, std::mt19937_64 & rng) {
    require(!probs.entries.empty(), "cannot sample from an empty distribution");
    const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    double cumulative = 0.0;
    llama_token fallback = probs.entries.back().first;
    for (const auto & kv : probs.entries) {
        if (kv.second > 0.0) {
            fallback = kv.first;
            cumulative += kv.second;
            if (u < cumulative) {
                return fallback;
            }
        }
    }
    return fallback;
}

inline llama_token sample_categorical(const std::vector<double> & probs, std::mt19937_64 & rng) {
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

static llama_token sample_residual_sparse(const SparseProbs & target,
                                          const SparseProbs & draft,
                                          std::mt19937_64 & rng) {
    std::vector<std::pair<llama_token, double>> residual;
    residual.reserve(target.entries.size());
    double sum = 0.0;
    if (draft.entries.size() > 64 && target.entries.size() > 64) {
        std::unordered_map<llama_token, double> draft_map;
        draft_map.reserve(draft.entries.size() * 2);
        for (const auto & kv : draft.entries) {
            draft_map.emplace(kv.first, kv.second);
        }
        for (const auto & kv : target.entries) {
            const auto it = draft_map.find(kv.first);
            const double q = it != draft_map.end() ? it->second : 0.0;
            const double diff = kv.second - q;
            if (diff > 0.0) {
                residual.emplace_back(kv.first, diff);
                sum += diff;
            }
        }
    } else {
        for (const auto & kv : target.entries) {
            const double diff = kv.second - draft.prob(kv.first);
            if (diff > 0.0) {
                residual.emplace_back(kv.first, diff);
                sum += diff;
            }
        }
    }
    if (!(sum > 0.0)) {
        return sample_categorical_sparse(target, rng);
    }
    const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * sum;
    double cumulative = 0.0;
    llama_token fallback = residual.back().first;
    for (const auto & kv : residual) {
        fallback = kv.first;
        cumulative += kv.second;
        if (u < cumulative) {
            return fallback;
        }
    }
    return fallback;
}

// Exact residual sampling for Dirac draft q(x) = 1[x == rejected_tok]:
// max(0, p(x) - q(x)) = p(x) for x != rejected_tok and 0 for x == rejected_tok.
static llama_token sample_dirac_residual_sparse(const SparseProbs & target,
                                                llama_token rejected_tok,
                                                std::mt19937_64 & rng) {
    double sum = 0.0;
    for (const auto & kv : target.entries) {
        if (kv.first != rejected_tok && kv.second > 0.0) {
            sum += kv.second;
        }
    }
    if (!(sum > 0.0)) {
        return sample_categorical_sparse(target, rng);
    }
    const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * sum;
    double cumulative = 0.0;
    llama_token fallback = target.entries.back().first;
    for (const auto & kv : target.entries) {
        if (kv.first != rejected_tok && kv.second > 0.0) {
            fallback = kv.first;
            cumulative += kv.second;
            if (u < cumulative) {
                return fallback;
            }
        }
    }
    return fallback;
}

inline llama_token sample_residual(const std::vector<double> & target,
                                   const std::vector<double> & draft,
                                   std::mt19937_64 & rng) {
    // Sparse single-pass residual collection without allocating a dense O(V) vector.
    std::vector<std::pair<llama_token, double>> sparse;
    sparse.reserve(128);
    double sum = 0.0;
    for (size_t i = 0; i < target.size(); ++i) {
        const double diff = target[i] - draft[i];
        if (diff > 0.0) {
            sparse.emplace_back(static_cast<llama_token>(i), diff);
            sum += diff;
        }
    }
    if (!(sum > 0.0)) {
        return sample_categorical(target, rng);
    }
    const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * sum;
    double cumulative = 0.0;
    llama_token fallback = sparse.back().first;
    for (const auto & kv : sparse) {
        fallback = kv.first;
        cumulative += kv.second;
        if (u < cumulative) {
            return fallback;
        }
    }
    return fallback;
}

// Zero-FLOP Prompt-Lookup Decoding (PLD): scans recent prompt + generated token history
// for the longest matching suffix n-gram (max_ngram down to min_ngram) and returns up to
// max_draft continuation tokens for exact Dirac speculative verification.
class PromptLookupDraft {
public:
    static std::vector<llama_token> lookup(const std::vector<llama_token> & history,
                                           int max_draft, int max_ngram = 4, int min_ngram = 2,
                                           int max_window = 4096) {
        const int n = static_cast<int>(history.size());
        if (max_draft <= 0 || n < min_ngram + 1) {
            return {};
        }
        const int start_floor = std::max(0, n - max_window);
        const int hi_n = std::min(max_ngram, n - 1);
        for (int gram = hi_n; gram >= min_ngram; --gram) {
            const int needle_start = n - gram;
            const llama_token last_tok = history[static_cast<size_t>(n - 1)];
            // Scan backwards so the most recent matching context wins.
            for (int pos = needle_start - 1; pos >= start_floor; --pos) {
                if (history[static_cast<size_t>(pos + gram - 1)] != last_tok) {
                    continue;
                }
                bool match = true;
                for (int k = 0; k < gram - 1; ++k) {
                    if (history[static_cast<size_t>(pos + k)] !=
                        history[static_cast<size_t>(needle_start + k)]) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    const int cont_start = pos + gram;
                    const int avail = std::min(max_draft, n - cont_start);
                    if (avail > 0) {
                        return std::vector<llama_token>(
                            history.begin() + cont_start,
                            history.begin() + cont_start + avail);
                    }
                }
            }
        }
        return {};
    }
};

static json hiergen(const LearnedHierarchy & hierarchy, Weights & weights, llama_model * model,
                    const std::vector<llama_token> & prompt, int budget, int threads,
                    llama_sampler * sampler, const TextBoundary & boundary,
                    const TokenObserver & observe, ResponseStarts starts,
                    const std::vector<llama_token> * teacher = nullptr,
                    SamplingParams sampling = {}, RenderedUserSpan rendered = {},
                    bool header_first = false, int inkling_header_begin = -1,
                    bool allow_experimental_teacher_prefix = true, bool compact_kv = false,
                    bool fast_prefill = false, int pld_max_draft = 0) {
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    const int chunk = hierarchy.chunk;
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
    const bool use_latent_prefix = hierarchy.has_learned_converter() ||
                                   (teacher && allow_experimental_teacher_prefix);
    // Skip allocating the coarse session & KV cache when coarse latent prefixes are unused.
    std::unique_ptr<Session> coarse;
    if (use_latent_prefix) {
        coarse = std::make_unique<Session>(
            model, std::max(1, complete + (tail + budget + transition_tail) / chunk),
            threads, true, 1, 0, compact_kv, nullptr, nullptr, true);
        coarse->fast_prefill = fast_prefill;
    }
    int coarse_positions = 0;
    const int legacy_bound = chunk + hierarchy.prefix + hierarchy.retrieval_tokens
                             + hierarchy.tool_context_tokens + hierarchy.active_turn_tokens;
    const int instruction_budget = rolling_tail ? std::max(rolling_tail, chunk / 2) : 0;
    const int bound = std::max(legacy_bound, chunk + rolling_tail + hierarchy.prefix +
                                          instruction_budget + 16 + 4 * hierarchy.retrieval_tokens);
    const bool use_mtp = hierarchy.has_mtp() && !teacher && (sampler == nullptr || sampling.temperature > 0.0f);
    const bool use_pld = !use_mtp && pld_max_draft > 0 && !teacher &&
                         (sampler == nullptr || sampling.temperature > 0.0f);
    const int spec_max_draft = use_mtp ? hierarchy.mtp_steps : (use_pld ? pld_max_draft : 0);
    Session local(model, bound, threads, use_mtp,
                  spec_max_draft > 0 ? static_cast<uint32_t>(spec_max_draft + 1) : 1,
                  spec_max_draft, compact_kv);
    local.fast_prefill = fast_prefill;
    const auto before_prefill = Clock::now();
    ResponsePrefix response(std::move(starts));
    PromptRecall recall(vocab, prompt, tools.empty() ? hierarchy.retrieval_tokens : 0, rendered);
    const int instruction_start = instruction_budget ? recall.last_instruction_start(instruction_budget) : length;
    const auto user_header = recall.user_header_range();
    const int user_hdr_begin = user_header.first;
    const int user_hdr_end = user_header.second;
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
        if (use_latent_prefix) {
            const auto prefix_latents = hierarchy.condition(coarse->hidden());
            const bool non_zero_prefix = std::any_of(prefix_latents.begin(), prefix_latents.end(),
                [](const std::vector<float> & row) {
                    return std::any_of(row.begin(), row.end(), [](float v) { return v != 0.0f; });
                });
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
                local.prefill_latents(prefix_latents, true, use_mtp);
                if (teacher) teacher_latent_rows_peak = std::max(teacher_latent_rows_peak, prefix_latents.size());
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
        (void)rollover;
        copied = std::max(copied, static_cast<int>(recovered.size()));
    };

    if (use_latent_prefix) {
        std::vector<std::vector<float>> latents;
        constexpr int prefill_batch = 128;
        for (int offset = 0, i = 0; offset < archive; ++i) {
            const int count = (i == 0 && partial) ? partial : chunk;
            latents.push_back(hierarchy.summarize(weights, prompt.data() + offset, count));
            offset += count;
            if (i + 1 == complete || latents.size() == prefill_batch) {
                coarse->prefill_latents(latents, i + 1 == complete);
                latents.clear();
            }
        }
        coarse_positions = coarse->position;
    } else {
        coarse_positions = complete;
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
    int pld_drafted = 0;
    int pld_accepted = 0;
    int pld_verify_batches = 0;
    auto sampled_first = started, sampled_last = started;
    const auto advance_coarse = [&](int consumed) {
        if (use_latent_prefix) {
            coarse->step(hierarchy.summarize(weights, current.data(), consumed));
            coarse_positions = coarse->position;
        } else {
            ++coarse_positions;
        }
    };
    if (!use_mtp && !use_pld) {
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
            const bool first_transition = coarse_positions == 0;
            const int threshold = chunk + (first_transition ? 0 : rolling_tail);
            if (static_cast<int>(current.size()) == threshold) {
                const int consumed = first_transition ? chunk - transition_tail : chunk;
                advance_coarse(consumed);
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
    } else if (use_pld) {
        const int vocabulary = llama_vocab_n_tokens(vocab);
        const bool stochastic = sampling.temperature > 0.0f;
        std::mt19937_64 rng(sampling.seed);
        bool has_rolled_over = false;
        std::vector<llama_token> pld_history;
        pld_history.reserve(prompt.size() + static_cast<size_t>(budget));
        pld_history.insert(pld_history.end(), prompt.begin(), prompt.end());
        const auto sample_next = [&]() -> llama_token {
            if (response.active()) {
                return response.sample(local, sampler, vocabulary);
            }
            if (stochastic) {
                const auto p = softmax_top_p_sparse(local.logits(vocabulary), sampling.temperature,
                                                    sampling.top_p, sampling.min_p);
                return sample_categorical_sparse(p, rng);
            }
            return local.sample(nullptr, vocabulary, {});
        };
        const auto greedy_argmax = [](const std::vector<float> & row) -> llama_token {
            const auto best = std::max_element(row.begin(), row.end());
            require(std::isfinite(*best), "model returned a non-finite logit");
            return static_cast<llama_token>(best - row.begin());
        };

        llama_token token = sample_next();
        sampled_first = sampled_last = Clock::now();
        tokens.push_back(token);
        pld_history.push_back(token);
        if (boundary.ends(vocab, token, in_text) || (observe && !observe(tokens))) {
            stopped = true;
        }
        while (!stopped && static_cast<int>(tokens.size()) < budget) {
            current.push_back(token);
            const bool first_transition = coarse_positions == 0;
            const int threshold = chunk + (first_transition ? 0 : rolling_tail);
            if (static_cast<int>(current.size()) == threshold) {
                const int consumed = first_transition ? chunk - transition_tail : chunk;
                advance_coarse(consumed);
                current.erase(current.begin(), current.begin() + consumed);
                archived = std::min(length, archived + consumed);
                has_rolled_over = true;
                apply_parent(true);
                if (!current.empty()) {
                    local.append(current.data(), static_cast<int>(current.size()));
                }
                local_peak = std::max(local_peak, static_cast<int>(local.position));
                token = sample_next();
                sampled_last = Clock::now();
                tokens.push_back(token);
                pld_history.push_back(token);
                if (boundary.ends(vocab, token, in_text) || (observe && !observe(tokens))) {
                    stopped = true;
                }
                continue;
            }
            const int remaining_budget = budget - static_cast<int>(tokens.size());
            const int room_before_rollover = threshold - 1 - static_cast<int>(current.size());
            const int room_in_bound = bound - static_cast<int>(local.position) - 1;
            const int max_k = response.active()
                ? 0
                : std::min({pld_max_draft, remaining_budget - 1, room_before_rollover, room_in_bound});
            const auto draft_tokens_vec = max_k > 0 ? PromptLookupDraft::lookup(pld_history, max_k)
                                                    : std::vector<llama_token>{};
            const int k = static_cast<int>(draft_tokens_vec.size());
            if (k <= 0) {
                local.step(token);
                local_peak = std::max(local_peak, static_cast<int>(local.position));
                token = sample_next();
                sampled_last = Clock::now();
                tokens.push_back(token);
                pld_history.push_back(token);
                if (boundary.ends(vocab, token, in_text) || (observe && !observe(tokens))) {
                    stopped = true;
                }
                continue;
            }

            std::vector<llama_token> verify_tokens;
            verify_tokens.reserve(static_cast<size_t>(k) + 1);
            verify_tokens.push_back(token);
            verify_tokens.insert(verify_tokens.end(), draft_tokens_vec.begin(), draft_tokens_vec.end());

            const llama_pos pos_before = local.position;
            const auto target_logits = local.verify_batch(verify_tokens.data(), k + 1, vocabulary);
            local_peak = std::max(local_peak, static_cast<int>(local.position));
            ++pld_verify_batches;
            pld_drafted += k;

            int accepted = 0;
            bool rejected = false;
            llama_token next_token = LLAMA_TOKEN_NULL;
            for (int j = 0; j < k; ++j) {
                const llama_token draft_tok = verify_tokens[static_cast<size_t>(j) + 1];
                llama_token verified_tok = LLAMA_TOKEN_NULL;
                bool match = false;
                if (stochastic) {
                    const auto p = softmax_top_p_sparse(target_logits[static_cast<size_t>(j)],
                                                        sampling.temperature, sampling.top_p, sampling.min_p);
                    const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
                    // Exact Dirac acceptance: P(accept draft_tok) = p(draft_tok).
                    if (u <= p.prob(draft_tok)) {
                        verified_tok = draft_tok;
                        match = true;
                    } else {
                        verified_tok = sample_dirac_residual_sparse(p, draft_tok, rng);
                        match = false;
                    }
                } else {
                    verified_tok = greedy_argmax(target_logits[static_cast<size_t>(j)]);
                    match = (verified_tok == draft_tok);
                }
                sampled_last = Clock::now();
                tokens.push_back(verified_tok);
                pld_history.push_back(verified_tok);
                if (match) {
                    ++accepted;
                    ++pld_accepted;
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
                    break;
                }
            }
            if (stopped) {
                break;
            }
            if (rejected) {
                const llama_pos keep_pos = pos_before + accepted + 1;
                if (!local.truncate(keep_pos)) {
                    if (coarse_positions > 0) {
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
                    const auto p = softmax_top_p_sparse(target_logits[static_cast<size_t>(k)],
                                                        sampling.temperature, sampling.top_p, sampling.min_p);
                    next_token = sample_categorical_sparse(p, rng);
                } else {
                    next_token = greedy_argmax(target_logits[static_cast<size_t>(k)]);
                }
                sampled_last = Clock::now();
                tokens.push_back(next_token);
                pld_history.push_back(next_token);
                if (boundary.ends(vocab, next_token, in_text) || (observe && !observe(tokens))) {
                    stopped = true;
                    break;
                }
                token = next_token;
            }
        }
    } else {
        const int vocabulary = llama_vocab_n_tokens(vocab);
        const bool stochastic = sampling.temperature > 0.0f;
        std::mt19937_64 rng(sampling.seed);
        bool has_rolled_over = false;
        const auto sample_next = [&]() -> llama_token {
            if (response.active()) {
                return response.sample(local, sampler, vocabulary);
            }
            if (stochastic) {
                const auto p = softmax_top_p_sparse(local.logits(vocabulary), sampling.temperature,
                                                    sampling.top_p, sampling.min_p);
                return sample_categorical_sparse(p, rng);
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
        while (!stopped && static_cast<int>(tokens.size()) < budget) {
            current.push_back(token);
            const bool first_transition = coarse_positions == 0;
            const int threshold = chunk + (first_transition ? 0 : rolling_tail);
            if (static_cast<int>(current.size()) == threshold) {
                const int consumed = first_transition ? chunk - transition_tail : chunk;
                advance_coarse(consumed);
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

            const auto mtp_latent = hierarchy.predict_mtp_latent(
                pending_hidden, weights.normalized_embedding(token));
            const auto draft_logits = weights.project_mtp_fused(
                mtp_latent.latent, mtp_latent.hidden_rms, k, vocabulary, threads,
                hierarchy.mtp_up_weights(), hierarchy.mtp_rank, hierarchy.mtp_steps);
            std::vector<llama_token> verify_tokens;
            verify_tokens.reserve(static_cast<size_t>(k) + 1);
            verify_tokens.push_back(token);
            std::vector<SparseProbs> draft_probs;
            if (stochastic) {
                draft_probs.reserve(k);
            }
            for (int j = 0; j < k; ++j) {
                if (stochastic) {
                    auto q = softmax_top_p_sparse(draft_logits[static_cast<size_t>(j)],
                                                  sampling.temperature, sampling.top_p, sampling.min_p);
                    verify_tokens.push_back(sample_categorical_sparse(q, rng));
                    draft_probs.push_back(std::move(q));
                } else {
                    verify_tokens.push_back(greedy_argmax(draft_logits[static_cast<size_t>(j)]));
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
                const llama_token draft_tok = verify_tokens[static_cast<size_t>(j) + 1];
                llama_token verified_tok = LLAMA_TOKEN_NULL;
                bool match = false;
                if (stochastic) {
                    const auto p = softmax_top_p_sparse(target_logits[static_cast<size_t>(j)],
                                                        sampling.temperature, sampling.top_p, sampling.min_p);
                    const auto & q = draft_probs[static_cast<size_t>(j)];
                    const double q_tok = q.prob(draft_tok);
                    const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
                    if (q_tok > 0.0 && u * q_tok <= p.prob(draft_tok)) {
                        verified_tok = draft_tok;
                        match = true;
                    } else {
                        verified_tok = sample_residual_sparse(p, q, rng);
                        match = false;
                    }
                } else {
                    verified_tok = greedy_argmax(target_logits[static_cast<size_t>(j)]);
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
                    if (coarse_positions > 0) {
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
                    const auto p = softmax_top_p_sparse(target_logits[static_cast<size_t>(k)],
                                                        sampling.temperature, sampling.top_p, sampling.min_p);
                    next_token = sample_categorical_sparse(p, rng);
                } else {
                    next_token = greedy_argmax(target_logits[static_cast<size_t>(k)]);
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
            {"global_positions", coarse_positions}, {"max_local_positions", local_peak},
            {"copied_archive_tokens", copied}, {"tool_context_tokens", tools.size()},
            {"active_turn_tokens", turn.prefix.size()}, {"kv_type", compact_kv ? "q8_0" : "f16"}};
    if (use_mtp) {
        result["mtp_drafted"] = mtp_drafted;
        result["mtp_accepted"] = mtp_accepted;
        result["mtp_verify_batches"] = mtp_verify_batches;
    }
    if (use_pld) {
        result["pld_drafted"] = pld_drafted;
        result["pld_accepted"] = pld_accepted;
        result["pld_verify_batches"] = pld_verify_batches;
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
