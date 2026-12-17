#pragma once

// Quest-style per-chunk coordinate-wise min/max embedding envelope
// (Tang et al., ICML 2024, arXiv:2406.10774).
// Computed in a single pass during LearnedHierarchy::summarize() with zero
// extra embedding lookups. Guarantees score_query(q) >= max_{t in chunk} dot(q, e_t).
struct QuestChunkEnvelope {
    int start_token = 0;
    int token_count = 0;
    std::vector<float> min_vec;
    std::vector<float> max_vec;

    void reset(int dim, int start = 0, int count = 0) {
        start_token = start;
        token_count = count;
        min_vec.assign(static_cast<size_t>(dim), std::numeric_limits<float>::infinity());
        max_vec.assign(static_cast<size_t>(dim), -std::numeric_limits<float>::infinity());
    }

    void update(const float * row, int dim) {
        for (int j = 0; j < dim; ++j) {
            const float v = row[j];
            if (v < min_vec[j]) min_vec[j] = v;
            if (v > max_vec[j]) max_vec[j] = v;
        }
    }

    // Exact Quest upper bound: sum_j max(q_j * min_{c,j}, q_j * max_{c,j}).
    float score_query(const float * q, int dim) const {
        if (dim <= 0 || static_cast<int>(min_vec.size()) < dim || static_cast<int>(max_vec.size()) < dim) {
            return -std::numeric_limits<float>::infinity();
        }
        double total = 0.0;
        for (int j = 0; j < dim; ++j) {
            const double qj = static_cast<double>(q[j]);
            const double lo = qj * static_cast<double>(min_vec[j]);
            const double hi = qj * static_cast<double>(max_vec[j]);
            total += (lo > hi) ? lo : hi;
        }
        return static_cast<float>(total);
    }
};

struct QuestChunkScore {
    int chunk_index = -1;
    int start_token = 0;
    int token_count = 0;
    float score = -std::numeric_limits<float>::infinity();
};

class QuestChunkIndex {
public:
    void add(QuestChunkEnvelope envelope) {
        chunks.push_back(std::move(envelope));
    }

    size_t size() const { return chunks.size(); }
    bool empty() const { return chunks.empty(); }
    const QuestChunkEnvelope & at(size_t idx) const { return chunks.at(idx); }

    std::vector<QuestChunkScore> rank(const float * q, int dim, int top_k = 1, int max_token_end = INT32_MAX) const {
        std::vector<QuestChunkScore> scored;
        scored.reserve(chunks.size());
        for (size_t i = 0; i < chunks.size(); ++i) {
            const auto & env = chunks[i];
            if (env.start_token >= max_token_end || env.token_count <= 0) {
                continue;
            }
            scored.push_back({static_cast<int>(i), env.start_token, env.token_count, env.score_query(q, dim)});
        }
        if (scored.empty() || top_k <= 0) {
            return {};
        }
        const size_t k = std::min(scored.size(), static_cast<size_t>(top_k));
        std::partial_sort(scored.begin(), scored.begin() + static_cast<ptrdiff_t>(k), scored.end(),
                          [](const QuestChunkScore & a, const QuestChunkScore & b) {
                              if (a.score != b.score) return a.score > b.score;
                              return a.chunk_index > b.chunk_index;
                          });
        scored.resize(k);
        return scored;
    }

private:
    std::vector<QuestChunkEnvelope> chunks;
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
        learned_converter = any_nz(chunk_down) || any_nz(chunk_up) ||
                            any_nz(converter_down) || any_nz(converter_up) || any_nz(converter_bias);
    }

    std::vector<float> summarize(Weights & weights, const llama_token * tokens, int count,
                                 QuestChunkEnvelope * envelope = nullptr, int start_token = 0) const {
        require(count > 0 && count <= chunk, "invalid learned PHOTON input chunk");
        const int pad = chunk - count;
        const int group_size = chunk / groups;
        std::vector<float> pooled(static_cast<size_t>(groups) * width, 0.0f);
        std::vector<float> flat_rows(static_cast<size_t>(count) * width);
        if (envelope) {
            envelope->reset(width, start_token, count);
        }
        for (int i = 0; i < count; ++i) {
            float * row = flat_rows.data() + static_cast<size_t>(i) * width;
            weights.normalized_embedding_into(tokens[i], row);
            if (envelope) {
                envelope->update(row, width);
            }
            float * group = pooled.data() + static_cast<size_t>((pad + i) / group_size) * width;
            for (int j = 0; j < width; ++j) {
                group[j] += row[j] / group_size;
            }
        }
        const bool has_salience = !salience.empty();
        const int heads = has_salience ? salience_heads : 1;
        const int slice = width / heads;
        std::vector<float> logits(count), mean(width, 0.0f);
        for (int h = 0; h < heads; ++h) {
            const float * sal = has_salience ? salience.data() + static_cast<size_t>(h) * width : nullptr;
            float maximum = -std::numeric_limits<float>::infinity();
            for (int i = 0; i < count; ++i) {
                const float * row = flat_rows.data() + static_cast<size_t>(i) * width;
                const float dot = sal ? std::inner_product(sal, sal + width, row, 0.0f) : 0.0f;
                logits[i] = log_chunk_weights[pad + i] + dot / salience_scale;
                maximum = std::max(maximum, logits[i]);
            }
            float sum = 0.0f;
            for (int i = 0; i < count; ++i) {
                const float weight = std::exp(logits[i] - maximum);
                sum += weight;
                const float * row = flat_rows.data() + static_cast<size_t>(i) * width;
                for (int j = h * slice; j < (h + 1) * slice; ++j) {
                    mean[j] += row[j] * weight;
                }
            }
            for (int j = h * slice; j < (h + 1) * slice; ++j) {
                mean[j] /= sum;
            }
        }
        auto hidden = multiply(chunk_down, pooled);
        if (nonlinear_mlp) {
            for (float & v : hidden) {
                v = silu(v);
            }
        }
        const auto delta = multiply(chunk_up, hidden);
        for (int i = 0; i < width; ++i) {
            mean[i] += delta[i];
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

    std::vector<float> predict_mtp(const std::vector<float> & hidden,
                                   const std::vector<float> & token_emb,
                                   int steps) const {
        require(steps > 0 && steps <= mtp_steps, "invalid MTP draft step count");
        require(static_cast<int>(hidden.size()) == width &&
                    static_cast<int>(token_emb.size()) == width,
                "invalid MTP input state width");
        const float hidden_rms = std::max(rms(hidden), 1.0e-6f);
        const float emb_rms = std::max(rms(token_emb), 1.0e-6f);
        std::vector<float> input(static_cast<size_t>(2) * width);
        for (int i = 0; i < width; ++i) {
            input[i] = hidden[i] / hidden_rms;
            input[width + i] = token_emb[i] / emb_rms;
        }
        auto latent = multiply(mtp_down, input);
        for (float & value : latent) {
            value = silu(value);
        }
        std::vector<float> states(static_cast<size_t>(steps) * width);
        for (int row = 0; row < steps * width; ++row) {
            states[row] = hidden_rms * std::inner_product(
                latent.begin(), latent.end(),
                mtp_up.begin() + static_cast<size_t>(row) * mtp_rank, 0.0f);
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
        std::vector<float> output(matrix.size() / input.size());
        for (size_t i = 0; i < output.size(); ++i) {
            output[i] = std::inner_product(input.begin(), input.end(), matrix.begin() + i * input.size(), 0.0f);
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

struct BlockVerifyResult {
    int accepted = 0;
    llama_token next_token = LLAMA_TOKEN_NULL;
};

// Block Verification (Sun et al., ICLR 2025, arXiv:2403.10444):
// Provably lossless joint-block verification evaluating prefix probability
// ratios backward from k down to 0, maximizing expected accepted block length
// with zero extra target forward passes.
static BlockVerifyResult block_verify_stochastic(
        const std::vector<llama_token> & draft_tokens,
        const std::vector<std::vector<double>> & draft_probs,
        const std::vector<std::vector<double>> & target_probs,
        std::mt19937_64 & rng) {
    const int k = static_cast<int>(draft_tokens.size());
    require(k > 0 && static_cast<int>(draft_probs.size()) == k &&
                static_cast<int>(target_probs.size()) == k + 1,
            "invalid block verification input dimensions");
    // Prefix acceptance ratios: r_0 = 1, r_{j+1} = min(1, r_j * p_j(x_j) / q_j(x_j)).
    std::vector<double> r(static_cast<size_t>(k) + 1, 1.0);
    for (int j = 0; j < k; ++j) {
        const llama_token tok = draft_tokens[j];
        const double q_tok = (tok >= 0 && static_cast<size_t>(tok) < draft_probs[j].size())
            ? draft_probs[j][tok] : 0.0;
        const double p_tok = (tok >= 0 && static_cast<size_t>(tok) < target_probs[j].size())
            ? target_probs[j][tok] : 0.0;
        if (q_tok > 0.0 && r[j] > 0.0) {
            const double ratio = r[j] * (p_tok / q_tok);
            r[j + 1] = ratio < 1.0 ? ratio : 1.0;
        } else {
            r[j + 1] = 0.0;
        }
    }

    // 1. Test full block acceptance (tau = k) with probability r_k.
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    if (r[k] >= 1.0 || (r[k] > 0.0 && uniform(rng) < r[k])) {
        return {k, sample_categorical(target_probs[k], rng)};
    }

    // 2. Backward pass from i = k - 1 down to 0.
    // At step i, conditional on tau < i + 1, accept tau = i with probability S_i / R_i
    // where S_i = sum_v max(0, r_i * p_i(v) - q_i(v)), R_i = sum_v max(0, q_i(v) - r_i * p_i(v)).
    // Since R_i - S_i = 1 - r_i >= 0, 0 <= S_i <= R_i always, and at i = 0 (r_0 = 1), S_0 == R_0.
    for (int i = k - 1; i >= 0; --i) {
        const auto & p = target_probs[i];
        const auto & q = draft_probs[i];
        const double ri = r[i];
        const size_t vocab_size = p.size();
        double S = 0.0;
        double R = 0.0;
        for (size_t v = 0; v < vocab_size; ++v) {
            const double diff = ri * p[v] - q[v];
            if (diff > 0.0) {
                S += diff;
            } else if (diff < 0.0) {
                R -= diff;
            }
        }
        const bool accept_here = (i == 0) || (S > 0.0 && R > 0.0 && uniform(rng) * R < S);
        if (accept_here) {
            if (!(S > 0.0)) {
                return {i, sample_categorical(p, rng)};
            }
            std::vector<double> residual(vocab_size, 0.0);
            const double inv_s = 1.0 / S;
            for (size_t v = 0; v < vocab_size; ++v) {
                const double diff = ri * p[v] - q[v];
                if (diff > 0.0) {
                    residual[v] = diff * inv_s;
                }
            }
            return {i, sample_categorical(residual, rng)};
        }
    }
    return {0, sample_categorical(target_probs[0], rng)};
}

// Linear-chain SuffixDecoding drafter (Oliaro et al., NeurIPS 2025 Spotlight, arXiv:2411.04975).
// Per-request bigram-indexed suffix matcher over prompt + generated tokens:
// O(1) bounded CPU lookup (<1 us), zero training, usable standalone or before predict_mtp.
class SuffixMatcher {
public:
    explicit SuffixMatcher(size_t max_bucket_entries = 16) : bucket_cap(max_bucket_entries) {}

    void reserve(size_t n) {
        history.reserve(n);
    }

    void append(const llama_token * data, size_t count) {
        history.reserve(history.size() + count);
        for (size_t i = 0; i < count; ++i) {
            push(data[i]);
        }
    }

    void push(llama_token token) {
        const int pos = static_cast<int>(history.size());
        history.push_back(token);
        if (pos >= 1) {
            const uint64_t key = pack_bigram(history[pos - 1], token);
            auto & bucket = index[key];
            if (bucket.size() >= bucket_cap) {
                bucket.erase(bucket.begin());
            }
            bucket.push_back(pos);
        }
    }

    // Draft up to max_draft continuation tokens from the longest (tie-break: most recent)
    // suffix match of length >= min_match in history[0..n-2].
    std::vector<llama_token> draft(int max_draft, int min_match = 3, int max_match = 32) const {
        const int n = static_cast<int>(history.size());
        if (max_draft <= 0 || min_match < 2 || n <= min_match) {
            return {};
        }
        const uint64_t key = pack_bigram(history[n - 2], history[n - 1]);
        const auto it = index.find(key);
        if (it == index.end()) {
            return {};
        }
        const auto & bucket = it->second;
        int best_len = 0;
        int best_pos = -1;
        // Iterate newest-to-oldest so ties favor the most recent occurrence.
        for (int b = static_cast<int>(bucket.size()) - 1; b >= 0; --b) {
            const int pos = bucket[b];
            if (pos >= n - 1) {
                continue;
            }
            const int limit = std::min({max_match, pos + 1, n});
            int len = 2;
            while (len < limit && history[pos - len] == history[n - 1 - len]) {
                ++len;
            }
            if (len > best_len) {
                best_len = len;
                best_pos = pos;
                if (best_len == max_match) {
                    break;
                }
            }
        }
        if (best_pos < 0 || best_len < min_match) {
            return {};
        }
        const int avail = n - 1 - best_pos;
        const int count = std::min(max_draft, avail);
        if (count <= 0) {
            return {};
        }
        return std::vector<llama_token>(history.begin() + best_pos + 1,
                                        history.begin() + best_pos + 1 + count);
    }

    size_t size() const { return history.size(); }

private:
    static uint64_t pack_bigram(llama_token a, llama_token b) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(b));
    }

    size_t bucket_cap;
    std::vector<llama_token> history;
    std::unordered_map<uint64_t, std::vector<int>> index;
};

static json hiergen(const LearnedHierarchy & hierarchy, Weights & weights, llama_model * model,
                    const std::vector<llama_token> & prompt, int budget, int threads,
                    llama_sampler * sampler, const TextBoundary & boundary,
                    const TokenObserver & observe, ResponseStarts starts,
                    const std::vector<llama_token> * teacher = nullptr,
                    SamplingParams sampling = {}, RenderedUserSpan rendered = {},
                    bool header_first = false, int inkling_header_begin = -1,
                    bool allow_experimental_teacher_prefix = true, bool compact_kv = false,
                    bool fast_prefill = false, ggml_type kv_type_k = GGML_TYPE_COUNT,
                    ggml_type kv_type_v = GGML_TYPE_COUNT, bool block_verify = true,
                    bool suffix_draft = false, int suffix_max_draft = 4,
                    bool quest_recall = false) {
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
    const ggml_type resolved_kv_k = (kv_type_k != GGML_TYPE_COUNT)
        ? kv_type_k : (compact_kv ? GGML_TYPE_Q8_0 : GGML_TYPE_F16);
    const ggml_type resolved_kv_v = (kv_type_v != GGML_TYPE_COUNT)
        ? kv_type_v : (compact_kv ? GGML_TYPE_Q8_0 : GGML_TYPE_F16);
    // Both sessions request only the last output row, including during batched prefill.
    Session coarse(model, std::max(1, complete + (tail + budget + transition_tail) / chunk),
                   threads, true, 1, 0, compact_kv, nullptr, nullptr, resolved_kv_k, resolved_kv_v);
    const int legacy_bound = chunk + hierarchy.prefix + hierarchy.retrieval_tokens
                             + hierarchy.tool_context_tokens + hierarchy.active_turn_tokens;
    const int instruction_budget = rolling_tail ? std::max(rolling_tail, chunk / 2) : 0;
    const int bound = std::max(legacy_bound, chunk + rolling_tail + hierarchy.prefix +
                                          instruction_budget + 16 + 4 * hierarchy.retrieval_tokens);
    const bool use_mtp = hierarchy.has_mtp() && !teacher && (sampler == nullptr || sampling.temperature > 0.0f);
    const bool use_suffix = suffix_draft && suffix_max_draft > 0 && !teacher &&
                            (sampler == nullptr || sampling.temperature > 0.0f);
    const bool use_spec = use_mtp || use_suffix;
    const int max_spec_steps = std::max(use_mtp ? hierarchy.mtp_steps : 0, use_suffix ? suffix_max_draft : 0);
    Session local(model, bound, threads, use_mtp,
                  use_spec ? static_cast<uint32_t>(max_spec_steps + 1) : 1,
                  use_spec ? max_spec_steps : 0, compact_kv, nullptr, nullptr, resolved_kv_k, resolved_kv_v);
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
    int archived = archive;
    int copied = 0;
    size_t teacher_latent_rows_peak = 0;
    int header_first_rebuilds = 0;
    std::vector<llama_token> header_first_ids;
    int cached_tools_len = 0;
    QuestChunkIndex quest_index;
    std::vector<float> quest_query;
    int quest_top_chunk = -1;
    if (quest_recall && hierarchy.retrieval_tokens > 0) {
        const auto qrange = recall.query_range();
        const int qbegin = std::clamp(qrange.first, 0, length);
        const int qend = std::clamp(qrange.second, qbegin, length);
        if (qend > qbegin) {
            quest_query.assign(static_cast<size_t>(weights.width), 0.0f);
            std::vector<float> row(static_cast<size_t>(weights.width));
            int qcount = 0;
            for (int qi = qbegin; qi < qend; ++qi) {
                if (llama_vocab_is_control(vocab, prompt[qi])) continue;
                weights.normalized_embedding_into(prompt[qi], row.data());
                for (int d = 0; d < weights.width; ++d) {
                    quest_query[d] += row[d];
                }
                ++qcount;
            }
            if (qcount > 0) {
                const float inv_q = 1.0f / static_cast<float>(qcount);
                for (float & v : quest_query) v *= inv_q;
            } else {
                quest_query.clear();
            }
        }
    }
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
            const auto prefix_latents = hierarchy.condition(coarse.hidden());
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
        auto recovered = recall.retrieve_records(search_end);
        if (recovered.empty() && quest_recall && !quest_query.empty() && !quest_index.empty() &&
            hierarchy.retrieval_tokens > 0 && tools.empty()) {
            const auto ranked = quest_index.rank(quest_query.data(), weights.width, 1, search_end);
            if (!ranked.empty()) {
                const auto & top = ranked.front();
                quest_top_chunk = top.chunk_index;
                const int span_start = std::clamp(top.start_token, 0, search_end);
                const int span_end = std::min(search_end, span_start + std::min(top.token_count, hierarchy.retrieval_tokens));
                for (int ti = span_start; ti < span_end; ++ti) {
                    if (!llama_vocab_is_control(vocab, prompt[ti])) {
                        recovered.push_back(prompt[ti]);
                    }
                }
            }
        }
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

    std::vector<std::vector<float>> latents;
    constexpr int prefill_batch = 128;
    for (int offset = 0, i = 0; offset < archive; ++i) {
        const int count = (i == 0 && partial) ? partial : chunk;
        if (quest_recall) {
            QuestChunkEnvelope env;
            latents.push_back(hierarchy.summarize(weights, prompt.data() + offset, count, &env, offset));
            quest_index.add(std::move(env));
        } else {
            latents.push_back(hierarchy.summarize(weights, prompt.data() + offset, count));
        }
        offset += count;
        if (i + 1 == complete || latents.size() == prefill_batch) {
            coarse.prefill_latents(latents, i + 1 == complete);
            latents.clear();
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
    int suffix_drafted = 0;
    int suffix_accepted = 0;
    int suffix_verify_batches = 0;
    auto sampled_first = started, sampled_last = started;
    if (!use_spec) {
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
                coarse.step(hierarchy.summarize(weights, current.data(), consumed));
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

        SuffixMatcher suffix_matcher;
        if (use_suffix) {
            suffix_matcher.reserve(prompt.size() + static_cast<size_t>(budget));
            suffix_matcher.append(prompt.data(), prompt.size());
        }

        llama_token token = sample_next();
        std::vector<float> pending_hidden = use_mtp ? local.hidden() : std::vector<float>{};
        sampled_first = sampled_last = Clock::now();
        tokens.push_back(token);
        if (use_suffix) {
            suffix_matcher.push(token);
        }
        if (boundary.ends(vocab, token, in_text) || (observe && !observe(tokens))) {
            stopped = true;
        }
        while (!stopped && static_cast<int>(tokens.size()) < budget) {
            current.push_back(token);
            const bool first_transition = coarse.position == 0;
            const int threshold = chunk + (first_transition ? 0 : rolling_tail);
            if (static_cast<int>(current.size()) == threshold) {
                const int consumed = first_transition ? chunk - transition_tail : chunk;
                coarse.step(hierarchy.summarize(weights, current.data(), consumed));
                current.erase(current.begin(), current.begin() + consumed);
                archived = std::min(length, archived + consumed);
                has_rolled_over = true;
                apply_parent(true);
                if (!current.empty()) {
                    local.append(current.data(), static_cast<int>(current.size()));
                }
                local_peak = std::max(local_peak, static_cast<int>(local.position));
                token = sample_next();
                if (use_mtp) pending_hidden = local.hidden();
                sampled_last = Clock::now();
                tokens.push_back(token);
                if (use_suffix) suffix_matcher.push(token);
                if (boundary.ends(vocab, token, in_text) || (observe && !observe(tokens))) {
                    stopped = true;
                }
                continue;
            }
            const int remaining_budget = budget - static_cast<int>(tokens.size());
            const int room_before_rollover = threshold - 1 - static_cast<int>(current.size());
            const int room_in_bound = bound - static_cast<int>(local.position) - 1;
            const int max_room = response.active()
                ? 0
                : std::min({remaining_budget - 1, room_before_rollover, room_in_bound});

            // Hybrid SuffixDecoding -> MTP fallback: try microsecond suffix lookup first.
            std::vector<llama_token> suffix_proposal;
            if (use_suffix && max_room > 0) {
                suffix_proposal = suffix_matcher.draft(std::min(suffix_max_draft, max_room));
            }
            const bool drafted_by_suffix = !suffix_proposal.empty();
            const int k = drafted_by_suffix
                ? static_cast<int>(suffix_proposal.size())
                : (use_mtp ? std::min(hierarchy.mtp_steps, max_room) : 0);

            if (k <= 0) {
                local.step(token);
                local_peak = std::max(local_peak, static_cast<int>(local.position));
                token = sample_next();
                if (use_mtp) pending_hidden = local.hidden();
                sampled_last = Clock::now();
                tokens.push_back(token);
                if (use_suffix) suffix_matcher.push(token);
                if (boundary.ends(vocab, token, in_text) || (observe && !observe(tokens))) {
                    stopped = true;
                }
                continue;
            }

            std::vector<llama_token> verify_tokens;
            verify_tokens.reserve(static_cast<size_t>(k) + 1);
            verify_tokens.push_back(token);
            std::vector<std::vector<double>> draft_probs;
            if (stochastic) {
                draft_probs.reserve(k);
            }
            if (drafted_by_suffix) {
                for (int j = 0; j < k; ++j) {
                    const llama_token tok = suffix_proposal[j];
                    verify_tokens.push_back(tok);
                    if (stochastic) {
                        std::vector<double> one_hot(static_cast<size_t>(vocabulary), 0.0);
                        if (tok >= 0 && tok < vocabulary) {
                            one_hot[tok] = 1.0;
                        }
                        draft_probs.push_back(std::move(one_hot));
                    }
                }
            } else {
                const auto draft_hiddens = hierarchy.predict_mtp(
                    pending_hidden, weights.normalized_embedding(token), k);
                const auto draft_logits = weights.project_logits(draft_hiddens, k, vocabulary, threads);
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
            if (drafted_by_suffix) {
                ++suffix_verify_batches;
                suffix_drafted += k;
            } else {
                ++mtp_verify_batches;
                mtp_drafted += k;
            }

            int accepted = 0;
            bool rejected = false;
            llama_token next_token = LLAMA_TOKEN_NULL;
            int next_hidden_index = k;
            bool bonus_already_sampled = false;

            if (stochastic && block_verify) {
                std::vector<llama_token> draft_only(verify_tokens.begin() + 1, verify_tokens.end());
                std::vector<std::vector<double>> target_probs;
                target_probs.reserve(static_cast<size_t>(k) + 1);
                for (int j = 0; j <= k; ++j) {
                    target_probs.push_back(softmax_top_p(target_logits[j], sampling.temperature, sampling.top_p));
                }
                const auto bv = block_verify_stochastic(draft_only, draft_probs, target_probs, rng);
                for (int j = 0; j < bv.accepted; ++j) {
                    const llama_token accepted_tok = draft_only[j];
                    sampled_last = Clock::now();
                    tokens.push_back(accepted_tok);
                    if (use_suffix) suffix_matcher.push(accepted_tok);
                    ++accepted;
                    if (drafted_by_suffix) ++suffix_accepted;
                    else ++mtp_accepted;
                    if (boundary.ends(vocab, accepted_tok, in_text) || (observe && !observe(tokens))) {
                        stopped = true;
                        break;
                    }
                    current.push_back(accepted_tok);
                }
                if (!stopped) {
                    if (bv.accepted < k) {
                        rejected = true;
                        next_token = bv.next_token;
                        next_hidden_index = bv.accepted;
                        sampled_last = Clock::now();
                        tokens.push_back(next_token);
                        if (use_suffix) suffix_matcher.push(next_token);
                        if (boundary.ends(vocab, next_token, in_text) || (observe && !observe(tokens))) {
                            stopped = true;
                        }
                    } else {
                        next_token = bv.next_token;
                        bonus_already_sampled = true;
                    }
                }
            } else {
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
                    if (use_suffix) suffix_matcher.push(verified_tok);
                    if (match) {
                        ++accepted;
                        if (drafted_by_suffix) ++suffix_accepted;
                        else ++mtp_accepted;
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
            }
            if (stopped) {
                break;
            }
            if (rejected) {
                if (use_mtp) pending_hidden = local.hidden(next_hidden_index);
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
                if (!bonus_already_sampled) {
                    if (stochastic) {
                        const auto p = softmax_top_p(target_logits[k], sampling.temperature, sampling.top_p);
                        next_token = sample_categorical(p, rng);
                    } else {
                        next_token = greedy_argmax(target_logits[k]);
                    }
                }
                sampled_last = Clock::now();
                tokens.push_back(next_token);
                if (use_suffix) suffix_matcher.push(next_token);
                if (boundary.ends(vocab, next_token, in_text) || (observe && !observe(tokens))) {
                    stopped = true;
                    break;
                }
                if (use_mtp) pending_hidden = local.hidden(k);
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
            {"active_turn_tokens", turn.prefix.size()},
            {"kv_type", resolved_kv_k == resolved_kv_v
                ? std::string(kv_type_name(resolved_kv_k))
                : (std::string(kv_type_name(resolved_kv_k)) + "/" + kv_type_name(resolved_kv_v))},
            {"kv_type_k", kv_type_name(resolved_kv_k)},
            {"kv_type_v", kv_type_name(resolved_kv_v)}};
    if (use_mtp) {
        result["mtp_drafted"] = mtp_drafted;
        result["mtp_accepted"] = mtp_accepted;
        result["mtp_verify_batches"] = mtp_verify_batches;
        result["block_verify"] = block_verify;
    }
    if (use_suffix) {
        result["suffix_drafted"] = suffix_drafted;
        result["suffix_accepted"] = suffix_accepted;
        result["suffix_verify_batches"] = suffix_verify_batches;
    }
    if (quest_recall) {
        result["quest_chunks_indexed"] = quest_index.size();
        result["quest_top_chunk"] = quest_top_chunk;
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
