#pragma once

#ifdef PHOTON_HIERGEN_STANDALONE_R12
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using llama_token = int32_t;
using llama_pos = int32_t;
using llama_seq_id = int32_t;
static constexpr llama_token LLAMA_TOKEN_NULL = -1;

static inline void require(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

static inline unsigned lowest_bit(uint32_t value) {
#ifdef _MSC_VER
    unsigned long index;
    _BitScanForward(&index, value);
    return static_cast<unsigned>(index);
#else
    return static_cast<unsigned>(__builtin_ctz(value));
#endif
}
#endif // PHOTON_HIERGEN_STANDALONE_R12

#ifndef PHOTON_HIERGEN_STANDALONE_R12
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

    std::vector<float> summarize(Weights & weights, const llama_token * tokens, int count) const {
        require(count > 0 && count <= chunk, "invalid learned PHOTON input chunk");
        const int pad = chunk - count;
        const int group_size = chunk / groups;
        std::vector<float> pooled(static_cast<size_t>(groups) * width, 0.0f);
        std::vector<float> flat_rows(static_cast<size_t>(count) * width);
        for (int i = 0; i < count; ++i) {
            float * row = flat_rows.data() + static_cast<size_t>(i) * width;
            weights.normalized_embedding_into(tokens[i], row);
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

#endif // !PHOTON_HIERGEN_STANDALONE_R12

[[maybe_unused]] static std::vector<double> softmax_top_p(const std::vector<float> & logits, float temperature, float top_p) {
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

[[maybe_unused]] static llama_token sample_categorical(const std::vector<double> & probs, std::mt19937_64 & rng) {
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

[[maybe_unused]] static llama_token sample_residual(const std::vector<double> & target,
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


// ============================================================================
// Round 12 PR 2: Fused Single-Pass Sparse Sampling, Unified Hybrid OPT-Tree
// with Exact Stochastic Coupling, Zero-Alloc FlatTreeBatch, & Adaptive
// Speculation Controller.
// ============================================================================

struct SparseEntry {
    int32_t tok = -1;
    float prob = 0.0f;
};

// Compact sorted sparse probability distribution ({tok, prob} descending by prob).
// Reuses internal vector capacity across calls for zero per-call heap allocations.
struct SparseDist {
    std::vector<SparseEntry> entries;

    void clear() {
        entries.clear();
    }

    void reserve(size_t n) {
        entries.reserve(n);
    }

    bool empty() const {
        return entries.empty();
    }

    size_t size() const {
        return entries.size();
    }

    float prob_of(int32_t tok) const {
        for (const auto & e : entries) {
            if (e.tok == tok) {
                return e.prob;
            }
        }
        return 0.0f;
    }
};

struct SparseSamplerParams {
    float temperature = 1.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    int32_t top_k = 0;
    float rep_penalty = 1.0f;
};

// Reusable workspace for fused single-pass sparse sampling (RepPen + Min-P +
// Top-K + Top-P / FlashGumbel) and O(|S_p| + |S_q|) exact sparse residual
// identity R_i = S_i + (1 - r_i). Zero per-call heap allocations after reserve().
class SparseSamplerWorkspace {
public:
    struct Cand {
        int32_t tok;
        float logit;
    };

    void reserve(int32_t vocab_size) {
        require(vocab_size > 0, "invalid vocabulary size for SparseSamplerWorkspace");
        if (vocab_size > vocab_cap_) {
            vocab_cap_ = vocab_size;
            const size_t words = (static_cast<size_t>(vocab_size) + 63u) >> 6;
            rep_bits_.assign(words, 0ULL);
            q_scratch_.assign(static_cast<size_t>(vocab_size), 0.0f);
        }
        if (rep_dirty_.capacity() < 512) rep_dirty_.reserve(512);
        if (candidates_.capacity() < 2048) candidates_.reserve(2048);
        if (weights_.capacity() < 2048) weights_.reserve(2048);
        if (residual_scratch_.capacity() < 2048) residual_scratch_.reserve(2048);
        if (deflate_scratch_.capacity() < 2048) deflate_scratch_.reserve(2048);
    }

    // Fused RepPen + Min-P + Top-K + Top-P into a sorted SparseDist with 0 heap allocs.
    void build_sparse_dist(const float * logits,
                           int32_t vocab_size,
                           const SparseSamplerParams & params,
                           SparseDist & out,
                           const int32_t * recent_tokens = nullptr,
                           int32_t recent_len = 0) {
        require(logits != nullptr && vocab_size > 0, "invalid logits pointer or vocab size");
        require(params.temperature > 0.0f && params.top_p > 0.0f && params.top_p <= 1.0f,
                "invalid sparse sampler temperature/top_p");
        require(params.min_p >= 0.0f && params.min_p <= 1.0f && params.top_k >= 0 && params.rep_penalty > 0.0f,
                "invalid sparse sampler min_p/top_k/rep_penalty");
        if (vocab_size > vocab_cap_) {
            reserve(vocab_size);
        }

        const bool use_rep = (params.rep_penalty != 1.0f) && (recent_tokens != nullptr) && (recent_len > 0);
        const float rep = params.rep_penalty;
        const float inv_rep = 1.0f / rep;
        if (use_rep) {
            mark_recent(recent_tokens, recent_len, vocab_size);
        }

        // Pass 1: Find max logit m (applying O(R) repetition-penalty bitmap only on non-zero 64-tok blocks).
        float m = -std::numeric_limits<float>::infinity();
        int32_t argmax_tok = 0;
        if (!use_rep) {
            for (int32_t i = 0; i < vocab_size; ++i) {
                const float z = logits[i];
                if (z > m) {
                    m = z;
                    argmax_tok = i;
                }
            }
        } else {
            const int32_t n_blocks = (vocab_size + 63) >> 6;
            for (int32_t b = 0; b < n_blocks; ++b) {
                const int32_t base = b << 6;
                const int32_t end = std::min(base + 64, vocab_size);
                const uint64_t mask = rep_bits_[static_cast<size_t>(b)];
                if (mask == 0ULL) {
                    for (int32_t i = base; i < end; ++i) {
                        const float z = logits[i];
                        if (z > m) {
                            m = z;
                            argmax_tok = i;
                        }
                    }
                } else {
                    for (int32_t i = base; i < end; ++i) {
                        float z = logits[i];
                        if ((mask >> (i - base)) & 1ULL) {
                            z = (z > 0.0f) ? (z * inv_rep) : (z * rep);
                        }
                        if (z > m) {
                            m = z;
                            argmax_tok = i;
                        }
                    }
                }
            }
        }
        require(std::isfinite(m), "model returned a non-finite logit");

        // Logit-space floor: z_floor = m + max(-18 * T, T * ln(p_min))
        const float T = params.temperature;
        const float floor_offset = (params.min_p > 0.0f)
            ? std::max(-18.0f * T, T * std::log(params.min_p))
            : (-18.0f * T);
        const float z_floor = m + floor_offset;

        // Pass 2: Fused threshold filter collecting surviving M << V candidates.
        candidates_.clear();
        if (!use_rep) {
            for (int32_t i = 0; i < vocab_size; ++i) {
                const float z = logits[i];
                if (z >= z_floor && std::isfinite(z)) {
                    candidates_.push_back({i, z});
                }
            }
        } else {
            const int32_t n_blocks = (vocab_size + 63) >> 6;
            for (int32_t b = 0; b < n_blocks; ++b) {
                const int32_t base = b << 6;
                const int32_t end = std::min(base + 64, vocab_size);
                const uint64_t mask = rep_bits_[static_cast<size_t>(b)];
                if (mask == 0ULL) {
                    for (int32_t i = base; i < end; ++i) {
                        const float z = logits[i];
                        if (z >= z_floor && std::isfinite(z)) {
                            candidates_.push_back({i, z});
                        }
                    }
                } else {
                    for (int32_t i = base; i < end; ++i) {
                        float z = logits[i];
                        if ((mask >> (i - base)) & 1ULL) {
                            z = (z > 0.0f) ? (z * inv_rep) : (z * rep);
                        }
                        if (z >= z_floor && std::isfinite(z)) {
                            candidates_.push_back({i, z});
                        }
                    }
                }
            }
            clear_recent();
        }

        if (candidates_.empty()) {
            candidates_.push_back({argmax_tok, m});
        }

        const auto cand_greater = [](const Cand & a, const Cand & b) {
            return (a.logit != b.logit) ? (a.logit > b.logit) : (a.tok < b.tok);
        };

        // Top-K via O(M) nth_element before sorting.
        if (params.top_k > 0 && static_cast<int32_t>(candidates_.size()) > params.top_k) {
            std::nth_element(candidates_.begin(), candidates_.begin() + params.top_k,
                             candidates_.end(), cand_greater);
            candidates_.resize(static_cast<size_t>(params.top_k));
        }

        std::sort(candidates_.begin(), candidates_.end(), cand_greater);

        // Compute exp() ONLY on the surviving M << V candidates.
        const size_t M = candidates_.size();
        const double inv_temp = 1.0 / static_cast<double>(T);
        const double peak_d = static_cast<double>(candidates_[0].logit);
        weights_.resize(M);
        double sum = 0.0;
        for (size_t i = 0; i < M; ++i) {
            const double w = std::exp((static_cast<double>(candidates_[i].logit) - peak_d) * inv_temp);
            weights_[i] = w;
            sum += w;
        }
        require(std::isfinite(sum) && sum > 0.0, "invalid sparse softmax normalizer");

        size_t cutoff = M;
        double kept_sum = sum;
        if (params.top_p < 1.0f) {
            const double target_mass = static_cast<double>(params.top_p) * sum;
            double acc = 0.0;
            cutoff = 0;
            for (; cutoff < M; ++cutoff) {
                acc += weights_[cutoff];
                if (acc >= target_mass) {
                    ++cutoff;
                    break;
                }
            }
            if (cutoff == 0) {
                cutoff = 1;
                acc = weights_[0];
            }
            kept_sum = acc;
        }

        const double inv_kept = 1.0 / kept_sum;
        out.entries.resize(cutoff);
        for (size_t i = 0; i < cutoff; ++i) {
            out.entries[i] = {candidates_[i].tok, static_cast<float>(weights_[i] * inv_kept)};
        }
    }

    // FlashGumbel: single-pass Gumbel-max sampling directly over filtered candidates.
    int32_t sample_flash_gumbel(const float * logits,
                                int32_t vocab_size,
                                const SparseSamplerParams & params,
                                std::mt19937_64 & rng,
                                const int32_t * recent_tokens = nullptr,
                                int32_t recent_len = 0) {
        SparseDist tmp;
        build_sparse_dist(logits, vocab_size, params, tmp, recent_tokens, recent_len);
        std::uniform_real_distribution<double> uni(1.0e-15, 1.0 - 1.0e-15);
        int32_t best_tok = tmp.entries[0].tok;
        double best_score = -std::numeric_limits<double>::infinity();
        for (const auto & e : tmp.entries) {
            if (e.prob <= 0.0f) continue;
            const double gumbel = -std::log(-std::log(uni(rng)));
            const double score = std::log(static_cast<double>(e.prob)) + gumbel;
            if (score > best_score) {
                best_score = score;
                best_tok = e.tok;
            }
        }
        return best_tok;
    }

    static int32_t sample_categorical(const SparseDist & dist, std::mt19937_64 & rng) {
        require(!dist.empty(), "cannot sample from empty SparseDist");
        const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
        double cumulative = 0.0;
        int32_t fallback = dist.entries[0].tok;
        for (const auto & e : dist.entries) {
            if (e.prob > 0.0f) {
                fallback = e.tok;
                cumulative += static_cast<double>(e.prob);
                if (u < cumulative) {
                    return e.tok;
                }
            }
        }
        return fallback;
    }

    // Exact sparse residual identity: R_i = S_i + (1 - r_i), where:
    //   r_i = sum_{x in S_p cap S_q} p(x)
    //   S_i = sum_{x in S_p cap S_q} max(0, p(x) - q(x))
    //   1 - r_i = sum_{x in S_p \ S_q} p(x)
    // Runs in O(|S_p| + |S_q|) with zero full-V scans and zero heap allocations.
    double residual_mass(const SparseDist & target, const SparseDist & draft) {
        for (const auto & e : draft.entries) {
            if (e.tok >= 0 && e.tok < vocab_cap_) {
                q_scratch_[static_cast<size_t>(e.tok)] = e.prob;
            }
        }
        double r_i = 0.0;
        double S_i = 0.0;
        double total_p = 0.0;
        for (const auto & e : target.entries) {
            const double p_x = static_cast<double>(e.prob);
            total_p += p_x;
            const float q_x = (e.tok >= 0 && e.tok < vocab_cap_) ? q_scratch_[static_cast<size_t>(e.tok)] : 0.0f;
            if (q_x > 0.0f) {
                r_i += p_x;
                const double diff = p_x - static_cast<double>(q_x);
                if (diff > 0.0) {
                    S_i += diff;
                }
            }
        }
        for (const auto & e : draft.entries) {
            if (e.tok >= 0 && e.tok < vocab_cap_) {
                q_scratch_[static_cast<size_t>(e.tok)] = 0.0f;
            }
        }
        const double R_i = S_i + std::max(0.0, total_p - r_i);
        return std::max(0.0, R_i);
    }

    // Sample from normalized max(0, target - draft) in O(|S_p| + |S_q|) using
    // the exact sparse residual identity R_i = S_i + (1 - r_i).
    int32_t sample_residual(const SparseDist & target, const SparseDist & draft, std::mt19937_64 & rng) {
        require(!target.empty(), "cannot sample residual from empty target SparseDist");
        for (const auto & e : draft.entries) {
            if (e.tok >= 0 && e.tok < vocab_cap_) {
                q_scratch_[static_cast<size_t>(e.tok)] = e.prob;
            }
        }
        residual_scratch_.clear();
        double r_i = 0.0;
        double S_i = 0.0;
        double total_p = 0.0;
        for (const auto & e : target.entries) {
            const double p_x = static_cast<double>(e.prob);
            total_p += p_x;
            const float q_x = (e.tok >= 0 && e.tok < vocab_cap_) ? q_scratch_[static_cast<size_t>(e.tok)] : 0.0f;
            if (q_x > 0.0f) {
                r_i += p_x;
                const double diff = p_x - static_cast<double>(q_x);
                if (diff > 0.0) {
                    S_i += diff;
                    residual_scratch_.push_back({e.tok, static_cast<float>(diff)});
                }
            } else if (p_x > 0.0) {
                residual_scratch_.push_back({e.tok, e.prob});
            }
        }
        for (const auto & e : draft.entries) {
            if (e.tok >= 0 && e.tok < vocab_cap_) {
                q_scratch_[static_cast<size_t>(e.tok)] = 0.0f;
            }
        }
        const double R_i = S_i + std::max(0.0, total_p - r_i);
        if (!(R_i > 1.0e-12) || residual_scratch_.empty()) {
            return sample_categorical(target, rng);
        }
        const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * R_i;
        double cumulative = 0.0;
        int32_t fallback = residual_scratch_.back().tok;
        for (const auto & e : residual_scratch_) {
            cumulative += static_cast<double>(e.prob);
            if (u < cumulative) {
                return e.tok;
            }
        }
        return fallback;
    }

    // Exact stochastic mass deflation: p_rem <- norm(max(0, p_rem - q_draft)) in O(|S_p| + |S_q|).
    bool deflate_in_place(SparseDist & p_rem, const SparseDist & q_draft) {
        for (const auto & e : q_draft.entries) {
            if (e.tok >= 0 && e.tok < vocab_cap_) {
                q_scratch_[static_cast<size_t>(e.tok)] = e.prob;
            }
        }
        deflate_scratch_.clear();
        double sum = 0.0;
        for (const auto & e : p_rem.entries) {
            const float q_x = (e.tok >= 0 && e.tok < vocab_cap_) ? q_scratch_[static_cast<size_t>(e.tok)] : 0.0f;
            const double diff = static_cast<double>(e.prob) - static_cast<double>(q_x);
            if (diff > 0.0) {
                deflate_scratch_.push_back({e.tok, static_cast<float>(diff)});
                sum += diff;
            }
        }
        for (const auto & e : q_draft.entries) {
            if (e.tok >= 0 && e.tok < vocab_cap_) {
                q_scratch_[static_cast<size_t>(e.tok)] = 0.0f;
            }
        }
        if (!(sum > 1.0e-12) || deflate_scratch_.empty()) {
            return false;
        }
        const double inv_sum = 1.0 / sum;
        for (auto & e : deflate_scratch_) {
            e.prob = static_cast<float>(static_cast<double>(e.prob) * inv_sum);
        }
        p_rem.entries.swap(deflate_scratch_);
        return true;
    }

    // Exact deterministic mass deflation: zero rejected_tok and renormalize in O(|S_p|).
    bool deflate_deterministic_in_place(SparseDist & p_rem, int32_t rejected_tok) {
        deflate_scratch_.clear();
        double sum = 0.0;
        for (const auto & e : p_rem.entries) {
            if (e.tok == rejected_tok) continue;
            if (e.prob > 0.0f) {
                deflate_scratch_.push_back(e);
                sum += static_cast<double>(e.prob);
            }
        }
        if (!(sum > 1.0e-12) || deflate_scratch_.empty()) {
            return false;
        }
        const double inv_sum = 1.0 / sum;
        for (auto & e : deflate_scratch_) {
            e.prob = static_cast<float>(static_cast<double>(e.prob) * inv_sum);
        }
        p_rem.entries.swap(deflate_scratch_);
        return true;
    }

private:
    void mark_recent(const int32_t * recent_tokens, int32_t recent_len, int32_t vocab_size) {
        rep_dirty_.clear();
        for (int32_t i = 0; i < recent_len; ++i) {
            const int32_t tok = recent_tokens[i];
            if (tok >= 0 && tok < vocab_size) {
                const int32_t w = tok >> 6;
                const uint64_t bit = 1ULL << (tok & 63);
                if (rep_bits_[static_cast<size_t>(w)] == 0ULL) {
                    rep_dirty_.push_back(w);
                }
                rep_bits_[static_cast<size_t>(w)] |= bit;
            }
        }
    }

    void clear_recent() {
        for (const int32_t w : rep_dirty_) {
            rep_bits_[static_cast<size_t>(w)] = 0ULL;
        }
        rep_dirty_.clear();
    }

    int32_t vocab_cap_ = 0;
    std::vector<uint64_t> rep_bits_;
    std::vector<int32_t> rep_dirty_;
    std::vector<Cand> candidates_;
    std::vector<double> weights_;
    std::vector<float> q_scratch_;
    std::vector<SparseEntry> residual_scratch_;
    std::vector<SparseEntry> deflate_scratch_;
};

// ============================================================================
// 2. Unified Hybrid Draft Tree (Suffix + MTP -> Single OPT-Tree) + Exact
//    Hybrid Deterministic+Stochastic Tree Verification (Zero TV Distance)
// ============================================================================

struct HybridTreeNode {
    int32_t token = -1;
    int32_t parent = -1;
    int32_t depth = 0;
    float cum_score = 1.0f;
    bool is_deterministic = false;
    int32_t draft_dist_idx = -1;
};

struct HybridTreeProposal {
    int32_t token = -1;
    float prob = 0.0f;
    bool is_deterministic = false;
    int32_t draft_dist_idx = -1;
};

struct HybridOptTree {
    static constexpr int32_t MAX_NODES = 32;

    int32_t n_nodes = 0;
    std::array<HybridTreeNode, MAX_NODES> nodes{};
    std::array<int32_t, MAX_NODES> child_count{};
    std::array<std::array<int32_t, MAX_NODES>, MAX_NODES> children{};

    void clear() {
        n_nodes = 0;
        child_count.fill(0);
    }

    void rebuild_children() {
        child_count.fill(0);
        // Pass 1: deterministic suffix children first -> guaranteed sibling 0.
        for (int32_t i = 1; i < n_nodes; ++i) {
            if (nodes[static_cast<size_t>(i)].is_deterministic) {
                const int32_t p = nodes[static_cast<size_t>(i)].parent;
                const int32_t c = child_count[static_cast<size_t>(p)]++;
                children[static_cast<size_t>(p)][static_cast<size_t>(c)] = i;
            }
        }
        // Pass 2: stochastic MTP children after deterministic sibling 0.
        for (int32_t i = 1; i < n_nodes; ++i) {
            if (!nodes[static_cast<size_t>(i)].is_deterministic) {
                const int32_t p = nodes[static_cast<size_t>(i)].parent;
                const int32_t c = child_count[static_cast<size_t>(p)]++;
                children[static_cast<size_t>(p)][static_cast<size_t>(c)] = i;
            }
        }
    }
};

// Priority-queue OPT-Tree builder combining deterministic suffix continuations
// (as sibling 0) and stochastic MTP draws up to draft budget B and max depth D.
class HybridOptTreeBuilder {
public:
    struct FrontierEntry {
        int32_t parent = 0;
        int32_t depth = 1;
        int32_t token = -1;
        float cum_score = 0.0f;
        bool is_deterministic = false;
        int32_t draft_dist_idx = -1;
        int32_t suffix_step = -1;
    };

    template <typename ExpandMtpFn>
    void build(HybridOptTree & tree,
               int32_t root_token,
               int32_t budget,
               int32_t max_depth,
               const int32_t * suffix_tokens,
               const float * suffix_probs,
               int32_t suffix_len,
               ExpandMtpFn && expand_mtp) const {
        tree.clear();
        const int32_t max_nodes = std::min<int32_t>(HybridOptTree::MAX_NODES, 1 + std::max<int32_t>(0, budget));
        tree.nodes[0] = {root_token, -1, 0, 1.0f, true, -1};
        tree.n_nodes = 1;
        if (budget <= 0 || max_depth <= 0) {
            return;
        }

        std::array<FrontierEntry, 256> heap{};
        int32_t heap_size = 0;
        const auto heap_cmp = [](const FrontierEntry & a, const FrontierEntry & b) {
            if (a.cum_score != b.cum_score) return a.cum_score < b.cum_score;
            if (a.is_deterministic != b.is_deterministic) return !a.is_deterministic;
            return a.depth > b.depth;
        };
        const auto push_frontier = [&](const FrontierEntry & e) {
            if (heap_size >= static_cast<int32_t>(heap.size())) return;
            heap[static_cast<size_t>(heap_size++)] = e;
            std::push_heap(heap.begin(), heap.begin() + heap_size, heap_cmp);
        };

        auto enqueue_mtp_children = [&](int32_t parent_idx, int32_t next_depth, float parent_score) {
            if (next_depth > max_depth) return;
            std::array<HybridTreeProposal, 16> props{};
            const int32_t n_props = expand_mtp(parent_idx, next_depth, props.data(),
                                               static_cast<int32_t>(props.size()));
            for (int32_t i = 0; i < n_props; ++i) {
                if (props[static_cast<size_t>(i)].prob <= 0.0f) continue;
                FrontierEntry fe;
                fe.parent = parent_idx;
                fe.depth = next_depth;
                fe.token = props[static_cast<size_t>(i)].token;
                fe.cum_score = parent_score * props[static_cast<size_t>(i)].prob;
                fe.is_deterministic = props[static_cast<size_t>(i)].is_deterministic;
                fe.draft_dist_idx = props[static_cast<size_t>(i)].draft_dist_idx;
                fe.suffix_step = -1;
                push_frontier(fe);
            }
        };

        // Seed root with deterministic suffix token 0 (if present) and MTP depth-1 draws.
        if (suffix_tokens != nullptr && suffix_len > 0 && max_depth >= 1) {
            const float p0 = (suffix_probs != nullptr) ? suffix_probs[0] : 0.85f;
            push_frontier({0, 1, suffix_tokens[0], p0, true, -1, 0});
        }
        enqueue_mtp_children(0, 1, 1.0f);

        while (tree.n_nodes < max_nodes && heap_size > 0) {
            std::pop_heap(heap.begin(), heap.begin() + heap_size, heap_cmp);
            const FrontierEntry top = heap[static_cast<size_t>(--heap_size)];
            if (top.depth > max_depth) continue;

            // Avoid duplicate (parent, token) child.
            bool duplicate = false;
            for (int32_t i = 1; i < tree.n_nodes; ++i) {
                const auto & existing = tree.nodes[static_cast<size_t>(i)];
                if (existing.parent == top.parent && existing.token == top.token) {
                    duplicate = true;
                    break;
                }
            }
            if (duplicate) continue;

            const int32_t node_idx = tree.n_nodes++;
            tree.nodes[static_cast<size_t>(node_idx)] = {
                top.token, top.parent, top.depth, top.cum_score,
                top.is_deterministic, top.draft_dist_idx
            };

            // Continue deterministic suffix chain along suffix nodes.
            if (top.suffix_step >= 0 && top.suffix_step + 1 < suffix_len && top.depth + 1 <= max_depth) {
                const int32_t next_s = top.suffix_step + 1;
                const float ps = (suffix_probs != nullptr) ? suffix_probs[next_s] : 0.85f;
                push_frontier({node_idx, top.depth + 1, suffix_tokens[next_s],
                               top.cum_score * ps, true, -1, next_s});
            }
            enqueue_mtp_children(node_idx, top.depth + 1, top.cum_score);
        }

        tree.rebuild_children();
    }
};

struct HybridVerifyResult {
    int32_t n_accepted = 0;
    int32_t last_accepted_node = 0;
    int32_t bonus_token = -1;
    int32_t n_emitted = 0;
    std::array<int32_t, HybridOptTree::MAX_NODES> emitted_tokens{};
};

// Exact hybrid deterministic + stochastic tree verification via sequential mass-deflation
// coupling. Preserves the exact target distribution p_u at every node (zero TV distance).
[[maybe_unused]] static HybridVerifyResult verify_hybrid_tree_exact(
        const HybridOptTree & tree,
        const SparseDist * target_dists,
        const SparseDist * draft_dists,
        SparseSamplerWorkspace & ws,
        std::mt19937_64 & rng,
        SparseDist & p_rem_scratch) {
    require(tree.n_nodes >= 1 && target_dists != nullptr, "invalid hybrid tree verification input");
    HybridVerifyResult res{};
    int32_t u = 0;
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    while (true) {
        p_rem_scratch.entries = target_dists[u].entries;
        bool descended = false;
        const int32_t n_children = tree.child_count[static_cast<size_t>(u)];

        for (int32_t ci = 0; ci < n_children; ++ci) {
            const int32_t c = tree.children[static_cast<size_t>(u)][static_cast<size_t>(ci)];
            const HybridTreeNode & child = tree.nodes[static_cast<size_t>(c)];
            const double p_x = static_cast<double>(p_rem_scratch.prob_of(child.token));
            const double r = uni(rng);

            if (child.is_deterministic) {
                // Deterministic sibling: accept with prob p_rem(x_c); on reject zero x_c and renormalize.
                if (p_x > 0.0 && r < p_x) {
                    res.emitted_tokens[static_cast<size_t>(res.n_emitted++)] = child.token;
                    ++res.n_accepted;
                    res.last_accepted_node = c;
                    u = c;
                    descended = true;
                    break;
                }
                if (!ws.deflate_deterministic_in_place(p_rem_scratch, child.token)) {
                    break;
                }
            } else {
                // Stochastic sibling: accept with prob min(1, p_rem(x_c) / q_c(x_c));
                // on reject deflate p_rem <- norm(max(0, p_rem - q_c)).
                require(draft_dists != nullptr && child.draft_dist_idx >= 0,
                        "missing draft SparseDist for stochastic tree node");
                const SparseDist & q_c = draft_dists[child.draft_dist_idx];
                const double q_x = static_cast<double>(q_c.prob_of(child.token));
                if (q_x > 0.0 && p_x > 0.0 && r * q_x < p_x) {
                    res.emitted_tokens[static_cast<size_t>(res.n_emitted++)] = child.token;
                    ++res.n_accepted;
                    res.last_accepted_node = c;
                    u = c;
                    descended = true;
                    break;
                }
                if (!ws.deflate_in_place(p_rem_scratch, q_c)) {
                    break;
                }
            }
        }

        if (!descended) {
            const int32_t bonus = SparseSamplerWorkspace::sample_categorical(p_rem_scratch, rng);
            res.bonus_token = bonus;
            res.emitted_tokens[static_cast<size_t>(res.n_emitted++)] = bonus;
            break;
        }
    }
    return res;
}

// ============================================================================
// 3. Zero-Allocation Stack FlatTreeBatch<MaxNodes> (O(B + L * D))
// ============================================================================

template <int32_t MaxNodes = 32>
struct FlatTreeBatch {
    static_assert(MaxNodes > 0 && MaxNodes <= 32, "FlatTreeBatch uses 32-bit bitmasks (MaxNodes <= 32)");

    int32_t n_nodes = 0;
    int32_t n_leaves = 0;
    std::array<llama_token, MaxNodes> tokens{};
    std::array<int32_t, MaxNodes> parent{};
    std::array<llama_pos, MaxNodes> pos{};
    std::array<int32_t, MaxNodes> depth{};
    std::array<uint32_t, MaxNodes> ancestor_mask{};
    std::array<uint32_t, MaxNodes> leaf_seq_mask{};
    std::array<int32_t, MaxNodes> leaf_nodes{};

    // Build flat positions, ancestor bitmasks, and leaf seq_id bitmasks in O(B + L * D)
    // with zero heap allocations. Requires topological order: parent[0] == -1, 0 <= parent[i] < i.
    void build(const llama_token * toks, const int32_t * parents, int32_t count, llama_pos base_pos) {
        require(count >= 1 && count <= MaxNodes, "FlatTreeBatch node count out of range");
        require(parents[0] == -1, "FlatTreeBatch root must have parent == -1");
        n_nodes = count;
        n_leaves = 0;

        std::array<uint8_t, MaxNodes> has_child{};
        for (int32_t i = 0; i < count; ++i) {
            const size_t idx = static_cast<size_t>(i);
            tokens[idx] = toks[i];
            parent[idx] = parents[i];
            leaf_seq_mask[idx] = 0u;
            if (i == 0) {
                depth[0] = 0;
                pos[0] = base_pos;
                ancestor_mask[0] = 1u;
            } else {
                const int32_t p = parents[i];
                require(p >= 0 && p < i, "FlatTreeBatch parents must be in topological order");
                has_child[static_cast<size_t>(p)] = 1u;
                depth[idx] = depth[static_cast<size_t>(p)] + 1;
                pos[idx] = pos[static_cast<size_t>(p)] + 1;
                ancestor_mask[idx] = ancestor_mask[static_cast<size_t>(p)] | (1u << i);
            }
        }

        // Assign contiguous leaf seq_ids 0..L-1 and propagate up root-to-leaf paths in O(L * D).
        for (int32_t i = 0; i < count; ++i) {
            if (!has_child[static_cast<size_t>(i)]) {
                const int32_t seq_id = n_leaves++;
                leaf_nodes[static_cast<size_t>(seq_id)] = i;
                const uint32_t seq_bit = 1u << seq_id;
                for (int32_t u = i; u >= 0; u = parent[static_cast<size_t>(u)]) {
                    leaf_seq_mask[static_cast<size_t>(u)] |= seq_bit;
                }
            }
        }
    }

    void build_from_tree(const HybridOptTree & tree, llama_pos base_pos) {
        require(tree.n_nodes >= 1 && tree.n_nodes <= MaxNodes, "HybridOptTree exceeds FlatTreeBatch capacity");
        std::array<llama_token, MaxNodes> toks{};
        std::array<int32_t, MaxNodes> pars{};
        for (int32_t i = 0; i < tree.n_nodes; ++i) {
            toks[static_cast<size_t>(i)] = tree.nodes[static_cast<size_t>(i)].token;
            pars[static_cast<size_t>(i)] = tree.nodes[static_cast<size_t>(i)].parent;
        }
        build(toks.data(), pars.data(), tree.n_nodes, base_pos);
    }

    int32_t winning_seq_for_node(int32_t node_idx) const {
        require(node_idx >= 0 && node_idx < n_nodes, "FlatTreeBatch node index out of range");
        const uint32_t mask = leaf_seq_mask[static_cast<size_t>(node_idx)];
        require(mask != 0u, "FlatTreeBatch node has empty leaf_seq_mask");
        return static_cast<int32_t>(lowest_bit(mask));
    }

    llama_pos keep_end_for_node(int32_t node_idx) const {
        require(node_idx >= 0 && node_idx < n_nodes, "FlatTreeBatch node index out of range");
        return pos[static_cast<size_t>(node_idx)] + 1;
    }
};

// ============================================================================
// 4. Closed-Loop Adaptive Speculation Depth & Tree Budget Controller
//    (EWMA Acceptance Rate + Roofline Latency Model + High-Entropy Auto-Bypass)
// ============================================================================

struct SpecDecision {
    int32_t budget = 0;
    int32_t depth = 0;
    bool is_probe = false;
    bool is_bypass = false;
    double predicted_tps = 0.0;
};

struct AdaptiveSpecConfig {
    float alpha_ewma_decay = 0.25f;
    float latency_ewma_decay = 0.20f;
    float initial_alpha = 0.55f;
    float bypass_alpha_threshold = 0.22f;
    int32_t probe_interval = 8;
    int32_t max_budget = 16;
    int32_t max_depth = 6;
    double initial_verify_base_ms = 10.0;
    double initial_verify_slope_ms = 0.25;
    double initial_draft_per_depth_ms = 0.60;
};

class AdaptiveSpecController {
public:
    explicit AdaptiveSpecController(const AdaptiveSpecConfig & cfg = {})
        : cfg_(cfg),
          ewma_alpha_(cfg.initial_alpha),
          verify_base_ms_(cfg.initial_verify_base_ms),
          verify_slope_ms_(cfg.initial_verify_slope_ms),
          draft_per_depth_ms_(cfg.initial_draft_per_depth_ms) {}

    // Predict expected accepted draft tokens for tree budget B and max depth D under acceptance rate alpha.
    static double expected_accepted(int32_t budget, int32_t depth, double alpha) {
        if (budget <= 0 || depth <= 0 || alpha <= 0.0) return 0.0;
        const double a = std::clamp(alpha, 0.0, 0.9999);
        const double avg_width = std::max(1.0, static_cast<double>(budget) / static_cast<double>(depth));
        // Effective per-level acceptance boosted by branching with diminishing returns.
        const double w_eff = 1.0 + 0.65 * std::log(1.0 + std::max(0.0, avg_width - 1.0));
        const double a_eff = 1.0 - std::pow(1.0 - a, w_eff);
        if (a_eff > 0.9995) {
            return static_cast<double>(depth);
        }
        return a_eff * (1.0 - std::pow(a_eff, static_cast<double>(depth))) / (1.0 - a_eff);
    }

    double predict_tps(int32_t budget, int32_t depth, double alpha) const {
        const double exp_toks = 1.0 + expected_accepted(budget, depth, alpha);
        const double draft_ms = (budget > 0) ? (draft_per_depth_ms_ * static_cast<double>(depth)) : 0.0;
        // Roofline verify latency: flat memory-bound base + marginal compute slope above batch 1.
        const double verify_ms = verify_base_ms_ + verify_slope_ms_ * static_cast<double>(budget);
        const double total_ms = std::max(1.0e-3, draft_ms + verify_ms);
        return (1000.0 * exp_toks) / total_ms;
    }

    SpecDecision select(int32_t budget_cap = 31, int32_t depth_cap = 8) {
        const int32_t b_max = std::min(cfg_.max_budget, budget_cap);
        const int32_t d_max = std::min(cfg_.max_depth, depth_cap);

        const double tps_bypass = predict_tps(0, 0, ewma_alpha_);
        SpecDecision best{0, 0, false, true, tps_bypass};

        // Candidate (B, D) menu spanning linear chains and branching OPT-Trees.
        static constexpr std::array<std::pair<int32_t, int32_t>, 10> kMenu = {{
            {2, 2}, {3, 3}, {4, 4}, {6, 4}, {8, 4},
            {8, 5}, {10, 5}, {12, 5}, {16, 6}, {20, 6}
        }};

        if (ewma_alpha_ >= cfg_.bypass_alpha_threshold && b_max >= 2 && d_max >= 1) {
            for (const auto & item : kMenu) {
                const int32_t b = std::min(item.first, b_max);
                const int32_t d = std::min({item.second, d_max, b});
                if (b <= 0 || d <= 0) continue;
                const double tps = predict_tps(b, d, ewma_alpha_);
                if (tps > best.predicted_tps * 1.01) {
                    best = {b, d, false, false, tps};
                }
            }
        }

        if (best.budget == 0) {
            ++consecutive_bypass_;
            ++bypass_steps_;
            if (cfg_.probe_interval > 0 && b_max >= 2 && d_max >= 1 &&
                (consecutive_bypass_ % cfg_.probe_interval) == 0) {
                ++probe_steps_;
                return {2, std::min(2, d_max), true, false, predict_tps(2, std::min(2, d_max), ewma_alpha_)};
            }
        } else {
            consecutive_bypass_ = 0;
        }
        return best;
    }

    void observe(int32_t drafted, int32_t accepted, double draft_ms, double verify_ms,
                 int32_t batch_nodes, int32_t depth_used, bool was_probe = false) {
        ++total_steps_;
        const double l_decay = static_cast<double>(cfg_.latency_ewma_decay);
        if (batch_nodes <= 1) {
            if (verify_ms > 0.0) {
                verify_base_ms_ = (1.0 - l_decay) * verify_base_ms_ + l_decay * verify_ms;
            }
            return;
        }
        const int32_t extra_nodes = batch_nodes - 1;
        if (verify_ms > 0.0 && extra_nodes > 0) {
            const double obs_slope = std::max(0.0, (verify_ms - verify_base_ms_) / static_cast<double>(extra_nodes));
            verify_slope_ms_ = (1.0 - l_decay) * verify_slope_ms_ + l_decay * obs_slope;
        }
        if (draft_ms >= 0.0 && depth_used > 0) {
            const double obs_draft = draft_ms / static_cast<double>(depth_used);
            draft_per_depth_ms_ = (1.0 - l_decay) * draft_per_depth_ms_ + l_decay * obs_draft;
        }
        if (drafted > 0) {
            // Effective per-step acceptance estimate from (accepted, depth_used).
            const double denom = static_cast<double>(std::max(1, depth_used));
            const double obs_alpha = std::clamp(static_cast<double>(accepted) / denom, 0.0, 1.0);
            // Faster recovery on positive probe hits after a high-entropy bypass.
            const double decay = (was_probe && obs_alpha >= 0.5)
                ? std::max(0.6, static_cast<double>(cfg_.alpha_ewma_decay))
                : static_cast<double>(cfg_.alpha_ewma_decay);
            ewma_alpha_ = (1.0 - decay) * ewma_alpha_ + decay * obs_alpha;
        }
    }

    double ewma_alpha() const { return ewma_alpha_; }
    double verify_base_ms() const { return verify_base_ms_; }
    double verify_slope_ms() const { return verify_slope_ms_; }
    double draft_per_depth_ms() const { return draft_per_depth_ms_; }
    int32_t total_steps() const { return total_steps_; }
    int32_t bypass_steps() const { return bypass_steps_; }
    int32_t probe_steps() const { return probe_steps_; }

private:
    AdaptiveSpecConfig cfg_;
    double ewma_alpha_ = 0.55;
    double verify_base_ms_ = 10.0;
    double verify_slope_ms_ = 0.25;
    double draft_per_depth_ms_ = 0.60;
    int32_t consecutive_bypass_ = 0;
    int32_t total_steps_ = 0;
    int32_t bypass_steps_ = 0;
    int32_t probe_steps_ = 0;
};

#ifndef PHOTON_HIERGEN_STANDALONE_R12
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

    std::vector<std::vector<float>> latents;
    constexpr int prefill_batch = 128;
    for (int offset = 0, i = 0; offset < archive; ++i) {
        const int count = (i == 0 && partial) ? partial : chunk;
        latents.push_back(hierarchy.summarize(weights, prompt.data() + offset, count));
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
        SparseSamplerWorkspace sparse_ws;
        SparseDist sparse_target;
        std::array<SparseDist, 32> sparse_drafts;
        SparseSamplerParams sparse_params;
        sparse_params.temperature = stochastic ? sampling.temperature : 1.0f;
        sparse_params.top_p = sampling.top_p;
        if (stochastic) {
            sparse_ws.reserve(vocabulary);
        }
        const auto sample_next = [&]() -> llama_token {
            if (response.active()) {
                return response.sample(local, sampler, vocabulary);
            }
            if (stochastic) {
                const auto row = local.logits(vocabulary);
                sparse_ws.build_sparse_dist(row.data(), vocabulary, sparse_params, sparse_target);
                return SparseSamplerWorkspace::sample_categorical(sparse_target, rng);
            }
            return local.sample(nullptr, vocabulary, {});
        };
        const auto greedy_argmax_ptr = [vocabulary](const float * row) -> llama_token {
            const float * best = std::max_element(row, row + vocabulary);
            require(std::isfinite(*best), "model returned a non-finite logit");
            return static_cast<llama_token>(best - row);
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

            const auto draft_hiddens = hierarchy.predict_mtp(
                pending_hidden, weights.normalized_embedding(token), k);
            const auto draft_logits = weights.project_logits(draft_hiddens, k, vocabulary, threads);
            std::vector<llama_token> verify_tokens;
            verify_tokens.reserve(static_cast<size_t>(k) + 1);
            verify_tokens.push_back(token);
            for (int j = 0; j < k; ++j) {
                if (stochastic) {
                    sparse_ws.build_sparse_dist(draft_logits[j].data(), vocabulary, sparse_params,
                                                sparse_drafts[static_cast<size_t>(j)]);
                    verify_tokens.push_back(
                        SparseSamplerWorkspace::sample_categorical(sparse_drafts[static_cast<size_t>(j)], rng));
                } else {
                    verify_tokens.push_back(greedy_argmax_ptr(draft_logits[j].data()));
                }
            }

            const llama_pos pos_before = local.position;
            const auto target_views = local.verify_batch_zero_copy(verify_tokens.data(), k + 1);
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
                    sparse_ws.build_sparse_dist(target_views[static_cast<size_t>(j)], vocabulary,
                                                sparse_params, sparse_target);
                    const SparseDist & q = sparse_drafts[static_cast<size_t>(j)];
                    const double p_x = static_cast<double>(sparse_target.prob_of(draft_tok));
                    const double q_x = static_cast<double>(q.prob_of(draft_tok));
                    const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
                    if (q_x > 0.0 && u * q_x <= p_x) {
                        verified_tok = draft_tok;
                        match = true;
                    } else {
                        verified_tok = sparse_ws.sample_residual(sparse_target, q, rng);
                        match = false;
                    }
                } else {
                    verified_tok = greedy_argmax_ptr(target_views[static_cast<size_t>(j)]);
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
                    sparse_ws.build_sparse_dist(target_views[static_cast<size_t>(k)], vocabulary,
                                                sparse_params, sparse_target);
                    next_token = SparseSamplerWorkspace::sample_categorical(sparse_target, rng);
                } else {
                    next_token = greedy_argmax_ptr(target_views[static_cast<size_t>(k)]);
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
#endif // !PHOTON_HIERGEN_STANDALONE_R12
