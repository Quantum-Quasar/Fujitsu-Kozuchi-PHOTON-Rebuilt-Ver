#pragma once

class RetrofitHierarchy {
public:
    using Row = std::vector<float>;
    using Rows = std::vector<Row>;

    struct Level {
        int width, chunk, prefix;
        Row start, chunk_down, chunk_up, converter_down, converter_up, pool_query;
        bool split_pooling;
        Row chunk_up_t, converter_up_t;

        void prepare_transposed() {
            if (!chunk_up.empty() && width > 0) {
                const int r = static_cast<int>(chunk_up.size() / static_cast<size_t>(width));
                if (r > 0) {
                    chunk_up_t = photon_simd::transpose_f32(chunk_up.data(), width, r);
                }
            }
            if (!converter_up.empty() && prefix > 0 && width > 0) {
                const int out_rows = prefix * width;
                const int r = static_cast<int>(converter_up.size() / static_cast<size_t>(out_rows));
                if (r > 0) {
                    converter_up_t = photon_simd::transpose_f32(converter_up.data(), out_rows, r);
                }
            }
        }

        Row compress(const Rows & children) const {
            require(children.size() == static_cast<size_t>(chunk), "incomplete retrofit chunk");
            Row input;
            input.reserve(static_cast<size_t>(chunk) * width);
            for (const auto & child : children) {
                require(child.size() == static_cast<size_t>(width), "invalid retrofit latent width");
                input.insert(input.end(), child.begin(), child.end());
            }
            const Row hidden = project(chunk_down, input);
            Row result(static_cast<size_t>(width), 0.0f);
            if (!chunk_up_t.empty()) {
                photon_simd::matvec_transposed_tiled_f32(
                    chunk_up_t.data(), hidden.data(), result.data(),
                    width, static_cast<int>(hidden.size()));
            } else {
                result = project(chunk_up, hidden);
            }
            if (!pool_query.empty()) {
                const auto heads = static_cast<int>(pool_query.size() / width);
                const auto scale = 1.0f / std::sqrt(static_cast<float>(width));
                Row scores(chunk);
                Row weights;
                if (!split_pooling) {
                    weights.assign(chunk, 0.0f);
                }
                const int slice_width = width / heads;
                for (int head = 0; head < heads; ++head) {
                    const float * q = pool_query.data() + static_cast<size_t>(head) * width;
                    float maximum = -std::numeric_limits<float>::infinity();
                    for (int child = 0; child < chunk; ++child) {
                        const float s = scale * photon_simd::dot_f32(children[child].data(), q, width);
                        scores[child] = s;
                        if (s > maximum) {
                            maximum = s;
                        }
                    }
                    float normalizer = 0.0f;
                    for (auto & score : scores) {
                        score = std::exp(score - maximum);
                        normalizer += score;
                    }
                    const float inv_norm = 1.0f / normalizer;
                    if (split_pooling) {
                        const int col_offset = head * slice_width;
                        for (int child = 0; child < chunk; ++child) {
                            const float weight = scores[child] * inv_norm;
                            photon_simd::axpy_f32(result.data() + col_offset,
                                                  children[child].data() + col_offset,
                                                  weight, slice_width);
                        }
                    } else {
                        const float inv_norm_heads = inv_norm / static_cast<float>(heads);
                        for (int child = 0; child < chunk; ++child) {
                            weights[child] += scores[child] * inv_norm_heads;
                        }
                    }
                }
                if (split_pooling) {
                    return result;
                }
                for (int child = 0; child < chunk; ++child) {
                    photon_simd::axpy_f32(result.data(), children[child].data(), weights[child], width);
                }
                return result;
            }
            // Row-major contiguous mean pool with precomputed reciprocal.
            const float inv_chunk = 1.0f / static_cast<float>(chunk);
            for (int row = 0; row < chunk; ++row) {
                photon_simd::axpy_f32(result.data(), children[row].data(), inv_chunk, width);
            }
            return result;
        }

        Rows condition(const Row & parent) const {
            require(parent.size() == static_cast<size_t>(width), "invalid retrofit parent width");
            Rows result(prefix, parent);
            if (converter_down.empty()) {
                return result;
            }
            const Row hidden = project(converter_down, parent);
            Row delta;
            if (!converter_up_t.empty()) {
                delta.resize(static_cast<size_t>(prefix) * width);
                photon_simd::matvec_transposed_tiled_f32(
                    converter_up_t.data(), hidden.data(), delta.data(),
                    prefix * width, static_cast<int>(hidden.size()));
            } else {
                delta = project(converter_up, hidden);
            }
            for (int slot = 0; slot < prefix; ++slot) {
                photon_simd::axpy_f32(result[slot].data(),
                                      delta.data() + static_cast<size_t>(slot) * width,
                                      1.0f, width);
            }
            return result;
        }

    private:
        static Row project(const Row & matrix, const Row & input) {
            const int cols = static_cast<int>(input.size());
            const int rows = static_cast<int>(matrix.size() / input.size());
            Row output(static_cast<size_t>(rows));
            photon_simd::matvec_4row_f32(matrix.data(), input.data(), output.data(), rows, cols);
            return output;
        }
    };

    RetrofitHierarchy(const fs::path & path, int width, const json & description) {
        std::ifstream file(path, std::ios::binary);
        require(bool(file), "could not open retrofit tensor file");
        std::unique_ptr<gguf_context, decltype(&gguf_free)> metadata(
            gguf_init_from_file(path.u8string().c_str(), {true, nullptr}), gguf_free);
        require(bool(metadata), "could not read retrofit tensor metadata");
        const auto string_value = [&](const char * name) {
            const auto key = gguf_find_key(metadata.get(), name);
            require(key >= 0 && gguf_get_kv_type(metadata.get(), key) == GGUF_TYPE_STRING,
                    "invalid retrofit tensor metadata");
            return std::string(gguf_get_val_str(metadata.get(), key));
        };
        fine_skip = description.value("fine_skip", false);
        const auto step_key = gguf_find_key(metadata.get(), "photon.training_steps");
        require(step_key >= 0 && gguf_get_kv_type(metadata.get(), step_key) == GGUF_TYPE_UINT32 &&
                    gguf_get_val_u32(metadata.get(), step_key) == description.at("training_steps") &&
                    string_value("general.architecture") == "inkling2_photon_retrofit" &&
                    string_value("photon.source_sha256") == description.at("source_sha256") &&
                    description.at("generation") == (fine_skip ? "hiergen_fine_skip" : "hiergen_paper"),
                "retrofit tensor metadata differs from the manifest");
        const auto chunks = description.at("chunks").get<std::vector<int>>();
        const auto prefixes = description.at("prefixes").get<std::vector<int>>();
        const auto rank = description.at("rank").get<int>();
        const auto learned_converter = description.at("learned_converter").get<bool>();
        const auto pool_heads = description.value("pool_heads", 0);
        const bool split_pooling = description.value("split_pooling", false);
        require(chunks.size() == prefixes.size() && !chunks.empty() && chunks.size() <= 2 &&
                    rank >= 1 && rank <= 64 && pool_heads >= 0 && pool_heads <= 8,
                "unsupported retrofit hierarchy dimensions");
        if (pool_heads) {
            const auto heads_key = gguf_find_key(metadata.get(), "photon.pool_heads");
            require(heads_key >= 0 && gguf_get_kv_type(metadata.get(), heads_key) == GGUF_TYPE_UINT32 &&
                        gguf_get_val_u32(metadata.get(), heads_key) == static_cast<uint32_t>(pool_heads),
                    "pooling head count does not match the sidecar");
        }
        if (split_pooling) {
            const auto key = gguf_find_key(metadata.get(), "photon.split_pooling");
            require(pool_heads >= 2 && width % pool_heads == 0 && key >= 0 &&
                        gguf_get_kv_type(metadata.get(), key) == GGUF_TYPE_UINT32 && gguf_get_val_u32(metadata.get(), key) == 1,
                    "invalid split pooling layout");
        }
        const auto read = [&](const std::string & name, int columns, int rows = 1) {
            const auto tensor = gguf_find_tensor(metadata.get(), name.c_str());
            require(tensor >= 0 && gguf_get_tensor_type(metadata.get(), tensor) == GGML_TYPE_F32,
                    "missing retrofit tensor");
            const auto * shape = gguf_get_tensor_ne(metadata.get(), tensor);
            require(shape[0] == columns && shape[1] == rows && shape[2] == 1 && shape[3] == 1,
                    "invalid retrofit tensor shape");
            Row values(static_cast<size_t>(columns) * rows);
            file.seekg(gguf_get_data_offset(metadata.get()) + gguf_get_tensor_offset(metadata.get(), tensor));
            require(bool(file.read(reinterpret_cast<char *>(values.data()), values.size() * sizeof(float))) &&
                        std::all_of(values.begin(), values.end(), [](float value) { return std::isfinite(value); }),
                    "invalid retrofit tensor values");
            return values;
        };
        if (fine_skip) {
            require(chunks.size() == 2, "fine skip requires two retrofit levels");
            const float logit = read("fine_skip_logit", 1).front();
            fine_skip_weight = 1.0f / (1.0f + std::exp(-logit));
        }
        for (size_t i = 0; i < chunks.size(); ++i) {
            const int chunk = chunks[i], prefix = prefixes[i];
            require(chunk >= 2 && chunk <= 512 && prefix >= 1 && prefix <= 32,
                    "unsupported retrofit chunk or prefix length");
            const auto name = "levels." + std::to_string(i) + ".";
            Level lvl{
                width, chunk, prefix, read(name + "start", width),
                read(name + "chunk_down.weight", chunk * width, rank),
                read(name + "chunk_up.weight", rank, width),
                learned_converter ? read(name + "converter_down.weight", width, rank) : Row{},
                learned_converter ? read(name + "converter_up.weight", rank, prefix * width) : Row{},
                pool_heads && i == 0 ? read(name + "pool_query", width, pool_heads) : Row{},
                split_pooling && i == 0,
                {}, {}
            };
            lvl.prepare_transposed();
            levels.push_back(std::move(lvl));
        }
    }

    std::vector<Level> levels;
    bool fine_skip = false;
    float fine_skip_weight = 0.0f;
};

static json retrofit_token_score(const std::vector<float> & scores, llama_token target) {
    require(target >= 0 && static_cast<size_t>(target) < scores.size(), "invalid study target token");
    const auto best = std::max_element(scores.begin(), scores.end());
    require(std::isfinite(*best) && std::isfinite(scores[target]), "non-finite study score");
    double normalizer = 0;
    int rank = 1;
    for (const auto score : scores) {
        normalizer += std::exp(static_cast<double>(score) - *best);
        rank += score > scores[target];
    }
    return {{"argmax", best - scores.begin()}, {"rank", rank},
            {"log_probability", static_cast<double>(scores[target]) - *best - std::log(normalizer)}};
}

static std::pair<json, json> retrofit_token_score_pair(const std::vector<float> & scores,
                                                       llama_token target0, llama_token target1) {
    require(target0 >= 0 && static_cast<size_t>(target0) < scores.size() &&
                target1 >= 0 && static_cast<size_t>(target1) < scores.size(),
            "invalid study target token");
    const auto best = std::max_element(scores.begin(), scores.end());
    const float s0 = scores[target0];
    const float s1 = scores[target1];
    require(std::isfinite(*best) && std::isfinite(s0) && std::isfinite(s1), "non-finite study score");
    const double peak = static_cast<double>(*best);
    double normalizer = 0.0;
    int rank0 = 1;
    int rank1 = 1;
    for (const float score : scores) {
        normalizer += std::exp(static_cast<double>(score) - peak);
        rank0 += (score > s0);
        rank1 += (score > s1);
    }
    const double log_z = peak + std::log(normalizer);
    const auto argmax = best - scores.begin();
    return {
        {{"argmax", argmax}, {"rank", rank0}, {"log_probability", static_cast<double>(s0) - log_z}},
        {{"argmax", argmax}, {"rank", rank1}, {"log_probability", static_cast<double>(s1) - log_z}},
    };
}

static json generate_retrofit(const RetrofitHierarchy & hierarchy, Weights & weights, llama_model * model,
                              const std::vector<llama_token> & prompt, int budget, int threads,
                              llama_sampler * sampler, const TextBoundary & boundary,
                              const TokenObserver & observe, ResponseStarts starts,
                              json * diagnostic = nullptr, llama_token study_target = LLAMA_TOKEN_NULL,
                              json * footprint = nullptr, bool omit_initial_prefix = false,
                              json * first_transition = nullptr, bool study_retention = false) {
    using Row = RetrofitHierarchy::Row;
    using Rows = RetrofitHierarchy::Rows;
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    const auto & fine = hierarchy.levels.front();
    const auto * upper = hierarchy.levels.size() == 2 ? &hierarchy.levels[1] : nullptr;
    const int total = static_cast<int>(prompt.size()) + budget;
    Session fine_encoder(model, std::max(1, total / fine.chunk), threads);
    Session local(model, fine.prefix + fine.chunk, threads, false);
    std::unique_ptr<Session> top_encoder, upper_decoder;
    if (upper) {
        top_encoder = std::make_unique<Session>(model, std::max(1, total / fine.chunk / upper->chunk), threads);
        upper_decoder = std::make_unique<Session>(model, upper->prefix + upper->chunk, threads);
    }
    const auto before_prefill = Clock::now();

    Rows raw, actual, prior_actual;
    Row parent = fine.start;
    Row top = upper ? upper->start : Row{};
    Row previous_top = top;
    const auto encode_chunk = [&] {
        fine_encoder.step(fine.compress(raw));
        raw.clear();
        if (upper) {
            actual.push_back(fine_encoder.hidden());
            if (actual.size() == static_cast<size_t>(upper->chunk)) {
                top_encoder->step(upper->compress(actual));
                previous_top = std::move(top);
                top = top_encoder->hidden();
                if (study_target != LLAMA_TOKEN_NULL) {
                    prior_actual = std::move(actual);
                }
                actual.clear();
            }
        }
    };
    const auto reset_upper = [&](const Row & condition) {
        upper_decoder->reset();
        upper_decoder->append_latents(upper->condition(condition));
    };
    const auto local_parent = [&] {
        Row fused = parent;
        if (hierarchy.fine_skip_weight > 0 && fine_encoder.position > 0) {
            const auto actual_parent = fine_encoder.hidden();
            for (size_t column = 0; column < fused.size(); ++column) {
                fused[column] += hierarchy.fine_skip_weight * (actual_parent[column] - fused[column]);
            }
        }
        return fused;
    };
    const auto reset_local = [&] {
        local.reset();
        auto slots = omit_initial_prefix && fine_encoder.position == 0 ? Rows{} : fine.condition(local_parent());
        slots.insert(slots.end(), raw.begin(), raw.end());
        local.append_latents(slots);
    };

    const int complete = static_cast<int>(prompt.size()) / fine.chunk;
    for (int offset = 0; offset < complete * fine.chunk; ++offset) {
        raw.push_back(weights.normalized_embedding(prompt[offset]));
        if (raw.size() == static_cast<size_t>(fine.chunk)) {
            encode_chunk();
        }
    }
    if (upper) {
        reset_upper(complete > 0 && actual.empty() ? previous_top : top);
        const int prior_chunks = complete > 0 && actual.empty() ? upper->chunk : static_cast<int>(actual.size());
        for (int index = 0; index < prior_chunks; ++index) {
            parent = upper_decoder->hidden();
            if (!actual.empty() || index + 1 < prior_chunks) {
                upper_decoder->step(parent);
            }
        }
        if (complete > 0 && actual.empty()) {
            reset_upper(top);
        }
    } else if (complete > 0) {
        parent = fine_encoder.hidden();
    }
    const int archived = complete * fine.chunk;
    for (auto it = prompt.begin() + archived; it != prompt.end(); ++it) {
        raw.push_back(weights.normalized_embedding(*it));
    }
    reset_local();
    local.synchronize();
    const auto prefilled = Clock::now();
    if (footprint) {
        size_t latent_elements = parent.size() + top.size() + previous_top.size();
        for (const auto * rows : {&raw, &actual, &prior_actual}) {
            for (const auto & row : *rows) {
                latent_elements += row.size();
            }
        }
        *footprint = {{"mode", "retrofit"}, {"prompt_tokens", prompt.size()},
                      {"prefill_seconds", std::chrono::duration<double>(prefilled - before_prefill).count()},
                      {"sessions", {{"fine_encoder", fine_encoder.state_footprint()},
                                    {"local_decoder", local.state_footprint()}}},
                      {"retained_latent_bytes", latent_elements * sizeof(float)}};
        if (upper) {
            (*footprint)["sessions"]["top_encoder"] = top_encoder->state_footprint();
            (*footprint)["sessions"]["upper_decoder"] = upper_decoder->state_footprint();
        }
        return {};
    }
    const auto * vocab = llama_model_get_vocab(model);
    if (study_target != LLAMA_TOKEN_NULL) {
        require(diagnostic != nullptr, "missing study output");
        const auto vocabulary = llama_vocab_n_tokens(vocab);
        // Alternate parents are evaluated in a fresh local KV. They never reach generation.
        const auto with_parent = [&](const Row & variant) {
            auto slots = fine.condition(variant);
            slots.insert(slots.end(), raw.begin(), raw.end());
            local.reset();
            local.append_latents(slots);
            return retrofit_token_score(local.logits(vocabulary), study_target);
        };
        *diagnostic = {
            {"deployed", retrofit_token_score(local.logits(vocabulary), study_target)},
            {"starting_latent", with_parent(fine.start)},
        };
        if (hierarchy.fine_skip) {
            (*diagnostic)["reconstructed_without_fine_skip"] = with_parent(parent);
        }
        if (complete) {
            (*diagnostic)["fine_encoder"] = with_parent(fine_encoder.hidden());
        }
        if (upper && complete) {
            const auto & actual_group = actual.empty() ? prior_actual : actual;
            require(!actual_group.empty(), "missing causal upper training states");
            auto slots = upper->condition(actual.empty() ? previous_top : top);
            slots.insert(slots.end(), actual_group.begin(), actual_group.end() - 1);
            upper_decoder->reset();
            upper_decoder->append_latents(slots);
            (*diagnostic)["teacher_forced_upper"] = with_parent(upper_decoder->hidden());
        }
        if (study_retention && complete) {
            Session comparison(model, fine.prefix + fine.chunk + 8, threads, false);
            const auto conditioned = fine.condition(local_parent());
            const auto score = [&](Rows slots, const Rows & recent) {
                slots.insert(slots.end(), recent.begin(), recent.end());
                slots.insert(slots.end(), raw.begin(), raw.end());
                comparison.reset();
                comparison.append_latents(slots);
                return retrofit_token_score(comparison.logits(vocabulary), study_target);
            };
            if (!raw.empty()) {
                (*diagnostic)["local_only"] = score({}, {});
            }
            for (const int retained : {1, 4, 8}) {
                if (retained > archived) {
                    continue;
                }
                Rows recent;
                for (int index = archived - retained; index < archived; ++index) {
                    recent.push_back(weights.normalized_embedding(prompt[index]));
                }
                const auto key = std::to_string(retained);
                (*diagnostic)["condition_and_tail_" + key] = score(conditioned, recent);
                (*diagnostic)["tail_only_" + key] = score({}, recent);
            }
        }
        return {};
    }
    if (diagnostic) {
        const auto fused = local_parent();
        auto all_local = fine.condition(fused);
        *diagnostic = {{"logits", local.logits(llama_vocab_n_tokens(vocab))}, {"preceding_parent", fused},
                       {"local_prefix", all_local}, {"local_tail_embeds", raw}};
        Session reference_session(model, fine.prefix + fine.chunk, threads, false);
        reference_session.prefill_latents(all_local, true, false);
        if (!raw.empty()) {
            reference_session.append(prompt.data() + archived, raw.size());
        }
        (*diagnostic)["split_local_logits"] = reference_session.logits(llama_vocab_n_tokens(vocab));
        if (upper) {
            (*diagnostic)["top_parent"] = top;
        }
    }
    ResponsePrefix response(std::move(starts));
    std::vector<llama_token> tokens;
    bool in_text = true, stopped = false;
    auto sampled_first = started, sampled_last = started;
    for (int i = 0; i < budget; ++i) {
        const auto token = response.sample(local, sampler, llama_vocab_n_tokens(vocab));
        sampled_last = Clock::now();
        if (!i) {
            sampled_first = sampled_last;
        }
        tokens.push_back(token);
        if (boundary.ends(vocab, token, in_text) || (observe && !observe(tokens))) {
            stopped = true;
            break;
        }
        if (i + 1 == budget) {
            break;
        }
        raw.push_back(weights.normalized_embedding(token));
        if (raw.size() < static_cast<size_t>(fine.chunk)) {
            local.step(token);
            continue;
        }
        if (upper) {
            parent = upper_decoder->hidden();
        }
        encode_chunk();
        if (upper) {
            if (actual.empty()) {
                reset_upper(top);
            } else {
                upper_decoder->step(parent);
            }
        } else {
            parent = fine_encoder.hidden();
        }
        reset_local();
        if (first_transition && fine_encoder.position == 1) {
            *first_transition = {{"logits", local.logits(llama_vocab_n_tokens(vocab))},
                                 {"preceding_parent", local_parent()},
                                 {"input_positions", prompt.size() + tokens.size()}};
        }
    }
    return {{"mode", hierarchy.fine_skip ? "retrofit_hiergen_fine_skip" : "retrofit_hiergen_paper"},
            {"tokens", tokens}, {"text", detokenize(vocab, tokens)},
            {"prompt_tokens", prompt.size()}, {"stopped", stopped},
            {"prefill_seconds", std::chrono::duration<double>(prefilled - before_prefill).count()},
            {"first_seconds", std::chrono::duration<double>(sampled_first - started).count()},
            {"decode_seconds", std::chrono::duration<double>(sampled_last - sampled_first).count()},
            {"total_seconds", std::chrono::duration<double>(Clock::now() - started).count()},
            {"fine_positions", fine_encoder.position}, {"top_positions", top_encoder ? top_encoder->position : 0}};
}
