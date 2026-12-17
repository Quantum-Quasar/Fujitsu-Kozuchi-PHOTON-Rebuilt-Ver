#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <string>
#include <string_view>

#define main shino_worker_main
#ifndef PHOTON_PROBE_WORKER_HEADER
#define PHOTON_PROBE_WORKER_HEADER "convert_unlock.cpp"
#endif
#include PHOTON_PROBE_WORKER_HEADER
#undef main

namespace {

using Clock = std::chrono::steady_clock;

struct Memory {
    std::mutex lock;
    double mib = 0.0;
};

static constexpr std::string_view kKvBufferMarker = "KV buffer size =";
static constexpr std::string_view kCudaMarker = "CUDA";

static void log_line(enum ggml_log_level, const char * line, void * data) {
    if (line == nullptr || data == nullptr) return;
    const std::string_view view(line);
    const std::size_t at = view.find(kKvBufferMarker);
    if (at == std::string_view::npos || view.find(kCudaMarker) == std::string_view::npos) {
        return;
    }
    const char * num_start = line + at + kKvBufferMarker.size();
    char * num_end = nullptr;
    const double size = std::strtod(num_start, &num_end);
    if (num_end != num_start) {
        auto & state = *static_cast<Memory *>(data);
        std::lock_guard<std::mutex> lock(state.lock);
        state.mib += size;
    }
}

}  // namespace

int main(int argc, char ** argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    try {
        require(argc == 2, "manifest required");
        llama_backend_init();
        {
            Memory memory;
            llama_log_set(log_line, &memory);
            Runtime runtime(argv[1], true);
            const auto * vocab = llama_model_get_vocab(runtime.get());
            const auto token = [&](std::string_view s) {
                llama_token id = 0;
                require(
                    llama_tokenize(vocab, s.data(), static_cast<int32_t>(s.size()), &id, 1, false, true) == 1,
                    "missing marker"
                );
                return id;
            };
            const TextBoundary normal_boundary{
                token("<|end_message|>"),
                token("<|content_thinking|>"),
                token("<|content_text|>")
            };
            write_json({{"ready", true}});

            std::string line;
            line.reserve(4096);
            json progress_msg = {{"progress", 0}, {"seconds", 0.0}};

            while (std::getline(std::cin, line)) {
                try {
                    const auto item = json::parse(line);
                    if (item.value("count_only", false)) {
                        const auto & text = item.at("prompt").get_ref<const std::string &>();
                        const int32_t count = -llama_tokenize(
                            vocab, text.data(), static_cast<int32_t>(text.size()), nullptr, 0, true, true
                        );
                        require(count > 0, "invalid token count");
                        write_json({{"token_count", count}});
                        continue;
                    }
                    const int requested = item.at("budget");
                    require(requested > 0 && requested < 65536, "bad budget");
                    const auto & prompt_text = item.at("prompt").get_ref<const std::string &>();
                    const auto prompt = tokenize(runtime.get(), prompt_text, 65536 - requested);
                    const bool reference = item.at("reference");
                    auto boundary = normal_boundary;
                    boundary.fixed_length = item.value("fixed_length", false);

                    uint64_t fingerprint = 14695981039346656037ull;
                    for (const auto id : prompt) {
                        fingerprint ^= static_cast<uint32_t>(id);
                        fingerprint *= 1099511628211ull;
                    }

                    {
                        std::lock_guard<std::mutex> lock(memory.lock);
                        memory.mib = 0.0;
                    }

                    const auto start = Clock::now();
                    double first = -1.0;
                    const TokenObserver progress = [&](const auto & tokens) {
                        const std::size_t count = tokens.size();
                        const bool need_first = (first < 0.0);
                        const bool need_progress = (count != 0u) && ((count & 1023u) == 0u);
                        if (!need_first && !need_progress) {
                            return true;
                        }
                        const double sec = std::chrono::duration<double>(Clock::now() - start).count();
                        if (need_first) {
                            first = sec;
                        }
                        if (need_progress) {
                            progress_msg["progress"] = count;
                            progress_msg["seconds"] = sec;
                            write_json(progress_msg);
                        }
                        return true;
                    };

                    auto result = reference
                        ? full_context(runtime.get(), prompt, requested, 8, nullptr, boundary, progress)
                        : runtime.generate(prompt, requested, 8, nullptr, boundary, progress);
                    const double total_seconds = std::chrono::duration<double>(Clock::now() - start).count();
                    double kv_mib = 0.0;
                    {
                        std::lock_guard<std::mutex> lock(memory.lock);
                        kv_mib = memory.mib;
                    }
                    result["seconds"] = total_seconds;
                    result["first_seconds"] = first < 0.0 ? json(nullptr) : json(first);
                    result["input_tokens"] = prompt.size();
                    result["input_id_fingerprint"] = fingerprint;
                    result["output_tokens"] = result.at("tokens").size();
                    result["kv_allocations_mib_sum"] = kv_mib;
                    write_json(result);
                } catch (const std::exception & e) {
                    write_json({{"error", e.what()}});
                }
            }
            llama_log_set(nullptr, nullptr);
        }
        llama_backend_free();
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
