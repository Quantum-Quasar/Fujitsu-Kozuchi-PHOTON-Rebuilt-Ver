#include <chrono>
#include <cstdio>
#include <mutex>
#define main shino_worker_main
#include "convert_unlock.cpp"
#undef main
using Clock = std::chrono::steady_clock;
struct Memory { std::mutex lock; double mib = 0; int previous = 0; };
static void log_line(enum ggml_log_level, const char * line, void * data) {
    std::string_view view(line);
    auto at = view.find("KV buffer size =");
    if (at == std::string_view::npos || view.find("CUDA") == std::string_view::npos) return;
    double size = 0;
    if (std::sscanf(line + at, "KV buffer size = %lf", &size) == 1) {
        auto & state = *static_cast<Memory *>(data);
        std::lock_guard<std::mutex> lock(state.lock);
        state.mib += size;
    }
}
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
                llama_token id;
                require(llama_tokenize(vocab, s.data(), s.size(), &id, 1, false, true) == 1, "missing marker");
                return id;
            };
            const TextBoundary normal_boundary{token("<|end_message|>"), token("<|content_thinking|>"), token("<|content_text|>")};
            write_json({{"ready",true}});
            std::string line;
            while (std::getline(std::cin,line)) {
                try {
                    const auto item = json::parse(line);
                    if (item.value("count_only", false)) {
                        const auto & text = item.at("prompt").get_ref<const std::string &>();
                        auto count = -llama_tokenize(vocab, text.data(), text.size(), nullptr, 0, true, true);
                        require(count > 0, "invalid token count");
                        write_json({{"token_count", count}});
                        continue;
                    }
                    const int requested = item.at("budget");
                    require(requested > 0 && requested < 65536, "bad budget");
                    const auto & prompt_text = item.at("prompt").get_ref<const std::string &>();
                    const auto prompt = tokenize(runtime.get(), prompt_text, 65536-requested);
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
                        memory.mib = 0;
                    }
                    const auto start = Clock::now();
                    double first = -1;
                    const TokenObserver progress = [&](const auto & tokens) {
                        const size_t n = tokens.size();
                        if (__builtin_expect(first < 0 || (n & 1023) == 0, 0)) {
                            const double sec = std::chrono::duration<double>(Clock::now()-start).count();
                            if (first < 0) first = sec;
                            if ((n & 1023) == 0) write_json({{"progress",n},{"seconds",sec}});
                        }
                        return true;
                    };
                    auto result = reference
                        ? full_context(runtime.get(), prompt, requested, 8, nullptr, boundary, progress)
                        : runtime.generate(prompt, requested, 8, nullptr, boundary, progress);
                    result["seconds"] = std::chrono::duration<double>(Clock::now()-start).count();
                    result["first_seconds"] = first < 0 ? json(nullptr) : json(first);
                    result["input_tokens"] = prompt.size();
                    result["input_id_fingerprint"] = fingerprint;
                    result["output_tokens"] = result.at("tokens").size();
                    {
                        std::lock_guard<std::mutex> lock(memory.lock);
                        result["kv_allocations_mib_sum"] = memory.mib;
                    }
                    write_json(result);
                } catch(const std::exception & e) { write_json({{"error",e.what()}}); }
            }
            llama_log_set(nullptr,nullptr);
        }
        llama_backend_free();
    } catch (const std::exception & e) { std::cerr << e.what() << '\n'; return 1; }
    return 0;
}
