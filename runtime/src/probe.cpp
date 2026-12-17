#include <algorithm>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <thread>
#define main shino_worker_main
#include "convert_unlock.cpp"
#undef main
using Clock = std::chrono::steady_clock;
struct Memory { std::mutex lock; double mib = 0; int previous = 0; };
static void log_line(enum ggml_log_level, const char * line, void * data) {
    auto & state = *static_cast<Memory *>(data);
    std::string_view view(line);
    std::lock_guard<std::mutex> lock(state.lock);
    auto at = view.find("KV buffer size =");
    if (at == std::string_view::npos || view.find("CUDA") == std::string_view::npos) return;
    double size = 0;
    if (std::sscanf(line + at, "KV buffer size = %lf", &size) == 1) state.mib += size;
}
int main(int argc, char ** argv) {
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
            const int threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
            write_json({{"ready",true}});
            std::string line;
            while (std::getline(std::cin,line)) {
                try {
                    const auto item = json::parse(line);
                    if (item.value("count_only", false)) {
                        const auto text = item.at("prompt").get<std::string>();
                        auto count = -llama_tokenize(vocab, text.data(), text.size(), nullptr, 0, true, true);
                        require(count > 0, "invalid token count");
                        write_json({{"token_count", count}});
                        continue;
                    }
                    const int requested = item.at("budget");
                    require(requested > 0 && requested < 65536, "bad budget");
                    const auto prompt = tokenize(runtime.get(), item.at("prompt").get<std::string>(), 65536-requested);
                    const bool reference = item.at("reference");
                    auto boundary = normal_boundary;
                    boundary.fixed_length = item.value("fixed_length", false);
                    uint64_t fingerprint = 14695981039346656037ull;
                    for (const auto id : prompt) {
                        fingerprint ^= static_cast<uint32_t>(id);
                        fingerprint *= 1099511628211ull;
                    }
                    memory.mib = 0;
                    const auto start = Clock::now();
                    double first = -1;
                    const TokenObserver progress = [&](const auto & tokens) {
                        const double sec = std::chrono::duration<double>(Clock::now()-start).count();
                        if (first < 0) first = sec;
                        if (tokens.size()%1024==0) write_json({{"progress",tokens.size()},{"seconds",sec}});
                        return true;
                    };
                    auto result = reference
                        ? full_context(runtime.get(), prompt, requested, threads, nullptr, boundary, progress)
                        : runtime.generate(prompt, requested, threads, nullptr, boundary, progress);
                    result["seconds"] = std::chrono::duration<double>(Clock::now()-start).count();
                    result["first_seconds"] = first < 0 ? json(nullptr) : json(first);
                    result["input_tokens"] = prompt.size();
                    result["input_id_fingerprint"] = fingerprint;
                    result["output_tokens"] = result.at("tokens").size();
                    result["kv_allocations_mib_sum"] = memory.mib;
                    write_json(result);
                } catch(const std::exception & e) { write_json({{"error",e.what()}}); }
            }
            llama_log_set(nullptr,nullptr);
        }
        llama_backend_free();
    } catch (const std::exception & e) { std::cerr << e.what() << '\n'; return 1; }
    return 0;
}
