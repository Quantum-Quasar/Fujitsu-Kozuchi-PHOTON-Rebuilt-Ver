#include "gguf.h"
#include "ggml-backend.h"
#include "llama.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <regex>
#ifdef _MSC_VER
#include <intrin.h>
#endif
#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

using json = nlohmann::json;
namespace fs = std::filesystem;

// The index of the lowest set bit of a nonzero value, on compilers with and without __builtin_ctz.
static unsigned lowest_bit(uint32_t value) {
#ifdef _MSC_VER
    unsigned long index;
    _BitScanForward(&index, value);
    return static_cast<unsigned>(index);
#else
    return static_cast<unsigned>(__builtin_ctz(value));
#endif
}

static unsigned lowest_bit(uint64_t value) {
#ifdef _MSC_VER
    unsigned long index;
    _BitScanForward64(&index, value);
    return static_cast<unsigned>(index);
#else
    return static_cast<unsigned>(__builtin_ctzll(value));
#endif
}

// Set by --device gpu: the GPU may be any backend's (CUDA first), not CUDA's alone.
static bool any_gpu = false;

static constexpr const char * format = "inkling2-photon-verified-v4";
static constexpr const char * hiergen_format = "inkling2-photon-hiergen-v5";
static constexpr const char * portable_format = "photon-hiergen-portable-v1";
static constexpr const char * retrofit_format = "inkling2-photon-retrofit-v1";
static constexpr const char * retrofit_pooling_format = "inkling2-photon-retrofit-v2";
static constexpr const char * retrofit_split_pooling_format = "inkling2-photon-retrofit-v3";
static constexpr const char * reuse_format = "inkling2-photon-reuse-v3";
static constexpr const char * previous_format = "inkling2-photon-reuse-v2";
static constexpr int draft_tokens = 16;

static void require(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

static int argument(const char * value, int min, int max) {
    size_t consumed = 0;
    const int number = std::stoi(value, &consumed);
    require(value[consumed] == '\0' && number >= min && number <= max,
            "integer argument outside the supported range");
    return number;
}

// Read only the GGUF directory. Each embedding row is read on demand from the
// same file that supplies the original quantized MoE and attention tensors.
class Weights {
public:
    explicit Weights(const fs::path & path, bool portable = false)
        : path(fs::canonical(path)), file(this->path, std::ios::binary) {
        require(bool(file), "could not open GGUF");
        std::unique_ptr<gguf_context, decltype(&gguf_free)> header(
            gguf_init_from_file(this->path.u8string().c_str(), {true, nullptr}), gguf_free);
        require(bool(header), "could not read GGUF metadata");
        const auto arch_key = gguf_find_key(header.get(), "general.architecture");
        require(arch_key >= 0 && gguf_get_kv_type(header.get(), arch_key) == GGUF_TYPE_STRING,
                "missing GGUF architecture");
        const std::string architecture = gguf_get_val_str(header.get(), arch_key);
        inkling_input = architecture == "inkling2_loop";
        require(portable || inkling_input,
                "this runtime expects the Unlock GGUF in inkling2_loop layout");
        const auto index = gguf_find_tensor(header.get(), "token_embd.weight");
        require(index >= 0, "GGUF has no token embedding");
        token_conditioned = gguf_find_tensor(header.get(), "per_layer_token_embd.weight") >= 0;
        const auto * shape = gguf_get_tensor_ne(header.get(), index);
        require(shape[0] > 0 && shape[0] <= 16384 && shape[1] > 0 &&
                    shape[2] == 1 && shape[3] == 1, "unsupported token embedding shape");
        if (inkling_input) {
            require(shape[0] == 2304 && shape[1] >= 200058,
                    "unexpected Inkling 2 Mini token embedding shape");
        }
        width = static_cast<int>(shape[0]);
        rows = shape[1];
        embedding_type = gguf_get_tensor_type(header.get(), index);
        offset = gguf_get_data_offset(header.get()) + gguf_get_tensor_offset(header.get(), index);
        row_bytes = ggml_row_size(embedding_type, width);
        const auto file_size = fs::file_size(this->path);
        require(offset <= file_size && static_cast<uint64_t>(rows) <= (file_size - offset) / row_bytes,
                "embedding rows extend beyond GGUF");
        for (int layer = 0; inkling_input && layer < 24; ++layer) {
            const std::string prefix = "blk." + std::to_string(layer) + ".";
            for (const char * name : {"ffn_gate_inp.weight", "ffn_gate_up_exps.weight",
                                      "ffn_down_exps.weight"}) {
                const auto tensor = gguf_find_tensor(header.get(), (prefix + name).c_str());
                require(tensor >= 0, "missing learned MoE tensor");
                const auto * moeshape = gguf_get_tensor_ne(header.get(), tensor);
                const bool router = std::strcmp(name, "ffn_gate_inp.weight") == 0;
                require((router ? moeshape[1] : moeshape[2]) == 128,
                        "unexpected Inkling 2 Mini MoE shape");
            }
        }
        identity = {{"path", this->path.u8string()}, {"bytes", file_size},
                    {"architecture", architecture}, {"width", width},
                    {"tensor_count", gguf_get_n_tensors(header.get())},
                    {"embedding_type", ggml_type_name(embedding_type)},
                    {"embedding_offset", offset}, {"embedding_rows", rows}};
        embedding_to_float = embedding_type == GGML_TYPE_F32
            ? nullptr : ggml_get_type_traits(embedding_type)->to_float;
        require(embedding_type == GGML_TYPE_F32 || embedding_to_float != nullptr,
                "unsupported token embedding quantization");
#ifndef _WIN32
        mapped_fd = ::open(this->path.c_str(), O_RDONLY);
        if (mapped_fd >= 0) {
            void * ptr = ::mmap(nullptr, static_cast<size_t>(file_size), PROT_READ, MAP_PRIVATE, mapped_fd, 0);
            if (ptr != MAP_FAILED) {
                mapped_base = static_cast<const uint8_t *>(ptr);
                mapped_size = static_cast<size_t>(file_size);
            } else {
                ::close(mapped_fd);
                mapped_fd = -1;
            }
        }
#endif
    }

    void embedding_into(llama_token token, float * dst) {
        require(token >= 0 && token < rows, "token outside the GGUF embedding table");
        const size_t pos = offset + row_bytes * static_cast<size_t>(token);
        const void * src = nullptr;
        if (mapped_base != nullptr) {
            src = mapped_base + pos;
        } else {
            if (encoded_scratch.size() < row_bytes) {
                encoded_scratch.resize(row_bytes);
            }
            file.seekg(static_cast<std::streamoff>(pos));
            require(bool(file.read(encoded_scratch.data(), row_bytes)), "could not read token embedding");
            src = encoded_scratch.data();
        }
        if (embedding_type == GGML_TYPE_F32) {
            std::memcpy(dst, src, row_bytes);
        } else {
            embedding_to_float(src, dst, width);
        }
    }

    std::vector<float> embedding(llama_token token) {
        std::vector<float> result(width);
        embedding_into(token, result.data());
        return result;
    }

    void normalized_embedding_into(llama_token token, float * dst) {
        if (!inkling_input) {
            embedding_into(token, dst);
            return;
        }
        ensure_embedding_norm();
        embedding_into(token, dst);
        double squared = 0.0;
        for (int column = 0; column < width; ++column) {
            squared += static_cast<double>(dst[column] * dst[column]);
        }
        const auto inverse_rms = 1.0f / std::sqrt(static_cast<float>(squared / width) + embedding_epsilon);
        for (int column = 0; column < width; ++column) {
            dst[column] = dst[column] * inverse_rms * embedding_norm[column];
        }
    }

    std::vector<float> normalized_embedding(llama_token token) {
        std::vector<float> row(width);
        normalized_embedding_into(token, row.data());
        return row;
    }

    void ensure_embedding_norm() {
        if (embedding_norm.empty()) {
            std::unique_ptr<gguf_context, decltype(&gguf_free)> header(
                gguf_init_from_file(path.u8string().c_str(), {true, nullptr}), gguf_free);
            require(bool(header), "could not read token normalization metadata");
            const auto norm = gguf_find_tensor(header.get(), "token_embd_norm.weight");
            const auto eps = gguf_find_key(header.get(), "inkling2_loop.attention.layer_norm_rms_epsilon");
            require(norm >= 0 && gguf_get_tensor_ne(header.get(), norm)[0] == width &&
                        gguf_get_tensor_ne(header.get(), norm)[1] == 1 &&
                        eps >= 0 && gguf_get_kv_type(header.get(), eps) == GGUF_TYPE_FLOAT32,
                    "invalid source token normalization");
            const auto type = gguf_get_tensor_type(header.get(), norm);
            std::vector<char> data(ggml_row_size(type, width));
            file.seekg(gguf_get_data_offset(header.get()) + gguf_get_tensor_offset(header.get(), norm));
            require(bool(file.read(data.data(), data.size())), "could not read source token normalization");
            embedding_norm.resize(width);
            if (type == GGML_TYPE_F32) {
                std::memcpy(embedding_norm.data(), data.data(), data.size());
            } else {
                const auto convert = ggml_get_type_traits(type)->to_float;
                require(convert != nullptr, "unsupported source token normalization type");
                convert(data.data(), embedding_norm.data(), width);
            }
            embedding_epsilon = gguf_get_val_f32(header.get(), eps);
            require(std::isfinite(embedding_epsilon) && embedding_epsilon > 0,
                    "invalid source token normalization epsilon");
        }
    }

    ~Weights() {
        if (out_graph_ctx) ggml_free(out_graph_ctx);
        if (out_galloc) ggml_gallocr_free(out_galloc);
        if (out_buffer) ggml_backend_buffer_free(out_buffer);
        if (out_ctx) ggml_free(out_ctx);
        if (out_backend) ggml_backend_free(out_backend);
#ifndef _WIN32
        if (mapped_base != nullptr) {
            ::munmap(const_cast<uint8_t *>(mapped_base), mapped_size);
        }
        if (mapped_fd >= 0) {
            ::close(mapped_fd);
        }
#endif
    }

    std::vector<std::vector<float>> project_logits(const std::vector<float> & hiddens,
                                                   int count, int vocabulary, int threads) {
        require(count > 0 && hiddens.size() == static_cast<size_t>(count) * width,
                "invalid MTP hidden batch size");
        ensure_output_projection(prefer_gpu_projection);
        require(vocabulary > 0 && vocabulary <= out_rows, "output projection vocabulary mismatch");
        if (out_set_n_threads && out_threads != threads) {
            out_set_n_threads(out_backend, threads);
            out_threads = threads;
        }
        if (out_graph_count != count) {
            if (out_graph_ctx) {
                ggml_free(out_graph_ctx);
                out_graph_ctx = nullptr;
            }
            out_graph_meta.assign(ggml_tensor_overhead() * 8 + ggml_graph_overhead(), 0);
            ggml_init_params gparams{out_graph_meta.size(), out_graph_meta.data(), true};
            out_graph_ctx = ggml_init(gparams);
            require(out_graph_ctx != nullptr, "could not allocate MTP projection graph context");
            out_input = ggml_new_tensor_2d(out_graph_ctx, GGML_TYPE_F32, width, count);
            ggml_set_input(out_input);
            out_logits = ggml_mul_mat(out_graph_ctx, out_weight, out_input);
            if (out_bias) {
                out_logits = ggml_add(out_graph_ctx, out_logits, out_bias);
            }
            ggml_set_output(out_logits);
            out_graph = ggml_new_graph(out_graph_ctx);
            ggml_build_forward_expand(out_graph, out_logits);
            require(ggml_gallocr_alloc_graph(out_galloc, out_graph),
                    "could not allocate MTP projection compute graph");
            out_graph_count = count;
        }
        ggml_backend_tensor_set(out_input, hiddens.data(), 0,
                                static_cast<size_t>(count) * width * sizeof(float));
        require(ggml_backend_graph_compute(out_backend, out_graph) == GGML_STATUS_SUCCESS,
                "MTP output projection compute failed");
        out_flat.resize(static_cast<size_t>(count) * out_rows);
        ggml_backend_tensor_get(out_logits, out_flat.data(), 0, out_flat.size() * sizeof(float));
        std::vector<std::vector<float>> result;
        result.reserve(count);
        for (int i = 0; i < count; ++i) {
            const float * row = out_flat.data() + static_cast<size_t>(i) * out_rows;
            result.emplace_back(row, row + vocabulary);
        }
        return result;
    }

    fs::path path;
    int width = 0;
    bool token_conditioned = false;
    bool prefer_gpu_projection = false;
    json identity;

private:
    void ensure_output_projection(bool prefer_gpu) {
        if (out_weight) {
            return;
        }
        std::unique_ptr<gguf_context, decltype(&gguf_free)> header(
            gguf_init_from_file(path.u8string().c_str(), {true, nullptr}), gguf_free);
        require(bool(header), "could not read GGUF metadata for MTP output projection");
        int64_t index = gguf_find_tensor(header.get(), "output.weight");
        if (index < 0) {
            index = gguf_find_tensor(header.get(), "token_embd.weight");
        }
        require(index >= 0, "GGUF has neither output.weight nor token_embd.weight");
        const auto * shape = gguf_get_tensor_ne(header.get(), index);
        require(shape[0] == width && shape[1] > 0 && shape[2] == 1 && shape[3] == 1,
                "unsupported output projection shape");
        const ggml_type w_type = gguf_get_tensor_type(header.get(), index);
        out_rows = shape[1];
        const size_t data_offset = gguf_get_data_offset(header.get());
        const size_t w_offset = data_offset + gguf_get_tensor_offset(header.get(), index);
        const size_t w_bytes = ggml_row_size(w_type, width) * static_cast<size_t>(out_rows);
        const auto file_size = fs::file_size(path);
        require(w_offset <= file_size && w_bytes <= file_size - w_offset,
                "output projection tensor extends beyond GGUF");

        const int64_t bias_index = gguf_find_tensor(header.get(), "output.bias");
        size_t bias_offset = 0;
        size_t bias_bytes = 0;
        ggml_type bias_type = GGML_TYPE_F32;
        if (bias_index >= 0) {
            const auto * bshape = gguf_get_tensor_ne(header.get(), bias_index);
            require(bshape[0] == out_rows && bshape[1] == 1 && bshape[2] == 1 && bshape[3] == 1,
                    "unsupported output.bias shape");
            bias_type = gguf_get_tensor_type(header.get(), bias_index);
            bias_offset = data_offset + gguf_get_tensor_offset(header.get(), bias_index);
            bias_bytes = ggml_row_size(bias_type, out_rows);
            require(bias_offset <= file_size && bias_bytes <= file_size - bias_offset,
                    "output bias tensor extends beyond GGUF");
        }

        ggml_backend_dev_t dev = nullptr;
        if (prefer_gpu) {
            dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
            if (dev != nullptr) {
                out_backend = ggml_backend_dev_init(dev, nullptr);
            }
        }
        if (out_backend == nullptr) {
            dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            require(dev != nullptr, "CPU ggml backend unavailable for MTP output projection");
            out_backend = ggml_backend_dev_init(dev, nullptr);
            require(out_backend != nullptr, "could not initialize CPU ggml backend for MTP");
        }
        if (ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev)) {
            out_set_n_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
        }
        out_galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(out_backend));
        require(out_galloc != nullptr, "could not initialize MTP graph allocator");

        ggml_init_params wparams{ggml_tensor_overhead() * 4, nullptr, true};
        out_ctx = ggml_init(wparams);
        require(out_ctx != nullptr, "could not initialize MTP weight context");
        out_weight = ggml_new_tensor_2d(out_ctx, w_type, width, out_rows);
        if (bias_index >= 0) {
            out_bias = ggml_new_tensor_1d(out_ctx, bias_type, out_rows);
        }
        out_buffer = ggml_backend_alloc_ctx_tensors(out_ctx, out_backend);
        require(out_buffer != nullptr, "could not allocate MTP output projection weights");

        const auto load_tensor = [&](ggml_tensor * tensor, size_t file_offset, size_t total_bytes) {
            file.clear();
            file.seekg(static_cast<std::streamoff>(file_offset));
            constexpr size_t chunk_bytes = 4 * 1024 * 1024;
            std::vector<uint8_t> staging(std::min(total_bytes, chunk_bytes));
            size_t copied = 0;
            while (copied < total_bytes) {
                const size_t step_bytes = std::min(staging.size(), total_bytes - copied);
                require(bool(file.read(reinterpret_cast<char *>(staging.data()), step_bytes)),
                        "could not read GGUF output projection weights");
                ggml_backend_tensor_set(tensor, staging.data(), copied, step_bytes);
                copied += step_bytes;
            }
        };
        load_tensor(out_weight, w_offset, w_bytes);
        if (out_bias) {
            load_tensor(out_bias, bias_offset, bias_bytes);
        }
    }

    bool inkling_input = false;
    std::ifstream file;
    std::vector<float> embedding_norm;
    float embedding_epsilon = 0.0f;
    int64_t rows = 0;
    size_t offset = 0;
    size_t row_bytes = 0;
    ggml_type embedding_type{};
    ggml_to_float_t embedding_to_float = nullptr;
    std::vector<char> encoded_scratch;
    const uint8_t * mapped_base = nullptr;
    size_t mapped_size = 0;
    int mapped_fd = -1;
    ggml_backend_t out_backend = nullptr;
    ggml_backend_set_n_threads_t out_set_n_threads = nullptr;
    ggml_gallocr_t out_galloc = nullptr;
    ggml_context * out_ctx = nullptr;
    ggml_backend_buffer_t out_buffer = nullptr;
    ggml_tensor * out_weight = nullptr;
    ggml_tensor * out_bias = nullptr;
    int64_t out_rows = 0;
    int out_threads = 0;
    std::vector<uint8_t> out_graph_meta;
    ggml_context * out_graph_ctx = nullptr;
    ggml_cgraph * out_graph = nullptr;
    ggml_tensor * out_input = nullptr;
    ggml_tensor * out_logits = nullptr;
    int out_graph_count = 0;
    std::vector<float> out_flat;
};

using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;

struct GpuOptions {
    bool gpu = false;
    int gpu_layers = -1;
    int main_gpu = 0;
    llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER;
    bool tensor_split_set = false;
    std::vector<float> tensor_split;
};

static std::vector<ggml_backend_dev_t> cuda_devices() {
    std::vector<ggml_backend_dev_t> devices;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        const auto device = ggml_backend_dev_get(i);
        if (std::string(ggml_backend_dev_name(device)).rfind("CUDA", 0) == 0) {
            devices.push_back(device);
        }
    }
    return devices;
}

struct ModelLayout {
    int physical_layers = 0;
    int logical_layers = 0;
    std::vector<size_t> layer_bytes;
    size_t output_bytes = 0;
};

static size_t tensor_bytes(const gguf_context * header, int64_t index) {
    const auto * shape = gguf_get_tensor_ne(header, index);
    return ggml_row_size(gguf_get_tensor_type(header, index), shape[0]) *
        static_cast<size_t>(shape[1]) * static_cast<size_t>(shape[2]) * static_cast<size_t>(shape[3]);
}

// Read the tensor sizes needed to place physical layers on the visible GPUs.
static ModelLayout model_layout(const fs::path & path) {
    std::unique_ptr<gguf_context, decltype(&gguf_free)> header(
        gguf_init_from_file(path.u8string().c_str(), {true, nullptr}), gguf_free);
    require(bool(header), "could not read GGUF metadata");
    const auto architecture_key = gguf_find_key(header.get(), "general.architecture");
    require(architecture_key >= 0 && gguf_get_kv_type(header.get(), architecture_key) == GGUF_TYPE_STRING,
            "missing GGUF architecture");
    const std::string architecture = gguf_get_val_str(header.get(), architecture_key);
    const auto count_key = gguf_find_key(header.get(), (architecture + ".block_count").c_str());
    require(count_key >= 0 && gguf_get_kv_type(header.get(), count_key) == GGUF_TYPE_UINT32,
            "missing GGUF block count");
    const int physical = static_cast<int>(gguf_get_val_u32(header.get(), count_key));
    require(physical > 0 && physical <= 4096, "invalid GGUF block count");
    ModelLayout layout;
    layout.physical_layers = physical;
    layout.logical_layers = physical;
    if (architecture == "inkling2_loop") {
        // The loop architecture repeats a core of physical blocks as extra cache slots.
        uint32_t passes = 0, begin = 0, end = 0;
        const auto loop_value = [&](const char * suffix, uint32_t & value) {
            const auto key = gguf_find_key(header.get(), (architecture + suffix).c_str());
            if (key < 0) return false;
            require(gguf_get_kv_type(header.get(), key) == GGUF_TYPE_UINT32,
                    "invalid GGUF loop metadata");
            value = gguf_get_val_u32(header.get(), key);
            return true;
        };
        require(loop_value(".loop.count", passes) && loop_value(".loop.start", begin) &&
                    loop_value(".loop.end", end) && passes >= 1 && begin < end &&
                    end <= static_cast<uint32_t>(physical),
                "invalid GGUF loop metadata");
        layout.logical_layers = physical + static_cast<int>((passes - 1) * (end - begin));
    }
    layout.layer_bytes.assign(physical, 0);
    for (int64_t index = 0; index < gguf_get_n_tensors(header.get()); ++index) {
        const char * name = gguf_get_tensor_name(header.get(), index);
        if (name == nullptr) continue;
        const size_t bytes = tensor_bytes(header.get(), index);
        if (std::strncmp(name, "blk.", 4) == 0) {
            char * stop = nullptr;
            const long layer = std::strtol(name + 4, &stop, 10);
            if (stop != name + 4 && *stop == '.' && layer >= 0 && layer < physical) {
                layout.layer_bytes[static_cast<size_t>(layer)] += bytes;
            }
        } else if (std::strncmp(name, "token_embd", 10) != 0 &&
                   std::strncmp(name, "per_layer_token_embd", 20) != 0) {
            // llama.cpp keeps the input embedding on the CPU and the output on the last GPU.
            layout.output_bytes += bytes;
        }
    }
    return layout;
}

// llama.cpp splits logical layers, but loop architectures expand a few physical
// blocks into many logical cache slots. A plain free-memory split would put
// every weight tensor on the first GPU, so pick a physical layer boundary that
// fits the visible GPU memory instead.
static std::vector<float> automatic_tensor_split(const ModelLayout & layout,
                                                 const std::vector<ggml_backend_dev_t> & devices) {
    const size_t count = devices.size();
    const int layers = layout.physical_layers;
    constexpr double reserve = 512.0 * 1024 * 1024;
    std::vector<double> usable(count);
    for (size_t i = 0; i < count; ++i) {
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(devices[i], &props);
        usable[i] = std::max(static_cast<double>(props.memory_free) - reserve, 1.0);
    }
    std::vector<double> prefix(layers + 1, 0.0);
    for (int i = 0; i < layers; ++i) {
        prefix[i + 1] = prefix[i] + static_cast<double>(layout.layer_bytes[i]);
    }
    const auto group_bytes = [&](size_t device, int begin, int end) {
        return prefix[end] - prefix[begin] +
            (device + 1 == count ? static_cast<double>(layout.output_bytes) : 0.0);
    };
    const double unset = std::numeric_limits<double>::lowest();
    std::vector<std::vector<double>> best(count + 1, std::vector<double>(layers + 1, unset));
    std::vector<std::vector<int>> cut(count + 1, std::vector<int>(layers + 1, -1));
    best[0][0] = std::numeric_limits<double>::max();
    for (size_t device = 1; device <= count; ++device) {
        for (int end = 0; end <= layers; ++end) {
            for (int begin = 0; begin <= end; ++begin) {
                if (best[device - 1][begin] == unset) continue;
                const double score = std::min(best[device - 1][begin],
                    usable[device - 1] - group_bytes(device - 1, begin, end));
                if (score > best[device][end]) {
                    best[device][end] = score;
                    cut[device][end] = begin;
                }
            }
        }
    }
    std::vector<int> ends(count, 0);
    int end = layers;
    for (size_t device = count; device > 0; --device) {
        ends[device - 1] = end;
        end = cut[device][end];
    }
    require(end == 0, "could not split the model across the visible GPUs");
    const double active = layout.logical_layers + 1.0;
    std::vector<float> weights(count, 0.0f);
    double previous = 0.0;
    for (size_t device = 0; device + 1 < count; ++device) {
        const double boundary = ends[device] / active;
        weights[device] = static_cast<float>(boundary - previous);
        previous = boundary;
    }
    weights[count - 1] = static_cast<float>(1.0 - previous);
    return weights;
}

static Model load_model(const fs::path & path, const GpuOptions & options = {}) {
    auto params = llama_model_default_params();
    std::vector<ggml_backend_dev_t> devices;
    std::vector<float> tensor_split;
    if (options.gpu) {
        devices = cuda_devices();
        if (devices.empty() && any_gpu) {
            // With --device gpu and no CUDA device, take the first other GPU (Vulkan, for one), integrated ones included.
            ggml_backend_dev_t fallback = nullptr;
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                const auto device = ggml_backend_dev_get(i);
                const auto type = ggml_backend_dev_type(device);
                if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                    fallback = device;
                    break;
                }
            }
            if (fallback) devices.push_back(fallback);
        }
        require(!devices.empty() && llama_supports_gpu_offload(),
                any_gpu ? "PHOTON requires a visible GPU" : "PHOTON requires a visible CUDA GPU");
        require(!options.tensor_split_set || options.tensor_split.size() <= devices.size(),
                "tensor split has more weights than visible GPUs");
        if (options.split_mode == LLAMA_SPLIT_MODE_ROW) {
            for (const auto device : devices) {
                const auto reg = ggml_backend_dev_backend_reg(device);
                require(reg && ggml_backend_reg_get_proc_address(reg, "ggml_backend_split_buffer_type"),
                        "--split-mode row is not supported by this GPU backend; use layer or none");
            }
        }
        std::vector<float> weights = options.tensor_split;
        if (!options.tensor_split_set && options.gpu_layers == -1 &&
            options.split_mode == LLAMA_SPLIT_MODE_LAYER && devices.size() >= 2) {
            const ModelLayout layout = model_layout(path);
            // Standard layer stacks use llama.cpp's own free-memory split.
            if (layout.logical_layers != layout.physical_layers) {
                weights = automatic_tensor_split(layout, devices);
            }
        }
        if (!weights.empty()) {
            // llama.cpp borrows llama_max_devices() values, including zero padding.
            tensor_split.assign(llama_max_devices(), 0.0f);
            std::copy(weights.begin(), weights.end(), tensor_split.begin());
            params.tensor_split = tensor_split.data();
        }
        params.split_mode = options.split_mode;
        params.main_gpu = options.main_gpu;
    }
    // An explicit empty device list keeps CPU mode from auto-selecting GPUs.
    devices.push_back(nullptr);
    params.devices = devices.data();
    params.n_gpu_layers = options.gpu ? options.gpu_layers : 0;
    params.load_mode = LLAMA_LOAD_MODE_MMAP;
    params.use_extra_bufts = false;
    Model model(llama_model_load_from_file(path.u8string().c_str(), params), llama_model_free);
    require(bool(model), "llama.cpp could not load the original Unlock model");
    return model;
}

class Session {
public:
    Session(llama_model * model, int limit, int threads, bool embeddings = true, uint32_t max_outputs = 0,
            int rollback = 0, bool compact_kv = false, ggml_backend_sched_eval_callback callback = nullptr,
            void * callback_data = nullptr)
        : ctx(nullptr, llama_free), batch(nullptr, llama_batch_ext_free) {
        width = llama_model_n_embd_inp(model);
        embeddings_enabled = embeddings;
        use_projected_hidden = embeddings && llama_model_n_embd_out(model) != width;
        capture_projected_hidden = use_projected_hidden;
        auto params = llama_context_default_params();
        params.n_ctx = limit;
        params.n_batch = std::min(limit, 512);
        params.n_ubatch = params.n_batch;
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
        params.n_outputs_max = max_outputs;
        params.n_threads = params.n_threads_batch = threads;
        params.n_rs_seq = rollback;
        if (compact_kv) {
            params.type_k = GGML_TYPE_Q8_0;
            params.type_v = GGML_TYPE_Q8_0;
        }
        params.embeddings = embeddings && !use_projected_hidden;
        params.pooling_type = LLAMA_POOLING_TYPE_NONE;
        require(!use_projected_hidden || !callback, "projected hidden extraction already uses the backend callback");
        params.cb_eval = use_projected_hidden ? read_projected_hidden : callback;
        params.cb_eval_user_data = use_projected_hidden ? this : callback_data;
        ctx.reset(llama_init_from_model(model, params));
        require(bool(ctx) && llama_n_ctx(ctx.get()) >= static_cast<unsigned>(limit),
                "could not allocate Inkling context");
        batch.reset(llama_batch_ext_init(ctx.get()));
        require(bool(batch), "could not allocate Inkling batch");
        batch_size = params.n_batch;
    }

    void reset() {
        llama_memory_clear(llama_get_memory(ctx.get()), false);
        position = 0;
    }

    void synchronize() {
        llama_synchronize(ctx.get());
    }

    json state_footprint() const {
        return {{"positions", position}, {"capacity_positions", llama_n_ctx(ctx.get())},
                {"serialized_sequence_bytes", llama_state_seq_get_size(ctx.get(), 0)}};
    }

    void step(llama_token token) {
        append(&token, 1);
    }

    void append(const llama_token * tokens, int count) {
        if (count <= 0) {
            return;
        }
        if (embeddings_enabled && count > 1) {
            if (!fast_prefill || !use_projected_hidden) {
                // Requesting native embeddings makes llama.cpp mark every token as an
                // output. Keep a single-token tail on sessions with a small output cap.
                capture_projected_hidden = false;
                llama_set_embeddings(ctx.get(), false);
                const int intermediate = count - 1;
                for (int start = 0; start < intermediate; start += batch_size) {
                    const int length = std::min(batch_size, intermediate - start);
                    llama_batch_ext_clear(batch.get());
                    for (int i = 0; i < length; ++i) {
                        attach(llama_batch_ext_add_token(batch.get(), 0, tokens[start + i]));
                    }
                    evaluate(length - 1);
                }
                capture_projected_hidden = use_projected_hidden;
                llama_set_embeddings(ctx.get(), !use_projected_hidden);
                llama_batch_ext_clear(batch.get());
                attach(llama_batch_ext_add_token(batch.get(), 0, tokens[count - 1]));
                evaluate(0);
                return;
            }
            for (int start = 0; start < count; start += batch_size) {
                const int length = std::min(batch_size, count - start);
                const bool is_last_chunk = (start + length == count);
                capture_projected_hidden = is_last_chunk && use_projected_hidden;
                llama_set_embeddings(ctx.get(), is_last_chunk && !use_projected_hidden);
                llama_batch_ext_clear(batch.get());
                for (int i = 0; i < length; ++i) {
                    attach(llama_batch_ext_add_token(batch.get(), 0, tokens[start + i]));
                }
                evaluate(length - 1);
            }
            return;
        }
        for (int start = 0; start < count; start += batch_size) {
            llama_batch_ext_clear(batch.get());
            const int length = std::min(batch_size, count - start);
            for (int i = 0; i < length; ++i) {
                attach(llama_batch_ext_add_token(batch.get(), 0, tokens[start + i]));
            }
            evaluate(length - 1);
        }
    }

    void append_draft(const llama_token * tokens, int count) {
        require(count > 0 && count <= batch_size, "invalid draft batch size");
        llama_batch_ext_clear(batch.get());
        for (int i = 0; i < count; ++i) {
            attach(llama_batch_ext_add_token(batch.get(), 0, tokens[i]));
            require(llama_batch_ext_set_output_logits(batch.get(), i, true), "could not request draft logits");
        }
        evaluate(count - 1);
    }

    std::vector<std::vector<float>> verify_batch(const llama_token * tokens, int count, int vocabulary) {
        append_draft(tokens, count);
        std::vector<std::vector<float>> result;
        result.reserve(count);
        for (int i = 0; i < count; ++i) {
            const float * scores = llama_get_logits_ith(ctx.get(), i);
            require(scores != nullptr, "runtime did not return verification batch logits");
            result.emplace_back(scores, scores + vocabulary);
        }
        return result;
    }

    bool truncate(llama_pos pos) {
        return discard_after(pos);
    }

    json teacher_rows(const std::vector<llama_token> & tokens, const std::vector<int> & positions,
                      int vocabulary, std::vector<float> & normalized) {
        json rows = json::array();
        size_t next = 0;
        for (int start = 0; start < static_cast<int>(tokens.size()) && next < positions.size();
             start += batch_size) {
            llama_batch_ext_clear(batch.get());
            const int length = std::min(batch_size, static_cast<int>(tokens.size()) - start);
            const size_t first = next;
            for (int i = 0; i < length; ++i) {
                attach(llama_batch_ext_add_token(batch.get(), 0, tokens[start + i]));
                if (next < positions.size() && positions[next] == start + i + 1) {
                    require(llama_batch_ext_set_output_logits(batch.get(), i, true),
                            "could not request teacher logits");
                    ++next;
                }
            }
            normalized.clear();
            evaluate(length - 1);
            const size_t output_rows = next - first + (next == first || positions[next - 1] != start + length);
            require(normalized.size() == output_rows * width, "unexpected native teacher state shape");
            for (size_t row = first; row < next; ++row) {
                const int offset = positions[row] - start - 1;
                const float * scores = llama_get_logits_ith(ctx.get(), offset);
                const float * hidden = normalized.data() + (row - first) * width;
                require(scores, "missing native teacher logits");
                rows.push_back({{"position", positions[row]},
                                {"logits", std::vector<float>(scores, scores + vocabulary)},
                                {"hidden", std::vector<float>(hidden, hidden + width)}});
            }
        }
        return rows;
    }

    bool discard_after(llama_pos first_rejected) {
        if (!llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, first_rejected, -1)) {
            return false;
        }
        position = first_rejected;
        return true;
    }

    void step(const std::vector<float> & state) {
        require(static_cast<int>(state.size()) == width, "latent width mismatch");
        llama_batch_ext_clear(batch.get());
        const llama_embd embedding{state.data(), 1, state.size()};
        attach(llama_batch_ext_add_embd(batch.get(), 0, embedding));
        evaluate(0);
    }

    void append_latents(const std::vector<std::vector<float>> & states) {
        require(!states.empty(), "empty latent batch");
        for (size_t begin = 0; begin < states.size(); begin += batch_size) {
            const size_t end = std::min(states.size(), begin + batch_size);
            llama_batch_ext_clear(batch.get());
            for (size_t index = begin; index < end; ++index) {
                const auto & row = states[index];
                require(static_cast<int>(row.size()) == width, "latent width mismatch");
                attach(llama_batch_ext_add_embd(batch.get(), 0, {row.data(), 1, row.size()}));
            }
            evaluate(static_cast<int>(end - begin - 1));
        }
    }

    void prefill_latents(const std::vector<std::vector<float>> & states, bool final_batch, bool return_hidden = true) {
        const int count = static_cast<int>(states.size());
        require(count > 0, "empty latent prefill batch");
        const bool single_output_tail = final_batch && (!fast_prefill || (return_hidden && !use_projected_hidden));
        const int batched = count - static_cast<int>(single_output_tail);
        for (int start = 0; start < batched; start += batch_size) {
            const int length = std::min(batch_size, batched - start);
            const bool is_last_chunk = final_batch && (start + length == count);
            capture_projected_hidden = is_last_chunk && use_projected_hidden && return_hidden;
            llama_set_embeddings(ctx.get(), is_last_chunk && return_hidden && !use_projected_hidden);
            llama_batch_ext_clear(batch.get());
            for (int i = 0; i < length; ++i) {
                const auto & state = states[start + i];
                require(static_cast<int>(state.size()) == width, "latent width mismatch");
                attach(llama_batch_ext_add_embd(batch.get(), 0, {state.data(), 1, state.size()}));
            }
            evaluate(length - 1);
        }
        embeddings_enabled = return_hidden;
        capture_projected_hidden = use_projected_hidden && return_hidden;
        llama_set_embeddings(ctx.get(), return_hidden && !use_projected_hidden);
        if (single_output_tail) {
            step(states.back());
        }
    }

    std::vector<float> hidden(int output_index = -1) {
        if (use_projected_hidden) {
            const int rows_captured = static_cast<int>(projected_hidden.size() / width);
            require(rows_captured > 0 && projected_hidden.size() == static_cast<size_t>(rows_captured) * width,
                    "backend did not expose a projected hidden state in the input embedding width");
            const int resolved = output_index < 0 ? rows_captured + output_index : output_index;
            require(resolved >= 0 && resolved < rows_captured, "projected hidden output index out of range");
            const float * row = projected_hidden.data() + static_cast<size_t>(resolved) * width;
            return {row, row + width};
        }
        const float * state = llama_get_embeddings_ith(ctx.get(), output_index);
        require(state != nullptr, "runtime did not return a token hidden state");
        return {state, state + width};
    }

    std::vector<float> logits(int vocabulary) {
        const float * state = llama_get_logits_ith(ctx.get(), -1);
        require(state != nullptr, "runtime did not return token logits");
        return {state, state + vocabulary};
    }

    llama_token sample(llama_sampler * sampler, int vocabulary, const std::vector<llama_token> & allowed,
                       int output_index = -1) {
        float * logits = llama_get_logits_ith(ctx.get(), output_index);
        require(logits != nullptr, "runtime did not return logits");
        if (!allowed.empty()) {
            std::vector<float> scores;
            scores.reserve(allowed.size());
            for (const auto token : allowed) {
                scores.push_back(logits[token]);
            }
            std::fill(logits, logits + vocabulary, -std::numeric_limits<float>::infinity());
            for (size_t i = 0; i < allowed.size(); ++i) {
                logits[allowed[i]] = scores[i];
            }
        }
        if (sampler) {
            return llama_sampler_sample(sampler, ctx.get(), output_index);
        }
        const auto * best = std::max_element(logits, logits + vocabulary);
        require(std::isfinite(*best), "model returned a non-finite logit");
        return static_cast<llama_token>(best - logits);
    }

    void append_early_abort(const llama_token * tokens, int count, bool & aborted_ok) {
        if (count <= 0) {
            return;
        }
        for (int start = 0; start < count; start += batch_size) {
            llama_batch_ext_clear(batch.get());
            const int length = std::min(batch_size, count - start);
            for (int i = 0; i < length; ++i) {
                attach(llama_batch_ext_add_token(batch.get(), 0, tokens[start + i]));
            }
            aborted_ok = false;
            require(llama_batch_ext_set_output_logits(batch.get(), length - 1, true),
                    "could not mark early-layer output");
            const int32_t rc = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
            require(rc == 0 || aborted_ok, "early-layer evaluation failed");
        }
    }

    llama_pos position = 0;
    bool fast_prefill = false;

private:
    static bool read_projected_hidden(ggml_tensor * tensor, bool ask, void * data) {
        auto & session = *static_cast<Session *>(data);
        const bool selected = session.capture_projected_hidden &&
            std::strcmp(ggml_get_name(tensor), "result_norm") == 0 &&
            tensor->type == GGML_TYPE_F32 && tensor->ne[0] == session.width &&
            tensor->ne[1] > 0 && tensor->ne[2] == 1 && tensor->ne[3] == 1 &&
            tensor->nb[0] == sizeof(float);
        if (ask) return selected;
        if (selected) {
            const size_t rows_captured = static_cast<size_t>(tensor->ne[1]);
            session.projected_hidden.resize(rows_captured * session.width);
            if (tensor->nb[1] == static_cast<size_t>(session.width) * sizeof(float)) {
                ggml_backend_tensor_get(tensor, session.projected_hidden.data(), 0,
                                        rows_captured * session.width * sizeof(float));
            } else {
                for (size_t row = 0; row < rows_captured; ++row) {
                    ggml_backend_tensor_get(tensor,
                                            session.projected_hidden.data() + row * session.width,
                                            row * tensor->nb[1],
                                            session.width * sizeof(float));
                }
            }
        }
        return true;
    }

    void attach(int index) {
        // Match llama.cpp text positions for M-RoPE embeddings. Scalar inputs read only p[0].
        const llama_pos p[4] = {position, position, position, 0};
        require(index >= 0 && llama_batch_ext_set_pos(batch.get(), index, p),
                "could not append input to the Inkling batch");
        ++position;
    }

    void evaluate(int last) {
        if (capture_projected_hidden) projected_hidden.clear();
        require(llama_batch_ext_set_output_logits(batch.get(), last, true) &&
                    llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0,
                "Inkling evaluation failed");
    }

    std::unique_ptr<llama_context, decltype(&llama_free)> ctx;
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch;
    int width = 0;
    int batch_size = 0;
    bool embeddings_enabled = false;
    bool use_projected_hidden = false;
    bool capture_projected_hidden = false;
    std::vector<float> projected_hidden;
};

// Zero-extra-VRAM early-layer encoder: reuses existing llama_model weights with
// a tiny n_ctx = chunk Session and aborts graph execution immediately after
// capturing layer l_out-(early_layers - 1) F32 hidden states.
class EarlyLayerSession {
public:
    EarlyLayerSession(llama_model * model, int chunk, int early_layers, int threads, bool compact_kv = false)
        : chunk(chunk),
          width(llama_model_n_embd_inp(model)),
          target_name("l_out-" + std::to_string(early_layers - 1)),
          session(model, std::max(1, chunk), threads, false, 1, 0, compact_kv,
                  &EarlyLayerSession::capture_layer, this) {
        require(early_layers > 0 && early_layers <= llama_model_n_layer(model),
                "invalid PHOTON early_layers count");
    }

    std::vector<float> encode_chunk(const llama_token * tokens, int count) {
        require(count > 0 && count <= chunk, "invalid early-layer chunk size");
        session.reset();
        captured.clear();
        captured.reserve(static_cast<size_t>(count) * width);
        expected_count = count;
        captured_ok = false;
        session.append_early_abort(tokens, count, captured_ok);
        require(captured.size() == static_cast<size_t>(count) * width,
                "early-layer encoder did not capture expected hidden states");
        return captured;
    }

private:
    static bool capture_layer(ggml_tensor * tensor, bool ask, void * data) {
        auto & self = *static_cast<EarlyLayerSession *>(data);
        const bool selected = std::strcmp(ggml_get_name(tensor), self.target_name.c_str()) == 0 &&
            tensor->type == GGML_TYPE_F32 &&
            tensor->ne[0] == self.width &&
            tensor->ne[1] > 0 && tensor->ne[1] <= self.expected_count &&
            tensor->ne[2] == 1 && tensor->ne[3] == 1 &&
            tensor->nb[0] == sizeof(float);
        if (ask) {
            return selected;
        }
        if (selected) {
            const size_t rows = static_cast<size_t>(tensor->ne[1]);
            const size_t prev = self.captured.size();
            self.captured.resize(prev + rows * static_cast<size_t>(self.width));
            if (tensor->nb[1] == static_cast<size_t>(self.width) * sizeof(float)) {
                ggml_backend_tensor_get(tensor, self.captured.data() + prev, 0,
                                        rows * static_cast<size_t>(self.width) * sizeof(float));
            } else {
                for (size_t row = 0; row < rows; ++row) {
                    ggml_backend_tensor_get(tensor,
                                            self.captured.data() + prev + row * static_cast<size_t>(self.width),
                                            row * tensor->nb[1],
                                            static_cast<size_t>(self.width) * sizeof(float));
                }
            }
            self.captured_ok = true;
            return false; // Abort remaining layers L_e .. L-1.
        }
        return true;
    }

    int chunk = 0;
    int width = 0;
    int expected_count = 0;
    bool captured_ok = false;
    std::string target_name;
    std::vector<float> captured;
    Session session;
};

static float rms(const std::vector<float> & values) {
    double squares = 0;
    for (float value : values) {
        squares += double(value) * value;
    }
    return static_cast<float>(std::sqrt(squares / values.size()));
}

static std::vector<float> at_scale(std::vector<float> values, float scale) {
    const float magnitude = rms(values);
    require(std::isfinite(magnitude) && magnitude > 0, "invalid latent RMS");
    for (float & value : values) {
        value *= scale / magnitude;
    }
    return values;
}

static std::vector<float> chunk_summary(const std::vector<std::vector<float>> & rows, float scale) {
    require(!rows.empty(), "cannot compress an empty chunk");
    std::vector<float> mean(rows.front().size());
    for (const auto & row : rows) {
        for (size_t i = 0; i < mean.size(); ++i) {
            mean[i] += row[i] / static_cast<float>(rows.size());
        }
    }
    return at_scale(std::move(mean), scale);
}

static std::string detokenize(const llama_vocab * vocab, const std::vector<llama_token> & tokens,
                              bool special = false) {
    if (tokens.empty()) {
        return {};
    }
    const auto size = -llama_detokenize(vocab, tokens.data(), tokens.size(), nullptr, 0, true, special);
    if (size == 0) {
        return {};
    }
    require(size > 0, "could not size the decoded text");
    std::string output(size, '\0');
    require(llama_detokenize(vocab, tokens.data(), tokens.size(), output.data(), size, true, special)
                == size, "could not detokenize generation");
    return output;
}

// A compact side channel for information that pooling into a latent can erase.
// Keep only query-term IDs per input position, and copy a bounded span of
// original token IDs back into the decoder when it has left the exact window.
struct RenderedUserSpan {
    int begin = 0;
    int end = 0;
};

class PromptRecall {
public:
    static constexpr int kMaxQueryTerms = 64;
    static constexpr double kAnchorMultiplier = 1.8;

    struct ExtractedTerm {
        std::string key;
        bool is_anchor = false;
    };

    PromptRecall(const llama_vocab * vocab, const std::vector<llama_token> & prompt, int limit,
                 RenderedUserSpan rendered = {})
        : vocab(vocab), prompt(prompt), limit(limit), rendered(rendered) {}

    // Unified O(N) ASCII/UTF-8 compound identifier and anchor extractor.
    // Detects snake_case, camelCase/PascalCase, file paths (a/b.ext), dotted keys (a.b.c),
    // ticket refs (INC-404), UUIDs/hex (0x7f), and numeric/version anchors (v2, 8443, 42),
    // emitting both the exact compound anchor (is_anchor = true) and split sub-atoms
    // (keeping 2-char atoms from compounds or containing digits).
    static std::vector<ExtractedTerm> extract_anchors_and_parts(std::string_view text) {
        std::vector<ExtractedTerm> out;
        if (text.empty()) return out;
        std::unordered_map<std::string, size_t> seen;
        const auto emit = [&](std::string_view raw, bool is_anchor) {
            if (raw.empty()) return;
            std::string lowered = ascii_lower(raw);
            auto [it, inserted] = seen.try_emplace(lowered, out.size());
            if (inserted) {
                out.push_back({std::move(lowered), is_anchor});
            } else if (is_anchor) {
                out[it->second].is_anchor = true;
            }
        };
        const auto is_lower = [](unsigned char c) { return c >= 'a' && c <= 'z'; };
        const auto is_upper = [](unsigned char c) { return c >= 'A' && c <= 'Z'; };
        const auto is_alpha = [&](unsigned char c) { return is_lower(c) || is_upper(c); };
        const auto is_digit = [](unsigned char c) { return c >= '0' && c <= '9'; };
        const auto is_alnum = [&](unsigned char c) { return is_alpha(c) || is_digit(c); };
        const auto is_hex = [&](unsigned char c) {
            return is_digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
        };
        const auto is_sep = [](unsigned char c) {
            return c == '_' || c == '/' || c == '.' || c == '-';
        };
        const auto is_run = [&](unsigned char c) {
            return c >= 128 || is_alnum(c) || is_sep(c);
        };
        const auto has_non_ascii_span = [](std::string_view sv) {
            for (unsigned char c : sv) {
                if (c >= 128) return true;
            }
            return false;
        };
        const auto emit_camel_parts = [&](std::string_view seg) {
            const size_t m = seg.size();
            size_t ca = 0;
            bool split_any = false;
            for (size_t cb = 1; cb < m; ++cb) {
                const unsigned char prev = static_cast<unsigned char>(seg[cb - 1]);
                const unsigned char cur = static_cast<unsigned char>(seg[cb]);
                const bool lower_to_upper = is_lower(prev) && is_upper(cur);
                const bool acronym_end = is_upper(prev) && is_upper(cur) &&
                                         cb + 1 < m && is_lower(static_cast<unsigned char>(seg[cb + 1]));
                if (lower_to_upper || acronym_end) {
                    const auto part = seg.substr(ca, cb - ca);
                    if (part.size() >= 2 || has_non_ascii_span(part)) {
                        emit(part, false);
                    }
                    ca = cb;
                    split_any = true;
                }
            }
            if (split_any) {
                const auto tail = seg.substr(ca);
                if (tail.size() >= 2 || has_non_ascii_span(tail)) {
                    emit(tail, false);
                }
            }
        };

        const size_t n = text.size();
        size_t i = 0;
        while (i < n) {
            if (!is_run(static_cast<unsigned char>(text[i]))) {
                ++i;
                continue;
            }
            size_t j = i + 1;
            while (j < n && is_run(static_cast<unsigned char>(text[j]))) {
                ++j;
            }
            size_t start = i;
            size_t stop = j;
            i = j;
            while (start < stop && (text[start] == '.' || text[start] == '/' || text[start] == '-')) {
                ++start;
            }
            while (stop > start && (text[stop - 1] == '.' || text[stop - 1] == '/' || text[stop - 1] == '-')) {
                --stop;
            }
            if (start >= stop) continue;

            const std::string_view run = text.substr(start, stop - start);
            bool has_sep = false;
            bool has_digit = false;
            bool has_non_ascii = false;
            bool has_camel = false;
            for (size_t k = 0; k < run.size(); ++k) {
                const unsigned char c = static_cast<unsigned char>(run[k]);
                if (is_sep(c)) has_sep = true;
                else if (is_digit(c)) has_digit = true;
                else if (c >= 128) has_non_ascii = true;
                if (k > 0) {
                    const unsigned char prev = static_cast<unsigned char>(run[k - 1]);
                    if (is_lower(prev) && is_upper(c)) {
                        has_camel = true;
                    } else if (is_upper(prev) && is_upper(c) &&
                               k + 1 < run.size() && is_lower(static_cast<unsigned char>(run[k + 1]))) {
                        has_camel = true;
                    }
                }
            }
            bool is_hex_lit = run.size() >= 3 && run[0] == '0' && (run[1] == 'x' || run[1] == 'X');
            if (is_hex_lit) {
                for (size_t k = 2; k < run.size(); ++k) {
                    if (!is_hex(static_cast<unsigned char>(run[k]))) {
                        is_hex_lit = false;
                        break;
                    }
                }
            }
            const bool is_compound = has_sep || has_camel || is_hex_lit;
            const bool is_numeric_anchor = has_digit && run.size() >= 2;
            if (is_compound || is_numeric_anchor) {
                emit(run, true);
                if (is_hex_lit) {
                    const auto tail = run.substr(2);
                    if (tail.size() >= 2) emit(tail, false);
                } else if (has_sep) {
                    size_t sa = 0;
                    while (sa < run.size()) {
                        while (sa < run.size() && is_sep(static_cast<unsigned char>(run[sa]))) ++sa;
                        size_t sb = sa;
                        while (sb < run.size() && !is_sep(static_cast<unsigned char>(run[sb]))) ++sb;
                        if (sb > sa) {
                            const auto seg = run.substr(sa, sb - sa);
                            if (seg.size() < run.size() && (seg.size() >= 2 || has_non_ascii_span(seg))) {
                                emit(seg, false);
                            }
                            emit_camel_parts(seg);
                        }
                        sa = sb;
                    }
                } else if (has_camel) {
                    emit_camel_parts(run);
                }
            } else if (run.size() >= 3 || has_non_ascii) {
                emit(run, false);
            }
        }
        return out;
    }

    // Dynamic rollover recall refresh: inspect the last 64 generated tokens for novel
    // high-IDF symbols matching archived lines.
    void set_generation_tail(const std::vector<llama_token> & tail_tokens) {
        if (limit == 0) return;
        const size_t start = tail_tokens.size() > 64 ? tail_tokens.size() - 64 : 0;
        uint64_t h = 14695981039346656037ULL;
        for (size_t i = start; i < tail_tokens.size(); ++i) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(tail_tokens[i]));
            h *= 1099511628211ULL;
        }
        h ^= static_cast<uint64_t>(tail_tokens.size() - start);
        h *= 1099511628211ULL;
        if (h == last_raw_tail_hash && (tail_tokens.size() - start) == gen_tail_tokens.size()) {
            return;
        }
        last_raw_tail_hash = h;
        gen_tail_tokens.assign(tail_tokens.begin() + static_cast<std::ptrdiff_t>(start), tail_tokens.end());
        gen_tail_dirty = true;
        if (record_prompt_end >= 0) {
            refresh_gen_anchors();
        } else {
            gen_anchor_hash = gen_tail_tokens.empty() ? 0 : h;
        }
    }

    uint64_t generation_tail_hash() const {
        return gen_anchor_hash;
    }

    std::vector<llama_token> retrieve(int old_end) {
        if (limit == 0 || old_end <= 0) {
            return {};
        }
        ensure_matches();
        const int end = std::clamp(old_end, 0, archive_end);
        if (end == 0) {
            return {};
        }
        if (end < win_end) {
            win_end = 0;
            win_active = 0;
            win_score = 0;
            std::fill(win_counts.begin(), win_counts.end(), 0);
            best_score = 0;
            best_start = 0;
            best_end = 0;
        }
        if (end < limit) {
            // There is only one partial span. Its score changes as it grows.
            while (win_end < end) {
                const int enter = matches[win_end++];
                if (enter >= 0 && win_counts[enter]++ == 0) {
                    win_score += weights[enter];
                    ++win_active;
                }
            }
            best_score = win_active > 0 ? win_score : 0;
            best_start = 0;
            best_end = end;
        } else {
            if (best_end < limit) {
                best_score = 0;
                best_start = 0;
                best_end = 0;
            }
            // Slide incrementally in O(N). Stride-4 aligned windows break ties
            // in favor of the latest surrounding passage; unaligned windows
            // (including tail edges) win whenever they strictly improve coverage.
            while (win_end < end) {
                const int enter = matches[win_end];
                if (enter >= 0 && win_counts[enter]++ == 0) {
                    win_score += weights[enter];
                    ++win_active;
                }
                if (win_end >= limit) {
                    const int leave = matches[win_end - limit];
                    if (leave >= 0 && --win_counts[leave] == 0) {
                        win_score -= weights[leave];
                        if (--win_active == 0) {
                            win_score = 0;
                        }
                    }
                }
                ++win_end;
                if (win_end >= limit) {
                    const int begin = win_end - limit;
                    const bool aligned = (begin % 4 == 0);
                    if (win_active > 0 &&
                        (aligned ? (win_score + 1e-12 >= best_score)
                                 : (win_score > best_score + 1e-9))) {
                        best_score = win_score;
                        best_start = begin;
                        best_end = win_end;
                    }
                }
            }
        }
        if (best_score <= 0) {
            return {};
        }
        std::vector<llama_token> result;
        for (int i = best_start; i < best_end; ++i) {
            if (!llama_vocab_is_control(vocab, prompt[i])) {
                result.push_back(prompt[i]);
            }
        }
        return result;
    }

    json range() const {
        return best_score > 0 ? json::array({best_start, best_end}) : json(nullptr);
    }

    // HierGen's exact window can have several disjoint pieces of evidence.
    // Keep the original window unless two shorter windows cover additional
    // query terms under the same token budget. RecGen uses its legacy recall.
    std::vector<llama_token> retrieve_diverse(int old_end) {
        auto original = retrieve(old_end);
        restored_ranges = json::array();
        if (best_score > 0) restored_ranges.push_back({best_start, best_end});
        const int end = std::clamp(old_end, 0, archive_end);
        const int width = limit / 2;
        if (!width || end <= limit || original.empty()) return original;

        struct Window {
            int begin = 0;
            uint64_t terms = 0;
            double score = 0;
        };
        const auto score = [&](uint64_t terms) {
            double result = 0;
            while (terms) {
                const unsigned index = lowest_bit(terms);
                result += weights[index];
                terms &= terms - 1;
            }
            return result;
        };
        const auto visit = [&](const auto & consider_window) {
            std::array<int, kMaxQueryTerms> counts{};
            uint64_t terms = 0;
            const auto bit = [](int id) { return uint64_t{1} << id; };
            for (int i = 0; i < end; ++i) {
                const int enter = matches[i];
                if (enter >= 0 && enter < kMaxQueryTerms && counts[enter]++ == 0) terms |= bit(enter);
                if (i >= width) {
                    const int leave = matches[i - width];
                    if (leave >= 0 && leave < kMaxQueryTerms && --counts[leave] == 0) terms &= ~bit(leave);
                }
                const int begin = i + 1 - width;
                if (begin >= 0 && (begin % 4 == 0 || i + 1 == end) && terms) {
                    consider_window(begin, terms);
                }
            }
        };
        Window first, second;
        visit([&](int begin, uint64_t terms) {
            const double value = score(terms);
            // Equal coverage often occurs on both sides of a label. Keep
            // the continuation after the label rather than earlier framing.
            if (value >= first.score) first = {begin, terms, value};
        });
        visit([&](int begin, uint64_t terms) {
            if (begin + width > first.begin && first.begin + width > begin) return;
            const double gain = score(terms & ~first.terms);
            if (gain > 0 && gain >= second.score) second = {begin, terms, gain};
        });
        if (second.score <= 0 || score(first.terms | second.terms) <= best_score + 1e-9) {
            return original;
        }

        if (first.begin > second.begin) std::swap(first, second);
        std::vector<llama_token> result;
        restored_ranges = json::array();
        for (const int begin : {first.begin, second.begin}) {
            restored_ranges.push_back({begin, begin + width});
            for (int i = begin; i < begin + width; ++i) {
                if (!llama_vocab_is_control(vocab, prompt[i])) result.push_back(prompt[i]);
            }
        }
        return result;
    }

    json restored() const { return restored_ranges; }

    std::pair<int, int> user_header_range() const {
        const auto & s = span();
        if (s.kind != UserSpan::Kind::chatml &&
            s.kind != UserSpan::Kind::llama3 &&
            s.kind != UserSpan::Kind::gemma &&
            s.kind != UserSpan::Kind::framed) {
            return {0, 0};
        }
        if (s.content_start <= s.turn_start || s.content_start - s.turn_start > 16) {
            return {0, 0};
        }
        return {s.turn_start, s.content_start};
    }

    int last_instruction_start(int maximum) const {
        const int end = static_cast<int>(prompt.size());
        const int lower = std::max(0, end - maximum);
        const auto & s = span();
        if (s.kind == UserSpan::Kind::none) return end;
        if (s.kind == UserSpan::Kind::inkling) {
            const int user_start = s.turn_start;
            const int content_end = s.content_end;
            int newest_text = content_end;
            while (newest_text > user_start + 1 &&
                   piece(prompt[newest_text - 1]).find_first_not_of(" \t\r\n") == std::string::npos) {
                --newest_text;
            }
            for (int i = newest_text - 1; i >= std::max(lower, user_start + 1); --i) {
                const auto text = piece(prompt[i]);
                if (text.find('\n') != std::string::npos) {
                    return text.back() == '\n' ? i + 1 : i;
                }
            }
            return std::max(lower, user_start);
        }
        const int content_start = s.content_start;
        const int content_end = s.content_end;
        if (content_end <= lower) return end;
        int newest_text = content_end;
        while (newest_text > content_start &&
               piece(prompt[newest_text - 1]).find_first_not_of(" \t\r\n") == std::string::npos) {
            --newest_text;
        }
        const int search_lo = std::max(lower, content_start);
        if (s.kind == UserSpan::Kind::plain && newest_text > search_lo) {
            std::string window;
            std::vector<size_t> offsets;
            offsets.reserve(newest_text - search_lo + 1);
            for (int i = search_lo; i < newest_text; ++i) {
                offsets.push_back(window.size());
                if (!llama_vocab_is_control(vocab, prompt[i])) {
                    window += piece(prompt[i]);
                }
            }
            offsets.push_back(window.size());
            const auto lower_ascii = ascii_lower(window);
            const auto tok_after = [&](size_t byte_pos) {
                const auto it = std::lower_bound(offsets.begin(), offsets.end(), byte_pos);
                return search_lo + static_cast<int>(std::min<size_t>(it - offsets.begin(), newest_text - search_lo));
            };
            const auto q_nl = lower_ascii.rfind("\nquestion:");
            if (q_nl != std::string::npos) {
                return std::min(newest_text, tok_after(q_nl + 1));
            }
            if (lower_ascii.rfind("question:", 0) == 0) {
                return search_lo;
            }
            const auto para = window.rfind("\n\n");
            if (para != std::string::npos) {
                size_t after = para + 2;
                while (after < window.size() && (window[after] == '\n' || window[after] == '\r')) {
                    ++after;
                }
                if (after < window.size()) {
                    return std::min(newest_text, tok_after(after));
                }
            }
        }
        for (int i = newest_text - 1; i >= search_lo; --i) {
            const auto text = piece(prompt[i]);
            const auto newline = text.find('\n');
            if (i == newest_text - 1 && newline != std::string::npos &&
                text.find_first_not_of(" \t\r\n", newline) == std::string::npos) {
                // Some tokenizers merge final punctuation and a trailing newline.
                // That ends the current line, rather than introducing a new one.
                continue;
            }
            if (newline != std::string::npos) {
                return text.back() == '\n' ? i + 1 : i;
            }
        }
        return search_lo;
    }

    // Record-oriented input needs the label and the value, which can be
    // separated by more than half a window. Score complete lines against the
    // final user paragraph and allow multiple records within a finite budget.
    std::vector<llama_token> retrieve_records(int old_end) {
        auto original = retrieve_records(old_end, false);
        if (std::none_of(records.begin(), records.end(), [old_end](const Record & record) {
                return record.start < old_end && record.suffix_excluded;
            })) return original;

        // Keep the original spans if the explicit-exclusion variant would
        // restore more tokens or decoded bytes.
        auto original_ranges = restored_ranges;
        auto candidate = retrieve_records(old_end, true);
        const auto bytes = [&](const std::vector<llama_token> & ids) {
            size_t n = 0;
            char unused = '\0';
            for (auto token : ids) {
                const auto it = piece_cache.find(token);
                if (it != piece_cache.end()) {
                    n += it->second.size();
                } else {
                    const auto size = llama_token_to_piece(vocab, token, &unused, 0, 0, false);
                    n += size < 0 ? -size : size;
                }
            }
            return n;
        };
        if (candidate.size() <= original.size() && bytes(candidate) <= bytes(original)) return candidate;
        restored_ranges = std::move(original_ranges);
        return original;
    }

    std::vector<llama_token> retrieve_records(int old_end, bool suffix_policy) {
        if (!limit || old_end <= 0) return {};
        const auto & s = span();
        if (s.kind == UserSpan::Kind::none) return retrieve_diverse(old_end);
        const int begin = s.content_start;
        const int end = s.content_end;
        const int cutoff = std::min(old_end, end);
        if (cutoff <= begin) return retrieve_diverse(old_end);
        if (record_prompt_end != end) build_records(begin, end);
        if (records.empty()) return retrieve_diverse(old_end);
        if (gen_tail_dirty) refresh_gen_anchors();

        const auto excluded = [&](const Record & record) {
            return record.excluded || (suffix_policy && record.suffix_excluded);
        };
        std::vector<size_t> selected;
        uint64_t covered = 0;
        // Reserve space for three complete evidence records and a bounded
        // continuation of the record across the exact-window boundary.
        int remaining = 4 * limit;
        // Preserve the start of a short record that straddles the KV cut.
        // Its remainder is already present in the exact local window.
        int bridge = cutoff;
        for (const auto & record : records) {
            if (!excluded(record) && record.start < cutoff && cutoff < record.end &&
                record.end - record.start <= 2 * limit &&
                cutoff - record.start <= limit) {
                bridge = record.start;
                remaining -= cutoff - bridge;
                break;
            }
        }
        const bool focused_reference = std::count_if(records.begin(), records.end(), [&](const Record & record) {
            return record.has_reference && record.end <= bridge && !excluded(record) && record.terms;
        }) >= 2;

        // 2-hop bridge entities extracted from Slot 0 (up to 6 rarest non-query anchors/terms).
        std::vector<std::pair<uint32_t, double>> bridge_targets;
        const auto score_entity_targets = [](const Record & record,
                                             const std::vector<std::pair<uint32_t, double>> & targets) {
            double total = 0.0;
            for (const auto & [tid, w] : targets) {
                if (std::binary_search(record.entity_ids.begin(), record.entity_ids.end(), tid)) {
                    total += w;
                }
            }
            return total;
        };

        const bool has_gen_refresh = !gen_anchor_targets.empty();
        const int primary_slots = has_gen_refresh ? 2 : 3;
        for (int slot = 0; slot < primary_slots; ++slot) {
            double best = 0;
            size_t found = records.size();
            for (size_t i = 0; i < records.size(); ++i) {
                const auto & record = records[i];
                if (record.end > bridge || record.end - record.start > remaining || excluded(record) ||
                    std::find(selected.begin(), selected.end(), i) != selected.end()) continue;
                const uint64_t new_terms = record.terms & ~covered;
                const double bridge_val = (slot == 1 && !bridge_targets.empty())
                    ? score_entity_targets(record, bridge_targets) : 0.0;
                if (focused_reference && !record.has_reference && !(bridge_val > 0.0)) continue;
                if (!new_terms && !(bridge_val > 0.0)) continue;
                const double query_val = new_terms
                    ? (record.phrase_score + record_score(record.terms) +
                       record_score(new_terms)) * (record.has_reference ? 2 : 1)
                    : 0.0;
                const double value = query_val + bridge_val;
                if (value > best) {
                    best = value;
                    found = i;
                }
            }
            if (found == records.size()) break;
            const auto & record = records[found];
            covered |= record.terms;
            remaining -= record.end - record.start;
            selected.push_back(found);

            // After selecting Slot 0, extract up to 6 rarest non-query anchors/terms
            // from Slot 0 (df <= max(4, records.size()/10)) for 2-hop bridging in Slot 1.
            if (slot == 0 && !record.entity_ids.empty()) {
                const uint32_t max_df = static_cast<uint32_t>(std::max<size_t>(4, records.size() / 10));
                std::vector<uint32_t> cands;
                cands.reserve(record.entity_ids.size());
                for (uint32_t tid : record.entity_ids) {
                    if (tid < bridge_df.size() && bridge_df[tid] >= 2 && bridge_df[tid] <= max_df) {
                        cands.push_back(tid);
                    }
                }
                std::sort(cands.begin(), cands.end(), [&](uint32_t a, uint32_t b) {
                    if (bridge_is_anchor[a] != bridge_is_anchor[b]) {
                        return bridge_is_anchor[a] > bridge_is_anchor[b];
                    }
                    if (bridge_df[a] != bridge_df[b]) return bridge_df[a] < bridge_df[b];
                    return a < b;
                });
                if (cands.size() > 6) cands.resize(6);
                bridge_targets.reserve(cands.size());
                for (uint32_t tid : cands) {
                    const double idf = std::log1p(double(records.size()) / (1.0 + bridge_df[tid]));
                    bridge_targets.emplace_back(tid, idf * (bridge_is_anchor[tid] ? kAnchorMultiplier : 1.0));
                }
            }
        }

        // Dynamic Rollover Recall Refresh: reserve 1 recall slot when a novel high-IDF
        // symbol in the last 64 generated tokens matches an archived record.
        if (has_gen_refresh) {
            double best = 0;
            size_t found = records.size();
            for (size_t i = 0; i < records.size(); ++i) {
                const auto & record = records[i];
                if (record.end > bridge || record.end - record.start > remaining || excluded(record) ||
                    std::find(selected.begin(), selected.end(), i) != selected.end()) continue;
                const double gen_val = score_entity_targets(record, gen_anchor_targets);
                if (gen_val <= 0.0) continue;
                const uint64_t new_terms = record.terms & ~covered;
                const double value = gen_val + (new_terms ? 0.25 * record_score(new_terms) : 0.0);
                if (value > best) {
                    best = value;
                    found = i;
                }
            }
            if (found != records.size()) {
                const auto & record = records[found];
                covered |= record.terms;
                remaining -= record.end - record.start;
                selected.push_back(found);
            } else if (selected.size() < 3) {
                // Fall back to standard query slot if no archived line matched the generation tail.
                double qbest = 0;
                size_t qfound = records.size();
                for (size_t i = 0; i < records.size(); ++i) {
                    const auto & record = records[i];
                    if (record.end > bridge || record.end - record.start > remaining || excluded(record) ||
                        (focused_reference && !record.has_reference) ||
                        std::find(selected.begin(), selected.end(), i) != selected.end()) continue;
                    const uint64_t new_terms = record.terms & ~covered;
                    if (!new_terms) continue;
                    const double value = (record.phrase_score + record_score(record.terms) +
                                          record_score(new_terms)) * (record.has_reference ? 2 : 1);
                    if (value > qbest) {
                        qbest = value;
                        qfound = i;
                    }
                }
                if (qfound != records.size()) {
                    const auto & record = records[qfound];
                    covered |= record.terms;
                    remaining -= record.end - record.start;
                    selected.push_back(qfound);
                }
            }
        }

        if (selected.size() < (s.kind == UserSpan::Kind::inkling ? 2u : 1u) &&
            std::none_of(records.begin(), records.end(), excluded)) {
            auto legacy = retrieve_diverse(old_end);
            if (legacy.empty() && !selected.empty()) {
                restored_ranges = json::array();
                std::vector<llama_token> result;
                const auto & record = records[selected.front()];
                restored_ranges.push_back({record.start, record.end});
                result.insert(result.end(), prompt.begin() + record.start, prompt.begin() + record.end);
                if (bridge < cutoff) {
                    restored_ranges.push_back({bridge, cutoff});
                    result.insert(result.end(), prompt.begin() + bridge, prompt.begin() + cutoff);
                }
                return result;
            }
            if (selected.empty() || restored_ranges.size() != 1 || legacy.size() != size_t(limit)) {
                return legacy;
            }
            const auto & record = records[selected.front()];
            // When the old window starts in the middle of a complete short
            // record, include its heading and keep the token budget fixed.
            // Do not realign unrelated or already complete windows.
            if (record.start >= best_start || best_start - record.start > limit / 4 ||
                best_start >= record.end || record.end > record.start + limit ||
                record.start + limit > cutoff) return legacy;
            const int stop = record.start + limit;
            if (std::any_of(prompt.begin()+record.start,prompt.begin()+stop,[&](llama_token token) {
                return llama_vocab_is_control(vocab,token);
            })) return legacy;
            restored_ranges = json::array({json::array({record.start,stop})});
            return {prompt.begin()+record.start,prompt.begin()+stop};
        }

        restored_ranges = json::array();
        std::vector<llama_token> result;
        const auto append = [&](int first, int last) {
            restored_ranges.push_back({first, last});
            result.insert(result.end(), prompt.begin() + first, prompt.begin() + last);
        };
        std::sort(selected.begin(), selected.end());
        for (size_t i : selected) append(records[i].start, records[i].end);
        if (bridge < cutoff) append(bridge, cutoff);
        return result;
    }

private:
    struct UserSpan {
        enum class Kind { none, inkling, chatml, llama3, gemma, framed, plain };
        Kind kind = Kind::none;
        int turn_start = 0;
        int content_start = 0;
        int content_end = 0;
    };

    struct Record {
        int start, end;
        uint64_t terms;
        double phrase_score;
        bool excluded;
        bool suffix_excluded;
        bool has_reference;
        std::vector<uint32_t> entity_ids;
    };

    void ensure_matches() {
        if (matches_ready || limit == 0) {
            return;
        }
        matches_ready = true;
        // Freeze the lookup query at prefill. Model-generated tokens must not
        // change which old spans are relevant to the input question.
        const auto & s = span();
        int query_start = 0;
        int query_end = static_cast<int>(prompt.size());
        if (s.kind == UserSpan::Kind::inkling || s.kind == UserSpan::Kind::none) {
            constexpr int query_window = 32;
            const int query_lower = std::max(0, int(prompt.size()) - query_window);
            query_start = query_lower;
            for (int i = query_end - 1; i >= query_lower; --i) {
                const auto text = piece(prompt[i]);
                if (text.find('?') == std::string::npos && text.find("？") == std::string::npos) {
                    continue;
                }
                query_end = i + 1;
                for (int j = i - 1; j >= query_lower; --j) {
                    const auto prior = piece(prompt[j]);
                    if (llama_vocab_is_control(vocab, prompt[j]) ||
                        prior.find_first_of(".!?\n") != std::string::npos ||
                        prior.find("。") != std::string::npos || prior.find("！") != std::string::npos ||
                        prior.find("？") != std::string::npos) {
                        query_start = j + 1;
                        break;
                    }
                }
                break;
            }
        } else {
            query_end = s.content_end;
            while (query_end > s.content_start &&
                   piece(prompt[query_end - 1]).find_first_not_of(" \t\r\n") == std::string::npos) {
                --query_end;
            }
            constexpr int query_window = 64;
            const int query_lower = std::max(s.content_start, query_end - query_window);
            query_start = query_lower;
            bool found_question = false;
            for (int i = query_end - 1; i >= query_lower; --i) {
                const auto text = piece(prompt[i]);
                if (text.find('?') == std::string::npos && text.find("？") == std::string::npos) {
                    continue;
                }
                found_question = true;
                query_end = i + 1;
                for (int j = i - 1; j >= query_lower; --j) {
                    const auto prior = piece(prompt[j]);
                    if (llama_vocab_is_control(vocab, prompt[j]) ||
                        prior.find_first_of(".!?\n") != std::string::npos ||
                        prior.find("。") != std::string::npos || prior.find("！") != std::string::npos ||
                        prior.find("？") != std::string::npos) {
                        query_start = j + 1;
                        break;
                    }
                }
                break;
            }
            if (!found_question) {
                bool found_line = false;
                for (int i = query_end - 1; i >= query_lower; --i) {
                    const auto text = piece(prompt[i]);
                    if (text.find('\n') != std::string::npos) {
                        query_start = text.back() == '\n' ? i + 1 : i;
                        found_line = true;
                        break;
                    }
                }
                if (!found_line) {
                    query_start = std::max(s.content_start, query_end - 32);
                }
            }
        }
        archive_end = query_start;
        std::unordered_map<std::string, int> query;
        std::vector<bool> query_is_anchor;
        std::string query_str;
        for (int i = query_start; i < query_end; ++i) {
            if (!llama_vocab_is_control(vocab, prompt[i])) {
                query_str += cached_piece(prompt[i]);
            }
        }
        for (const auto & item : extract_anchors_and_parts(query_str)) {
            if (static_cast<int>(query.size()) < kMaxQueryTerms) {
                auto [it, inserted] = query.try_emplace(item.key, static_cast<int>(query.size()));
                if (inserted) {
                    query_is_anchor.push_back(item.is_anchor);
                } else if (item.is_anchor) {
                    query_is_anchor[it->second] = true;
                }
            }
        }
        for (int i = query_start; i < query_end; ++i) {
            const auto word = term_from_piece(prompt[i], cached_piece(prompt[i]));
            if (!word.empty() && static_cast<int>(query.size()) < kMaxQueryTerms) {
                auto [it, inserted] = query.try_emplace(word, static_cast<int>(query.size()));
                if (inserted) query_is_anchor.push_back(false);
            }
        }

        std::vector<int> counts(query.size(), 0);
        matches.reserve(archive_end);
        std::unordered_map<llama_token, int> cache;
        for (int i = 0; i < archive_end; ++i) {
            const auto token = prompt[i];
            auto [entry, missing] = cache.try_emplace(token, -1);
            if (missing) {
                const auto found = query.find(term_from_piece(token, cached_piece(token)));
                if (found != query.end()) {
                    entry->second = found->second;
                }
            }
            const int id = entry->second;
            matches.push_back(static_cast<int8_t>(id));
            if (id >= 0) {
                ++counts[id];
            }
        }
        weights.clear();
        weights.reserve(counts.size());
        for (size_t i = 0; i < counts.size(); ++i) {
            const double mult = (i < query_is_anchor.size() && query_is_anchor[i]) ? kAnchorMultiplier : 1.0;
            weights.push_back(std::log1p(double(archive_end) / (1.0 + counts[i])) * mult);
        }
        win_counts.assign(weights.size(), 0);
    }

    void refresh_gen_anchors() {
        gen_tail_dirty = false;
        gen_anchor_targets.clear();
        gen_anchor_hash = 0;
        if (gen_tail_tokens.empty() || records.empty() || bridge_vocab.empty()) {
            return;
        }
        std::string tail_text;
        for (llama_token tok : gen_tail_tokens) {
            if (!llama_vocab_is_control(vocab, tok)) {
                tail_text += cached_piece(tok);
            }
        }
        const uint32_t max_df = static_cast<uint32_t>(std::max<size_t>(4, records.size() / 10));
        std::vector<uint32_t> matched;
        for (const auto & item : extract_anchors_and_parts(tail_text)) {
            if (query_term_keys.find(item.key) != query_term_keys.end()) continue;
            const auto it = bridge_vocab.find(item.key);
            if (it == bridge_vocab.end()) continue;
            const uint32_t tid = it->second;
            if (tid < bridge_df.size() && bridge_df[tid] >= 1 && bridge_df[tid] <= max_df) {
                matched.push_back(tid);
            }
        }
        if (matched.empty()) {
            return;
        }
        std::sort(matched.begin(), matched.end());
        matched.erase(std::unique(matched.begin(), matched.end()), matched.end());
        std::sort(matched.begin(), matched.end(), [&](uint32_t a, uint32_t b) {
            if (bridge_is_anchor[a] != bridge_is_anchor[b]) {
                return bridge_is_anchor[a] > bridge_is_anchor[b];
            }
            if (bridge_df[a] != bridge_df[b]) return bridge_df[a] < bridge_df[b];
            return a < b;
        });
        if (matched.size() > 8) matched.resize(8);
        uint64_t sig = 14695981039346656037ULL;
        gen_anchor_targets.reserve(matched.size());
        for (uint32_t tid : matched) {
            const double idf = std::log1p(double(records.size()) / (1.0 + bridge_df[tid]));
            gen_anchor_targets.emplace_back(tid, idf * (bridge_is_anchor[tid] ? kAnchorMultiplier : 1.0));
            sig ^= static_cast<uint64_t>(tid);
            sig *= 1099511628211ULL;
        }
        gen_anchor_hash = sig;
    }

    static std::string ascii_lower(std::string_view text) {
        std::string out;
        out.reserve(text.size());
        for (unsigned char c : text) {
            out += (c >= 'A' && c <= 'Z') ? char(c + ('a' - 'A')) : char(c);
        }
        return out;
    }

    static std::string_view trim_spaces(std::string_view text) {
        while (!text.empty() && (text.front() == ' ' || text.front() == '\t' || text.front() == '\r')) {
            text.remove_prefix(1);
        }
        while (!text.empty() && (text.back() == ' ' || text.back() == '\t' || text.back() == '\r')) {
            text.remove_suffix(1);
        }
        return text;
    }

    const std::string & cached_piece(llama_token token) const {
        auto [entry, inserted] = piece_cache.try_emplace(token);
        if (inserted) entry->second = piece(token);
        return entry->second;
    }

    const UserSpan & span() const {
        if (!span_ready) {
            user_span = detect_user_span();
            if (rendered.end > rendered.begin && user_span.kind != UserSpan::Kind::inkling) {
                // Preserve recognized user markers only when the template-derived
                // boundary confirms them. Ignore role-like strings in documents.
                const bool marker_matches = user_span.kind != UserSpan::Kind::plain &&
                    user_span.kind != UserSpan::Kind::none &&
                    std::abs(user_span.content_start - rendered.begin) <= 1 &&
                    std::abs(user_span.content_end - rendered.end) <= 1;
                user_span = {UserSpan::Kind::framed,
                    marker_matches ? std::min(user_span.turn_start, rendered.begin) : rendered.begin,
                    rendered.begin, rendered.end};
            }
            span_ready = true;
        }
        return user_span;
    }

    UserSpan detect_user_span() const {
        const int length = static_cast<int>(prompt.size());
        if (length == 0) return {};

        // 1. Inkling special tokens (preserved verbatim).
        const auto inkling_user = marker("<|message_user|>");
        if (inkling_user != LLAMA_TOKEN_NULL) {
            const auto it = std::find(prompt.rbegin(), prompt.rend(), inkling_user);
            if (it != prompt.rend()) {
                const auto inkling_end = marker("<|end_message|>");
                const int turn_start = static_cast<int>(it.base() - prompt.begin()) - 1;
                const int content_start = turn_start + 1;
                const int content_end = inkling_end != LLAMA_TOKEN_NULL
                    ? static_cast<int>(std::find(prompt.begin() + content_start, prompt.end(), inkling_end) - prompt.begin())
                    : length;
                return {UserSpan::Kind::inkling, turn_start, content_start, content_end};
            }
        }

        // Helper for "<start>user\n...<end>" single-token special templates (ChatML, Gemma).
        const auto match_role_newline = [&](UserSpan::Kind kind, std::string_view start_text,
                                            std::string_view end_text) -> UserSpan {
            const auto start_tok = marker(start_text);
            if (start_tok == LLAMA_TOKEN_NULL) return {};
            const auto end_tok = marker(end_text);
            for (int i = length - 1; i >= 0; --i) {
                if (prompt[i] != start_tok) continue;
                std::string header;
                int body = -1;
                for (int j = i + 1; j < length && header.size() < 24; ++j) {
                    if (llama_vocab_is_control(vocab, prompt[j])) break;
                    const auto p = piece(prompt[j]);
                    header += p;
                    const auto nl = header.find('\n');
                    if (nl != std::string::npos) {
                        if (trim_spaces(std::string_view(header.data(), nl)) == "user") {
                            const auto local_nl = p.find('\n');
                            body = (local_nl != std::string::npos && local_nl + 1 < p.size()) ? j : j + 1;
                        }
                        break;
                    }
                }
                if (body >= 0) {
                    int content_end = length;
                    for (int k = body; k < length; ++k) {
                        if ((end_tok != LLAMA_TOKEN_NULL && prompt[k] == end_tok) || prompt[k] == start_tok) {
                            content_end = k;
                            break;
                        }
                    }
                    return {kind, i, body, content_end};
                }
            }
            return {};
        };

        // 2. ChatML (Qwen2 / Qwen3) special tokens.
        if (auto found = match_role_newline(UserSpan::Kind::chatml, "<|im_start|>", "<|im_end|>");
            found.kind != UserSpan::Kind::none) {
            return found;
        }

        // 3. Llama-3 special tokens.
        const auto l3_start = marker("<|start_header_id|>");
        const auto l3_end = marker("<|end_header_id|>");
        if (l3_start != LLAMA_TOKEN_NULL && l3_end != LLAMA_TOKEN_NULL) {
            const auto l3_eot = marker("<|eot_id|>");
            for (int i = length - 1; i >= 0; --i) {
                if (prompt[i] != l3_start) continue;
                std::string role;
                int header_end = -1;
                const int scan_limit = std::min(length, i + 16);
                for (int j = i + 1; j < scan_limit; ++j) {
                    if (prompt[j] == l3_end) {
                        header_end = j;
                        break;
                    }
                    if (llama_vocab_is_control(vocab, prompt[j])) break;
                    role += piece(prompt[j]);
                }
                if (header_end >= 0 && trim_spaces(role) == "user") {
                    int body = header_end + 1;
                    while (body < length && !llama_vocab_is_control(vocab, prompt[body]) &&
                           piece(prompt[body]).find_first_not_of(" \t\r\n") == std::string::npos) {
                        ++body;
                    }
                    int content_end = length;
                    for (int k = body; k < length; ++k) {
                        if ((l3_eot != LLAMA_TOKEN_NULL && prompt[k] == l3_eot) || prompt[k] == l3_start) {
                            content_end = k;
                            break;
                        }
                    }
                    return {UserSpan::Kind::llama3, i, body, content_end};
                }
            }
        }

        // 4. Gemma special tokens.
        if (auto found = match_role_newline(UserSpan::Kind::gemma, "<start_of_turn>", "<end_of_turn>");
            found.kind != UserSpan::Kind::none) {
            return found;
        }

        // Gemma 4 renamed the role delimiters while retaining the same framing.
        if (auto found = match_role_newline(UserSpan::Kind::gemma, "<|turn>", "<turn|>");
            found.kind != UserSpan::Kind::none) {
            return found;
        }

        // 5. Text-level chat template fallback + plain-text fallback.
        std::string full_text;
        std::vector<size_t> offsets;
        offsets.reserve(length + 1);
        for (int i = 0; i < length; ++i) {
            offsets.push_back(full_text.size());
            if (!llama_vocab_is_control(vocab, prompt[i])) {
                full_text += cached_piece(prompt[i]);
            }
        }
        offsets.push_back(full_text.size());

        const auto token_at_byte = [&](size_t b) {
            const auto it = std::upper_bound(offsets.begin(), offsets.end(), b);
            const int idx = static_cast<int>(it - offsets.begin()) - 1;
            return std::clamp(idx, 0, length);
        };
        const auto token_after_byte = [&](size_t b) {
            const auto it = std::lower_bound(offsets.begin(), offsets.end(), b);
            return std::clamp(static_cast<int>(it - offsets.begin()), 0, length);
        };
        const auto match_text_template = [&](UserSpan::Kind kind, std::string_view open_a,
                                             std::string_view open_b, std::string_view close_a,
                                             std::string_view close_b, bool skip_leading_ws) -> UserSpan {
            size_t pos = full_text.rfind(open_a);
            size_t len = open_a.size();
            if (!open_b.empty()) {
                const size_t pos_b = full_text.rfind(open_b);
                if (pos_b != std::string::npos && (pos == std::string::npos || pos_b > pos)) {
                    pos = pos_b;
                    len = open_b.size();
                }
            }
            if (pos == std::string::npos) return {};
            size_t body_byte = pos + len;
            if (skip_leading_ws) {
                while (body_byte < full_text.size() &&
                       (full_text[body_byte] == '\n' || full_text[body_byte] == '\r')) {
                    ++body_byte;
                }
            }
            size_t end_byte = full_text.size();
            for (std::string_view closer : {close_a, close_b}) {
                if (closer.empty()) continue;
                const size_t cpos = full_text.find(closer, body_byte);
                if (cpos != std::string::npos && cpos < end_byte) end_byte = cpos;
            }
            return {kind, token_at_byte(pos), token_after_byte(body_byte), token_after_byte(end_byte)};
        };

        if (auto found = match_text_template(UserSpan::Kind::chatml, "<|im_start|>user\n",
                                             "<|im_start|>user\r\n", "<|im_end|>", "<|im_start|>", false);
            found.kind != UserSpan::Kind::none) {
            return found;
        }
        if (auto found = match_text_template(UserSpan::Kind::llama3, "<|start_header_id|>user<|end_header_id|>",
                                             "", "<|eot_id|>", "<|start_header_id|>", true);
            found.kind != UserSpan::Kind::none) {
            return found;
        }
        if (auto found = match_text_template(UserSpan::Kind::gemma, "<start_of_turn>user\n",
                                             "<start_of_turn>user\r\n", "<end_of_turn>", "<start_of_turn>", false);
            found.kind != UserSpan::Kind::none) {
            return found;
        }

        if (auto found = match_text_template(UserSpan::Kind::gemma, "<|turn>user\n",
                                             "<|turn>user\r\n", "<turn|>", "<|turn>", false);
            found.kind != UserSpan::Kind::none) {
            return found;
        }

        // Plain-text fallback: strip trailing "Answer:" / "assistant:" cue if present.
        int content_start = 0;
        while (content_start < length && llama_vocab_is_control(vocab, prompt[content_start])) {
            ++content_start;
        }
        int turn_start = content_start;
        int content_end = length;
        size_t trimmed_end = full_text.size();
        while (trimmed_end > 0 &&
               (full_text[trimmed_end - 1] == ' ' || full_text[trimmed_end - 1] == '\t' ||
                full_text[trimmed_end - 1] == '\r' || full_text[trimmed_end - 1] == '\n')) {
            --trimmed_end;
        }
        if (trimmed_end > 0) {
            const size_t last_nl = full_text.rfind('\n', trimmed_end - 1);
            if (last_nl != std::string::npos) {
                const auto last_line = trim_spaces(
                    std::string_view(full_text.data() + last_nl + 1, trimmed_end - (last_nl + 1)));
                const auto lowered = ascii_lower(last_line);
                if (lowered == "answer:" || lowered == "assistant:" ||
                    last_line == "回答:" || last_line == "回答：") {
                    content_end = token_after_byte(last_nl);
                    if (lowered == "assistant:") {
                        const auto prefix_lower = ascii_lower(std::string_view(full_text.data(), last_nl));
                        size_t upos = prefix_lower.rfind("\nuser: ");
                        size_t ulen = 7;
                        if (upos != std::string::npos) {
                            turn_start = token_after_byte(upos + 1);
                            content_start = token_after_byte(upos + ulen);
                        } else if (prefix_lower.rfind("user: ", 0) == 0) {
                            turn_start = content_start;
                            content_start = token_after_byte(6);
                        }
                    }
                }
            }
        }
        return {UserSpan::Kind::plain, turn_start, content_start, content_end};
    }

    llama_token marker(std::string_view text) const {
        llama_token token;
        return llama_tokenize(vocab, text.data(), text.size(), &token, 1, false, true) == 1
            ? token : LLAMA_TOKEN_NULL;
    }

    double record_score(uint64_t terms) const {
        double score = 0;
        while (terms) {
            const unsigned index = lowest_bit(terms);
            score += record_weights[index];
            terms &= terms - 1;
        }
        return score;
    }

    static std::vector<std::string> excluded_labels(const std::string & query) {
        std::vector<std::string> labels;
        static const std::regex english(
            R"((?:^|[.!?]\s+)(?:please\s+)?(?:ignore|omit|exclude|do not use)\s+(?:the\s+)?([^.!?,;]+))",
            std::regex::icase);
        for (std::sregex_iterator it(query.begin(),query.end(),english), end; it!=end; ++it) {
            const auto label = (*it)[1].str();
            if (label.size() <= 48) labels.push_back(label);
        }
        // Extract the object of an explicit exclusion from the user's text.
        // Match only the record heading, so an audit record describing an
        // exclusion does not itself become excluded.
        for (std::string_view verb : {"は除外", "を除外", "を採用しない", "は採用しない",
                                      "を使わない", "は使わない", "は採用せず"}) {
            const auto at = query.find(verb);
            if (at == std::string::npos) continue;
            size_t first = 0;
            for (std::string_view separator : {"。", "、", "\n"}) {
                const auto boundary = query.rfind(separator, at);
                if (boundary != std::string::npos) first = std::max(first,boundary+separator.size());
            }
            auto label = query.substr(first,at-first);
            for (std::string_view generic : {"の記録", "の文書", "の項目"}) {
                if (label.size() > generic.size() &&
                    label.compare(label.size()-generic.size(),generic.size(),generic)==0) {
                    label.resize(label.size()-generic.size());
                    break;
                }
            }
            if (!label.empty() && label.size() <= 36) labels.push_back(std::move(label));
        }
        return labels;
    }

    static std::string_view record_heading(std::string_view line) {
        const auto start = line.find_first_not_of(" \t\r");
        if (start == std::string_view::npos) return {};
        line.remove_prefix(start);
        for (const auto & shape : {std::pair{std::string_view("【"),std::string_view("】")},
                                   std::pair{std::string_view("["),std::string_view("]")}}) {
            if (line.compare(0,shape.first.size(),shape.first) != 0) continue;
            const auto end = line.find(shape.second,shape.first.size());
            if (end != std::string_view::npos)
                return line.substr(shape.first.size(),end-shape.first.size());
        }
        const auto end = line.find_first_of(":|\r\n");
        return end > 48 ? std::string_view{} : line.substr(0,end);
    }

    // Reference IDs use ASCII letters, digits, hyphens and underscores.
    // A clipped token window is not an identifier boundary.
    static bool reference_char(unsigned char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
               (c >= '0' && c <= '9') || c == '-' || c == '_';
    }

    static bool reference_boundary(std::string_view text, size_t first, size_t last,
                                   bool left_continues, bool right_continues) {
        return !(first ? reference_char(text[first - 1]) : left_continues) &&
               !(last < text.size() ? reference_char(text[last]) : right_continues);
    }

    void build_records(int begin, int end) {
        record_prompt_end = end;
        records.clear();
        bridge_vocab.clear();
        bridge_df.clear();
        bridge_is_anchor.clear();
        query_term_keys.clear();
        record_weights.fill(0.0);

        // Cache token pieces once, including newlines. Never re-tokenize
        // normalized text as evidence, and reuse piece_cache instead of re-calling piece().
        std::vector<std::pair<int,int>> lines;
        int start = begin;
        for (int i = begin; i < end; ++i) {
            const auto token = prompt[i];
            const auto & text = cached_piece(token);
            if (text.find('\n') != std::string::npos || llama_vocab_is_control(vocab, token)) {
                if (i + 1 > start) lines.push_back({start, i + 1});
                start = i + 1;
            }
        }
        if (start < end) lines.push_back({start, end});
        while (!lines.empty() && std::all_of(prompt.begin() + lines.back().first,
                 prompt.begin() + lines.back().second, [&](llama_token id) {
                     return cached_piece(id).find_first_not_of(" \t\n\r") == std::string::npos;
                 })) lines.pop_back();
        if (lines.size() < 3) return;
        const int query_start = std::max(lines.back().first, end - 128);
        const auto reference_continues = [&](int token, int step) {
            for (int i = token; i >= begin && i < end; i += step) {
                if (llama_vocab_is_control(vocab, prompt[i])) return false;
                const auto & text = cached_piece(prompt[i]);
                if (!text.empty()) return reference_char(step < 0 ? text.back() : text.front());
            }
            return false;
        };
        const int query_begin = std::max(lines.back().first, end - 256);
        std::string query_text;
        for (int i = query_begin; i < end; ++i) query_text += cached_piece(prompt[i]);
        const auto labels = excluded_labels(query_text);
        const bool query_left_continues = reference_continues(query_begin - 1, -1);
        std::vector<std::string> references;
        {
            // Fast O(N) ASCII scanner equivalent to [A-Za-z][A-Za-z0-9]{0,15}[-_][0-9][A-Za-z0-9-]{1,20}
            // with reference_boundary() check (avoids slow std::regex backtracking).
            const auto is_alpha = [](unsigned char c) {
                return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
            };
            const auto is_digit = [](unsigned char c) { return c >= '0' && c <= '9'; };
            const auto is_alnum = [&](unsigned char c) { return is_alpha(c) || is_digit(c); };
            const size_t n = query_text.size();
            size_t i = 0;
            while (i < n) {
                if (!is_alpha(static_cast<unsigned char>(query_text[i]))) {
                    ++i;
                    continue;
                }
                const size_t ref_start = i;
                // Only valid if left boundary is not a reference_char.
                if (ref_start ? reference_char(query_text[ref_start - 1]) : query_left_continues) {
                    ++i;
                    continue;
                }
                size_t j = ref_start + 1;
                const size_t max_prefix = std::min(n, ref_start + 16);
                while (j < max_prefix && is_alnum(static_cast<unsigned char>(query_text[j]))) {
                    ++j;
                }
                if (j < n && (query_text[j] == '-' || query_text[j] == '_') &&
                    j + 1 < n && is_digit(static_cast<unsigned char>(query_text[j + 1]))) {
                    size_t k = j + 2;
                    const size_t max_tail = std::min(n, j + 2 + 20);
                    while (k < max_tail &&
                           (is_alnum(static_cast<unsigned char>(query_text[k])) || query_text[k] == '-')) {
                        ++k;
                    }
                    if (k >= j + 3 && reference_boundary(query_text, ref_start, k, query_left_continues, false)) {
                        references.emplace_back(query_text, ref_start, k - ref_start);
                        i = k;
                        continue;
                    }
                }
                ++i;
            }
        }

        // Collect all candidate query terms (anchors + sub-atoms + token-level non-ASCII)
        // and bigram phrases using cached pieces.
        struct QueryCand {
            std::string key;
            bool is_anchor = false;
            int first_seen = 0;
        };
        std::vector<QueryCand> query_cands;
        std::unordered_map<std::string, size_t> query_cand_idx;
        const auto add_query_cand = [&](std::string key, bool is_anchor) {
            if (key.empty()) return;
            auto [it, inserted] = query_cand_idx.try_emplace(key, query_cands.size());
            if (inserted) {
                query_cands.push_back({std::move(key), is_anchor, static_cast<int>(query_cands.size())});
            } else if (is_anchor) {
                query_cands[it->second].is_anchor = true;
            }
        };

        std::string tail_query_text;
        std::unordered_map<uint64_t, int> phrases;
        const auto join = [](llama_token a, llama_token b) {
            return (static_cast<uint64_t>(a) << 32) | static_cast<uint32_t>(b);
        };
        for (int i = query_start; i < end; ++i) {
            const auto token = prompt[i];
            if (!llama_vocab_is_control(vocab, token)) {
                const auto & p = cached_piece(token);
                tail_query_text += p;
                auto w = term_from_piece(token, p);
                if (!w.empty()) add_query_cand(std::move(w), false);
            }
            if (i > query_start) phrases.try_emplace(join(prompt[i - 1], token), 0);
        }
        for (auto & item : extract_anchors_and_parts(tail_query_text)) {
            add_query_cand(std::move(item.key), item.is_anchor);
        }
        if (query_cands.empty()) return;

        for (int i = begin + 1; i < query_start; ++i) {
            const auto hit = phrases.find(join(prompt[i - 1], prompt[i]));
            if (hit != phrases.end()) ++hit->second;
        }
        std::unordered_map<uint64_t, double> phrase_weights;
        phrase_weights.reserve(phrases.size());
        for (const auto & kv : phrases) {
            phrase_weights.emplace(kv.first, std::log1p(double(query_start - begin) / (1.0 + kv.second)));
        }

        std::vector<std::pair<int,int>> candidates;
        candidates.reserve(lines.size());
        const int max_rec = std::max(4, 2 * limit);
        const int step_rec = std::max(4, limit);
        for (const auto & line : lines) {
            const auto [la, lb] = line;
            if (lb > query_start || lb - la < 3) continue;
            if (lb - la <= max_rec) {
                candidates.push_back({la, lb});
            } else {
                for (int s = la; s < lb; s += step_rec) {
                    const int e = std::min(lb, s + max_rec);
                    if (e - s >= 3) candidates.push_back({s, e});
                    if (e == lb) break;
                }
            }
        }

        struct PendingRecord {
            int a, b;
            double phrase_score;
            bool excluded;
            bool suffix_excluded;
            bool has_reference;
            std::vector<uint32_t> term_ids;
        };
        std::vector<PendingRecord> pending;
        pending.reserve(candidates.size());

        const auto intern_term = [&](const std::string & key, bool is_anchor) -> uint32_t {
            auto [it, inserted] = bridge_vocab.try_emplace(key, static_cast<uint32_t>(bridge_df.size()));
            if (inserted) {
                bridge_df.push_back(0);
                bridge_is_anchor.push_back(is_anchor ? 1 : 0);
            } else if (is_anchor) {
                bridge_is_anchor[it->second] = 1;
            }
            return it->second;
        };

        for (const auto & line : candidates) {
            const auto [a, b] = line;
            if (b > query_start || b - a < 3 || b - a > max_rec ||
                std::any_of(prompt.begin() + a, prompt.begin() + b, [&](llama_token token) {
                    return llama_vocab_is_control(vocab, token);
                })) continue;

            std::string raw;
            double pscore = 0;
            std::vector<uint32_t> rec_ids;
            for (int i = a; i < b; ++i) {
                const auto & p = cached_piece(prompt[i]);
                raw += p;
                auto w = term_from_piece(prompt[i], p);
                if (!w.empty()) {
                    rec_ids.push_back(intern_term(w, false));
                }
                if (i > a) {
                    const auto ph = phrase_weights.find(join(prompt[i - 1], prompt[i]));
                    if (ph != phrase_weights.end()) pscore += ph->second;
                }
            }
            for (const auto & item : extract_anchors_and_parts(raw)) {
                rec_ids.push_back(intern_term(item.key, item.is_anchor));
            }
            std::sort(rec_ids.begin(), rec_ids.end());
            rec_ids.erase(std::unique(rec_ids.begin(), rec_ids.end()), rec_ids.end());
            for (uint32_t tid : rec_ids) {
                ++bridge_df[tid];
            }

            bool excluded = false;
            bool suffix_excluded = false;
            bool has_reference = false;
            if (!labels.empty() || !references.empty()) {
                if (!labels.empty()) {
                    const auto heading = record_heading(raw);
                    const auto normalized = ascii_lower(trim_spaces(heading));
                    excluded = std::any_of(labels.begin(), labels.end(), [&](const std::string & label) {
                        return heading.find(label) != std::string_view::npos;
                    });
                    constexpr std::string_view suffix = " only";
                    if (!excluded && normalized.size() > suffix.size() &&
                        normalized.compare(normalized.size() - suffix.size(), suffix.size(), suffix) == 0) {
                        const auto parent_heading = normalized.substr(0, normalized.size() - suffix.size());
                        suffix_excluded = std::any_of(labels.begin(), labels.end(), [&](const std::string & label) {
                            return parent_heading == label || parent_heading + "s" == label;
                        });
                    }
                }
                if (!references.empty()) {
                    has_reference = std::any_of(references.begin(), references.end(), [&](const std::string & ref) {
                        for (size_t pos = raw.find(ref); pos != std::string::npos; pos = raw.find(ref, pos + 1)) {
                            const size_t stop = pos + ref.size();
                            if (reference_boundary(raw, pos, stop,
                                    pos == 0 && reference_continues(line.first - 1, -1),
                                    stop == raw.size() && reference_continues(line.second, 1))) return true;
                        }
                        return false;
                    });
                }
            }
            pending.push_back({a, b, pscore, excluded, suffix_excluded, has_reference, std::move(rec_ids)});
        }
        if (pending.empty()) return;

        // Prioritize exact compound anchors and rarest IDF terms into the 64-bit mask.
        const auto cand_df = [&](const QueryCand & c) -> uint32_t {
            const auto it = bridge_vocab.find(c.key);
            return it != bridge_vocab.end() ? bridge_df[it->second] : 0u;
        };
        std::sort(query_cands.begin(), query_cands.end(), [&](const QueryCand & a, const QueryCand & b) {
            const uint32_t dfa = cand_df(a);
            const uint32_t dfb = cand_df(b);
            const bool hita = dfa > 0;
            const bool hitb = dfb > 0;
            if (hita != hitb) return hita > hitb;
            if (a.is_anchor != b.is_anchor) return a.is_anchor > b.is_anchor;
            if (dfa != dfb) return dfa < dfb;
            return a.first_seen < b.first_seen;
        });

        const size_t qcount = std::min<size_t>(query_cands.size(), kMaxQueryTerms);
        std::vector<int8_t> term_to_qbit(bridge_df.size(), -1);
        for (size_t qi = 0; qi < qcount; ++qi) {
            const auto & c = query_cands[qi];
            query_term_keys.emplace(c.key, static_cast<int>(qi));
            const auto it = bridge_vocab.find(c.key);
            const uint32_t df = it != bridge_vocab.end() ? bridge_df[it->second] : 0u;
            const double idf = std::log1p(double(pending.size()) / (1.0 + df));
            record_weights[qi] = idf * (c.is_anchor ? kAnchorMultiplier : 1.0);
            if (it != bridge_vocab.end()) {
                term_to_qbit[it->second] = static_cast<int8_t>(qi);
            }
        }

        records.reserve(pending.size());
        for (auto & pr : pending) {
            uint64_t terms = 0;
            std::vector<uint32_t> non_query_ids;
            non_query_ids.reserve(pr.term_ids.size());
            for (uint32_t tid : pr.term_ids) {
                const int8_t qbit = term_to_qbit[tid];
                if (qbit >= 0) {
                    terms |= uint64_t{1} << qbit;
                } else {
                    non_query_ids.push_back(tid);
                }
            }
            records.push_back({pr.a, pr.b, terms, pr.phrase_score, pr.excluded,
                               pr.suffix_excluded, pr.has_reference, std::move(non_query_ids)});
        }
        if (gen_tail_dirty) {
            refresh_gen_anchors();
        }
    }

    static bool word_char(unsigned char c) {
        return c >= 128 || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
               (c >= '0' && c <= '9');
    }

    std::string piece(llama_token token) const {
        char bytes[256];
        const int size = llama_token_to_piece(vocab, token, bytes, sizeof(bytes), 0, false);
        return size > 0 ? std::string(bytes, size) : std::string{};
    }

    std::string term_from_piece(llama_token token, std::string_view text) const {
        if (llama_vocab_is_control(vocab, token)) {
            return {};
        }
        std::string result;
        bool non_ascii = false;
        for (const unsigned char c : text) {
            if (!word_char(c)) {
                continue;
            }
            non_ascii |= c >= 128;
            result += c >= 'A' && c <= 'Z' ? char(c + ('a' - 'A')) : char(c);
        }
        return result.size() >= 3 || non_ascii ? result : std::string{};
    }

    const llama_vocab * vocab;
    const std::vector<llama_token> & prompt;
    int limit;
    RenderedUserSpan rendered;
    mutable bool span_ready = false;
    mutable UserSpan user_span;
    mutable std::unordered_map<llama_token, std::string> piece_cache;
    bool matches_ready = false;
    int archive_end = 0;
    std::vector<int8_t> matches;
    std::vector<double> weights;
    std::vector<int> win_counts;
    int win_end = 0;
    int win_active = 0;
    double win_score = 0;
    int best_start = 0;
    int best_end = 0;
    double best_score = 0;
    json restored_ranges = json::array();
    int record_prompt_end = -1;
    std::array<double, kMaxQueryTerms> record_weights{};
    std::vector<Record> records;
    std::unordered_map<std::string, uint32_t> bridge_vocab;
    std::vector<uint32_t> bridge_df;
    std::vector<uint8_t> bridge_is_anchor;
    std::unordered_map<std::string, int> query_term_keys;
    std::vector<llama_token> gen_tail_tokens;
    std::vector<std::pair<uint32_t, double>> gen_anchor_targets;
    uint64_t last_raw_tail_hash = 0;
    uint64_t gen_anchor_hash = 0;
    bool gen_tail_dirty = false;
};

using TokenObserver = std::function<bool(const std::vector<llama_token> &)>;
using ResponseStarts = std::vector<std::vector<llama_token>>;

class ResponsePrefix {
public:
    explicit ResponsePrefix(ResponseStarts candidates) : starts(std::move(candidates)) {}

    bool active() const { return !starts.empty(); }

    llama_token sample(Session & session, llama_sampler * sampler, int vocabulary, int output_index = -1) {
        allowed.clear();
        for (const auto & start : starts) {
            allowed.push_back(start[position]);
        }
        const auto token = session.sample(sampler, vocabulary, allowed, output_index);
        const auto complete = [&](const auto & start) {
            return start[position] == token && start.size() == position + 1;
        };
        if (std::any_of(starts.begin(), starts.end(), complete)) {
            starts.clear();
        } else {
            starts.erase(std::remove_if(starts.begin(), starts.end(), [&](const auto & start) {
                return start[position] != token;
            }), starts.end());
        }
        ++position;
        return token;
    }

private:
    ResponseStarts starts;
    std::vector<llama_token> allowed;
    size_t position = 0;
};

struct TextBoundary {
    llama_token end = LLAMA_TOKEN_NULL;
    llama_token thinking = LLAMA_TOKEN_NULL;
    llama_token text = LLAMA_TOKEN_NULL;

    bool ends(const llama_vocab * vocab, llama_token token, bool & in_text) const {
        if (token == thinking) {
            in_text = false;
        } else if (token == text) {
            in_text = true;
        }
        return llama_vocab_is_eog(vocab, token) || (in_text && token == end);
    }
};

struct SamplingParams {
    float temperature = 0.0f;
    float top_p = 1.0f;
    uint32_t seed = 0;
};

static json full_context(llama_model * model, const std::vector<llama_token> & prompt,
                         int budget, int threads, llama_sampler * sampler = nullptr,
                         const TextBoundary & boundary = {}, const TokenObserver & observe = {},
                         ResponseStarts starts = {}, const std::vector<llama_token> & draft = {}) {
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    double prefill_seconds = 0;
    // Inkling also stores short-convolution state. Retain enough snapshots
    // to roll that state back alongside the attention keys and values.
    const int rollback = draft.size() > 1 ? static_cast<int>(draft.size()) - 1 : 0;
    // Reserve room for ordinary answers before growing towards the caller's
    // full token budget. Cache allocation must not depend on the user supplying
    // a small output limit.
    int room = std::min(budget, 512);
    std::unique_ptr<Session> target;
    bool compact_kv = false;
    const auto allocate = [&](int snapshots) {
        target.reset();
        const int limit = static_cast<int>(prompt.size()) + room;
        try {
            target = std::make_unique<Session>(model, limit, threads, false, 0, snapshots, compact_kv);
        } catch (const std::runtime_error &) {
            if (compact_kv) {
                throw;
            }
            compact_kv = true;
            target = std::make_unique<Session>(model, limit, threads, false, 0, snapshots, compact_kv);
        }
        const auto before_prefill = Clock::now();
        target->append(prompt.data(), prompt.size());
        target->synchronize();
        prefill_seconds += std::chrono::duration<double>(Clock::now() - before_prefill).count();
    };
    allocate(rollback);
    const double initial_prefill_seconds = prefill_seconds;
    const auto * vocab = llama_model_get_vocab(model);
    const int vocabulary = llama_vocab_n_tokens(vocab);
    ResponsePrefix prefix(std::move(starts));
    std::vector<llama_token> tokens;
    bool stopped = false;
    bool in_text = true;
    size_t accepted = 0;
    auto sampled_first = started, sampled_last = started;
    const auto commit = [&](llama_token token) {
        sampled_last = Clock::now();
        if (tokens.empty()) {
            sampled_first = sampled_last;
        }
        tokens.push_back(token);
        stopped = boundary.ends(vocab, token, in_text) || (observe && !observe(tokens));
    };

    if (!draft.empty()) {
        const auto first = prefix.sample(*target, sampler, vocabulary);
        commit(first);
        if (first == draft.front()) {
            ++accepted;
            if (!stopped && draft.size() > 1) {
                // Verify the remaining proposal in one causal batch. Only the
                // target sampler advances. Discard speculative KV on mismatch.
                target->append_draft(draft.data(), draft.size() - 1);
                for (size_t i = 1; i < draft.size(); ++i) {
                    const auto token = prefix.sample(*target, sampler, vocabulary, i - 1);
                    commit(token);
                    if (token == draft[i]) {
                        ++accepted;
                    }
                    if (stopped) {
                        break;
                    }
                    if (token != draft[i]) {
                        if (!target->discard_after(prompt.size() + i)) {
                            target->reset();
                            target->append(prompt.data(), prompt.size());
                            target->append(tokens.data(), i);
                        }
                        break;
                    }
                }
            }
        }
    }
    while (!stopped && tokens.size() < static_cast<size_t>(budget)) {
        if (!tokens.empty()) {
            if (target->position == static_cast<llama_pos>(prompt.size()) + room) {
                room = std::min(budget, room * 2);
                allocate(0);
                target->append(tokens.data(), tokens.size() - 1);
            }
            target->step(tokens.back());
        }
        commit(prefix.sample(*target, sampler, vocabulary));
    }
    if (!stopped && !tokens.empty() && target->position < static_cast<llama_pos>(prompt.size()) + room) {
        target->step(tokens.back());
    }
    return {{"mode", "baseline"}, {"tokens", tokens}, {"text", detokenize(vocab, tokens)},
            {"global_positions", target->position}, {"prompt_tokens", prompt.size()}, {"stopped", stopped},
            {"draft_proposed", draft.size()}, {"draft_accepted", accepted},
            {"prefill_seconds", initial_prefill_seconds},
            {"first_seconds", std::chrono::duration<double>(sampled_first - started).count()},
            {"decode_seconds", std::chrono::duration<double>(sampled_last - sampled_first).count()},
            {"total_seconds", std::chrono::duration<double>(Clock::now() - started).count()},
            {"kv_type", compact_kv ? "q8_0" : "f16"}};
}

static json recgen(Weights & weights, llama_model * model, const std::vector<llama_token> & prompt,
                   int chunk, int history_limit, int recall_limit, int budget, int threads,
                   llama_sampler * sampler = nullptr, const TextBoundary & boundary = {},
                   const TokenObserver & observe = {}, ResponseStarts starts = {}) {
    const int complete = static_cast<int>(prompt.size()) / chunk;
    const float scale = rms(weights.embedding(prompt.front()));
    require(std::isfinite(scale) && scale > 0, "invalid original embedding RMS");
    Session coarse(model, std::max(1, static_cast<int>((prompt.size() + budget) / chunk)), threads);
    const auto * vocab = llama_model_get_vocab(model);
    PromptRecall recall(vocab, prompt, recall_limit);
    // One parent prefix, retrieved span, recent history, and at most chunk - 1 new positions.
    Session local(model, recall_limit + history_limit + chunk + 1, threads);
    std::vector<std::vector<float>> states;
    states.reserve(chunk);
    int consumed = complete * chunk;
    int coarse_prefixes = 0;
    int recall_prefixes = 0;
    int max_retrieved = 0;
    std::vector<llama_token> history(
        prompt.begin() + std::max(0, consumed - history_limit), prompt.begin() + consumed);
    const auto remember = [&](llama_token token) {
        ++consumed;
        if (history_limit > 0) {
            if (static_cast<int>(history.size()) == history_limit) {
                history.erase(history.begin());
            }
            history.push_back(token);
        }
    };
    const auto start_chunk = [&] {
        local.reset();
        if (coarse.position > 0 && consumed > static_cast<int>(history.size())) {
            local.step(at_scale(coarse.hidden(), scale));
            ++coarse_prefixes;
        }
        const auto retrieved = recall.retrieve(consumed - static_cast<int>(history.size()));
        if (!retrieved.empty()) {
            local.append(retrieved.data(), static_cast<int>(retrieved.size()));
            ++recall_prefixes;
            max_retrieved = std::max(max_retrieved, static_cast<int>(retrieved.size()));
        }
        if (!history.empty()) {
            local.append(history.data(), static_cast<int>(history.size()));
        }
    };

    constexpr int prefill_batch = 128;
    std::vector<std::vector<float>> latents;
    latents.reserve(prefill_batch);
    for (int block = 0; block < complete; ++block) {
        for (int offset = 0; offset < chunk; ++offset) {
            states.push_back(weights.embedding(prompt[block * chunk + offset]));
        }
        latents.push_back(chunk_summary(states, scale));
        states.clear();
        const bool final_batch = block + 1 == complete;
        if (final_batch || static_cast<int>(latents.size()) == prefill_batch) {
            coarse.prefill_latents(latents, final_batch);
            latents.clear();
        }
    }
    start_chunk();
    for (size_t i = complete * chunk; i < prompt.size(); ++i) {
        states.push_back(local.position == 0 ? weights.embedding(prompt[i]) : local.hidden());
        local.step(prompt[i]);
        remember(prompt[i]);
    }

    std::vector<llama_token> tokens;
    int local_peak = local.position;
    int recursive_updates = 0;
    bool stopped = false;
    bool in_text = true;
    ResponsePrefix prefix(std::move(starts));
    for (int i = 0; i < budget; ++i) {
        const auto token = prefix.sample(local, sampler, llama_vocab_n_tokens(vocab));
        tokens.push_back(token);
        if (boundary.ends(vocab, token, in_text)) {
            stopped = true;
            break;
        }
        if (observe && !observe(tokens)) {
            stopped = true;
            break;
        }
        // The hidden row that predicted this token is its top-down reconstruction.
        states.push_back(local.hidden());
        remember(token);
        if (static_cast<int>(states.size()) == chunk) {
            coarse.step(chunk_summary(states, scale));
            ++recursive_updates;
            if (consumed == static_cast<int>(history.size())) {
                local.step(token);
            } else {
                start_chunk();
            }
            states.clear();
        } else {
            local.step(token);
        }
        local_peak = std::max(local_peak, local.position);
    }
    require(local_peak <= recall_limit + history_limit + chunk &&
                coarse.position == complete + recursive_updates,
            "RecGen violated its position budget");
    return {{"mode", "recgen"}, {"tokens", tokens}, {"text", detokenize(vocab, tokens)},
            {"prompt_tokens", prompt.size()}, {"stopped", stopped},
            {"prefill_chunks", complete}, {"recursive_updates", recursive_updates},
            {"global_positions", coarse.position}, {"max_local_positions", local_peak},
            {"coarse_prefixes", coarse_prefixes}, {"exact_history_limit", history_limit},
            {"recall_prefixes", recall_prefixes}, {"max_retrieved_positions", max_retrieved},
            {"recall_source_range", recall.range()}};
}

#include "hiergen_model.h"
#include "photon_retrofit.h"

static json receive_bundle_config() {
    std::string line;
    require(bool(std::getline(std::cin, line)), "missing PHOTON bundle initialization");
    auto manifest = json::parse(line);
    require(manifest.at("format") == portable_format, "unsupported PHOTON bundle configuration");
    const auto source = manifest.at("source").at("path").get<std::string>();
    const auto weights = manifest.at("hierarchy").at("weights").get<std::string>();
    require(fs::u8path(source).is_absolute() && fs::u8path(weights).is_absolute(), "invalid PHOTON cache paths");
    return manifest;
}

static std::vector<llama_token> tokenize(llama_model * model, const std::string & text, int prompt_limit) {
    require(!text.empty() && text.size() <= 4 * 1024 * 1024, "invalid prompt size");
    const auto * vocab = llama_model_get_vocab(model);
    const int count = -llama_tokenize(vocab, text.data(), text.size(), nullptr, 0, true, true);
    require(count > 0 && count <= prompt_limit, "prompt exceeds the model context");
    std::vector<llama_token> prompt(count);
    require(llama_tokenize(vocab, text.data(), text.size(), prompt.data(), count, true, true) == count,
            "could not tokenize the prompt");
    return prompt;
}

// Project byte offsets from the rendered template onto the already-tokenized
// prompt. A boundary-spanning token belongs to the span at the start, but not
// at the end: avoid feeding a following role marker into retrieval.
static RenderedUserSpan rendered_user_span(llama_model * model, const std::string & text,
                                            const std::vector<llama_token> & prompt,
                                            const json & bounds) {
    if (!bounds.is_array() || bounds.size() != 2 ||
        !bounds[0].is_number_integer() || !bounds[1].is_number_integer()) return {};
    const auto begin = bounds[0].get<int64_t>();
    const auto end = bounds[1].get<int64_t>();
    if (begin < 0 || end <= begin || end > static_cast<int64_t>(text.size())) return {};
    const auto utf8_boundary = [&](int64_t offset) {
        return offset == static_cast<int64_t>(text.size()) ||
               (static_cast<unsigned char>(text[offset]) & 0xc0) != 0x80;
    };
    if (!utf8_boundary(begin) || !utf8_boundary(end)) return {};
    const auto * vocab = llama_model_get_vocab(model);
    const auto align = [&](int64_t bytes) {
        if (bytes == static_cast<int64_t>(text.size())) return static_cast<int>(prompt.size());
        const int count = -llama_tokenize(vocab, text.data(), bytes, nullptr, 0, true, true);
        if (count < 0 || count > static_cast<int>(prompt.size()) + 8) return -1;
        std::vector<llama_token> prefix(count);
        if (llama_tokenize(vocab, text.data(), bytes, prefix.data(), count, true, true) != count) return -1;
        const auto mismatch = std::mismatch(prefix.begin(), prefix.end(), prompt.begin(), prompt.end());
        if (prefix.end() - mismatch.first > 8) return -1;
        return static_cast<int>(mismatch.second - prompt.begin());
    };
    const int a = align(begin), b = align(end);
    return a >= 0 && b > a ? RenderedUserSpan{a, b} : RenderedUserSpan{};
}

class Runtime {
public:
    explicit Runtime(json config, const GpuOptions & options = {})
        : manifest(std::move(config)), weights(fs::u8path(manifest.at("source").at("path").get<std::string>()),
                                                  manifest.at("format") == portable_format),
          model(load_checked(options)) {
        weights.prefer_gpu_projection = options.gpu;
        const auto & version = manifest.at("format");
        if (version == hiergen_format || version == portable_format ||
            version == retrofit_format || version == retrofit_pooling_format ||
            version == retrofit_split_pooling_format) {
            const auto & description = manifest.at("hierarchy");
            const auto path = fs::u8path(description.at("weights").get<std::string>());
            if (version != hiergen_format && version != portable_format) {
                retrofit = std::make_unique<RetrofitHierarchy>(path, weights.width, description);
            } else {
                learned = std::make_unique<LearnedHierarchy>(path, weights.width, description);
            }
        }
    }

    bool portable_mode() const { return manifest.at("format") == portable_format; }
    bool supports_compact_kv() const { return static_cast<bool>(learned); }
    bool supports_header_first() const {
        return portable_mode() && learned && learned->has_learned_converter();
    }

    json generate(const std::vector<llama_token> & prompt, int budget, int threads,
                  llama_sampler * sampler = nullptr, const TextBoundary & boundary = {},
                  const TokenObserver & observe = {}, ResponseStarts starts = {},
                  SamplingParams sampling = {}, RenderedUserSpan rendered = {},
                  bool header_first = false, int inkling_header_begin = -1, bool compact_kv = false,
                  bool fast_prefill = false) {
        if (learned) {
            return hiergen(*learned, weights, model.get(), prompt, budget, threads, sampler, boundary,
                           observe, std::move(starts), nullptr, sampling, rendered, header_first, inkling_header_begin, true, compact_kv, fast_prefill);
        }
        if (retrofit) {
            return generate_retrofit(*retrofit, weights, model.get(), prompt, budget, threads, sampler,
                                     boundary, observe, std::move(starts));
        }
        if (manifest.at("format") != format) {
            return generate_hierarchy(prompt, budget, threads, sampler, boundary, observe, std::move(starts));
        }
        const int count = std::min(budget, manifest.at("verification").at("draft_tokens").get<int>());
        std::vector<llama_token> draft;
        try {
            draft = generate_hierarchy(prompt, count, threads, nullptr, boundary, {}, starts)
                        .at("tokens").get<std::vector<llama_token>>();
        } catch (const std::runtime_error & error) {
            // The hierarchy is optional for a validated answer.
            std::cerr << "PHOTON draft unavailable: " << error.what() << '\n';
        }
        auto result = full_context(model.get(), prompt, budget, threads, sampler, boundary, observe,
                                   std::move(starts), draft);
        result["mode"] = "verified";
        return result;
    }

    json generate_hierarchy(const std::vector<llama_token> & prompt, int budget, int threads,
                            llama_sampler * sampler = nullptr, const TextBoundary & boundary = {},
                            const TokenObserver & observe = {}, ResponseStarts starts = {}) {
        require(!learned && !retrofit, "trained PHOTON manifest uses HierGen; use configured mode");
        return recgen(weights, model.get(), prompt, manifest.at("chunk_size").get<int>(),
                      manifest.at("exact_history").get<int>(), manifest.value("recall_tokens", 0),
                      budget, threads, sampler, boundary, observe, std::move(starts));
    }

    llama_model * get() const { return model.get(); }

    json retrofit_study(const std::vector<llama_token> & prompt, llama_token target, int threads,
                        bool study_retention = false) {
        require(bool(retrofit), "study requires a retrofit manifest");
        const auto * vocab = llama_model_get_vocab(model.get());
        json scores;
        generate_retrofit(*retrofit, weights, model.get(), prompt, 1, threads,
                          nullptr, {}, {}, {}, &scores, target, nullptr, false, nullptr, study_retention);
        Session flat(model.get(), prompt.size(), threads, false);
        flat.append(prompt.data(), prompt.size());
        scores["flat"] = retrofit_token_score(flat.logits(llama_vocab_n_tokens(vocab)), target);
        for (auto & score : scores) {
            const auto token = score.at("argmax").get<llama_token>();
            score["argmax_text"] = detokenize(vocab, {token}, true);
        }
        return {{"tokens", prompt.size()}, {"target", target}, {"scores", scores},
                {"target_text", detokenize(vocab, {target}, true)}};
    }

    json probe_state_footprint(const std::vector<llama_token> & prompt, int budget, int threads, bool reference) {
        if (reference) {
            Session flat(model.get(), prompt.size() + budget, threads, false);
            const auto started = std::chrono::steady_clock::now();
            flat.append(prompt.data(), prompt.size());
            flat.synchronize();
            const auto prefilled = std::chrono::steady_clock::now();
            return {{"mode", "original_gguf"}, {"prompt_tokens", prompt.size()},
                    {"prefill_seconds", std::chrono::duration<double>(prefilled - started).count()},
                    {"sessions", {{"flat", flat.state_footprint()}}}, {"retained_latent_bytes", 0}};
        }
        require(bool(retrofit), "state footprint requires a retrofit manifest");
        json study;
        generate_retrofit(*retrofit, weights, model.get(), prompt, budget, threads,
                          nullptr, {}, {}, {}, nullptr, LLAMA_TOKEN_NULL, &study);
        return study;
    }

    json probe_first_transition(const std::vector<llama_token> & tokens, int split, int threads) {
        require(bool(retrofit) && tokens.size() == static_cast<size_t>(retrofit->levels.front().chunk) &&
                    split > 0 && split < tokens.size(),
                "first transition requires exactly one chunk and a split inside it");
        const auto * vocab = llama_model_get_vocab(model.get());
        const int vocabulary = llama_vocab_n_tokens(vocab);
        require(std::all_of(tokens.begin(), tokens.end(), [&](llama_token token) {
            return token >= 0 && token < vocabulary;
        }), "first transition input contains an invalid token");
        const std::vector<llama_token> prefix(tokens.begin(), tokens.begin() + split);
        const std::vector<llama_token> forced(tokens.begin() + split, tokens.end());
        require(std::none_of(forced.begin(), forced.end(), [&](llama_token token) {
            return llama_vocab_is_eog(vocab, token);
        }), "forced continuation must not contain end-of-generation tokens");
        json transition;
        auto generated = generate_retrofit(*retrofit, weights, model.get(), prefix, forced.size() + 1, threads,
                                           nullptr, {}, {}, {forced}, nullptr, LLAMA_TOKEN_NULL, nullptr, false,
                                           &transition);
        const auto emitted = generated.at("tokens").get<std::vector<llama_token>>();
        require(!transition.is_null() && emitted.size() == forced.size() + 1 &&
                    std::equal(forced.begin(), forced.end(), emitted.begin()),
                "first transition did not consume the forced continuation");
        auto prefilled = first_retrofit_logits(tokens, threads);
        Session reference(model.get(), tokens.size(), threads, false);
        reference.append(tokens.data(), tokens.size());
        const auto logits = reference.logits(vocabulary);
        const auto target = static_cast<llama_token>(std::max_element(logits.begin(), logits.end()) - logits.begin());
        const auto learned = prefilled.at("local_prefix").get<RetrofitHierarchy::Rows>();
        Session local(model.get(), learned.size() + 8, threads, false);
        json boundary_context = json::object();
        for (const int retained : {1, 4, 8}) {
            if (tokens.size() < static_cast<size_t>(retained)) {
                continue;
            }
            RetrofitHierarchy::Rows suffix;
            for (auto token = tokens.end() - retained; token != tokens.end(); ++token) {
                suffix.push_back(weights.normalized_embedding(*token));
            }
            auto conditioned = learned;
            conditioned.insert(conditioned.end(), suffix.begin(), suffix.end());
            local.reset();
            local.append_latents(conditioned);
            auto with_condition = local.logits(vocabulary);
            local.reset();
            local.append_latents(suffix);
            boundary_context[std::to_string(retained)] = {
                {"condition_and_suffix", with_condition}, {"suffix_only", local.logits(vocabulary)}};
        }
        return {{"tokens", tokens}, {"split", split}, {"incremental", std::move(transition)},
                {"prefilled", {{"logits", prefilled.at("logits")},
                               {"preceding_parent", prefilled.at("preceding_parent")}}},
                {"reference_logits", logits}, {"reference_argmax", target},
                {"boundary_context", std::move(boundary_context)},
                {"parent_variants", retrofit_study(tokens, target, threads)}};
    }

    json probe_pair_choice(const std::vector<llama_token> & tokens, const std::array<llama_token, 2> & choices,
                          int threads, bool reference) {
        const int vocabulary = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        const auto valid = [vocabulary](llama_token token) { return token >= 0 && token < vocabulary; };
        require(!tokens.empty() && std::all_of(tokens.begin(), tokens.end(), valid) &&
                    choices[0] != choices[1] && std::all_of(choices.begin(), choices.end(), valid),
                "invalid paired choice tokens");
        std::vector<float> logits;
        if (reference) {
            Session flat(model.get(), tokens.size(), threads, false);
            flat.append(tokens.data(), tokens.size());
            logits = flat.logits(vocabulary);
        } else {
            require(bool(retrofit), "paired choice requires a retrofit manifest");
            json diagnostic;
            generate_retrofit(*retrofit, weights, model.get(), tokens, 1, threads, nullptr, {}, {}, {},
                              &diagnostic);
            logits = diagnostic.at("logits").get<std::vector<float>>();
        }
        return {{"input_tokens", tokens.size()}, {"choices", choices},
                {"correct", retrofit_token_score(logits, choices[0])},
                {"alternative", retrofit_token_score(logits, choices[1])},
                {"correct_log_odds", double(logits[choices[0]]) - logits[choices[1]]}};
    }

    json probe_without_initial_prefix(const std::vector<llama_token> & prompt, int budget, int threads,
                                      llama_sampler * sampler, const TextBoundary & boundary,
                                      ResponseStarts starts) {
        require(bool(retrofit), "initial prefix ablation requires a retrofit");
        auto result = generate_retrofit(*retrofit, weights, model.get(), prompt, budget, threads, sampler,
                                        boundary, {}, std::move(starts), nullptr, LLAMA_TOKEN_NULL, nullptr, true);
        result["initial_prefix_ablated"] = true;
        return result;
    }

    json probe_local_start_logits(const std::vector<llama_token> & prompt, int threads) {
        require(bool(retrofit) && !prompt.empty(), "local start probe requires a retrofit and input");
        const auto & fine = retrofit->levels.front();
        require(prompt.size() < static_cast<size_t>(fine.chunk), "input already contains a complete chunk");
        const int vocabulary = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        RetrofitHierarchy::Rows embeddings;
        for (const auto token : prompt) {
            embeddings.push_back(weights.normalized_embedding(token));
        }
        Session local(model.get(), fine.prefix + fine.chunk, threads, false);
        local.append(prompt.data(), prompt.size());
        json scores = {{"token_ids", local.logits(vocabulary)}};
        local.reset();
        local.append_latents(embeddings);
        scores["normalized_embeddings"] = local.logits(vocabulary);
        local.reset();
        local.position = fine.prefix;
        local.append_latents(embeddings);
        scores["position_offset"] = local.logits(vocabulary);
        const auto with_prefix = [&](RetrofitHierarchy::Rows slots) {
            local.reset();
            slots.insert(slots.end(), embeddings.begin(), embeddings.end());
            local.append_latents(slots);
            return local.logits(vocabulary);
        };
        scores["zero_prefix"] = with_prefix(RetrofitHierarchy::Rows(fine.prefix,
            RetrofitHierarchy::Row(weights.width, 0.0f)));
        scores["learned_prefix"] = with_prefix(fine.condition(fine.start));
        return {{"prompt_tokens", prompt.size()}, {"prefix_positions", fine.prefix}, {"scores", std::move(scores)}};
    }

    json probe_embedding_logits(const std::vector<llama_token> & prompt, int threads, bool layer_states) {
        require(!prompt.empty() && prompt.size() <= 512, "embedding probe expects 1 to 512 input tokens");
        const auto vocabulary = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        json layer_outputs = json::object();
        const auto capture = [](ggml_tensor * tensor, bool ask, void * data) -> bool {
            const std::string_view name(ggml_get_name(tensor));
            const bool experts = name.substr(0, 13) == "ffn_moe_topk-" && tensor->type == GGML_TYPE_I32;
            const bool hidden = (name.substr(0, 6) == "l_out-" || name == "result_norm" ||
                                 name.substr(0, 8) == "ffn_inp-" || name.substr(0, 8) == "ffn_out-") &&
                                tensor->type == GGML_TYPE_F32;
            const bool selected = (experts || hidden) && tensor->ne[2] == 1 && tensor->ne[3] == 1 &&
                                  tensor->nb[0] == ggml_type_size(tensor->type);
            if (ask) {
                return selected;
            }
            if (selected && experts) {
                std::vector<int32_t> row(tensor->ne[0]);
                ggml_backend_tensor_get(tensor, row.data(), (tensor->ne[1] - 1) * tensor->nb[1],
                                        row.size() * sizeof(int32_t));
                (*static_cast<json *>(data))[std::string(name)].push_back(std::move(row));
            } else if (selected) {
                std::vector<float> row(tensor->ne[0]);
                ggml_backend_tensor_get(tensor, row.data(), (tensor->ne[1] - 1) * tensor->nb[1],
                                        row.size() * sizeof(float));
                (*static_cast<json *>(data))[std::string(name)].push_back(std::move(row));
            }
            return true;
        };
        Session tokens(model.get(), prompt.size(), threads, false, 0, 0, false,
                       layer_states ? +capture : nullptr, &layer_outputs);
        tokens.append(prompt.data(), prompt.size());
        RetrofitHierarchy::Rows embeddings;
        embeddings.reserve(prompt.size());
        for (const auto token : prompt) {
            embeddings.push_back(weights.normalized_embedding(token));
        }
        Session latents(model.get(), prompt.size(), threads, false);
        latents.append_latents(embeddings);
        json result = {{"input_ids", prompt}, {"token_logits", tokens.logits(vocabulary)},
                       {"embedding_logits", latents.logits(vocabulary)}};
        if (layer_states) {
            result["layer_outputs"] = std::move(layer_outputs);
        }
        return result;
    }

    json first_retrofit_logits(const std::vector<llama_token> & prompt, int threads) {
        require(bool(retrofit), "first-logit probe requires a retrofit manifest");
        json diagnostic;
        auto result = generate_retrofit(*retrofit, weights, model.get(), prompt, 1, threads,
                                        nullptr, {}, {}, {}, &diagnostic);
        result.update(diagnostic);
        result["input_ids"] = prompt;
        return result;
    }

private:
    Model load_checked(const GpuOptions & options) {
        require(weights.identity == manifest.at("source"), "source GGUF metadata changed");
        Model loaded = load_model(weights.path, options);
        const bool projected = manifest.contains("compatibility") &&
            manifest.at("compatibility").value("hidden_interface", "direct") == "backend-result";
        require(llama_model_n_embd_inp(loaded.get()) == weights.width &&
                    (llama_model_n_embd_out(loaded.get()) == weights.width || projected),
                "runtime embedding width differs from GGUF");
        return loaded;
    }

    json manifest;
    Weights weights;
    Model model;
    std::unique_ptr<LearnedHierarchy> learned;
    std::unique_ptr<RetrofitHierarchy> retrofit;
};

static void write_json(const json & value) {
    std::cout << value.dump(-1, ' ', false, json::error_handler_t::replace) << std::endl;
}

static void list_devices() {
    json devices = json::array();
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        const auto device = ggml_backend_dev_get(i);
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(device, &props);
        const char * type = "meta";
        switch (ggml_backend_dev_type(device)) {
            case GGML_BACKEND_DEVICE_TYPE_CPU:   type = "cpu";   break;
            case GGML_BACKEND_DEVICE_TYPE_GPU:   type = "gpu";   break;
            case GGML_BACKEND_DEVICE_TYPE_IGPU:  type = "igpu";  break;
            case GGML_BACKEND_DEVICE_TYPE_ACCEL: type = "accel"; break;
            case GGML_BACKEND_DEVICE_TYPE_META:  break;
        }
        devices.push_back({{"index", i},
                           {"name", ggml_backend_dev_name(device)},
                           {"description", ggml_backend_dev_description(device)},
                           {"type", type},
                           {"memory_free", props.memory_free},
                           {"memory_total", props.memory_total}});
    }
    write_json({{"devices", devices},
                {"cuda", !cuda_devices().empty()},
                {"gpu_offload", llama_supports_gpu_offload()}});
}

static void check_portable(const char * path) {
    Weights weights(fs::u8path(path), true);
    const auto model = load_model(weights.path);
    require(llama_model_has_decoder(model.get()) && !llama_model_has_encoder(model.get()) &&
                !llama_model_is_diffusion(model.get()),
            "PHOTON HierGen requires an autoregressive text decoder");
    require(llama_model_n_embd_inp(model.get()) == weights.width,
            "base model needs a model-specific input projection");
    require(llama_model_n_ctx_train(model.get()) >= 8, "insufficient base context");
    const auto * vocab = llama_model_get_vocab(model.get());
    const int vocab_size = llama_vocab_n_tokens(vocab);
    require(vocab_size > 0, "base model has no text vocabulary");
    const auto tokens = tokenize(model.get(), "A short test: alpha 123. 次の手順", 128);
    const int sampled = std::min<int>(tokens.size(), 8);
    Session by_id(model.get(), sampled, 2, true);
    Session by_vector(model.get(), sampled, 2, true);
    double max_error = 0;
    double squared_error = 0;
    double squared_logits = 0;
    for (int i = 0; i < sampled; ++i) {
        by_id.step(tokens[i]);
        by_vector.step(weights.normalized_embedding(tokens[i]));
        const auto expected = by_id.logits(vocab_size);
        const auto actual = by_vector.logits(vocab_size);
        const auto hidden = by_vector.hidden();
        require(std::all_of(hidden.begin(),hidden.end(),[](float x) { return std::isfinite(x); }),
                "non-finite hidden state in embedding input mode");
        for (int j = 0; j < vocab_size; ++j) {
            require(std::isfinite(expected[j]) && std::isfinite(actual[j]),
                    "non-finite logits during embedding input check");
            const double error = static_cast<double>(expected[j]) - actual[j];
            max_error = std::max(max_error, std::abs(error));
            squared_error += error * error;
            squared_logits += static_cast<double>(expected[j]) * expected[j];
        }
    }
    const double relative_error = std::sqrt(squared_error / std::max(1.0e-30,squared_logits));
    const bool matches_tokens = max_error <= 0.05 && relative_error <= 0.005;
    if (!matches_tokens) {
        require(weights.token_conditioned,
                "direct embeddings do not reproduce token input; model-specific preprocessor required");
        // Per-layer tables use token identity for text. The backend supplies
        // its own neutral identity for continuous latents. Validate that
        // the latent input affects the logits after returning to text.
        require(tokens.size() >= 2, "insufficient tokens for latent input check");
        by_id.reset();
        by_vector.reset();
        auto latent = weights.normalized_embedding(tokens.front());
        by_id.step(latent);
        for (auto & value : latent) value = -value;
        by_vector.step(latent);
        by_id.step(tokens[1]);
        by_vector.step(tokens[1]);
        const auto first = by_id.logits(vocab_size);
        const auto second = by_vector.logits(vocab_size);
        double effect = 0;
        for (int i = 0; i < vocab_size; ++i) {
            require(std::isfinite(first[i]) && std::isfinite(second[i]), "non-finite mixed latent/text logits");
            effect = std::max(effect, std::abs(double(first[i]) - second[i]));
        }
        require(effect > 1e-4, "backend ignores the continuous latent input");
    }
    write_json({{"source",weights.identity}, {"sampled_tokens",sampled},
                {"logits_max_abs_error",max_error},{"logits_relative_l2",relative_error},
                {"embedding_interface",matches_tokens ? "direct" : "token-conditioned"},
                {"hidden_interface",llama_model_n_embd_out(model.get()) == weights.width
                    ? "direct" : "backend-result"},
                {"context",llama_model_n_ctx_train(model.get())}});
}

static void calibrate_portable(const char * path, int threads, const GpuOptions & options) {
    Weights weights(fs::u8path(path), true);
    const auto model = load_model(weights.path, options);
    std::string line;
    while (std::getline(std::cin, line)) {
        try {
            const auto request = json::parse(line);
            const auto prefix_policy = request.value("teacher_prefix_policy", std::string("experimental"));
            require(prefix_policy == "experimental" || prefix_policy == "serving",
                    "teacher_prefix_policy must be experimental or serving");
            const auto description = request.at("hierarchy");
            const LearnedHierarchy hierarchy(fs::u8path(description.at("weights").get<std::string>()),
                                             weights.width, description);
            const auto & rows = request.at("examples");
            double loss = 0;
            size_t count = 0, teacher_latent_rows_peak = 0;
            for (const auto & row : rows) {
                auto ids = row.at("ids").get<std::vector<llama_token>>();
                const auto offset = row.at("prompt_tokens").get<size_t>();
                require(offset >= static_cast<size_t>(hierarchy.chunk) && offset < ids.size(),
                        "calibration row must contain compressed prompt and a response");
                std::vector<llama_token> response(ids.begin() + offset, ids.end());
                ids.resize(offset);
                const auto score = hiergen(hierarchy, weights, model.get(), ids, response.size(), threads,
                                           nullptr, {}, {}, {}, &response, {}, {}, false, -1, prefix_policy == "experimental");
                loss += score.at("teacher_nll").get<double>();
                teacher_latent_rows_peak =
                    std::max(teacher_latent_rows_peak, score.at("teacher_latent_rows_peak").get<size_t>());
                count += response.size();
            }
            require(count > 0 && std::isfinite(loss), "invalid native calibration result");
            write_json({{"tokens", count}, {"nll", loss / count},
                        {"teacher_latent_rows_peak", teacher_latent_rows_peak},
                        {"teacher_prefix_policy", prefix_policy},
                        {"serving_latent_prefix_eligible", hierarchy.has_learned_converter()}});
        } catch (const std::exception & error) {
            write_json({{"error", error.what()}});
        }
    }
}

static void tokenize_portable(const char * path) {
    auto params = llama_model_default_params();
    params.n_gpu_layers = 0;
    params.vocab_only = true;
    Model model(llama_model_load_from_file(path,params),llama_model_free);
    require(bool(model), "llama.cpp could not load the source vocabulary");
    std::string line;
    while (std::getline(std::cin,line)) {
        const auto item = json::parse(line);
        const auto prompt = item.at("prompt").get<std::string>();
        const auto response = item.at("response").get<std::string>();
        // Vocab-only loads do not initialize a decoder's context metadata.
        constexpr int bound = 1048576;
        const auto first = tokenize(model.get(),prompt,bound);
        const auto joined = tokenize(model.get(),prompt+response,bound);
        require(first.size() < joined.size() && std::equal(first.begin(),first.end(),joined.begin()),
                "response must begin on a token boundary and contain at least one token");
        write_json({{"ids",joined},{"prompt_tokens",first.size()}});
    }
}

static void run(json config, int budget, int threads, const GpuOptions & options) {
    Runtime runtime(std::move(config), options);
    const std::string text{std::istreambuf_iterator<char>(std::cin), {}};
    const auto prompt = tokenize(runtime.get(), text, llama_model_n_ctx_train(runtime.get()) - budget);

    write_json(runtime.generate(prompt, budget, threads));
}

// Keep the short suffix that the tokenizer's punctuation cleanup can still
// rewrite. Raw byte frames let the gateway assemble split UTF-8 characters.
class TokenStream {
public:
    bool emit(const std::string & text, bool final = false) {
        if (cancelled) {
            return false;
        }
        constexpr size_t suffix = 4;
        const size_t end = final ? text.size() : text.size() > suffix ? text.size() - suffix : 0;
        require(text.compare(0, committed.size(), committed) == 0, "unstable decoded token prefix");
        if (end <= committed.size()) {
            return true;
        }
        const std::vector<uint8_t> bytes(text.begin() + committed.size(), text.begin() + end);
        committed.assign(text, 0, end);
        write_json({{"piece", bytes}});
        std::string command;
        require(bool(std::getline(std::cin, command)) && (command == "continue" || command == "stop"),
                "invalid stream acknowledgement");
        cancelled = command == "stop";
        return !cancelled;
    }

private:
    std::string committed;
    bool cancelled = false;
};

static void worker(json config, int context, int threads, GpuOptions options, bool offline_probe = false) {
    if (offline_probe && options.gpu) {
        if (const char * layers = std::getenv("SHINO_PHOTON_PROBE_GPU_LAYERS")) {
            options.gpu_layers = argument(layers, 1, 256);
        }
    }
    Runtime runtime(std::move(config), options);
    const auto * vocab = llama_model_get_vocab(runtime.get());
    const bool portable = runtime.portable_mode();
    const auto control_token = [vocab,portable](std::string_view marker) {
        llama_token token = LLAMA_TOKEN_NULL;
        const auto count = llama_tokenize(vocab,marker.data(),marker.size(),&token,1,false,true);
        if (portable && count != 1) return LLAMA_TOKEN_NULL;
        require(count == 1,
                "missing Inkling control token");
        return token;
    };
    const TextBoundary text_boundary{
        control_token("<|end_message|>"), control_token("<|content_thinking|>"), control_token("<|content_text|>"),
    };
    const int context_limit = std::min(context, llama_model_n_ctx_train(runtime.get()));
    write_json({{"ready", true}, {"device", options.gpu ? (any_gpu ? "gpu" : "cuda") : "cpu"},
                {"framed_tools", !portable}, {"header_first", runtime.supports_header_first()},
                {"compact_kv", runtime.supports_compact_kv()}, {"fast_prefill", runtime.supports_compact_kv()}});
    std::string line;
    while (std::getline(std::cin, line)) {
        int budget;
        bool stream, framed, stop_at_text_end, reference, omit_initial_prefix, header_first, compact_kv, fast_prefill;
        int inkling_header_begin = -1;
        std::vector<llama_token> prompt;
        RenderedUserSpan rendered;
        ResponseStarts starts;
        float temperature, top_p;
        uint32_t seed;
        try {
            const auto request = json::parse(line);
            if (offline_probe && request.contains("study_pair_choices")) {
                const auto tokens = request.at("input_ids").get<std::vector<llama_token>>();
                const auto choices = request.at("study_pair_choices").get<std::vector<llama_token>>();
                require(tokens.size() < context_limit && choices.size() == 2,
                        "paired choice exceeds context or does not have two options");
                write_json(runtime.probe_pair_choice(tokens, {choices[0], choices[1]}, threads,
                    request.value("reference", false)));
                continue;
            }
            if (offline_probe && request.contains("first_transition_split")) {
                write_json(runtime.probe_first_transition(request.at("input_ids").get<std::vector<llama_token>>(),
                    request.at("first_transition_split").get<int>(), threads));
                continue;
            }
            if (offline_probe && request.contains("study_target_token")) {
                const auto tokens = request.at("input_ids").get<std::vector<llama_token>>();
                const auto target = request.at("study_target_token").get<llama_token>();
                const int vocabulary = llama_vocab_n_tokens(vocab);
                require(!tokens.empty() && tokens.size() < context_limit && target >= 0 && target < vocabulary &&
                            std::all_of(tokens.begin(), tokens.end(), [vocabulary](llama_token token) {
                                return token >= 0 && token < vocabulary;
                            }), "invalid tokenized study request");
                write_json(runtime.retrofit_study(tokens, target, threads,
                                                  request.value("study_retention", false)));
                continue;
            }
            if (offline_probe && request.contains("teacher_positions")) {
                const auto positions = request.at("teacher_positions").get<std::vector<int>>();
                const auto tokens = request.at("input_ids").get<std::vector<llama_token>>();
                const int vocabulary = llama_vocab_n_tokens(vocab);
                require(!positions.empty() && positions.size() <= 64 && positions.front() > 0 &&
                            std::adjacent_find(positions.begin(), positions.end(), std::greater_equal<int>()) ==
                                positions.end() &&
                            positions.back() < tokens.size() && tokens.size() <= context_limit &&
                            std::all_of(tokens.begin(), tokens.end(), [vocabulary](llama_token token) {
                                return token >= 0 && token < vocabulary;
                            }), "invalid native teacher request");
                std::vector<float> normalized;
                const auto capture = [](ggml_tensor * tensor, bool ask, void * data) -> bool {
                    if (std::string_view(ggml_get_name(tensor)) != "result_norm") {
                        return false;
                    }
                    if (!ask) {
                        require(tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor),
                                "unexpected native teacher state storage");
                        auto & values = *static_cast<std::vector<float> *>(data);
                        values.resize(ggml_nelements(tensor));
                        ggml_backend_tensor_get(tensor, values.data(), 0, values.size() * sizeof(float));
                    }
                    return true;
                };
                Session session(runtime.get(), tokens.size() - 1, threads, false, 0, 0, false, +capture, &normalized);
                write_json({{"rows", session.teacher_rows(
                    {tokens.begin(), tokens.end() - 1}, positions, vocabulary, normalized)}});
                continue;
            }
            const auto & limit = request.at("budget");
            require(limit.is_number_integer() && limit >= 1 && limit <= INT32_MAX,
                    "invalid generation budget");
            const int requested = limit.get<int>();
            stream = request.value("stream", false);
            reference = offline_probe && request.value("reference", false);
            omit_initial_prefix = offline_probe && request.value("omit_initial_prefix", false);
            require(!omit_initial_prefix || (!reference && !stream), "initial prefix ablation is offline only");
            header_first = request.value("header_first", false);
            require(!header_first || runtime.supports_header_first(),
                    "header-first requires a portable bundle with a learned converter");
            compact_kv = request.value("compact_kv", false);
            fast_prefill = request.value("fast_prefill", false);
            require(!(compact_kv || fast_prefill) ||
                    (runtime.supports_compact_kv() && !reference && !omit_initial_prefix),
                    "compact-kv and fast-prefill require the learned HierGen generation path");
            framed = request.value("framed", false);
            stop_at_text_end = request.value("stop_at_text_end", !framed);
            temperature = request.at("temperature").get<float>();
            top_p = request.at("top_p").get<float>();
            seed = request.at("seed").get<uint32_t>();
            require(temperature >= 0 && temperature <= 2 &&
                        top_p > 0 && top_p <= 1, "invalid generation settings");
            std::string text;
            if (portable && request.contains("messages")) {
                const auto messages = request.at("messages");
                require(messages.is_array() && !messages.empty() && messages.size() <= 512,
                        "invalid chat message count");
                std::vector<std::string> roles, bodies;
                for (const auto & message : messages) {
                    const auto role = message.at("role").get<std::string>();
                    require(role == "system" || role == "user" || role == "assistant", "invalid chat role");
                    roles.push_back(role);
                    bodies.push_back(message.at("content").get<std::string>());
                }
                std::vector<llama_chat_message> chat;
                for (size_t i=0;i<roles.size();++i) chat.push_back({roles[i].c_str(),bodies[i].c_str()});
                const auto * pattern = llama_model_chat_template(runtime.get(),nullptr);
                if (pattern) {
                    const int n = llama_chat_apply_template(pattern,chat.data(),chat.size(),true,nullptr,0);
                    require(n > 0 && n <= 4 * 1024 * 1024, "unsupported native chat template");
                    text.resize(n);
                    require(llama_chat_apply_template(pattern,chat.data(),chat.size(),true,text.data(),n)==n,
                            "could not render native chat template");
                } else {
                    for (size_t i=0;i<roles.size();++i) text += roles[i]+": "+bodies[i]+"\n";
                    text += "assistant: ";
                }
            } else {
                text = request.at("prompt").get<std::string>();
            }
            prompt = tokenize(runtime.get(), text, context_limit - 1);
            if (portable && request.contains("rendered_user_bytes"))
                rendered = rendered_user_span(runtime.get(), text, prompt, request["rendered_user_bytes"]);
            if (header_first && request.contains("header_user_bytes")) {
                const auto bounds = rendered_user_span(runtime.get(), text, prompt, request["header_user_bytes"]);
                const auto user = control_token("<|message_user|>");
                const auto content = control_token("<|content_text|>");
                if (user != LLAMA_TOKEN_NULL && content != LLAMA_TOKEN_NULL &&
                    bounds.begin >= 2 && prompt[bounds.begin - 2] == user && prompt[bounds.begin - 1] == content) {
                    inkling_header_begin = bounds.begin - 2;
                }
            }
            budget = std::min(requested, context_limit - static_cast<int>(prompt.size()));
            if (offline_probe && request.value("state_footprint", false)) {
                require(!stream, "state footprint is an offline diagnostic");
                write_json(runtime.probe_state_footprint(prompt, budget, threads, reference));
                continue;
            }
            if (offline_probe && request.value("embedding_logits", false)) {
                require(!stream, "embedding parity is an offline diagnostic");
                write_json(runtime.probe_embedding_logits(prompt, threads, request.value("layer_states", false)));
                continue;
            }
            if (offline_probe && request.value("local_start_logits", false)) {
                require(!stream, "local start parity is an offline diagnostic");
                write_json(runtime.probe_local_start_logits(prompt, threads));
                continue;
            }
            if (offline_probe && request.contains("study_continuation")) {
                const auto joined = tokenize(runtime.get(), request.at("prompt").get<std::string>() +
                    request.at("study_continuation").get<std::string>(), context_limit);
                const auto offset = request.value("study_offset", 0);
                require(!stream && offset >= 0 && joined.size() > prompt.size() + static_cast<size_t>(offset) &&
                            std::equal(prompt.begin(), prompt.end(), joined.begin()),
                        "invalid or retokenized study continuation");
                const auto target_index = prompt.size() + offset;
                prompt.assign(joined.begin(), joined.begin() + target_index);
                write_json(runtime.retrofit_study(prompt, joined[target_index], threads,
                                                  request.value("study_retention", false)));
                continue;
            }
            for (const auto & start : request.value("response_starts", std::vector<std::string>{})) {
                const int count = -llama_tokenize(vocab, start.data(), start.size(), nullptr, 0, false, true);
                require(count > 0, "invalid Inkling response prefix");
                std::vector<llama_token> ids(count);
                require(llama_tokenize(vocab, start.data(), start.size(), ids.data(), count, false, true) == count,
                        "could not tokenize the Inkling response prefix");
                starts.push_back(std::move(ids));
            }
        } catch (const std::exception &) {
            write_json({{"error", "Invalid generation settings or model context exceeded"}});
            continue;
        }
        std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(nullptr, llama_sampler_free);
        if (temperature > 0) {
            sampler.reset(llama_sampler_chain_init(llama_sampler_chain_default_params()));
            llama_sampler_chain_add(sampler.get(), llama_sampler_init_temp(temperature));
            llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_p(top_p, 1));
            llama_sampler_chain_add(sampler.get(), llama_sampler_init_dist(seed));
        }
        TokenStream output;
        TokenObserver observe;
        if (stream) {
            write_json({{"accepted", true}});
            observe = [&](const std::vector<llama_token> & tokens) {
                return output.emit(detokenize(vocab, tokens, framed));
            };
        }
        try {
            const TextBoundary boundary = stop_at_text_end ? text_boundary : TextBoundary{};
            auto result = omit_initial_prefix
                ? runtime.probe_without_initial_prefix(prompt, budget, threads, sampler.get(), boundary, std::move(starts))
                : reference
                    ? full_context(runtime.get(), prompt, budget, threads, sampler.get(), boundary, observe, std::move(starts))
                    : runtime.generate(prompt, budget, threads, sampler.get(), boundary, observe, std::move(starts),
                                       SamplingParams{temperature, top_p, seed}, rendered, header_first, inkling_header_begin, compact_kv, fast_prefill);
            if (framed) {
                result["text"] = detokenize(vocab, result.at("tokens").get<std::vector<llama_token>>(), true);
            }
            if (stream) {
                output.emit(result.at("text").get<std::string>(), true);
            }
            write_json(result);
        } catch (const std::exception & error) {
            std::cerr << "Inkling generation failed: " << error.what() << '\n';
            write_json({{"error", "Inkling generation failed"}, {"status", 502}});
        }
    }
}

static llama_split_mode split_mode_argument(const char * value) {
    const std::string mode(value);
    if (mode == "none") return LLAMA_SPLIT_MODE_NONE;
    if (mode == "layer") return LLAMA_SPLIT_MODE_LAYER;
    if (mode == "row") return LLAMA_SPLIT_MODE_ROW;
    throw std::runtime_error("invalid split mode (use none, layer, or row)");
}

static std::vector<float> tensor_split_argument(const char * value) {
    std::vector<float> weights;
    const std::string text(value);
    size_t start = 0;
    while (start <= text.size()) {
        const size_t end = text.find(',', start);
        const std::string item = text.substr(start, end == std::string::npos ? std::string::npos : end - start);
        require(!item.empty(), "tensor split contains an empty weight");
        size_t consumed = 0;
        const float weight = std::stof(item, &consumed);
        require(consumed == item.size() && std::isfinite(weight) && weight >= 0,
                "invalid tensor split weight");
        weights.push_back(weight);
        if (end == std::string::npos) break;
        start = end + 1;
    }
    require(!weights.empty() && std::any_of(weights.begin(), weights.end(),
                [](float weight) { return weight > 0; }),
            "tensor split needs at least one positive weight");
    require(weights.size() <= llama_max_devices(), "too many tensor split weights");
    return weights;
}

static GpuOptions gpu_options(bool gpu, int argc, char ** argv, int first) {
    GpuOptions options;
    options.gpu = gpu;
    for (int i = first; i < argc; ++i) {
        const std::string name = argv[i];
        require(i + 1 < argc, "missing GPU option value");
        const char * value = argv[++i];
        if (name == "--gpu-layers") {
            options.gpu_layers = argument(value, -1, 1000);
        } else if (name == "--split-mode") {
            options.split_mode = split_mode_argument(value);
        } else if (name == "--main-gpu") {
            options.main_gpu = argument(value, 0, static_cast<int>(llama_max_devices()) - 1);
        } else if (name == "--tensor-split") {
            options.tensor_split = tensor_split_argument(value);
            options.tensor_split_set = true;
        } else {
            require(false, "unknown GPU option");
        }
    }
    require(gpu || (options.gpu_layers == -1 && options.split_mode == LLAMA_SPLIT_MODE_LAYER &&
                        options.main_gpu == 0 && !options.tensor_split_set),
            "GPU options require a GPU device");
    return options;
}

static int worker_main(int argc, char ** argv) {
    try {
        if (argc == 3 && std::string(argv[1]) == "check-portable") {
            llama_backend_init();
            check_portable(argv[2]);
            llama_backend_free();
        } else if (argc == 3 && std::string(argv[1]) == "tokenize-portable") {
            llama_backend_init();
            tokenize_portable(argv[2]);
            llama_backend_free();
        } else if (argc == 2 && std::string(argv[1]) == "devices") {
            llama_backend_init();
            list_devices();
            llama_backend_free();
        } else if (argc >= 5 && std::string(argv[1]) == "calibrate-portable") {
            require(argc == 5, "invalid calibration arguments");
            const std::string device = argv[4];
            require(device == "cpu" || device == "cuda", "invalid calibration device");
            GpuOptions options;
            options.gpu = device == "cuda";
            llama_backend_init();
            calibrate_portable(argv[2], argument(argv[3], 1, 256), options);
            llama_backend_free();
        } else if (argc >= 5 && std::string(argv[1]) == "run-internal") {
            const std::string device = argv[4];
            require(device == "cpu" || device == "cuda" || device == "gpu", "invalid run device");
            any_gpu = device == "gpu";
            const GpuOptions options = gpu_options(device != "cpu", argc, argv, 5);
            llama_backend_init();
            run(receive_bundle_config(), argument(argv[2], 1, 4096),
                argument(argv[3], 1, 256), options);
            llama_backend_free();
        } else if (argc >= 5 && std::string(argv[1]) == "serve-internal") {
            const std::string device = argv[4];
            require(device == "cpu" || device == "cuda" || device == "gpu", "invalid worker device");
            any_gpu = device == "gpu";
            const GpuOptions options = gpu_options(device != "cpu", argc, argv, 5);
            llama_backend_init();
            worker(receive_bundle_config(), argument(argv[2], 1, 1048576),
                   argument(argv[3], 1, 256), options);
            llama_backend_free();
        } else {
            std::cerr << "Use photon.py chat MODEL.photon to start inference.\n";
            return 2;
        }
    } catch (const std::exception & error) {
        std::cerr << "convert_unlock: " << error.what() << '\n';
        return 1;
    }
    return 0;
}

#ifdef _WIN32
int wmain(int argc, wchar_t ** argv) {
    std::vector<std::string> encoded;
    encoded.reserve(argc);
    for (int i = 0; i < argc; ++i) {
        encoded.push_back(fs::path(argv[i]).u8string());
    }
    std::vector<char *> args;
    args.reserve(argc);
    for (auto & value : encoded) {
        args.push_back(value.data());
    }
    return worker_main(argc, args.data());
}
#else
int main(int argc, char ** argv) {
    return worker_main(argc, argv);
}
#endif
