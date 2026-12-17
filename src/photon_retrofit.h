#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <list>
#include <numeric>
#include <unordered_map>
#include <vector>

// ============================================================================
// 1. Quantized F16 / Q8_0 sidecar weight storage & fused dot-product helpers
// ============================================================================

enum class RetrofitWeightFormat {
    F32 = 0,
    F16 = 1,
    Q8_0 = 2,
};

static inline uint16_t retrofit_f32_to_f16(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
    uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 128) {
        // Inf or NaN
        if (mant == 0) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
    }
    if (exp > 15) {
        // Overflow to Inf
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp < -14) {
        // Subnormal or zero
        if (exp < -24) {
            return static_cast<uint16_t>(sign);
        }
        mant |= 0x00800000u;
        const int shift = -14 - exp + 13;
        const uint32_t half = 1u << (shift - 1);
        const uint32_t round_bit = (mant + half - 1u + ((mant >> shift) & 1u)) >> shift;
        return static_cast<uint16_t>(sign | round_bit);
    }
    // Normal F16 with round-to-nearest-even
    const uint32_t h_exp = static_cast<uint32_t>(exp + 15) << 10;
    const uint32_t round_add = 0x00000FFFu + ((mant >> 13) & 1u);
    const uint32_t rounded = mant + round_add;
    if (rounded & 0x00800000u) {
        // Mantissa overflow increments exponent
        const uint32_t next_exp = h_exp + (1u << 10);
        if (next_exp >= 0x7C00u) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        return static_cast<uint16_t>(sign | next_exp);
    }
    return static_cast<uint16_t>(sign | h_exp | (rounded >> 13));
}

static inline float retrofit_f16_to_f32_compute(uint16_t bits) {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
    const uint32_t exp = (bits >> 10) & 0x1Fu;
    uint32_t mant = bits & 0x03FFu;
    uint32_t out = 0;

    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            // Subnormal -> normalize
            int32_t e = -14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x03FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float result = 0.0f;
    std::memcpy(&result, &out, sizeof(result));
    return result;
}

static inline float retrofit_f16_to_f32(uint16_t bits) {
    static const std::array<float, 65536> kF16Table = [] {
        std::array<float, 65536> table{};
        for (uint32_t i = 0; i < 65536u; ++i) {
            table[i] = retrofit_f16_to_f32_compute(static_cast<uint16_t>(i));
        }
        return table;
    }();
    return kF16Table[bits];
}

// Binary-compatible with GGML's block_q8_0: 2-byte F16 scale + 32 int8 weights = 34 bytes
// (128 / 34 = 3.7647x smaller than 32 x F32).
struct BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be exactly 34 bytes");

static inline size_t retrofit_q8_0_blocks_for(size_t n) {
    return (n + 31u) / 32u;
}

static inline void retrofit_quantize_row_q8_0(const float * src, BlockQ8_0 * dst, size_t n) {
    const size_t n_blocks = retrofit_q8_0_blocks_for(n);
    for (size_t b = 0; b < n_blocks; ++b) {
        const size_t base = b * 32u;
        const size_t rem = std::min<size_t>(32u, n - base);
        float amax = 0.0f;
        for (size_t j = 0; j < rem; ++j) {
            const float a = std::fabs(src[base + j]);
            if (a > amax) {
                amax = a;
            }
        }
        const float d = amax / 127.0f;
        dst[b].d = retrofit_f32_to_f16(d);
        const float d_f16 = retrofit_f16_to_f32(dst[b].d);
        const float id = (d_f16 != 0.0f) ? (1.0f / d_f16) : 0.0f;
        for (size_t j = 0; j < rem; ++j) {
            const float scaled = src[base + j] * id;
            const int q = static_cast<int>(std::lround(scaled));
            dst[b].qs[j] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
        }
        for (size_t j = rem; j < 32u; ++j) {
            dst[b].qs[j] = 0;
        }
    }
}

static inline void retrofit_dequantize_row_q8_0(const BlockQ8_0 * src, float * dst, size_t n) {
    const size_t n_blocks = retrofit_q8_0_blocks_for(n);
    for (size_t b = 0; b < n_blocks; ++b) {
        const size_t base = b * 32u;
        const size_t rem = std::min<size_t>(32u, n - base);
        const float d = retrofit_f16_to_f32(src[b].d);
        for (size_t j = 0; j < rem; ++j) {
            dst[base + j] = d * static_cast<float>(src[b].qs[j]);
        }
    }
}

static inline float retrofit_dot_q8_0_f32(const BlockQ8_0 * w, const float * x, size_t n) {
    const size_t full_blocks = n / 32u;
    float acc = 0.0f;
    for (size_t b = 0; b < full_blocks; ++b) {
        const float d = retrofit_f16_to_f32(w[b].d);
        const int8_t * qs = w[b].qs;
        const float * xb = x + b * 32u;
        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
        for (size_t j = 0; j < 32u; j += 4u) {
            sum0 += static_cast<float>(qs[j + 0]) * xb[j + 0];
            sum1 += static_cast<float>(qs[j + 1]) * xb[j + 1];
            sum2 += static_cast<float>(qs[j + 2]) * xb[j + 2];
            sum3 += static_cast<float>(qs[j + 3]) * xb[j + 3];
        }
        acc += d * ((sum0 + sum1) + (sum2 + sum3));
    }
    const size_t rem = n - full_blocks * 32u;
    if (rem > 0) {
        const float d = retrofit_f16_to_f32(w[full_blocks].d);
        const int8_t * qs = w[full_blocks].qs;
        const float * xb = x + full_blocks * 32u;
        float sum = 0.0f;
        for (size_t j = 0; j < rem; ++j) {
            sum += static_cast<float>(qs[j]) * xb[j];
        }
        acc += d * sum;
    }
    return acc;
}

static inline float retrofit_dot_q8_0_q8_0(const BlockQ8_0 * w, const BlockQ8_0 * x, size_t n_blocks) {
    float acc = 0.0f;
    for (size_t b = 0; b < n_blocks; ++b) {
        const float dw = retrofit_f16_to_f32(w[b].d);
        const float dx = retrofit_f16_to_f32(x[b].d);
        const int8_t * wq = w[b].qs;
        const int8_t * xq = x[b].qs;
        int32_t sumi = 0;
        for (size_t j = 0; j < 32u; ++j) {
            sumi += static_cast<int32_t>(wq[j]) * static_cast<int32_t>(xq[j]);
        }
        acc += (dw * dx) * static_cast<float>(sumi);
    }
    return acc;
}

struct QuantizedMatrixF16 {
    int rows = 0;
    int cols = 0;
    std::vector<uint16_t> data;

    bool empty() const { return data.empty(); }
    size_t memory_bytes() const { return data.size() * sizeof(uint16_t); }

    static QuantizedMatrixF16 from_f32(const float * src, int r, int c) {
        QuantizedMatrixF16 m;
        m.rows = r;
        m.cols = c;
        const size_t total = static_cast<size_t>(r) * static_cast<size_t>(c);
        m.data.resize(total);
        for (size_t i = 0; i < total; ++i) {
            m.data[i] = retrofit_f32_to_f16(src[i]);
        }
        return m;
    }

    void dequantize(float * dst) const {
        for (size_t i = 0; i < data.size(); ++i) {
            dst[i] = retrofit_f16_to_f32(data[i]);
        }
    }

    std::vector<float> matvec(const float * x) const {
        std::vector<float> out(static_cast<size_t>(rows), 0.0f);
        const size_t c = static_cast<size_t>(cols);
        for (int r = 0; r < rows; ++r) {
            const uint16_t * row_ptr = data.data() + static_cast<size_t>(r) * c;
            float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
            size_t j = 0;
            for (; j + 4u <= c; j += 4u) {
                sum0 += retrofit_f16_to_f32(row_ptr[j + 0]) * x[j + 0];
                sum1 += retrofit_f16_to_f32(row_ptr[j + 1]) * x[j + 1];
                sum2 += retrofit_f16_to_f32(row_ptr[j + 2]) * x[j + 2];
                sum3 += retrofit_f16_to_f32(row_ptr[j + 3]) * x[j + 3];
            }
            float acc = (sum0 + sum1) + (sum2 + sum3);
            for (; j < c; ++j) {
                acc += retrofit_f16_to_f32(row_ptr[j]) * x[j];
            }
            out[static_cast<size_t>(r)] = acc;
        }
        return out;
    }
};

struct QuantizedMatrixQ8_0 {
    int rows = 0;
    int cols = 0;
    size_t blocks_per_row = 0;
    std::vector<BlockQ8_0> blocks;

    bool empty() const { return blocks.empty(); }
    size_t memory_bytes() const { return blocks.size() * sizeof(BlockQ8_0); }

    static QuantizedMatrixQ8_0 from_f32(const float * src, int r, int c) {
        QuantizedMatrixQ8_0 m;
        m.rows = r;
        m.cols = c;
        m.blocks_per_row = retrofit_q8_0_blocks_for(static_cast<size_t>(c));
        m.blocks.resize(static_cast<size_t>(r) * m.blocks_per_row);
        for (int row = 0; row < r; ++row) {
            retrofit_quantize_row_q8_0(
                src + static_cast<size_t>(row) * static_cast<size_t>(c),
                m.blocks.data() + static_cast<size_t>(row) * m.blocks_per_row,
                static_cast<size_t>(c));
        }
        return m;
    }

    void dequantize(float * dst) const {
        for (int row = 0; row < rows; ++row) {
            retrofit_dequantize_row_q8_0(
                blocks.data() + static_cast<size_t>(row) * blocks_per_row,
                dst + static_cast<size_t>(row) * static_cast<size_t>(cols),
                static_cast<size_t>(cols));
        }
    }

    std::vector<float> matvec_f32_input(const float * x) const {
        std::vector<float> out(static_cast<size_t>(rows), 0.0f);
        for (int r = 0; r < rows; ++r) {
            out[static_cast<size_t>(r)] = retrofit_dot_q8_0_f32(
                blocks.data() + static_cast<size_t>(r) * blocks_per_row,
                x, static_cast<size_t>(cols));
        }
        return out;
    }

    // Fused Q8_0 x Q8_0 integer matvec when amortizing input quantization across >= 4 rows;
    // falls back to Q8_0 x F32 for tiny row counts.
    std::vector<float> matvec(const float * x) const {
        if (rows < 4) {
            return matvec_f32_input(x);
        }
        std::vector<BlockQ8_0> xq(blocks_per_row);
        retrofit_quantize_row_q8_0(x, xq.data(), static_cast<size_t>(cols));
        std::vector<float> out(static_cast<size_t>(rows), 0.0f);
        for (int r = 0; r < rows; ++r) {
            out[static_cast<size_t>(r)] = retrofit_dot_q8_0_q8_0(
                blocks.data() + static_cast<size_t>(r) * blocks_per_row,
                xq.data(), blocks_per_row);
        }
        return out;
    }
};

// ============================================================================
// 2. Compact token-ID `raw` replay buffer & closed-loop `actual` drift filter
// ============================================================================

struct CompactTokenBuffer {
    std::vector<llama_token> tokens;

    void reserve(size_t n) { tokens.reserve(n); }
    void push_back(llama_token tok) { tokens.push_back(tok); }
    void clear() { tokens.clear(); }
    size_t size() const { return tokens.size(); }
    bool empty() const { return tokens.empty(); }
    const llama_token * data() const { return tokens.data(); }

    size_t memory_bytes() const {
        return tokens.size() * sizeof(llama_token);
    }

    size_t equivalent_float_bytes(int hidden_width) const {
        return tokens.size() * static_cast<size_t>(hidden_width) * sizeof(float);
    }

    static double compression_ratio(int hidden_width) {
        return static_cast<double>(static_cast<size_t>(hidden_width) * sizeof(float)) /
               static_cast<double>(sizeof(llama_token));
    }

    template <typename EmbedFn>
    std::vector<std::vector<float>> materialize(EmbedFn && embed_fn) const {
        std::vector<std::vector<float>> rows;
        rows.reserve(tokens.size());
        for (const auto tok : tokens) {
            rows.push_back(embed_fn(tok));
        }
        return rows;
    }
};

// Closed-loop feedback filter blending predicted parent latent with actual encoded
// chunk hidden state: filtered = (1 - alpha) * predicted + alpha * actual.
static inline std::vector<float> retrofit_closed_loop_filter(
    const std::vector<float> & predicted,
    const std::vector<float> & actual_state,
    float alpha,
    float * drift_l2_out = nullptr) {
    if (predicted.empty() || predicted.size() != actual_state.size()) {
        if (drift_l2_out) {
            *drift_l2_out = 0.0f;
        }
        return actual_state;
    }
    const float clamped = std::max(0.0f, std::min(1.0f, alpha));
    std::vector<float> filtered(actual_state.size());
    double drift_sq = 0.0;
    for (size_t i = 0; i < actual_state.size(); ++i) {
        const float diff = actual_state[i] - predicted[i];
        drift_sq += static_cast<double>(diff) * static_cast<double>(diff);
        filtered[i] = predicted[i] + clamped * diff;
    }
    if (drift_l2_out) {
        *drift_l2_out = static_cast<float>(std::sqrt(drift_sq));
    }
    return filtered;
}

struct ClosedLoopLatentFilter {
    float alpha = 0.5f;
    size_t steps = 0;
    double cumulative_drift_l2 = 0.0;
    float last_drift_l2 = 0.0f;

    explicit ClosedLoopLatentFilter(float feedback_alpha = 0.5f)
        : alpha(std::max(0.0f, std::min(1.0f, feedback_alpha))) {}

    std::vector<float> apply(const std::vector<float> & predicted,
                             const std::vector<float> & actual_state) {
        float drift = 0.0f;
        auto out = retrofit_closed_loop_filter(predicted, actual_state, alpha, &drift);
        last_drift_l2 = drift;
        cumulative_drift_l2 += static_cast<double>(drift);
        ++steps;
        return out;
    }

    double mean_drift_l2() const {
        return steps > 0 ? cumulative_drift_l2 / static_cast<double>(steps) : 0.0;
    }
};

// ============================================================================
// 3. In-place `compact_kv` / sliding-window KV compaction
// ============================================================================

// Evicts stale middle positions [keep_prefix, keep_prefix + evict_count) in-place
// and shifts [keep_prefix + evict_count, current_pos) left by -evict_count using
// llama_memory_seq_rm + llama_memory_seq_add. Returns false if the backend does
// not support shifting or if bounds are invalid (caller should fall back to reset).
static inline bool compact_kv_sliding_window(llama_context * ctx,
                                             llama_seq_id seq_id,
                                             llama_pos & current_pos,
                                             llama_pos keep_prefix,
                                             llama_pos evict_count) {
    if (ctx == nullptr || keep_prefix < 0 || evict_count <= 0) {
        return false;
    }
    if (current_pos <= keep_prefix + evict_count) {
        return false;
    }
    llama_memory_t mem = llama_get_memory(ctx);
    if (mem == nullptr || !llama_memory_can_shift(mem)) {
        return false;
    }
    const llama_pos evict_end = keep_prefix + evict_count;
    if (!llama_memory_seq_rm(mem, seq_id, keep_prefix, evict_end)) {
        return false;
    }
    llama_memory_seq_add(mem, seq_id, evict_end, current_pos, -evict_count);
    current_pos -= evict_count;
    return true;
}

// Convenience wrapper that compacts `seq_id` down to `target_len` positions while
// preserving [0, keep_prefix). Returns true if already within budget or compacted.
static inline bool compact_kv_to_budget(llama_context * ctx,
                                        llama_seq_id seq_id,
                                        llama_pos & current_pos,
                                        llama_pos keep_prefix,
                                        llama_pos target_len) {
    if (keep_prefix < 0 || target_len < keep_prefix) {
        return false;
    }
    const llama_pos evict_count = current_pos - target_len;
    if (evict_count <= 0) {
        return true;
    }
    return compact_kv_sliding_window(ctx, seq_id, current_pos, keep_prefix, evict_count);
}

// ============================================================================
// 4. Two-Tier System/Tool Prefix KV Cache (Tier-1 VRAM + Tier-2 Host RAM LRU)
// ============================================================================

enum class PrefixCacheHit {
    Miss = 0,
    Tier1Vram = 1,
    Tier2Ram = 2,
};

class PrefixKVCache {
public:
    struct Stats {
        size_t tier1_hits = 0;
        size_t tier2_hits = 0;
        size_t misses = 0;
        size_t stores = 0;
        size_t vram_evictions = 0;
        size_t ram_evictions = 0;
        size_t ram_bytes_used = 0;
        size_t ram_entries = 0;
        size_t vram_entries_used = 0;
    };

    explicit PrefixKVCache(size_t vram_slots = 4,
                           size_t ram_budget_bytes = 512ULL * 1024ULL * 1024ULL,
                           llama_seq_id base_vram_seq_id = 1)
        : ram_budget_(ram_budget_bytes) {
        vram_slots_.resize(vram_slots);
        for (size_t i = 0; i < vram_slots; ++i) {
            vram_slots_[i].seq_id = static_cast<llama_seq_id>(base_vram_seq_id + static_cast<llama_seq_id>(i));
        }
    }

    // 64-bit FNV-1a hash over token IDs mixed with sequence length.
    static uint64_t hash_prefix(const llama_token * tokens, size_t count) {
        uint64_t h = 14695981039346656037ULL;
        constexpr uint64_t prime = 1099511628211ULL;
        for (size_t i = 0; i < count; ++i) {
            const uint32_t tok = static_cast<uint32_t>(tokens[i]);
            h ^= (tok & 0xFFu);        h *= prime;
            h ^= ((tok >> 8) & 0xFFu); h *= prime;
            h ^= ((tok >> 16) & 0xFFu); h *= prime;
            h ^= ((tok >> 24) & 0xFFu); h *= prime;
        }
        const uint64_t len = static_cast<uint64_t>(count);
        for (int b = 0; b < 8; ++b) {
            h ^= ((len >> (b * 8)) & 0xFFu);
            h *= prime;
        }
        return h;
    }

    static bool tokens_equal(const std::vector<llama_token> & stored,
                             const llama_token * tokens,
                             size_t count) {
        return stored.size() == count &&
               (count == 0 || std::memcmp(stored.data(), tokens, count * sizeof(llama_token)) == 0);
    }

    // Attempts to restore a cached prefix into `dst_seq_id` of `ctx`.
    // Checks Tier-1 VRAM first (via llama_memory_seq_cp), then Tier-2 Host RAM
    // (via llama_state_seq_set_data, promoting into Tier-1 when slots exist).
    PrefixCacheHit restore(llama_context * ctx,
                           llama_seq_id dst_seq_id,
                           const llama_token * tokens,
                           size_t count) {
        if (ctx == nullptr || tokens == nullptr || count == 0) {
            ++stats_.misses;
            return PrefixCacheHit::Miss;
        }
        const uint64_t h = hash_prefix(tokens, count);
        llama_memory_t mem = llama_get_memory(ctx);

        // Tier-1 VRAM lookup
        for (auto & slot : vram_slots_) {
            if (slot.occupied && slot.hash == h && tokens_equal(slot.tokens, tokens, count)) {
                if (mem != nullptr) {
                    llama_memory_seq_rm(mem, dst_seq_id, -1, -1);
                    llama_memory_seq_cp(mem, slot.seq_id, dst_seq_id, 0, static_cast<llama_pos>(count));
                }
                slot.last_used_tick = ++tick_;
                ++stats_.tier1_hits;
                return PrefixCacheHit::Tier1Vram;
            }
        }

        // Tier-2 Host RAM LRU lookup
        auto it = find_ram_entry(h, tokens, count);
        if (it != ram_lru_.end()) {
            if (mem != nullptr) {
                llama_memory_seq_rm(mem, dst_seq_id, -1, -1);
            }
            const size_t loaded = llama_state_seq_set_data(
                ctx, it->state.data(), it->state.size(), dst_seq_id);
            if (loaded > 0) {
                ram_lru_.splice(ram_lru_.begin(), ram_lru_, it);
                if (!vram_slots_.empty() && mem != nullptr) {
                    promote_to_vram(ctx, dst_seq_id, h, tokens, count);
                }
                ++stats_.tier2_hits;
                return PrefixCacheHit::Tier2Ram;
            }
        }

        ++stats_.misses;
        return PrefixCacheHit::Miss;
    }

    // Stores the prefix KV state from `src_seq_id` of `ctx` into Tier-1 VRAM
    // (if configured) and/or Tier-2 Host RAM LRU.
    bool store(llama_context * ctx,
               llama_seq_id src_seq_id,
               const llama_token * tokens,
               size_t count) {
        if (ctx == nullptr || tokens == nullptr || count == 0) {
            return false;
        }
        const uint64_t h = hash_prefix(tokens, count);
        bool stored = false;

        if (!vram_slots_.empty()) {
            promote_to_vram(ctx, src_seq_id, h, tokens, count);
            stored = true;
        }

        if (ram_budget_ > 0) {
            const size_t state_size = llama_state_seq_get_size(ctx, src_seq_id);
            if (state_size > 0 && state_size <= ram_budget_) {
                std::vector<uint8_t> buf(state_size);
                const size_t copied = llama_state_seq_get_data(ctx, buf.data(), buf.size(), src_seq_id);
                if (copied > 0) {
                    buf.resize(copied);
                    if (store_ram_entry_hashed(h, tokens, count, std::move(buf))) {
                        stored = true;
                    }
                }
            }
        }
        if (stored) {
            ++stats_.stores;
        }
        return stored;
    }

    // Direct Tier-2 Host RAM store (O(1) LRU insertion & eviction under byte budget).
    bool store_ram_entry(const llama_token * tokens, size_t count, std::vector<uint8_t> state) {
        if (tokens == nullptr || count == 0 || state.empty()) {
            return false;
        }
        const bool ok = store_ram_entry_hashed(hash_prefix(tokens, count), tokens, count, std::move(state));
        if (ok) {
            ++stats_.stores;
        }
        return ok;
    }

    // Direct Tier-2 Host RAM lookup (O(1) LRU promotion, collision-safe token verification).
    const std::vector<uint8_t> * lookup_ram_entry(const llama_token * tokens, size_t count) {
        if (tokens == nullptr || count == 0) {
            ++stats_.misses;
            return nullptr;
        }
        const uint64_t h = hash_prefix(tokens, count);
        auto it = find_ram_entry(h, tokens, count);
        if (it == ram_lru_.end()) {
            ++stats_.misses;
            return nullptr;
        }
        ram_lru_.splice(ram_lru_.begin(), ram_lru_, it);
        ++stats_.tier2_hits;
        return &it->state;
    }

    bool contains(const llama_token * tokens, size_t count) const {
        if (tokens == nullptr || count == 0) {
            return false;
        }
        const uint64_t h = hash_prefix(tokens, count);
        for (const auto & slot : vram_slots_) {
            if (slot.occupied && slot.hash == h && tokens_equal(slot.tokens, tokens, count)) {
                return true;
            }
        }
        const auto bucket_it = ram_index_.find(h);
        if (bucket_it != ram_index_.end()) {
            for (const auto & it : bucket_it->second) {
                if (tokens_equal(it->tokens, tokens, count)) {
                    return true;
                }
            }
        }
        return false;
    }

    void clear(llama_context * ctx = nullptr) {
        llama_memory_t mem = ctx ? llama_get_memory(ctx) : nullptr;
        for (auto & slot : vram_slots_) {
            if (slot.occupied && mem != nullptr) {
                llama_memory_seq_rm(mem, slot.seq_id, -1, -1);
            }
            slot.occupied = false;
            slot.hash = 0;
            slot.tokens.clear();
            slot.last_used_tick = 0;
        }
        ram_index_.clear();
        ram_lru_.clear();
        ram_bytes_used_ = 0;
    }

    Stats stats() const {
        Stats s = stats_;
        s.ram_bytes_used = ram_bytes_used_;
        s.ram_entries = ram_lru_.size();
        s.vram_entries_used = 0;
        for (const auto & slot : vram_slots_) {
            if (slot.occupied) {
                ++s.vram_entries_used;
            }
        }
        return s;
    }

    size_t ram_bytes_used() const { return ram_bytes_used_; }
    size_t ram_budget_bytes() const { return ram_budget_; }
    size_t ram_entry_count() const { return ram_lru_.size(); }
    size_t vram_slot_count() const { return vram_slots_.size(); }

private:
    struct VramSlot {
        llama_seq_id seq_id = 0;
        uint64_t hash = 0;
        std::vector<llama_token> tokens;
        bool occupied = false;
        uint64_t last_used_tick = 0;
    };

    struct RamEntry {
        uint64_t hash = 0;
        std::vector<llama_token> tokens;
        std::vector<uint8_t> state;
    };

    using RamList = std::list<RamEntry>;
    using RamIter = RamList::iterator;

    RamIter find_ram_entry(uint64_t h, const llama_token * tokens, size_t count) {
        auto bucket_it = ram_index_.find(h);
        if (bucket_it == ram_index_.end()) {
            return ram_lru_.end();
        }
        for (auto it : bucket_it->second) {
            if (tokens_equal(it->tokens, tokens, count)) {
                return it;
            }
        }
        return ram_lru_.end();
    }

    void erase_ram_iter(RamIter it) {
        const uint64_t h = it->hash;
        ram_bytes_used_ -= it->state.size();
        auto bucket_it = ram_index_.find(h);
        if (bucket_it != ram_index_.end()) {
            auto & vec = bucket_it->second;
            for (size_t i = 0; i < vec.size(); ++i) {
                if (vec[i] == it) {
                    vec[i] = vec.back();
                    vec.pop_back();
                    break;
                }
            }
            if (vec.empty()) {
                ram_index_.erase(bucket_it);
            }
        }
        ram_lru_.erase(it);
    }

    bool store_ram_entry_hashed(uint64_t h,
                                const llama_token * tokens,
                                size_t count,
                                std::vector<uint8_t> state) {
        if (ram_budget_ == 0 || state.size() > ram_budget_) {
            return false;
        }
        // Replace existing entry if already present
        auto existing = find_ram_entry(h, tokens, count);
        if (existing != ram_lru_.end()) {
            erase_ram_iter(existing);
        }
        while (!ram_lru_.empty() && ram_bytes_used_ + state.size() > ram_budget_) {
            auto victim = std::prev(ram_lru_.end());
            erase_ram_iter(victim);
            ++stats_.ram_evictions;
        }
        RamEntry entry;
        entry.hash = h;
        entry.tokens.assign(tokens, tokens + count);
        entry.state = std::move(state);
        ram_bytes_used_ += entry.state.size();
        ram_lru_.push_front(std::move(entry));
        ram_index_[h].push_back(ram_lru_.begin());
        return true;
    }

    void promote_to_vram(llama_context * ctx,
                         llama_seq_id src_seq_id,
                         uint64_t h,
                         const llama_token * tokens,
                         size_t count) {
        if (vram_slots_.empty() || ctx == nullptr) {
            return;
        }
        llama_memory_t mem = llama_get_memory(ctx);
        if (mem == nullptr) {
            return;
        }
        // 1. Check if already in Tier-1
        VramSlot * target = nullptr;
        for (auto & slot : vram_slots_) {
            if (slot.occupied && slot.hash == h && tokens_equal(slot.tokens, tokens, count)) {
                slot.last_used_tick = ++tick_;
                return;
            }
            if (!slot.occupied && target == nullptr) {
                target = &slot;
            }
        }
        // 2. Evict LRU Tier-1 slot if full (demoting to Tier-2 RAM if needed)
        if (target == nullptr) {
            target = &vram_slots_[0];
            for (auto & slot : vram_slots_) {
                if (slot.last_used_tick < target->last_used_tick) {
                    target = &slot;
                }
            }
            if (target->occupied && ram_budget_ > 0 &&
                find_ram_entry(target->hash, target->tokens.data(), target->tokens.size()) == ram_lru_.end()) {
                const size_t sz = llama_state_seq_get_size(ctx, target->seq_id);
                if (sz > 0 && sz <= ram_budget_) {
                    std::vector<uint8_t> buf(sz);
                    const size_t copied = llama_state_seq_get_data(ctx, buf.data(), buf.size(), target->seq_id);
                    if (copied > 0) {
                        buf.resize(copied);
                        store_ram_entry_hashed(target->hash, target->tokens.data(), target->tokens.size(), std::move(buf));
                    }
                }
            }
            ++stats_.vram_evictions;
        }
        llama_memory_seq_rm(mem, target->seq_id, -1, -1);
        llama_memory_seq_cp(mem, src_seq_id, target->seq_id, 0, static_cast<llama_pos>(count));
        target->hash = h;
        target->tokens.assign(tokens, tokens + count);
        target->occupied = true;
        target->last_used_tick = ++tick_;
    }

    std::vector<VramSlot> vram_slots_;
    size_t ram_budget_ = 0;
    size_t ram_bytes_used_ = 0;
    uint64_t tick_ = 0;
    RamList ram_lru_;
    std::unordered_map<uint64_t, std::vector<RamIter>> ram_index_;
    Stats stats_;
};

#ifndef PHOTON_RETROFIT_STANDALONE_HELPERS

class RetrofitHierarchy {
public:
    using Row = std::vector<float>;
    using Rows = std::vector<Row>;

    struct Level {
        int width, chunk, prefix;
        Row start, chunk_down, chunk_up, converter_down, converter_up, pool_query;
        bool split_pooling;
        RetrofitWeightFormat weight_format = RetrofitWeightFormat::F32;
        QuantizedMatrixF16 chunk_down_f16;
        QuantizedMatrixF16 chunk_up_f16;
        QuantizedMatrixQ8_0 chunk_down_q8;
        QuantizedMatrixQ8_0 chunk_up_q8;

        void quantize_weights(RetrofitWeightFormat fmt) {
            weight_format = fmt;
            if (fmt == RetrofitWeightFormat::F32 || chunk_down.empty() || chunk_up.empty()) {
                return;
            }
            const int down_cols = chunk * width;
            const int rank = static_cast<int>(chunk_down.size() / static_cast<size_t>(down_cols));
            if (fmt == RetrofitWeightFormat::F16) {
                chunk_down_f16 = QuantizedMatrixF16::from_f32(chunk_down.data(), rank, down_cols);
                chunk_up_f16 = QuantizedMatrixF16::from_f32(chunk_up.data(), width, rank);
                chunk_down.clear();
                chunk_down.shrink_to_fit();
                chunk_up.clear();
                chunk_up.shrink_to_fit();
            } else if (fmt == RetrofitWeightFormat::Q8_0) {
                chunk_down_q8 = QuantizedMatrixQ8_0::from_f32(chunk_down.data(), rank, down_cols);
                chunk_up_q8 = QuantizedMatrixQ8_0::from_f32(chunk_up.data(), width, rank);
                chunk_down.clear();
                chunk_down.shrink_to_fit();
                chunk_up.clear();
                chunk_up.shrink_to_fit();
            }
        }

        size_t projection_weight_bytes() const {
            if (!chunk_down_q8.empty() && !chunk_up_q8.empty()) {
                return chunk_down_q8.memory_bytes() + chunk_up_q8.memory_bytes();
            }
            if (!chunk_down_f16.empty() && !chunk_up_f16.empty()) {
                return chunk_down_f16.memory_bytes() + chunk_up_f16.memory_bytes();
            }
            return (chunk_down.size() + chunk_up.size()) * sizeof(float);
        }

        Row compress(const Rows & children) const {
            require(children.size() == static_cast<size_t>(chunk), "incomplete retrofit chunk");
            Row input;
            input.reserve(static_cast<size_t>(chunk) * width);
            for (const auto & child : children) {
                require(child.size() == static_cast<size_t>(width), "invalid retrofit latent width");
                input.insert(input.end(), child.begin(), child.end());
            }
            Row hidden;
            Row result;
            if (!chunk_down_q8.empty() && !chunk_up_q8.empty()) {
                hidden = chunk_down_q8.matvec(input.data());
                result = chunk_up_q8.matvec(hidden.data());
            } else if (!chunk_down_f16.empty() && !chunk_up_f16.empty()) {
                hidden = chunk_down_f16.matvec(input.data());
                result = chunk_up_f16.matvec(hidden.data());
            } else {
                hidden = project(chunk_down, input);
                result = project(chunk_up, hidden);
            }
            if (!pool_query.empty()) {
                const auto heads = static_cast<int>(pool_query.size() / width);
                const auto scale = 1.0f / std::sqrt(static_cast<float>(width));
                Row weights(chunk, 0.0f), scores(chunk);
                for (int head = 0; head < heads; ++head) {
                    for (int child = 0; child < chunk; ++child) {
                        scores[child] = scale * std::inner_product(
                            children[child].begin(), children[child].end(),
                            pool_query.begin() + head * width, 0.0f);
                    }
                    const float maximum = *std::max_element(scores.begin(), scores.end());
                    float normalizer = 0;
                    for (auto & score : scores) {
                        score = std::exp(score - maximum);
                        normalizer += score;
                    }
                    for (int child = 0; child < chunk; ++child) {
                        if (split_pooling) {
                            const int slice_width = width / heads;
                            const float weight = scores[child] / normalizer;
                            for (int column = head * slice_width; column < (head + 1) * slice_width; ++column) {
                                result[column] += weight * children[child][column];
                            }
                        } else {
                            weights[child] += scores[child] / (normalizer * heads);
                        }
                    }
                }
                if (split_pooling) {
                    return result;
                }
                for (int child = 0; child < chunk; ++child) {
                    for (int column = 0; column < width; ++column) {
                        result[column] += weights[child] * children[child][column];
                    }
                }
                return result;
            }
            for (int column = 0; column < width; ++column) {
                float sum = 0;
                for (int row = 0; row < chunk; ++row) {
                    sum += children[row][column];
                }
                result[column] += sum / chunk;
            }
            return result;
        }

        Rows condition(const Row & parent) const {
            require(parent.size() == static_cast<size_t>(width), "invalid retrofit parent width");
            Rows result(prefix, parent);
            if (converter_down.empty()) {
                return result;
            }
            const Row delta = project(converter_up, project(converter_down, parent));
            for (int slot = 0; slot < prefix; ++slot) {
                for (int column = 0; column < width; ++column) {
                    result[slot][column] += delta[slot * width + column];
                }
            }
            return result;
        }

    private:
        static Row project(const Row & matrix, const Row & input) {
            Row output(matrix.size() / input.size());
            for (size_t row = 0; row < output.size(); ++row) {
                output[row] = std::inner_product(input.begin(), input.end(),
                                                  matrix.begin() + row * input.size(), 0.0f);
            }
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
        const std::string fmt_name = description.value("weight_format", std::string("f32"));
        RetrofitWeightFormat target_format = RetrofitWeightFormat::F32;
        if (fmt_name == "f16" || fmt_name == "F16") {
            target_format = RetrofitWeightFormat::F16;
        } else if (fmt_name == "q8_0" || fmt_name == "Q8_0") {
            target_format = RetrofitWeightFormat::Q8_0;
        }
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
            require(tensor >= 0, "missing retrofit tensor");
            const auto ttype = gguf_get_tensor_type(metadata.get(), tensor);
            require(ttype == GGML_TYPE_F32 || ttype == GGML_TYPE_F16 || ttype == GGML_TYPE_Q8_0,
                    "unsupported retrofit tensor type");
            const auto * shape = gguf_get_tensor_ne(metadata.get(), tensor);
            require(shape[0] == columns && shape[1] == rows && shape[2] == 1 && shape[3] == 1,
                    "invalid retrofit tensor shape");
            Row values(static_cast<size_t>(columns) * rows);
            file.seekg(gguf_get_data_offset(metadata.get()) + gguf_get_tensor_offset(metadata.get(), tensor));
            if (ttype == GGML_TYPE_F32) {
                require(bool(file.read(reinterpret_cast<char *>(values.data()), values.size() * sizeof(float))),
                        "invalid retrofit tensor values");
            } else if (ttype == GGML_TYPE_F16) {
                std::vector<uint16_t> raw_f16(values.size());
                require(bool(file.read(reinterpret_cast<char *>(raw_f16.data()), raw_f16.size() * sizeof(uint16_t))),
                        "invalid retrofit f16 tensor values");
                for (size_t idx = 0; idx < values.size(); ++idx) {
                    values[idx] = retrofit_f16_to_f32(raw_f16[idx]);
                }
            } else {
                const size_t bpr = retrofit_q8_0_blocks_for(static_cast<size_t>(columns));
                std::vector<BlockQ8_0> raw_q8(static_cast<size_t>(rows) * bpr);
                require(bool(file.read(reinterpret_cast<char *>(raw_q8.data()), raw_q8.size() * sizeof(BlockQ8_0))),
                        "invalid retrofit q8_0 tensor values");
                for (int r = 0; r < rows; ++r) {
                    retrofit_dequantize_row_q8_0(
                        raw_q8.data() + static_cast<size_t>(r) * bpr,
                        values.data() + static_cast<size_t>(r) * static_cast<size_t>(columns),
                        static_cast<size_t>(columns));
                }
            }
            require(std::all_of(values.begin(), values.end(), [](float value) { return std::isfinite(value); }),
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
            levels.push_back({
                width, chunk, prefix, read(name + "start", width),
                read(name + "chunk_down.weight", chunk * width, rank),
                read(name + "chunk_up.weight", rank, width),
                learned_converter ? read(name + "converter_down.weight", width, rank) : Row{},
                learned_converter ? read(name + "converter_up.weight", rank, prefix * width) : Row{},
                pool_heads && i == 0 ? read(name + "pool_query", width, pool_heads) : Row{},
                split_pooling && i == 0,
                RetrofitWeightFormat::F32, {}, {}, {}, {},
            });
            if (target_format != RetrofitWeightFormat::F32) {
                levels.back().quantize_weights(target_format);
            }
        }
    }

    void quantize_weights(RetrofitWeightFormat fmt) {
        for (auto & level : levels) {
            level.quantize_weights(fmt);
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

static json generate_retrofit(const RetrofitHierarchy & hierarchy, Weights & weights, llama_model * model,
                              const std::vector<llama_token> & prompt, int budget, int threads,
                              llama_sampler * sampler, const TextBoundary & boundary,
                              const TokenObserver & observe, ResponseStarts starts,
                              json * diagnostic = nullptr, llama_token study_target = LLAMA_TOKEN_NULL,
                              json * footprint = nullptr, bool omit_initial_prefix = false,
                              json * first_transition = nullptr, bool study_retention = false,
                              float closed_loop_alpha = -1.0f, PrefixKVCache * prefix_cache = nullptr) {
    (void)prefix_cache;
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

    // Compact token-ID replay buffer (~2,000x smaller than float hidden rows)
    CompactTokenBuffer raw_tokens;
    raw_tokens.reserve(static_cast<size_t>(fine.chunk));
    Rows actual, prior_actual;
    Row parent = fine.start;
    Row top = upper ? upper->start : Row{};
    Row previous_top = top;

    // Default closed-loop feedback gain: 0.0 for exact diagnostic/study parity,
    // 0.5 for active generation rollovers to suppress autoregressive latent drift.
    const float effective_alpha = closed_loop_alpha >= 0.0f
        ? std::max(0.0f, std::min(1.0f, closed_loop_alpha))
        : ((diagnostic != nullptr || study_target != LLAMA_TOKEN_NULL) ? 0.0f : 0.5f);
    ClosedLoopLatentFilter closed_loop_filter(effective_alpha);

    const auto materialize_raw = [&] {
        return raw_tokens.materialize([&](llama_token tok) {
            return weights.normalized_embedding(tok);
        });
    };

    const auto encode_chunk = [&] {
        const Rows chunk_embeds = materialize_raw();
        fine_encoder.step(fine.compress(chunk_embeds));
        raw_tokens.clear();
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
        if (!raw_tokens.empty()) {
            const Rows tail_embeds = materialize_raw();
            slots.insert(slots.end(), tail_embeds.begin(), tail_embeds.end());
        }
        local.append_latents(slots);
    };

    const int complete = static_cast<int>(prompt.size()) / fine.chunk;
    for (int offset = 0; offset < complete * fine.chunk; ++offset) {
        raw_tokens.push_back(prompt[offset]);
        if (raw_tokens.size() == static_cast<size_t>(fine.chunk)) {
            encode_chunk();
        }
    }
    if (upper) {
        reset_upper(complete > 0 && actual.empty() ? previous_top : top);
        const int prior_chunks = complete > 0 && actual.empty() ? upper->chunk : static_cast<int>(actual.size());
        for (int index = 0; index < prior_chunks; ++index) {
            parent = upper_decoder->hidden();
            if (!actual.empty() || index + 1 < prior_chunks) {
                const Row step_latent = (!actual.empty() && effective_alpha > 0.0f &&
                                         index < static_cast<int>(actual.size()))
                    ? closed_loop_filter.apply(parent, actual[static_cast<size_t>(index)])
                    : parent;
                upper_decoder->step(step_latent);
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
        raw_tokens.push_back(*it);
    }
    reset_local();
    local.synchronize();
    const auto prefilled = Clock::now();
    if (footprint) {
        size_t latent_elements = parent.size() + top.size() + previous_top.size();
        for (const auto * rows : {&actual, &prior_actual}) {
            for (const auto & row : *rows) {
                latent_elements += row.size();
            }
        }
        const size_t raw_bytes = raw_tokens.memory_bytes();
        *footprint = {{"mode", "retrofit"}, {"prompt_tokens", prompt.size()},
                      {"prefill_seconds", std::chrono::duration<double>(prefilled - before_prefill).count()},
                      {"sessions", {{"fine_encoder", fine_encoder.state_footprint()},
                                    {"local_decoder", local.state_footprint()}}},
                      {"retained_latent_bytes", latent_elements * sizeof(float) + raw_bytes},
                      {"retained_raw_token_bytes", raw_bytes}};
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
        const Rows raw_embeds = materialize_raw();
        // Alternate parents are evaluated in a fresh local KV. They never reach generation.
        const auto with_parent = [&](const Row & variant) {
            auto slots = fine.condition(variant);
            slots.insert(slots.end(), raw_embeds.begin(), raw_embeds.end());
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
                slots.insert(slots.end(), raw_embeds.begin(), raw_embeds.end());
                comparison.reset();
                comparison.append_latents(slots);
                return retrofit_token_score(comparison.logits(vocabulary), study_target);
            };
            if (!raw_embeds.empty()) {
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
        const Rows raw_embeds = materialize_raw();
        *diagnostic = {{"logits", local.logits(llama_vocab_n_tokens(vocab))}, {"preceding_parent", fused},
                       {"local_prefix", all_local}, {"local_tail_embeds", raw_embeds}};
        Session reference_session(model, fine.prefix + fine.chunk, threads, false);
        reference_session.prefill_latents(all_local, true, false);
        if (!raw_tokens.empty()) {
            reference_session.append(prompt.data() + archived, static_cast<int>(raw_tokens.size()));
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
        raw_tokens.push_back(token);
        if (raw_tokens.size() < static_cast<size_t>(fine.chunk)) {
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
                const Row step_latent = effective_alpha > 0.0f
                    ? closed_loop_filter.apply(parent, actual.back())
                    : parent;
                upper_decoder->step(step_latent);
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
            {"fine_positions", fine_encoder.position}, {"top_positions", top_encoder ? top_encoder->position : 0},
            {"closed_loop_steps", closed_loop_filter.steps},
            {"closed_loop_mean_drift_l2", closed_loop_filter.mean_drift_l2()}};
}

#endif // PHOTON_RETROFIT_STANDALONE_HELPERS
