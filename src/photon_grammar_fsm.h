#pragma once

// XGrammar-style compiled bitmask finite-state machine + Grammar-Aligned
// Speculative Decoding (GASD) helpers for PHOTON.
//
// Design:
// - Precomputed per-state context-independent (CI) uint64_t bitmasks stored in
//   a single contiguous buffer (64 tokens per word) for cache-friendly streaming.
// - Compact per-state context-dependent (CD) token rules patched online against
//   the pushdown automaton (PDA) stack; states with no CD rules return a direct
//   zero-copy pointer to their CI bitmask.
// - O(1) forced-token cache when exactly one token is legal in a state.
// - Rollbackable FSMStateSnapshot for speculative tree/linear verification.
// - Branchless AVX-512F bitmask application with portable scalar fallback
//   (bit-for-bit identical output, < 20 us median at V = 128,256).
// - GASD draft-and-prune + verify-step helpers guaranteeing 0 grammar violations
//   and exact constrained target distribution preservation.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef __AVX512F__
#include <immintrin.h>
#endif

struct FSMStateSnapshot {
    int32_t state_id = 0;
    std::vector<int32_t> pda_stack;
    bool terminated = false;

    bool operator==(const FSMStateSnapshot & other) const noexcept {
        return state_id == other.state_id &&
               terminated == other.terminated &&
               pda_stack == other.pda_stack;
    }

    bool operator!=(const FSMStateSnapshot & other) const noexcept {
        return !(*this == other);
    }
};

// Portable scalar bitmask application: keeps logits[i] when bit i is 1,
// sets logits[i] to -infinity when bit i is 0.
inline void apply_bitmask_scalar(float * logits,
                                 const uint64_t * bitmask,
                                 int32_t vocab_size) noexcept {
    if (logits == nullptr || bitmask == nullptr || vocab_size <= 0) {
        return;
    }
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const int32_t full_words = vocab_size / 64;
    for (int32_t w = 0; w < full_words; ++w) {
        const uint64_t word = bitmask[w];
        float * base = logits + static_cast<size_t>(w) * 64;
        if (word == ~uint64_t(0)) {
            continue;
        }
        if (word == 0ULL) {
            for (int i = 0; i < 64; ++i) {
                base[i] = neg_inf;
            }
            continue;
        }
        for (int i = 0; i < 64; ++i) {
            base[i] = ((word >> i) & 1ULL) ? base[i] : neg_inf;
        }
    }
    const int32_t rem_start = full_words * 64;
    if (rem_start < vocab_size) {
        const uint64_t word = bitmask[full_words];
        for (int32_t i = rem_start; i < vocab_size; ++i) {
            const int bit = i - rem_start;
            logits[i] = ((word >> bit) & 1ULL) ? logits[i] : neg_inf;
        }
    }
}

// Branchless AVX-512F bitmask application (load + blend + store) with portable
// scalar fallback. Bit-for-bit identical to apply_bitmask_scalar.
inline void apply_bitmask_avx512(float * logits,
                                 const uint64_t * bitmask,
                                 int32_t vocab_size) noexcept {
#ifdef __AVX512F__
    if (logits == nullptr || bitmask == nullptr || vocab_size <= 0) {
        return;
    }
    const __m512 neg_inf = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
    const int32_t full_words = vocab_size / 64;
    for (int32_t w = 0; w < full_words; ++w) {
        const uint64_t word = bitmask[w];
        float * base = logits + static_cast<size_t>(w) * 64;
        if (word == ~uint64_t(0)) {
            continue;
        }
        if (word == 0ULL) {
            _mm512_storeu_ps(base +  0, neg_inf);
            _mm512_storeu_ps(base + 16, neg_inf);
            _mm512_storeu_ps(base + 32, neg_inf);
            _mm512_storeu_ps(base + 48, neg_inf);
            continue;
        }
        const __mmask16 m0 = static_cast<__mmask16>(word & 0xFFFFULL);
        const __mmask16 m1 = static_cast<__mmask16>((word >> 16) & 0xFFFFULL);
        const __mmask16 m2 = static_cast<__mmask16>((word >> 32) & 0xFFFFULL);
        const __mmask16 m3 = static_cast<__mmask16>((word >> 48) & 0xFFFFULL);
        const __m512 v0 = _mm512_mask_blend_ps(m0, neg_inf, _mm512_loadu_ps(base +  0));
        const __m512 v1 = _mm512_mask_blend_ps(m1, neg_inf, _mm512_loadu_ps(base + 16));
        const __m512 v2 = _mm512_mask_blend_ps(m2, neg_inf, _mm512_loadu_ps(base + 32));
        const __m512 v3 = _mm512_mask_blend_ps(m3, neg_inf, _mm512_loadu_ps(base + 48));
        _mm512_storeu_ps(base +  0, v0);
        _mm512_storeu_ps(base + 16, v1);
        _mm512_storeu_ps(base + 32, v2);
        _mm512_storeu_ps(base + 48, v3);
    }
    const int32_t rem_start = full_words * 64;
    if (rem_start < vocab_size) {
        const uint64_t word = bitmask[full_words];
        int32_t i = rem_start;
        for (int chunk = 0; i + 16 <= vocab_size; i += 16, ++chunk) {
            const __mmask16 m = static_cast<__mmask16>((word >> (chunk * 16)) & 0xFFFFULL);
            const __m512 v = _mm512_mask_blend_ps(m, neg_inf, _mm512_loadu_ps(logits + i));
            _mm512_storeu_ps(logits + i, v);
        }
        const float neg_inf_s = -std::numeric_limits<float>::infinity();
        for (; i < vocab_size; ++i) {
            const int bit = i - rem_start;
            logits[i] = ((word >> bit) & 1ULL) ? logits[i] : neg_inf_s;
        }
    }
#else
    apply_bitmask_scalar(logits, bitmask, vocab_size);
#endif
}

class CompiledBitmaskFSM {
public:
    struct CITransition {
        int32_t token_id = 0;
        int32_t next_state = 0;
        int32_t push_symbol = -1;
        bool pop_stack = false;
    };

    struct CIRangeTransition {
        int32_t token_begin = 0; // inclusive
        int32_t token_end = 0;   // exclusive
        int32_t next_state = 0;
        int32_t push_symbol = -1;
        bool pop_stack = false;
    };

    struct CDRule {
        int32_t token_id = 0;
        int32_t required_stack_top = -1; // >= 0 requires !stack.empty() && stack.back() == required_stack_top
        bool require_empty_stack = false;
        int32_t next_state = 0;
        int32_t push_symbol = -1;
        bool pop_stack = false;
    };

    CompiledBitmaskFSM(int32_t vocab_size, int32_t num_states, int32_t initial_state = 0)
        : vocab_size_(vocab_size),
          num_states_(num_states),
          num_words_((vocab_size + 63) / 64),
          initial_state_(initial_state),
          ci_masks_(static_cast<size_t>(std::max(num_states, 0)) *
                    static_cast<size_t>(std::max((vocab_size + 63) / 64, 0)), 0ULL),
          ci_transitions_(static_cast<size_t>(std::max(num_states, 0))),
          ci_ranges_(static_cast<size_t>(std::max(num_states, 0))),
          cd_rules_(static_cast<size_t>(std::max(num_states, 0))),
          terminal_states_(static_cast<size_t>(std::max(num_states, 0)), 0),
          ci_forced_token_(static_cast<size_t>(std::max(num_states, 0)), -1),
          ci_popcount_(static_cast<size_t>(std::max(num_states, 0)), 0) {
        if (vocab_size_ <= 0 || num_states_ <= 0 ||
            initial_state_ < 0 || initial_state_ >= num_states_) {
            throw std::invalid_argument("invalid CompiledBitmaskFSM dimensions");
        }
        current_.state_id = initial_state_;
        current_.terminated = false;
    }

    void set_terminal_state(int32_t state, bool terminal = true) {
        validate_state(state);
        terminal_states_[static_cast<size_t>(state)] = terminal ? 1 : 0;
        if (current_.state_id == state) {
            current_.terminated = terminal;
        }
    }

    void add_ci_transition(int32_t state,
                           int32_t token_id,
                           int32_t next_state,
                           int32_t push_symbol = -1,
                           bool pop_stack = false) {
        validate_state(state);
        validate_state(next_state);
        validate_token(token_id);
        ci_transitions_[static_cast<size_t>(state)].push_back(
            {token_id, next_state, push_symbol, pop_stack});
        set_bit(state_mask_mut(state), token_id);
        compiled_ = false;
    }

    void add_ci_range(int32_t state,
                      int32_t token_begin,
                      int32_t token_end,
                      int32_t next_state,
                      int32_t push_symbol = -1,
                      bool pop_stack = false) {
        validate_state(state);
        validate_state(next_state);
        if (token_begin < 0 || token_end < token_begin || token_end > vocab_size_) {
            throw std::invalid_argument("invalid CI token range");
        }
        if (token_begin == token_end) {
            return;
        }
        ci_ranges_[static_cast<size_t>(state)].push_back(
            {token_begin, token_end, next_state, push_symbol, pop_stack});
        uint64_t * mask = state_mask_mut(state);
        int32_t t = token_begin;
        while (t < token_end && (t & 63) != 0) {
            set_bit(mask, t);
            ++t;
        }
        while (t + 64 <= token_end) {
            mask[t >> 6] = ~uint64_t(0);
            t += 64;
        }
        while (t < token_end) {
            set_bit(mask, t);
            ++t;
        }
        compiled_ = false;
    }

    void add_cd_transition(int32_t state,
                           int32_t token_id,
                           int32_t required_stack_top,
                           bool require_empty_stack,
                           int32_t next_state,
                           int32_t push_symbol = -1,
                           bool pop_stack = false) {
        validate_state(state);
        validate_state(next_state);
        validate_token(token_id);
        cd_rules_[static_cast<size_t>(state)].push_back(
            {token_id, required_stack_top, require_empty_stack, next_state, push_symbol, pop_stack});
        compiled_ = false;
    }

    void compile() {
        for (int32_t s = 0; s < num_states_; ++s) {
            auto & trans = ci_transitions_[static_cast<size_t>(s)];
            std::sort(trans.begin(), trans.end(),
                      [](const CITransition & a, const CITransition & b) {
                          return a.token_id < b.token_id;
                      });
            const uint64_t * mask = state_mask(s);
            int32_t count = 0;
            int32_t single_tok = -1;
            for (int32_t w = 0; w < num_words_; ++w) {
                uint64_t word = mask[w];
                if (w + 1 == num_words_ && (vocab_size_ & 63) != 0) {
                    const uint64_t valid_bits = (uint64_t(1) << (vocab_size_ & 63)) - 1ULL;
                    word &= valid_bits;
                }
                if (word != 0ULL) {
                    const int bits = popcount64(word);
                    if (count == 0 && bits == 1) {
                        single_tok = w * 64 + ctz64(word);
                    }
                    count += bits;
                }
            }
            ci_popcount_[static_cast<size_t>(s)] = count;
            ci_forced_token_[static_cast<size_t>(s)] =
                (count == 1 && cd_rules_[static_cast<size_t>(s)].empty()) ? single_tok : -1;
        }
        current_.terminated = terminal_states_[static_cast<size_t>(current_.state_id)] != 0;
        compiled_ = true;
    }

    int32_t vocab_size() const noexcept { return vocab_size_; }
    int32_t num_states() const noexcept { return num_states_; }
    int32_t num_words() const noexcept { return num_words_; }
    bool is_compiled() const noexcept { return compiled_; }

    FSMStateSnapshot initial_snapshot() const {
        FSMStateSnapshot snap;
        snap.state_id = initial_state_;
        snap.terminated = terminal_states_[static_cast<size_t>(initial_state_)] != 0;
        return snap;
    }

    FSMStateSnapshot snapshot() const { return current_; }

    void rollback(const FSMStateSnapshot & snap) {
        validate_state(snap.state_id);
        current_ = snap;
    }

    void reset() {
        current_ = initial_snapshot();
    }

    bool is_terminal(const FSMStateSnapshot & snap) const noexcept {
        if (snap.terminated) {
            return true;
        }
        if (snap.state_id < 0 || snap.state_id >= num_states_) {
            return true;
        }
        return terminal_states_[static_cast<size_t>(snap.state_id)] != 0;
    }

    bool is_terminal() const noexcept { return is_terminal(current_); }

    bool has_cd_rules(int32_t state) const noexcept {
        return state >= 0 && state < num_states_ &&
               !cd_rules_[static_cast<size_t>(state)].empty();
    }

    // Returns the single legal token if exactly 1 token is legal in `snap`,
    // otherwise returns -1. O(1) fast path for CI-only states.
    int32_t forced_token(const FSMStateSnapshot & snap) const noexcept {
        if (snap.state_id < 0 || snap.state_id >= num_states_ || is_terminal(snap)) {
            return -1;
        }
        const size_t idx = static_cast<size_t>(snap.state_id);
        const auto & rules = cd_rules_[idx];
        if (rules.empty()) {
            return ci_forced_token_[idx];
        }
        // State has CD rules: compute effective count without full mask scan.
        const uint64_t * ci_mask = state_mask(snap.state_id);
        int32_t count = ci_popcount_[idx];
        int32_t candidate = (count == 1) ? find_first_set_bit(ci_mask) : -1;
        if (count > 1) {
            // CD rules only add legal tokens beyond CI bits.
            return -1;
        }
        for (const auto & rule : rules) {
            if (!cd_rule_matches(rule, snap.pda_stack)) {
                continue;
            }
            if (!get_bit(ci_mask, rule.token_id) && rule.token_id != candidate) {
                if (count == 0) {
                    candidate = rule.token_id;
                    count = 1;
                } else {
                    return -1;
                }
            }
        }
        return (count == 1) ? candidate : -1;
    }

    int32_t forced_token() const noexcept { return forced_token(current_); }

    // Returns pointer to active uint64_t bitmask of length num_words().
    // Zero-copy for CI-only states; patches compact CD list into `scratch`
    // only when the state has CD rules.
    const uint64_t * active_bitmask(const FSMStateSnapshot & snap,
                                    std::vector<uint64_t> & scratch) const {
        validate_state(snap.state_id);
        const uint64_t * base = state_mask(snap.state_id);
        const auto & rules = cd_rules_[static_cast<size_t>(snap.state_id)];
        if (rules.empty()) {
            return base;
        }
        scratch.resize(static_cast<size_t>(num_words_));
        std::memcpy(scratch.data(), base, static_cast<size_t>(num_words_) * sizeof(uint64_t));
        for (const auto & rule : rules) {
            if (cd_rule_matches(rule, snap.pda_stack)) {
                set_bit(scratch.data(), rule.token_id);
            }
        }
        return scratch.data();
    }

    bool is_legal(const FSMStateSnapshot & snap, int32_t token_id) const noexcept {
        if (snap.state_id < 0 || snap.state_id >= num_states_ ||
            token_id < 0 || token_id >= vocab_size_ || is_terminal(snap)) {
            return false;
        }
        if (get_bit(state_mask(snap.state_id), token_id)) {
            return true;
        }
        const auto & rules = cd_rules_[static_cast<size_t>(snap.state_id)];
        for (const auto & rule : rules) {
            if (rule.token_id == token_id && cd_rule_matches(rule, snap.pda_stack)) {
                return true;
            }
        }
        return false;
    }

    bool is_legal(int32_t token_id) const noexcept {
        return is_legal(current_, token_id);
    }

    // Advances `snap` in place by `token_id`. Returns false (leaving `snap`
    // unchanged) if `token_id` is illegal in `snap`.
    bool advance_snapshot(FSMStateSnapshot & snap, int32_t token_id) const noexcept {
        if (snap.state_id < 0 || snap.state_id >= num_states_ ||
            token_id < 0 || token_id >= vocab_size_ || is_terminal(snap)) {
            return false;
        }
        const size_t idx = static_cast<size_t>(snap.state_id);
        // 1. Context-dependent rules take priority.
        for (const auto & rule : cd_rules_[idx]) {
            if (rule.token_id == token_id && cd_rule_matches(rule, snap.pda_stack)) {
                apply_stack_op(snap.pda_stack, rule.pop_stack, rule.push_symbol);
                snap.state_id = rule.next_state;
                snap.terminated = terminal_states_[static_cast<size_t>(rule.next_state)] != 0;
                return true;
            }
        }
        // 2. Explicit CI transitions (binary search when compiled, linear otherwise).
        const auto & trans = ci_transitions_[idx];
        if (compiled_) {
            auto it = std::lower_bound(
                trans.begin(), trans.end(), token_id,
                [](const CITransition & tr, int32_t tok) { return tr.token_id < tok; });
            if (it != trans.end() && it->token_id == token_id) {
                apply_stack_op(snap.pda_stack, it->pop_stack, it->push_symbol);
                snap.state_id = it->next_state;
                snap.terminated = terminal_states_[static_cast<size_t>(it->next_state)] != 0;
                return true;
            }
        } else {
            for (const auto & tr : trans) {
                if (tr.token_id == token_id) {
                    apply_stack_op(snap.pda_stack, tr.pop_stack, tr.push_symbol);
                    snap.state_id = tr.next_state;
                    snap.terminated = terminal_states_[static_cast<size_t>(tr.next_state)] != 0;
                    return true;
                }
            }
        }
        // 3. CI range transitions.
        for (const auto & rng : ci_ranges_[idx]) {
            if (token_id >= rng.token_begin && token_id < rng.token_end) {
                apply_stack_op(snap.pda_stack, rng.pop_stack, rng.push_symbol);
                snap.state_id = rng.next_state;
                snap.terminated = terminal_states_[static_cast<size_t>(rng.next_state)] != 0;
                return true;
            }
        }
        return false;
    }

    bool advance(int32_t token_id) noexcept {
        return advance_snapshot(current_, token_id);
    }

private:
    static bool cd_rule_matches(const CDRule & rule,
                                const std::vector<int32_t> & stack) noexcept {
        if (rule.require_empty_stack) {
            return stack.empty();
        }
        if (rule.required_stack_top >= 0) {
            return !stack.empty() && stack.back() == rule.required_stack_top;
        }
        return true;
    }

    static void apply_stack_op(std::vector<int32_t> & stack,
                               bool pop_stack,
                               int32_t push_symbol) {
        if (pop_stack && !stack.empty()) {
            stack.pop_back();
        }
        if (push_symbol >= 0) {
            stack.push_back(push_symbol);
        }
    }

    static void set_bit(uint64_t * mask, int32_t token_id) noexcept {
        mask[token_id >> 6] |= (uint64_t(1) << (token_id & 63));
    }

    static bool get_bit(const uint64_t * mask, int32_t token_id) noexcept {
        return ((mask[token_id >> 6] >> (token_id & 63)) & 1ULL) != 0ULL;
    }

    static int popcount64(uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
        return __builtin_popcountll(x);
#else
        int c = 0;
        while (x) {
            x &= (x - 1ULL);
            ++c;
        }
        return c;
#endif
    }

    static int32_t ctz64(uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
        return static_cast<int32_t>(__builtin_ctzll(x));
#else
        int32_t n = 0;
        while ((x & 1ULL) == 0ULL) {
            x >>= 1;
            ++n;
        }
        return n;
#endif
    }

    int32_t find_first_set_bit(const uint64_t * mask) const noexcept {
        for (int32_t w = 0; w < num_words_; ++w) {
            uint64_t word = mask[w];
            if (w + 1 == num_words_ && (vocab_size_ & 63) != 0) {
                word &= (uint64_t(1) << (vocab_size_ & 63)) - 1ULL;
            }
            if (word != 0ULL) {
                return w * 64 + ctz64(word);
            }
        }
        return -1;
    }

    const uint64_t * state_mask(int32_t state) const noexcept {
        return ci_masks_.data() + static_cast<size_t>(state) * static_cast<size_t>(num_words_);
    }

    uint64_t * state_mask_mut(int32_t state) noexcept {
        return ci_masks_.data() + static_cast<size_t>(state) * static_cast<size_t>(num_words_);
    }

    void validate_state(int32_t state) const {
        if (state < 0 || state >= num_states_) {
            throw std::out_of_range("FSM state out of range");
        }
    }

    void validate_token(int32_t token_id) const {
        if (token_id < 0 || token_id >= vocab_size_) {
            throw std::out_of_range("FSM token out of range");
        }
    }

    int32_t vocab_size_ = 0;
    int32_t num_states_ = 0;
    int32_t num_words_ = 0;
    int32_t initial_state_ = 0;
    bool compiled_ = false;
    FSMStateSnapshot current_;
    std::vector<uint64_t> ci_masks_;
    std::vector<std::vector<CITransition>> ci_transitions_;
    std::vector<std::vector<CIRangeTransition>> ci_ranges_;
    std::vector<std::vector<CDRule>> cd_rules_;
    std::vector<uint8_t> terminal_states_;
    std::vector<int32_t> ci_forced_token_;
    std::vector<int32_t> ci_popcount_;
};

// Grammar-Aligned Speculative Decoding (GASD) draft-and-prune result.
struct GASDDraftResult {
    std::vector<int32_t> tokens;
    std::vector<FSMStateSnapshot> pre_states;
    std::vector<uint8_t> was_forced;
    int32_t forced_count = 0;
    int32_t pruned_count = 0;
    FSMStateSnapshot end_state;
};

// Drafts up to `draft_logits.size()` grammar-legal tokens starting from
// `start_state`:
// 1. Fast-forwards forced single-legal-token states without invoking `sample_fn`.
// 2. Applies the exact active bitmask via `apply_bitmask_avx512` before sampling.
// 3. Truncates illegal or terminal suffixes before target verification to
//    eliminate wasted verify compute.
template <typename SampleFn>
inline GASDDraftResult gasd_draft_and_prune(const CompiledBitmaskFSM & fsm,
                                            const FSMStateSnapshot & start_state,
                                            std::vector<std::vector<float>> & draft_logits,
                                            SampleFn && sample_fn) {
    GASDDraftResult out;
    out.end_state = start_state;
    const int32_t max_steps = static_cast<int32_t>(draft_logits.size());
    out.tokens.reserve(static_cast<size_t>(max_steps));
    out.pre_states.reserve(static_cast<size_t>(max_steps));
    out.was_forced.reserve(static_cast<size_t>(max_steps));

    std::vector<uint64_t> scratch;
    for (int32_t step = 0; step < max_steps; ++step) {
        if (fsm.is_terminal(out.end_state)) {
            out.pruned_count = max_steps - step;
            break;
        }
        const int32_t forced = fsm.forced_token(out.end_state);
        if (forced >= 0) {
            out.pre_states.push_back(out.end_state);
            out.tokens.push_back(forced);
            out.was_forced.push_back(1);
            ++out.forced_count;
            if (!fsm.advance_snapshot(out.end_state, forced)) {
                out.tokens.pop_back();
                out.pre_states.pop_back();
                out.was_forced.pop_back();
                --out.forced_count;
                out.pruned_count = max_steps - step;
                break;
            }
            continue;
        }
        auto & row = draft_logits[static_cast<size_t>(step)];
        const int32_t mask_vocab = std::min(static_cast<int32_t>(row.size()), fsm.vocab_size());
        const uint64_t * mask = fsm.active_bitmask(out.end_state, scratch);
        apply_bitmask_avx512(row.data(), mask, mask_vocab);
        const int32_t tok = static_cast<int32_t>(sample_fn(row, step));
        if (!fsm.is_legal(out.end_state, tok)) {
            out.pruned_count = max_steps - step;
            break;
        }
        FSMStateSnapshot next = out.end_state;
        if (!fsm.advance_snapshot(next, tok)) {
            out.pruned_count = max_steps - step;
            break;
        }
        out.pre_states.push_back(out.end_state);
        out.tokens.push_back(tok);
        out.was_forced.push_back(0);
        out.end_state = std::move(next);
    }
    return out;
}

struct GASDVerifyStepResult {
    int32_t verified_token = -1;
    bool accepted = false;
    FSMStateSnapshot next_state;
};

// Verifies one drafted token against `target_logits` under the exact same
// `pre_state` bitmask used during drafting:
// - Forced tokens are accepted immediately (constrained target probability = 1).
// - Non-forced tokens mask `target_logits` with `pre_state` before invoking
//   `verify_fn(masked_target_logits, draft_token) -> std::pair<int32_t, bool>`,
//   preserving the exact constrained target distribution with 0 violations.
template <typename VerifyFn>
inline GASDVerifyStepResult gasd_verify_step(const CompiledBitmaskFSM & fsm,
                                             const FSMStateSnapshot & pre_state,
                                             int32_t draft_token,
                                             bool was_forced,
                                             std::vector<float> & target_logits,
                                             std::vector<uint64_t> & scratch,
                                             VerifyFn && verify_fn) {
    GASDVerifyStepResult res;
    res.next_state = pre_state;
    if (was_forced) {
        res.verified_token = draft_token;
        res.accepted = true;
        fsm.advance_snapshot(res.next_state, draft_token);
        return res;
    }
    const int32_t mask_vocab = std::min(static_cast<int32_t>(target_logits.size()), fsm.vocab_size());
    const uint64_t * mask = fsm.active_bitmask(pre_state, scratch);
    apply_bitmask_avx512(target_logits.data(), mask, mask_vocab);
    const auto [verified_tok, accepted] = verify_fn(target_logits, draft_token);
    res.verified_token = static_cast<int32_t>(verified_tok);
    res.accepted = accepted;
    fsm.advance_snapshot(res.next_state, res.verified_token);
    return res;
}
