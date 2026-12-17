#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace photon::kv {

// ============================================================================
// 1. Arena-Backed RadixPrefixTree (RadixAttention Prefix KV Cache)
// ============================================================================
// Maps token-ID prefixes to (seq_id, pos_start, pos_end) with:
//   - O(matched_len) match_prefix
//   - O(1) amortized split_node (edge split preserves existing child node handle
//     and propagates lock_ref upward)
//   - lock_path / unlock_path ref-counting so active requests cannot be evicted
//   - Intrusive doubly-linked LRU list over evictable (unlocked) leaves
class RadixPrefixTree {
public:
    using EvictCallback = std::function<void(int32_t seq_id, int32_t pos_start, int32_t pos_end)>;

    struct Node {
        std::vector<int32_t> tokens;
        int32_t seq_id = -1;
        int32_t pos_start = 0;
        int32_t pos_end = 0;
        int32_t parent = -1;
        std::unordered_map<int32_t, int32_t> children;
        int32_t lock_ref = 0;
        uint64_t last_access = 0;
        int32_t lru_prev = -1;
        int32_t lru_next = -1;
        bool in_lru = false;
        bool alive = false;
    };

    struct PrefixMatch {
        int32_t matched_len = 0;
        int32_t last_node = 0;
        int32_t seq_id = -1;
        int32_t pos_start = 0;
        int32_t pos_end = 0;
        std::vector<int32_t> matched_nodes;
    };

    struct Stats {
        uint64_t queries = 0;
        uint64_t hits = 0;
        uint64_t total_query_tokens = 0;
        uint64_t matched_tokens = 0;
        uint64_t evicted_tokens = 0;
        uint64_t splits = 0;
    };

    RadixPrefixTree() {
        clear();
    }

    void clear() {
        arena_.clear();
        free_list_.clear();
        lru_head_ = -1;
        lru_tail_ = -1;
        lru_count_ = 0;
        total_cached_tokens_ = 0;
        clock_ = 0;
        stats_ = Stats{};
        // Allocate root node at index 0.
        Node root;
        root.alive = true;
        arena_.push_back(std::move(root));
    }

    // Match the longest cached prefix of tokens[0..len).
    // Splits an edge if the match ends strictly inside a compressed edge.
    PrefixMatch match_prefix(const int32_t * tokens, size_t len) {
        PrefixMatch result;
        stats_.queries += 1;
        stats_.total_query_tokens += len;
        if (tokens == nullptr || len == 0) {
            return result;
        }

        int32_t cur = 0;
        size_t offset = 0;
        while (offset < len) {
            auto it = arena_[static_cast<size_t>(cur)].children.find(tokens[offset]);
            if (it == arena_[static_cast<size_t>(cur)].children.end()) {
                break;
            }
            int32_t child_idx = it->second;
            const auto & edge = arena_[static_cast<size_t>(child_idx)].tokens;
            const size_t max_cmp = std::min(edge.size(), len - offset);
            size_t common = 0;
            while (common < max_cmp && edge[common] == tokens[offset + common]) {
                ++common;
            }
            if (common == 0) {
                break;
            }
            if (common < edge.size()) {
                // Mid-edge match: split edge so matched prefix ends cleanly on a node boundary.
                child_idx = split_node(child_idx, common);
            }
            touch_node(child_idx);
            offset += common;
            cur = child_idx;
            result.matched_nodes.push_back(cur);
            const auto & node = arena_[static_cast<size_t>(cur)];
            result.last_node = cur;
            result.seq_id = node.seq_id;
            result.pos_start = node.pos_start;
            result.pos_end = node.pos_end;
        }

        result.matched_len = static_cast<int32_t>(offset);
        if (offset > 0) {
            stats_.hits += 1;
            stats_.matched_tokens += offset;
        }
        return result;
    }

    PrefixMatch match_prefix(const std::vector<int32_t> & tokens) {
        return match_prefix(tokens.data(), tokens.size());
    }

    // Split node_idx at split_pos (0 < split_pos < node.tokens.size()).
    // Allocates an upper parent node holding tokens[0..split_pos) and keeps
    // node_idx as the lower child holding tokens[split_pos..end), preserving
    // existing handles to node_idx and propagating lock_ref upward.
    int32_t split_node(int32_t node_idx, size_t split_pos) {
        assert(node_idx > 0 && static_cast<size_t>(node_idx) < arena_.size());
        assert(arena_[static_cast<size_t>(node_idx)].alive);
        assert(split_pos > 0 && split_pos < arena_[static_cast<size_t>(node_idx)].tokens.size());

        const int32_t upper_idx = alloc_node();
        // Re-fetch references after possible arena_ reallocation in alloc_node().
        Node & lower = arena_[static_cast<size_t>(node_idx)];
        Node & upper = arena_[static_cast<size_t>(upper_idx)];

        const int32_t parent_idx = lower.parent;
        const int32_t first_tok = lower.tokens[0];
        const int32_t split_delta = static_cast<int32_t>(split_pos);

        upper.tokens.assign(lower.tokens.begin(), lower.tokens.begin() + static_cast<std::ptrdiff_t>(split_pos));
        upper.seq_id = lower.seq_id;
        upper.pos_start = lower.pos_start;
        upper.pos_end = lower.pos_start + split_delta;
        upper.parent = parent_idx;
        upper.lock_ref = lower.lock_ref;
        upper.last_access = lower.last_access;
        upper.in_lru = false;
        upper.lru_prev = -1;
        upper.lru_next = -1;

        lower.tokens.erase(lower.tokens.begin(), lower.tokens.begin() + static_cast<std::ptrdiff_t>(split_pos));
        lower.pos_start += split_delta;
        lower.parent = upper_idx;

        const int32_t lower_first_tok = lower.tokens[0];
        upper.children[lower_first_tok] = node_idx;
        arena_[static_cast<size_t>(parent_idx)].children[first_tok] = upper_idx;

        stats_.splits += 1;
        return upper_idx;
    }

    // Insert a token sequence backed by seq_id starting at base_pos.
    // Returns the terminal node index representing tokens[0..len).
    int32_t insert_prefix(const int32_t * tokens, size_t len, int32_t seq_id, int32_t base_pos = 0) {
        if (tokens == nullptr || len == 0) {
            return 0;
        }
        int32_t cur = 0;
        size_t offset = 0;

        while (offset < len) {
            auto it = arena_[static_cast<size_t>(cur)].children.find(tokens[offset]);
            if (it == arena_[static_cast<size_t>(cur)].children.end()) {
                break;
            }
            int32_t child_idx = it->second;
            const auto & edge = arena_[static_cast<size_t>(child_idx)].tokens;
            const size_t max_cmp = std::min(edge.size(), len - offset);
            size_t common = 0;
            while (common < max_cmp && edge[common] == tokens[offset + common]) {
                ++common;
            }
            if (common < edge.size()) {
                child_idx = split_node(child_idx, common);
            }
            touch_node(child_idx);
            offset += common;
            cur = child_idx;
        }

        if (offset < len) {
            // cur is about to gain a child, so it is no longer a leaf.
            if (arena_[static_cast<size_t>(cur)].in_lru) {
                lru_remove(cur);
            }
            const int32_t leaf_idx = alloc_node();
            Node & leaf = arena_[static_cast<size_t>(leaf_idx)];
            leaf.tokens.assign(tokens + offset, tokens + len);
            leaf.seq_id = seq_id;
            leaf.pos_start = base_pos + static_cast<int32_t>(offset);
            leaf.pos_end = base_pos + static_cast<int32_t>(len);
            leaf.parent = cur;
            leaf.lock_ref = 0;
            leaf.last_access = ++clock_;

            arena_[static_cast<size_t>(cur)].children[leaf.tokens[0]] = leaf_idx;
            total_cached_tokens_ += (len - offset);
            lru_push_front(leaf_idx);
            cur = leaf_idx;
        }

        return cur;
    }

    int32_t insert_prefix(const std::vector<int32_t> & tokens, int32_t seq_id, int32_t base_pos = 0) {
        return insert_prefix(tokens.data(), tokens.size(), seq_id, base_pos);
    }

    // Pin all nodes along path from node_idx up to (excluding) root.
    void lock_path(int32_t node_idx) {
        int32_t cur = node_idx;
        while (cur > 0) {
            Node & node = arena_[static_cast<size_t>(cur)];
            assert(node.alive);
            if (node.lock_ref == 0 && node.in_lru) {
                lru_remove(cur);
            }
            node.lock_ref += 1;
            cur = node.parent;
        }
    }

    // Unpin all nodes along path from node_idx up to (excluding) root.
    void unlock_path(int32_t node_idx) {
        int32_t cur = node_idx;
        while (cur > 0) {
            Node & node = arena_[static_cast<size_t>(cur)];
            assert(node.alive);
            assert(node.lock_ref > 0);
            node.lock_ref -= 1;
            node.last_access = ++clock_;
            if (node.lock_ref == 0 && node.children.empty() && !node.in_lru) {
                lru_push_front(cur);
            }
            cur = node.parent;
        }
    }

    // Evict unlocked LRU leaves until at least needed_tokens are reclaimed
    // (or no evictable leaves remain). Returns total tokens evicted.
    size_t evict_for(size_t needed_tokens, const EvictCallback & on_evict = nullptr) {
        size_t evicted = 0;
        while (evicted < needed_tokens && lru_tail_ != -1) {
            const int32_t victim_idx = lru_tail_;
            lru_remove(victim_idx);

            Node & victim = arena_[static_cast<size_t>(victim_idx)];
            assert(victim.alive && victim.lock_ref == 0 && victim.children.empty());

            const int32_t parent_idx = victim.parent;
            const int32_t first_tok = victim.tokens.empty() ? 0 : victim.tokens[0];
            const size_t n_tok = victim.tokens.size();
            const int32_t seq_id = victim.seq_id;
            const int32_t pos_start = victim.pos_start;
            const int32_t pos_end = victim.pos_end;

            if (on_evict) {
                on_evict(seq_id, pos_start, pos_end);
            }

            if (parent_idx >= 0) {
                Node & parent = arena_[static_cast<size_t>(parent_idx)];
                parent.children.erase(first_tok);
                if (parent_idx > 0 && parent.children.empty() && parent.lock_ref == 0 && !parent.in_lru) {
                    lru_push_back(parent_idx);
                }
            }

            free_node(victim_idx);
            evicted += n_tok;
            total_cached_tokens_ -= n_tok;
            stats_.evicted_tokens += n_tok;
        }
        return evicted;
    }

    size_t total_cached_tokens() const { return total_cached_tokens_; }
    size_t lru_leaf_count() const { return lru_count_; }
    size_t live_node_count() const { return arena_.size() - free_list_.size(); }
    const Node & node(int32_t idx) const { return arena_.at(static_cast<size_t>(idx)); }
    const Stats & stats() const { return stats_; }

    double hit_rate() const {
        return stats_.queries > 0 ? static_cast<double>(stats_.hits) / static_cast<double>(stats_.queries) : 0.0;
    }

    double token_savings_rate() const {
        return stats_.total_query_tokens > 0
            ? static_cast<double>(stats_.matched_tokens) / static_cast<double>(stats_.total_query_tokens)
            : 0.0;
    }

private:
    int32_t alloc_node() {
        int32_t idx = -1;
        if (!free_list_.empty()) {
            idx = free_list_.back();
            free_list_.pop_back();
            arena_[static_cast<size_t>(idx)] = Node{};
        } else {
            idx = static_cast<int32_t>(arena_.size());
            arena_.emplace_back();
        }
        arena_[static_cast<size_t>(idx)].alive = true;
        return idx;
    }

    void free_node(int32_t idx) {
        Node & n = arena_[static_cast<size_t>(idx)];
        n.tokens.clear();
        n.children.clear();
        n.parent = -1;
        n.seq_id = -1;
        n.lock_ref = 0;
        n.in_lru = false;
        n.lru_prev = -1;
        n.lru_next = -1;
        n.alive = false;
        free_list_.push_back(idx);
    }

    void touch_node(int32_t idx) {
        Node & n = arena_[static_cast<size_t>(idx)];
        n.last_access = ++clock_;
        if (n.in_lru && idx != lru_head_) {
            lru_remove(idx);
            lru_push_front(idx);
        }
    }

    void lru_push_front(int32_t idx) {
        Node & n = arena_[static_cast<size_t>(idx)];
        assert(!n.in_lru);
        n.lru_prev = -1;
        n.lru_next = lru_head_;
        if (lru_head_ != -1) {
            arena_[static_cast<size_t>(lru_head_)].lru_prev = idx;
        } else {
            lru_tail_ = idx;
        }
        lru_head_ = idx;
        n.in_lru = true;
        ++lru_count_;
    }

    void lru_push_back(int32_t idx) {
        Node & n = arena_[static_cast<size_t>(idx)];
        assert(!n.in_lru);
        n.lru_prev = lru_tail_;
        n.lru_next = -1;
        if (lru_tail_ != -1) {
            arena_[static_cast<size_t>(lru_tail_)].lru_next = idx;
        } else {
            lru_head_ = idx;
        }
        lru_tail_ = idx;
        n.in_lru = true;
        ++lru_count_;
    }

    void lru_remove(int32_t idx) {
        Node & n = arena_[static_cast<size_t>(idx)];
        assert(n.in_lru);
        if (n.lru_prev != -1) {
            arena_[static_cast<size_t>(n.lru_prev)].lru_next = n.lru_next;
        } else {
            lru_head_ = n.lru_next;
        }
        if (n.lru_next != -1) {
            arena_[static_cast<size_t>(n.lru_next)].lru_prev = n.lru_prev;
        } else {
            lru_tail_ = n.lru_prev;
        }
        n.lru_prev = -1;
        n.lru_next = -1;
        n.in_lru = false;
        --lru_count_;
    }

    std::vector<Node> arena_;
    std::vector<int32_t> free_list_;
    int32_t lru_head_ = -1;
    int32_t lru_tail_ = -1;
    size_t lru_count_ = 0;
    size_t total_cached_tokens_ = 0;
    uint64_t clock_ = 0;
    Stats stats_{};
};

// ============================================================================
// 2. Sarathi-Serve ChunkedPrefillBatcher
// ============================================================================
// Packs decode tokens first (1 token per decoding sequence with
// output_logits = true), then piggybacks prefill chunks into the remaining
// token_budget (output_logits = true ONLY on the final token of a sequence's
// final prefill chunk).
class ChunkedPrefillBatcher {
public:
    struct SequenceWork {
        int32_t seq_id = -1;
        std::vector<int32_t> pending_tokens;
        size_t cursor = 0;
        int32_t kv_pos = 0;
        bool is_decode = false;

        bool has_pending() const { return cursor < pending_tokens.size(); }
        size_t remaining() const { return cursor < pending_tokens.size() ? (pending_tokens.size() - cursor) : 0; }
    };

    struct BatchToken {
        int32_t seq_id = -1;
        int32_t token_id = 0;
        int32_t pos = 0;
        bool output_logits = false;
        bool is_decode = false;
    };

    struct StepPlan {
        std::vector<BatchToken> tokens;
        int32_t n_decode_tokens = 0;
        int32_t n_prefill_tokens = 0;
        int32_t n_output_logits = 0;
        std::vector<int32_t> completed_prefill_seqs;
    };

    explicit ChunkedPrefillBatcher(int32_t default_token_budget = 512)
        : default_token_budget_(std::max(1, default_token_budget)) {}

    int32_t default_token_budget() const { return default_token_budget_; }
    void set_default_token_budget(int32_t budget) { default_token_budget_ = std::max(1, budget); }

    StepPlan plan_step(std::vector<SequenceWork> & active, int32_t token_budget = 0) const {
        const int32_t budget = token_budget > 0 ? token_budget : default_token_budget_;
        StepPlan plan;
        plan.tokens.reserve(static_cast<size_t>(budget));

        // Phase 1: Pack decode tokens first (1 token per decoding sequence).
        for (auto & seq : active) {
            if (static_cast<int32_t>(plan.tokens.size()) >= budget) {
                break;
            }
            if (!seq.is_decode || !seq.has_pending()) {
                continue;
            }
            plan.tokens.push_back(BatchToken{
                seq.seq_id,
                seq.pending_tokens[seq.cursor],
                seq.kv_pos,
                /*output_logits=*/true,
                /*is_decode=*/true
            });
            seq.cursor += 1;
            seq.kv_pos += 1;
            plan.n_decode_tokens += 1;
            plan.n_output_logits += 1;
        }

        // Phase 2: Fill remaining budget with chunked prefill tokens.
        int32_t remaining_budget = budget - static_cast<int32_t>(plan.tokens.size());
        for (auto & seq : active) {
            if (remaining_budget <= 0) {
                break;
            }
            if (seq.is_decode || !seq.has_pending()) {
                continue;
            }
            const int32_t take = static_cast<int32_t>(
                std::min<size_t>(static_cast<size_t>(remaining_budget), seq.remaining()));
            for (int32_t i = 0; i < take; ++i) {
                const bool is_final = (seq.cursor + 1 == seq.pending_tokens.size());
                plan.tokens.push_back(BatchToken{
                    seq.seq_id,
                    seq.pending_tokens[seq.cursor],
                    seq.kv_pos,
                    /*output_logits=*/is_final,
                    /*is_decode=*/false
                });
                seq.cursor += 1;
                seq.kv_pos += 1;
                plan.n_prefill_tokens += 1;
                if (is_final) {
                    plan.n_output_logits += 1;
                    seq.is_decode = true;
                    plan.completed_prefill_seqs.push_back(seq.seq_id);
                }
            }
            remaining_budget -= take;
        }

        return plan;
    }

private:
    int32_t default_token_budget_ = 512;
};

// ============================================================================
// 3. BitsetSlotAllocator + ContinuousBatchScheduler
// ============================================================================
// O(1) uint64_t bitset slot allocator for up to 64 llama_seq_id slots.
class BitsetSlotAllocator {
public:
    static constexpr int32_t kMaxSlots = 64;

    explicit BitsetSlotAllocator(int32_t capacity = kMaxSlots)
        : capacity_(std::clamp(capacity, 1, kMaxSlots)) {
        reset();
    }

    void reset() {
        free_mask_ = (capacity_ == kMaxSlots)
            ? ~uint64_t{0}
            : ((uint64_t{1} << static_cast<unsigned>(capacity_)) - 1ULL);
    }

    // Returns allocated slot in [0, capacity_), or -1 if all slots are occupied.
    int32_t allocate() {
        if (free_mask_ == 0ULL) {
            return -1;
        }
        const int32_t slot = ctz64(free_mask_);
        free_mask_ &= ~(uint64_t{1} << static_cast<unsigned>(slot));
        return slot;
    }

    // Releases a previously allocated slot. Returns false if invalid or already free.
    bool release(int32_t slot) {
        if (slot < 0 || slot >= capacity_) {
            return false;
        }
        const uint64_t bit = uint64_t{1} << static_cast<unsigned>(slot);
        if ((free_mask_ & bit) != 0ULL) {
            return false;
        }
        free_mask_ |= bit;
        return true;
    }

    bool is_allocated(int32_t slot) const {
        if (slot < 0 || slot >= capacity_) {
            return false;
        }
        return (free_mask_ & (uint64_t{1} << static_cast<unsigned>(slot))) == 0ULL;
    }

    int32_t capacity() const { return capacity_; }
    int32_t free_count() const { return popcount64(free_mask_); }
    int32_t active_count() const { return capacity_ - free_count(); }

    uint64_t active_mask() const {
        const uint64_t valid = (capacity_ == kMaxSlots)
            ? ~uint64_t{0}
            : ((uint64_t{1} << static_cast<unsigned>(capacity_)) - 1ULL);
        return (~free_mask_) & valid;
    }

private:
    static int32_t ctz64(uint64_t v) {
#ifdef _MSC_VER
        unsigned long idx = 0;
        _BitScanForward64(&idx, v);
        return static_cast<int32_t>(idx);
#else
        return static_cast<int32_t>(__builtin_ctzll(v));
#endif
    }

    static int32_t popcount64(uint64_t v) {
#ifdef _MSC_VER
        return static_cast<int32_t>(__popcnt64(v));
#else
        return static_cast<int32_t>(__builtin_popcountll(v));
#endif
    }

    int32_t capacity_ = kMaxSlots;
    uint64_t free_mask_ = ~uint64_t{0};
};

// Continuous batching scheduler with SJF + aging admission, zero-stall slot
// recycling, and preemption-to-coarse-KV when live KV approaches kv_budget.
class ContinuousBatchScheduler {
public:
    using PreemptCallback = std::function<void(int32_t seq_id, uint64_t req_id, int32_t kv_tokens)>;

    struct Request {
        uint64_t req_id = 0;
        int32_t prompt_len = 0;
        int32_t max_new_tokens = 1;
        uint64_t arrival_step = 0;
        int32_t generated_tokens = 0;
        int32_t kv_tokens = 0;
        int32_t seq_id = -1;
        bool preempted_to_coarse = false;

        int32_t remaining_work() const {
            const int32_t rem_gen = std::max(0, max_new_tokens - generated_tokens);
            const int32_t rem_prompt = (kv_tokens >= prompt_len) ? 0 : (prompt_len - kv_tokens);
            return rem_prompt + rem_gen;
        }
    };

    struct Stats {
        uint64_t admitted = 0;
        uint64_t completed = 0;
        uint64_t preemptions = 0;
        uint64_t oom_events = 0;
        uint64_t slot_recycles = 0;
        int32_t peak_live_kv = 0;
    };

    ContinuousBatchScheduler(int32_t max_slots,
                             int32_t kv_budget,
                             double aging_weight = 4.0)
        : allocator_(max_slots),
          kv_budget_(std::max(1, kv_budget)),
          aging_weight_(aging_weight) {}

    void enqueue(Request req) {
        req.arrival_step = current_step_;
        req.seq_id = -1;
        waiting_.push_back(std::move(req));
    }

    // Admit waiting requests in SJF + aging order while slots and kv_budget allow.
    // Returns list of newly admitted seq_ids.
    std::vector<int32_t> admit() {
        std::vector<int32_t> newly_admitted;
        while (!waiting_.empty() && allocator_.free_count() > 0) {
            // Find best candidate by SJF + aging score (lower is better).
            size_t best_idx = waiting_.size();
            double best_score = std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < waiting_.size(); ++i) {
                const auto & r = waiting_[i];
                const int32_t needed_kv = r.preempted_to_coarse
                    ? std::max(1, r.prompt_len / 8 + r.generated_tokens + 1)
                    : std::max(1, r.prompt_len);
                if (live_kv_tokens_ + needed_kv > kv_budget_) {
                    continue;
                }
                const double age = static_cast<double>(current_step_ - r.arrival_step);
                const double score = static_cast<double>(r.remaining_work()) - aging_weight_ * age;
                if (score < best_score) {
                    best_score = score;
                    best_idx = i;
                }
            }
            if (best_idx == waiting_.size()) {
                break;
            }
            const int32_t slot = allocator_.allocate();
            if (slot < 0) {
                break;
            }
            Request req = std::move(waiting_[best_idx]);
            waiting_.erase(waiting_.begin() + static_cast<std::ptrdiff_t>(best_idx));
            req.seq_id = slot;
            const int32_t initial_kv = req.preempted_to_coarse
                ? std::max(1, req.prompt_len / 8 + req.generated_tokens)
                : std::max(1, req.prompt_len);
            req.kv_tokens = initial_kv;
            live_kv_tokens_ += initial_kv;
            stats_.peak_live_kv = std::max(stats_.peak_live_kv, live_kv_tokens_);
            stats_.admitted += 1;
            active_.push_back(std::move(req));
            newly_admitted.push_back(slot);
        }
        return newly_admitted;
    }

    // Advance one decode step for all active sequences:
    //   1. If growing KV would exceed kv_budget_, preempt victim(s) to coarse KV.
    //   2. Increment generated_tokens and kv_tokens for surviving active requests.
    //   3. Immediately recycle slots of completed requests and admit waiting ones.
    std::vector<uint64_t> step(const PreemptCallback & on_preempt = nullptr) {
        current_step_ += 1;

        // Preempt victims while projected KV usage exceeds kv_budget_.
        while (active_.size() > 1 &&
               live_kv_tokens_ + static_cast<int32_t>(active_.size()) > kv_budget_) {
            // Choose victim with largest remaining work (reverse SJF), breaking ties by latest arrival.
            size_t victim_idx = 0;
            int32_t worst_work = -1;
            uint64_t latest_arrival = 0;
            for (size_t i = 0; i < active_.size(); ++i) {
                const int32_t w = active_[i].remaining_work();
                if (w > worst_work || (w == worst_work && active_[i].arrival_step >= latest_arrival)) {
                    worst_work = w;
                    latest_arrival = active_[i].arrival_step;
                    victim_idx = i;
                }
            }
            Request victim = std::move(active_[victim_idx]);
            active_.erase(active_.begin() + static_cast<std::ptrdiff_t>(victim_idx));

            live_kv_tokens_ -= victim.kv_tokens;
            if (on_preempt) {
                on_preempt(victim.seq_id, victim.req_id, victim.kv_tokens);
            }
            allocator_.release(victim.seq_id);
            victim.seq_id = -1;
            victim.kv_tokens = 0;
            victim.preempted_to_coarse = true;
            waiting_.push_back(std::move(victim));
            stats_.preemptions += 1;
        }

        // Advance surviving active requests and collect completions.
        std::vector<uint64_t> finished;
        size_t i = 0;
        while (i < active_.size()) {
            auto & req = active_[i];
            if (live_kv_tokens_ + 1 > kv_budget_) {
                // Even a single request exceeded budget (cannot happen if prompt_len <= kv_budget).
                stats_.oom_events += 1;
                ++i;
                continue;
            }
            req.generated_tokens += 1;
            req.kv_tokens += 1;
            live_kv_tokens_ += 1;
            stats_.peak_live_kv = std::max(stats_.peak_live_kv, live_kv_tokens_);

            if (req.generated_tokens >= req.max_new_tokens) {
                finished.push_back(req.req_id);
                live_kv_tokens_ -= req.kv_tokens;
                allocator_.release(req.seq_id);
                active_.erase(active_.begin() + static_cast<std::ptrdiff_t>(i));
                stats_.completed += 1;
                stats_.slot_recycles += 1;
            } else {
                ++i;
            }
        }

        // Zero-stall immediate admission into newly recycled slots.
        admit();
        return finished;
    }

    bool empty() const { return active_.empty() && waiting_.empty(); }
    size_t active_count() const { return active_.size(); }
    size_t waiting_count() const { return waiting_.size(); }
    int32_t live_kv_tokens() const { return live_kv_tokens_; }
    int32_t kv_budget() const { return kv_budget_; }
    uint64_t current_step() const { return current_step_; }
    const BitsetSlotAllocator & allocator() const { return allocator_; }
    const std::vector<Request> & active_requests() const { return active_; }
    const Stats & stats() const { return stats_; }

private:
    BitsetSlotAllocator allocator_;
    int32_t kv_budget_ = 4096;
    double aging_weight_ = 4.0;
    int32_t live_kv_tokens_ = 0;
    uint64_t current_step_ = 0;
    std::vector<Request> waiting_;
    std::vector<Request> active_;
    Stats stats_{};
};

// ============================================================================
// 4. Lazy Watermark KvExtentCompactor
// ============================================================================
// Tracks live (seq_id, pos_min, pos_max, phys_start, length) KV extents.
// Avoids eager shifting on every removal; only emits minimal-displacement
// llama_memory_seq_add delta operations when external fragmentation F >= tau
// (default 0.25) or when bump allocation would overflow pool_capacity.
class KvExtentCompactor {
public:
    struct Extent {
        int32_t seq_id = -1;
        int32_t pos_min = 0;
        int32_t pos_max = -1;
        int32_t phys_start = 0;
        int32_t length = 0;
    };

    struct ShiftOp {
        int32_t seq_id = -1;
        int32_t p0 = 0;
        int32_t p1 = 0;
        int32_t delta = 0;
        int32_t old_phys_start = 0;
        int32_t new_phys_start = 0;
    };

    struct Stats {
        uint64_t compactions = 0;
        uint64_t shift_ops = 0;
        uint64_t skipped_compactions = 0;
        uint64_t total_tokens_moved = 0;
    };

    explicit KvExtentCompactor(int32_t pool_capacity, double fragmentation_threshold = 0.25)
        : pool_capacity_(std::max(1, pool_capacity)),
          tau_(std::clamp(fragmentation_threshold, 0.0, 1.0)) {}

    // External fragmentation ratio over the high-water-mark span:
    // F = (high_water_mark - live_tokens) / high_water_mark.
    double fragmentation() const {
        if (high_water_mark_ <= 0) {
            return 0.0;
        }
        return static_cast<double>(high_water_mark_ - live_tokens_) /
               static_cast<double>(high_water_mark_);
    }

    bool needs_compaction(int32_t pending_alloc = 0) const {
        if (live_tokens_ == 0) {
            return false;
        }
        if (pending_alloc > 0 && high_water_mark_ + pending_alloc > pool_capacity_) {
            return (live_tokens_ + pending_alloc) <= pool_capacity_;
        }
        return fragmentation() >= tau_;
    }

    // Allocate a contiguous extent of `length` tokens for `seq_id`.
    // If bump allocation overflows pool_capacity_ but total live_tokens + length
    // fits, automatically compacts first (recording shift ops in out_shifts if given).
    // Returns assigned phys_start, or -1 if insufficient total capacity.
    int32_t allocate_extent(int32_t seq_id,
                            int32_t pos_min,
                            int32_t length,
                            std::vector<ShiftOp> * out_shifts = nullptr) {
        if (length <= 0 || live_tokens_ + length > pool_capacity_) {
            return -1;
        }
        if (high_water_mark_ + length > pool_capacity_) {
            auto ops = compact(/*force=*/true);
            if (out_shifts) {
                out_shifts->insert(out_shifts->end(), ops.begin(), ops.end());
            }
        }
        if (high_water_mark_ + length > pool_capacity_) {
            return -1;
        }
        const int32_t phys = high_water_mark_;
        Extent ext;
        ext.seq_id = seq_id;
        ext.pos_min = pos_min;
        ext.pos_max = pos_min + length - 1;
        ext.phys_start = phys;
        ext.length = length;
        extents_.push_back(ext);
        high_water_mark_ += length;
        live_tokens_ += length;
        return phys;
    }

    // Remove an extent by seq_id without eagerly shifting remaining extents.
    bool remove_extent(int32_t seq_id) {
        auto it = std::find_if(extents_.begin(), extents_.end(),
                               [seq_id](const Extent & e) { return e.seq_id == seq_id; });
        if (it == extents_.end()) {
            return false;
        }
        live_tokens_ -= it->length;
        extents_.erase(it);
        recompute_high_water_mark();
        return true;
    }

    // Trim an extent's logical range (e.g. partial prefix eviction).
    bool trim_extent(int32_t seq_id, int32_t new_pos_min, int32_t new_pos_max) {
        auto it = std::find_if(extents_.begin(), extents_.end(),
                               [seq_id](const Extent & e) { return e.seq_id == seq_id; });
        if (it == extents_.end()) {
            return false;
        }
        if (new_pos_max < new_pos_min) {
            return remove_extent(seq_id);
        }
        const int32_t old_len = it->length;
        const int32_t lead_drop = std::max(0, new_pos_min - it->pos_min);
        const int32_t new_len = new_pos_max - new_pos_min + 1;
        it->pos_min = new_pos_min;
        it->pos_max = new_pos_max;
        it->phys_start += lead_drop;
        it->length = new_len;
        live_tokens_ += (new_len - old_len);
        recompute_high_water_mark();
        return true;
    }

    // Compact live extents contiguously starting at physical offset 0.
    // Skips work if !force && fragmentation() < tau_.
    // Emits minimal-displacement ShiftOps (delta == 0 extents are not moved).
    std::vector<ShiftOp> compact(bool force = false) {
        std::vector<ShiftOp> ops;
        if (!force && fragmentation() < tau_) {
            stats_.skipped_compactions += 1;
            return ops;
        }
        std::sort(extents_.begin(), extents_.end(),
                  [](const Extent & a, const Extent & b) { return a.phys_start < b.phys_start; });

        int32_t cursor = 0;
        for (auto & ext : extents_) {
            const int32_t delta = cursor - ext.phys_start;
            if (delta != 0) {
                ops.push_back(ShiftOp{
                    ext.seq_id,
                    ext.pos_min,
                    ext.pos_max + 1,
                    delta,
                    ext.phys_start,
                    cursor
                });
                ext.phys_start = cursor;
                stats_.total_tokens_moved += static_cast<uint64_t>(ext.length);
            }
            cursor += ext.length;
        }
        high_water_mark_ = cursor;
        if (!ops.empty()) {
            stats_.compactions += 1;
            stats_.shift_ops += ops.size();
        }
        return ops;
    }

    // Compact and immediately invoke callback (e.g. llama_memory_seq_add) for each ShiftOp.
    size_t compact_and_apply(const std::function<void(const ShiftOp &)> & apply_fn, bool force = false) {
        const auto ops = compact(force);
        if (apply_fn) {
            for (const auto & op : ops) {
                apply_fn(op);
            }
        }
        return ops.size();
    }

    // Verify that all live extents are strictly contiguous starting at 0 with zero gaps/overlaps.
    bool is_contiguous() const {
        if (extents_.empty()) {
            return high_water_mark_ == 0 && live_tokens_ == 0;
        }
        auto sorted = extents_;
        std::sort(sorted.begin(), sorted.end(),
                  [](const Extent & a, const Extent & b) { return a.phys_start < b.phys_start; });
        int32_t cursor = 0;
        for (const auto & e : sorted) {
            if (e.phys_start != cursor) {
                return false;
            }
            cursor += e.length;
        }
        return cursor == live_tokens_ && cursor == high_water_mark_;
    }

    int32_t pool_capacity() const { return pool_capacity_; }
    int32_t live_tokens() const { return live_tokens_; }
    int32_t high_water_mark() const { return high_water_mark_; }
    double threshold() const { return tau_; }
    const std::vector<Extent> & extents() const { return extents_; }
    const Stats & stats() const { return stats_; }

private:
    void recompute_high_water_mark() {
        int32_t hwm = 0;
        for (const auto & e : extents_) {
            hwm = std::max(hwm, e.phys_start + e.length);
        }
        high_water_mark_ = hwm;
    }

    int32_t pool_capacity_ = 0;
    double tau_ = 0.25;
    int32_t live_tokens_ = 0;
    int32_t high_water_mark_ = 0;
    std::vector<Extent> extents_;
    Stats stats_{};
};

}  // namespace photon::kv
