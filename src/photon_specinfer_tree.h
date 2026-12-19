#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace photon {
namespace tree_attn {

// =============================================================================
// SpecInfer 64-Bit Ancestor-Bitmask Tree Attention + In-Place Accepted-Path
// KV Compaction (Miao et al., ASPLOS 2024)
//
// Represents any speculative token tree of size N <= 64 using a compact array
// of 64-bit ancestor bitmasks:
//   ancestor_mask[i] = (1ULL << i) | ancestor_mask[parent[i]]
// Allows O(1) causal visibility checks (bit test), O(N) topological greedy
// verification, and zero-waste in-place KV cache compaction of only the
// accepted path [root -> ... -> leaf] into contiguous slots [base_pos .. base_pos + L - 1]!
// =============================================================================

struct SpecTree {
    int32_t num_nodes = 0;
    std::vector<int32_t> tokens;
    std::vector<int32_t> parents;       // -1 for root (node 0)
    std::vector<int32_t> depths;        // 0 for root
    std::vector<uint64_t> ancestor_mask; // bit j set iff j is ancestor of i (or j == i)

    void reset(int32_t root_token) {
        num_nodes = 1;
        tokens = {root_token};
        parents = {-1};
        depths = {0};
        ancestor_mask = {1ULL};
    }

    int32_t add_child(int32_t parent_idx, int32_t token_id) {
        if (num_nodes >= 64 || parent_idx < 0 || parent_idx >= num_nodes) return -1;
        int32_t idx = num_nodes++;
        tokens.push_back(token_id);
        parents.push_back(parent_idx);
        depths.push_back(depths[parent_idx] + 1);
        ancestor_mask.push_back(ancestor_mask[parent_idx] | (1ULL << idx));
        return idx;
    }

    inline bool attends(int32_t query_node, int32_t key_node) const {
        return ((ancestor_mask[query_node] >> key_node) & 1ULL) != 0ULL;
    }

    // O(N) exact topological greedy verification:
    // Given target_argmax[i] (target next-token prediction at node i),
    // walks from root (0) down the unique child matching target_argmax[cur]
    // until no child matches, returning accepted node indices (including root)
    // and the final bonus/corrected token.
    struct VerifyOutcome {
        std::vector<int32_t> accepted_node_indices; // e.g., [0, c1, c2]
        std::vector<int32_t> accepted_tokens;       // tokens emitted AFTER root
    };

    VerifyOutcome verify_greedy(const std::vector<int32_t>& target_argmax) const {
        VerifyOutcome out;
        if (num_nodes == 0) return out;
        int32_t cur = 0;
        out.accepted_node_indices.push_back(0);
        while (true) {
            int32_t pred = target_argmax[cur];
            out.accepted_tokens.push_back(pred);
            int32_t next_node = -1;
            for (int32_t i = cur + 1; i < num_nodes; ++i) {
                if (parents[i] == cur && tokens[i] == pred) {
                    next_node = i;
                    break;
                }
            }
            if (next_node < 0) break;
            cur = next_node;
            out.accepted_node_indices.push_back(cur);
        }
        return out;
    }
};

// In-place KV cache compaction: moves accepted tree-node KV vectors from their
// scattered tree slots [base_pos + node_idx] into contiguous [base_pos + k].
// Because accepted_node_indices is strictly increasing (topological order),
// forward copying never overwrites an unread accepted slot!
inline void compact_accepted_tree_kv(
    float* kv_cache, // [max_seq, dim]
    int32_t base_pos,
    int32_t dim,
    const std::vector<int32_t>& accepted_node_indices) {
    for (size_t k = 0; k < accepted_node_indices.size(); ++k) {
        int32_t src_pos = base_pos + accepted_node_indices[k];
        int32_t dst_pos = base_pos + static_cast<int32_t>(k);
        if (src_pos != dst_pos) {
            std::copy_n(kv_cache + static_cast<size_t>(src_pos) * dim,
                        dim,
                        kv_cache + static_cast<size_t>(dst_pos) * dim);
        }
    }
}

} // namespace tree_attn
} // namespace photon
