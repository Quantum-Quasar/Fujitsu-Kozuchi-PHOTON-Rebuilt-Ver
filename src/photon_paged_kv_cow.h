#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace photon {
namespace paged_kv {

// =============================================================================
// vLLM PagedAttention Block-Table Virtual Memory & Copy-on-Write (CoW) KV
// Manager (Kwon et al., SOSP 2023)
//
// Eliminates internal/external KV cache fragmentation via fixed-size physical
// blocks (`block_size` tokens/block), per-sequence logical->physical block
// tables, O(1) free-list allocation, zero-copy beam/prefix forking (refcount++),
// and lazy Copy-on-Write (CoW) when a shared block is mutated!
// =============================================================================

class PagedKvManager {
public:
    PagedKvManager(int32_t num_physical_blocks, int32_t block_size, int32_t token_dim)
        : num_blocks_(num_physical_blocks),
          block_size_(block_size),
          token_dim_(token_dim),
          ref_counts_(num_physical_blocks, 0),
          storage_(static_cast<size_t>(num_physical_blocks) * block_size * token_dim, 0.0f) {
        free_blocks_.reserve(num_physical_blocks);
        for (int32_t b = num_physical_blocks - 1; b >= 0; --b) {
            free_blocks_.push_back(b);
        }
    }

    int32_t create_sequence() {
        int32_t seq_id = next_seq_id_++;
        seq_tables_[seq_id] = {};
        seq_lens_[seq_id] = 0;
        return seq_id;
    }

    // Zero-copy fork: shares all physical blocks of `src_seq` by incrementing refcounts!
    int32_t fork_sequence(int32_t src_seq) {
        int32_t dst_seq = next_seq_id_++;
        const auto& src_table = seq_tables_.at(src_seq);
        seq_tables_[dst_seq] = src_table;
        seq_lens_[dst_seq] = seq_lens_.at(src_seq);
        for (int32_t phys : src_table) {
            ref_counts_[phys]++;
        }
        return dst_seq;
    }

    // Append one token's KV vector [token_dim] to `seq_id`, triggering lazy CoW if needed!
    void append_token(int32_t seq_id, const float* kv_vec) {
        auto& table = seq_tables_.at(seq_id);
        int32_t pos = seq_lens_.at(seq_id);
        int32_t logical_blk = pos / block_size_;
        int32_t slot_in_blk = pos % block_size_;

        if (logical_blk >= static_cast<int32_t>(table.size())) {
            int32_t new_phys = alloc_block();
            table.push_back(new_phys);
        } else {
            // Lazy Copy-on-Write if appending into a shared partially-filled block!
            int32_t cur_phys = table[logical_blk];
            if (ref_counts_[cur_phys] > 1) {
                int32_t new_phys = alloc_block();
                std::memcpy(block_ptr(new_phys), block_ptr(cur_phys),
                            static_cast<size_t>(block_size_) * token_dim_ * sizeof(float));
                ref_counts_[cur_phys]--;
                table[logical_blk] = new_phys;
                ++cow_copies_;
            }
        }

        int32_t phys = table[logical_blk];
        float* dst = block_ptr(phys) + static_cast<size_t>(slot_in_blk) * token_dim_;
        std::memcpy(dst, kv_vec, static_cast<size_t>(token_dim_) * sizeof(float));
        seq_lens_[seq_id] = pos + 1;
    }

    const float* get_token_kv(int32_t seq_id, int32_t pos) const {
        const auto& table = seq_tables_.at(seq_id);
        int32_t phys = table[pos / block_size_];
        return block_ptr(phys) + static_cast<size_t>(pos % block_size_) * token_dim_;
    }

    void free_sequence(int32_t seq_id) {
        auto it = seq_tables_.find(seq_id);
        if (it == seq_tables_.end()) return;
        for (int32_t phys : it->second) {
            if (--ref_counts_[phys] == 0) {
                free_blocks_.push_back(phys);
            }
        }
        seq_tables_.erase(it);
        seq_lens_.erase(seq_id);
    }

    int32_t num_free_blocks() const { return static_cast<int32_t>(free_blocks_.size()); }
    int32_t num_used_blocks() const { return num_blocks_ - num_free_blocks(); }
    uint64_t cow_copies() const { return cow_copies_; }

private:
    int32_t alloc_block() {
        if (free_blocks_.empty()) throw std::runtime_error("PagedKvManager: out of physical blocks");
        int32_t b = free_blocks_.back();
        free_blocks_.pop_back();
        ref_counts_[b] = 1;
        return b;
    }

    float* block_ptr(int32_t phys) {
        return storage_.data() + static_cast<size_t>(phys) * block_size_ * token_dim_;
    }
    const float* block_ptr(int32_t phys) const {
        return storage_.data() + static_cast<size_t>(phys) * block_size_ * token_dim_;
    }

    int32_t num_blocks_;
    int32_t block_size_;
    int32_t token_dim_;
    int32_t next_seq_id_ = 1;
    uint64_t cow_copies_ = 0;
    std::vector<int32_t> free_blocks_;
    std::vector<int32_t> ref_counts_;
    std::vector<float> storage_;
    std::unordered_map<int32_t, std::vector<int32_t>> seq_tables_;
    std::unordered_map<int32_t, int32_t> seq_lens_;
};

} // namespace paged_kv
} // namespace photon
