#pragma once

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace photon {
namespace sam_pld {

// =============================================================================
// O(1)-Amortized Suffix Automaton (SAM) Prompt-Lookup Speculative Drafting
// (Saxena 2023 + Blumer et al. Online Linear-Time Suffix Automaton)
//
// Standard Prompt-Lookup Decoding (PLD) scans the entire O(L) prompt+history
// on every decode step to find matching n-gram suffixes.
// A Suffix Automaton (SAM) indexes the entire token stream online in O(L) time
// and O(L) states, answering the EXACT LONGEST SUFFIX MATCH query in O(1)
// amortized time per generated token!
// =============================================================================

class SuffixAutomatonDrafter {
public:
    struct State {
        int32_t len = 0;        // length of longest string in endpos class
        int32_t link = -1;      // suffix link
        int32_t first_pos = -1; // earliest end position in stream_
        std::unordered_map<int32_t, int32_t> next;
    };

    SuffixAutomatonDrafter() { reset(); }

    void reset() {
        states_.clear();
        states_.push_back(State{0, -1, -1, {}});
        stream_.clear();
        last_ = 0;
    }

    // Online O(1)-amortized append of token `tok` to both stream and automaton.
    void extend(int32_t tok) {
        int32_t pos = static_cast<int32_t>(stream_.size());
        stream_.push_back(tok);

        int32_t cur = static_cast<int32_t>(states_.size());
        states_.push_back(State{states_[last_].len + 1, 0, pos, {}});

        int32_t p = last_;
        while (p != -1 && states_[p].next.find(tok) == states_[p].next.end()) {
            states_[p].next[tok] = cur;
            p = states_[p].link;
        }
        if (p == -1) {
            states_[cur].link = 0;
        } else {
            int32_t q = states_[p].next[tok];
            if (states_[p].len + 1 == states_[q].len) {
                states_[cur].link = q;
            } else {
                int32_t clone = static_cast<int32_t>(states_.size());
                states_.push_back(states_[q]);
                states_[clone].len = states_[p].len + 1;
                while (p != -1) {
                    auto it = states_[p].next.find(tok);
                    if (it == states_[p].next.end() || it->second != q) break;
                    it->second = clone;
                    p = states_[p].link;
                }
                states_[q].link = states_[cur].link = clone;
            }
        }
        last_ = cur;
    }

    void seed(const std::vector<int32_t>& prompt) {
        for (int32_t tok : prompt) extend(tok);
    }

    // Find the longest suffix of `query_tail` occurring in the indexed stream
    // (with at least 1 following token) and return up to `max_draft` continuation
    // tokens in O(|query_tail|) time — independent of prompt length L!
    std::vector<int32_t> draft_from_suffix(
        const std::vector<int32_t>& query_tail, int32_t max_draft, int32_t min_match = 2) const {
        if (query_tail.empty() || max_draft <= 0) return {};

        int32_t cur = 0;
        int32_t match_len = 0;
        int32_t best_len = 0;
        int32_t best_end_pos = -1;

        for (int32_t tok : query_tail) {
            while (cur != -1 && states_[cur].next.find(tok) == states_[cur].next.end()) {
                cur = states_[cur].link;
                if (cur != -1) match_len = states_[cur].len;
            }
            if (cur == -1) {
                cur = 0;
                match_len = 0;
            } else {
                cur = states_[cur].next.at(tok);
                ++match_len;
                int32_t ep = states_[cur].first_pos;
                if (match_len >= min_match && ep >= 0 && ep + 1 < static_cast<int32_t>(stream_.size())) {
                    if (match_len >= best_len) {
                        best_len = match_len;
                        best_end_pos = ep;
                    }
                }
            }
        }

        if (best_end_pos < 0) return {};
        std::vector<int32_t> draft;
        draft.reserve(max_draft);
        for (int32_t k = 1; k <= max_draft && best_end_pos + k < static_cast<int32_t>(stream_.size()); ++k) {
            draft.push_back(stream_[best_end_pos + k]);
        }
        return draft;
    }

    size_t num_states() const { return states_.size(); }

private:
    std::vector<State> states_;
    std::vector<int32_t> stream_;
    int32_t last_ = 0;
};

} // namespace sam_pld
} // namespace photon
