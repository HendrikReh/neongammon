// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
//
// Search helpers shared by direct_cubeful*.cpp.
#pragma once

#include "bgbot/direct_cubeful.h"
#include "bgbot/match_equity.h"
#include "bgbot/moves.h"
#include "bgbot/multipy.h"
#include "bgbot/pubeval.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

namespace bgbot {

namespace dcfn_detail {

// Values within this of the best play count as tied.
constexpr float PICK_TIE_EPS = 1e-6f;

// Best move first. The board breaks ties, so the order never depends on move
// generation.
struct BetterMove {
    template <typename Move>
    bool operator()(const Move& a, const Move& b) const {
        if (a.equity != b.equity) return a.equity > b.equity;
        return a.board < b.board;
    }
};

inline void rank_moves(std::vector<DirectMoveEval>& moves) {
    std::sort(moves.begin(), moves.end(), BetterMove{});
    const float best_eq = moves[0].equity;
    for (auto& m : moves) m.equity_diff = m.equity - best_eq;
}

inline uint64_t hash_board26_fast(const Board& b) {
    uint64_t w[13];
    std::memcpy(w, b.data(), sizeof(w));
    uint64_t h = 0x9E3779B97F4A7C15ULL;
    for (int i = 0; i < 13; ++i) {
        h ^= w[i] * 0xBF58476D1CE4E5B9ULL;
        h = (h << 27) | (h >> 37);
        h *= 0x94D049BB133111EBULL;
    }
    return h ? h : 1ULL;
}

// A nonblocking exclusive claim protects the ordinary payload during reads
// as well as writes. Contention is a cache miss. Writers publish an even
// sequence number and readers put it back after copying the payload.
inline uint64_t claim_read(std::atomic<uint64_t>& seq) {
    uint64_t n = seq.load(std::memory_order_relaxed);
    if (!n || (n & 1) || !seq.compare_exchange_strong(
            n, n + 1, std::memory_order_acquire, std::memory_order_relaxed)) return 0;
    return n;
}

inline std::pair<double, int>* filter_scores(size_t n) {
    static thread_local std::vector<std::pair<double, int>> scores;
    if (scores.size() < n) scores.resize(n);
    return scores.data();
}

// Buffers for scoring a batch of plays. Every thread has one set, which all
// functions that score a batch take turns using through PlayBatchLease.
struct PlayBatch {
    std::vector<Board> plays;
    std::vector<int> live;  // The entries that need the network.
    std::vector<float> h0;  // One row of MAX_S floats per live entry.
    std::vector<dcfn_v6::BoardSummaryV6> sums;

    // Make room for n rows. Existing rows are kept, but may move.
    void reserve_h0(size_t n) {
        if (h0.size() < n * dcfn_v6::MAX_S) h0.resize(grown(n) * dcfn_v6::MAX_S);
    }
    void reserve_rows(size_t n) {
        reserve_h0(n);
        if (sums.size() < n) sums.resize(grown(n));
    }
    float* h0_row(size_t i) { return h0.data() + i * dcfn_v6::MAX_S; }

private:
    static size_t grown(size_t n) { return std::max<size_t>(64, n + n / 2); }
};

// Borrows this thread's PlayBatch. A function that holds a lease must not call
// another that takes one, nor hand work to the thread pool: the calling thread
// runs pool tasks too. Debug builds assert this.
class PlayBatchLease {
public:
    PlayBatchLease() {
        assert(!slot_.leased);
        slot_.leased = true;
    }
    ~PlayBatchLease() { slot_.leased = false; }
    PlayBatchLease(const PlayBatchLease&) = delete;
    PlayBatchLease& operator=(const PlayBatchLease&) = delete;

    PlayBatch* operator->() const { return &slot_.batch; }

private:
    struct Slot {
        PlayBatch batch;
        bool leased = false;
    };
    static Slot& thread_slot() {
        static thread_local Slot slot;
        return slot;
    }
    Slot& slot_ = thread_slot();
};

// Every search and rollout scores the plays of a contact roll with the network.
// A roll with more than PUBEVAL_MAX_PLAYS plays first keeps the PUBEVAL_KEEP
// best by PubEval. PubEval is far weaker than the network, so a tighter limit
// loses the best reply: keeping 4 cost 3-ply about 0.13 PR.
inline constexpr int PUBEVAL_MAX_PLAYS = 16;
inline constexpr int PUBEVAL_KEEP = 15;

// Copy the `keep` best plays by PubEval score to `out`, best first.
inline void pubeval_shortlist(const Board* cands, int n, int keep, bool race, Board* out) {
    auto* scores = filter_scores(static_cast<size_t>(n));
    for (int c = 0; c < n; ++c) scores[c] = {-PubEval::score_candidate(cands[c], race), c};
    std::partial_sort(scores, scores + keep, scores + n);
    for (int k = 0; k < keep; ++k) out[k] = cands[scores[k].second];
}

// Finds repeated boards among one position's plays. The caller owns the boards
// and refers to them by id. Boards added past 3/4 full are not remembered, so a
// repeat of one gets a new id: more work, same result.
template <typename Id, size_t Size>
class BoardIndex {
public:
    struct Probe { uint64_t hash; size_t slot; Id id; };

    // `id` is -1 for a new board. Pass such a probe to add().
    template <typename BoardOf>
    Probe find(const Board& b, BoardOf&& board_of) const {
        const uint64_t hash = hash_board26_fast(b);
        size_t slot = static_cast<size_t>(hash) & (Size - 1u);
        while (hashes_[slot] != 0ULL) {
            if (hashes_[slot] == hash && board_of(ids_[slot]) == b) return {hash, slot, ids_[slot]};
            slot = (slot + 1u) & (Size - 1u);
        }
        return {hash, slot, static_cast<Id>(-1)};
    }

    void add(const Probe& probe, Id id) {
        if (static_cast<size_t>(id) >= Size / 4 * 3) return;
        hashes_[probe.slot] = probe.hash;
        ids_[probe.slot] = id;
    }

private:
    static_assert((Size & (Size - 1u)) == 0);
    uint64_t hashes_[Size]{};
    Id ids_[Size];
};

// Share the stratified dice stream and checker depth policy with
// the single-branch recorder. Recording consumes no extra RNG draws.
struct OpeningDice {
    int ordered_to_r21[36];
    uint8_t perm1[36][36];
    explicit OpeningDice(uint32_t seed) {
        static constexpr int LPT_UNIQ_21[21] = {
            0, 2, 5, 9, 14, 20,
            1, 3, 4, 6, 7, 8, 10, 11, 12, 13, 15, 16, 17, 18, 19
        };
        int k36 = 0;
        for (int i = 0; i < 21; ++i) ordered_to_r21[k36++] = LPT_UNIQ_21[i];
        for (int i = 6; i < 21; ++i) ordered_to_r21[k36++] = LPT_UNIQ_21[i];
        std::mt19937 p_rng(seed ^ 0xA5A55A5Au);
        for (int i = 0; i < 36; ++i) {
            for (int j = 0; j < 36; ++j) perm1[i][j] = static_cast<uint8_t>(j);
            for (int j = 35; j > 0; --j) {
                const int sw = static_cast<int>(p_rng() % static_cast<uint32_t>(j + 1));
                std::swap(perm1[i][j], perm1[i][sw]);
            }
        }
    }
    int first(int i) const { return ordered_to_r21[i]; }
    int second(int i, int trial) const { return first(perm1[i][(trial / 36) % 36]); }
};

inline constexpr int DICE_PAIR_TO_R21[7][7] = {
    {-1, -1, -1, -1, -1, -1, -1},
    {-1,  0,  1,  3,  6, 10, 15},
    {-1,  1,  2,  4,  7, 11, 16},
    {-1,  3,  4,  5,  8, 12, 17},
    {-1,  6,  7,  8,  9, 13, 18},
    {-1, 10, 11, 12, 13, 14, 19},
    {-1, 15, 16, 17, 18, 19, 20},
};

inline bool same_cube_slot_ci(const CubeInfo& a, const CubeInfo& b) {
    return a.cube_value == b.cube_value &&
           a.owner == b.owner &&
           a.match.away1 == b.match.away1 &&
           a.match.away2 == b.match.away2 &&
           a.match.is_crawford == b.match.is_crawford &&
           a.gammonless == b.gammonless && a.jacoby == b.jacoby &&
           a.beaver == b.beaver &&
           a.max_cube_value == b.max_cube_value;
}

inline float branch_eq_to_tree_val(float eq, const CubeInfo& ci) {
    if (ci.is_money()) return eq;
    return eq2mwc(eq, ci.match.away1, ci.match.away2, ci.cube_value, ci.match.is_crawford);
}

inline float tree_val_to_branch_eq(float v, const CubeInfo& ci) {
    if (ci.is_money()) return v;
    return mwc2eq(v, ci.match.away1, ci.match.away2, ci.cube_value, ci.match.is_crawford);
}

inline float award_to_tree_val(int signed_award, const CubeInfo& ci) {
    if (ci.is_money()) {
        if (ci.singles_only() || (ci.jacoby_active() && !cube_is_dead(ci)))
            return signed_award > 0 ? 1.0f : -1.0f;
        return static_cast<float>(signed_award);
    }
    return get_met_after(ci.match.away1, ci.match.away2,
                         ci.cube_value * std::abs(signed_award),
                         signed_award > 0, ci.match.is_crawford);
}

inline int rollout_move_ply(const Board& b, int ply) {
    if (ply <= 2 || b[25] || b[0]) return ply;
    for (int i = 7; i <= 24; ++i) if (b[i] > 0) return ply;
    for (int i = 1; i <= 18; ++i) if (b[i] < 0) return ply;
    return 2;
}

} // namespace dcfn_detail

struct DirectCubefulEngine::MoveBaseV6 {
    Board board{};
    bool race = false;
    int front = 0;
    int regime20 = -1;
    int spec = 0;
    int stem_id = 0;
    int bar_off[4]{};
    alignas(64) float glob[dcfn_v6::MAX_GLOB_DIM];
    alignas(64) float preact[dcfn_v6::MAX_S2];
};

struct DirectCubefulEngine::RollFan {
    // What one trial needs: the plays of its roll and the mean over all rolls,
    // as equity for money and match-winning chance in a match.
    struct Pick {
        double mean;
        float eq, gap;
        Board best, second;
    };

    // By 1-ply equity. A roll with one play repeats it, a dance keeps the board.
    Board best[21], second[21];
    float eq[21];   // Equity of the best play.
    float gap[21];  // Its lead over the second, or 1e9 without a choice.

    double mean(const CubeInfo& ci) const {
        double sum = 0.0;
        for (int r = 0; r < 21; ++r) {
            const double value = dcfn_detail::branch_eq_to_tree_val(eq[r], ci);
            sum += static_cast<double>(dcfn_detail::ROLLS_21[r].weight) / 36.0 * value;
        }
        return sum;
    }
    Pick pick(int r, double mean_value) const { return {mean_value, eq[r], gap[r], best[r], second[r]}; }
};

// The rolls a 2-ply cube decision looked at, for the checker play that follows.
// A slot is -1 if that cube state was not evaluated.
struct DirectCubefulEngine::Cube2PVrReuse {
    int nd_slot[2]{-1, -1};
    int tk_slot[2]{-1, -1};
    RollFan fan[4];
};

struct DirectCubefulEngine::RecordedFan {
    using Candidate = RolloutStrategy::RecordedCandidate;
    int actual;
    int legal = 0;
    std::array<float, 5> best[21]{};
    std::vector<Candidate> candidates;
};

} // namespace bgbot
