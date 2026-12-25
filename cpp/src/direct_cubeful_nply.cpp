// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
//
// The 3-ply and deeper search, and the position cache its threads share.
#include "direct_cubeful_internal.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace bgbot {

namespace {

// At most six simultaneous root contexts in the fused search, followed
// by two expansions (ND, take, capped beaver) at 4P. Reserve a sentinel.
constexpr int MAX_BRANCHES = 6 * 3 * 3;

constexpr int SLOT_COUNT = MAX_BRANCHES + 1;

} // namespace

struct DirectCubefulEngine::V45ChildSubtree {
    Board opp_b{};
    CubeInfo sub_aci[SLOT_COUNT]{};
    int sub_cci = 0;
    uint64_t key = 0;
    float res[SLOT_COUNT]{};
    bool done = false;
};

struct DirectCubefulEngine::V45NodeState {
    struct V45SlotUidPair { int16_t sl; int32_t uid; };

    MoveBaseV6 base;
    CubeInfo aci_in[SLOT_COUNT]{};
    int cci = 0;
    CubeInfo exp_aci[SLOT_COUNT]{};
    int exp_cci = 0;
    CubeInfo slot_ci[SLOT_COUNT]{};
    int canon_sl[SLOT_COUNT]{};
    int prim_sl = 0;
    int plies = 2;
    bool is_root_fixed = false;
    bool is_money = true;
    bool specialist_root = false;
    bool allow_bif_node = false;
    bool want_outcomes = false;
    bool want_cl = false;
    bool tt_hit = false;
    bool can_memo = false;
    uint64_t tt_key = 0;
    uint64_t cur_gen = 0;
    float cached_vals[SLOT_COUNT]{};

    int act_sls[SLOT_COUNT]{};
    int n_act_sl = 0;

    int roll_off[22]{};
    bool roll_no_moves[21]{};
    bool any_no_moves = false;
    int32_t roll_pick_uid[21][SLOT_COUNT]{};
    int32_t roll_slot_task[21][SLOT_COUNT]{};
    int8_t roll_slot_subidx[21][SLOT_COUNT]{};
    int32_t no_moves_task = -1;

    std::vector<Board> uniq_post;
    std::vector<ridge_detail::OutcomeLimits> uniq_limits;
    std::vector<dcfn_detail::ExactAward> uniq_exact;
    std::vector<uint8_t> uniq_need_1ply;
    std::vector<int32_t> live_uids;
    std::vector<int32_t> roll_uids;

    std::vector<float> slot_uid_eq;
    std::vector<uint8_t> slot_uid_done;
    std::vector<dcfn_v6::BoardSummaryV6> v6_summaries;

    std::vector<V45SlotUidPair> batch2_pairs;
};

void DirectCubefulEngine::ensure_search_cache() const {
    std::call_once(tt_once_, [this] {
        shared_tt_ = std::vector<dcfn_detail::SharedCacheSlot>(SHARED_TT_SIZE);
    });
}

uint64_t DirectCubefulEngine::search_cache_key(
    const Board& b, const CubeInfo* aci, int cci, int plies, bool is_root_fixed,
    bool specialist_root) const {
    uint64_t h = engine_id_ ^ (static_cast<uint64_t>(plies) * 0x9E3779B97F4A7C15ULL) ^ (is_root_fixed ? 0xF00DULL : 0xCAFEULL);
    h ^= (static_cast<uint64_t>(bif_policy_) << 24);
    if (specialist_root) h ^= 0xC2766AD834F26817ULL;
    for (int i = 0; i < 26; ++i) {
        h ^= static_cast<uint64_t>(b[i] + 32);
        h *= 0x100000001B3ULL;
    }
    for (int s = 0; s < cci; ++s) {
        const auto& c = aci[s];
        uint64_t ck = (c.cube_value <= 0) ? 0xDEADULL : dcfn_detail::context_key(0, c);
        h ^= ck + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
    }
    return h ? h : 1ULL;
}

bool DirectCubefulEngine::probe_shared_tt(
    uint64_t key, uint64_t gen, const Board& b, int plies, int cci, float* out_vals) const {
    if (cci > 16) return false;
    ensure_search_cache();
    auto& slot = shared_tt_[static_cast<size_t>(key) & SHARED_TT_MASK];
    const auto claim = dcfn_detail::claim_read(slot.seq);
    if (!claim) return false;
    const bool hit = slot.gen == gen && slot.key == key && slot.plies == plies &&
                     slot.cci == cci && slot.board == b;
    if (hit) std::memcpy(out_vals, slot.vals, static_cast<size_t>(cci) * sizeof(float));
    slot.seq.store(claim, std::memory_order_release);
    return hit;
}

void DirectCubefulEngine::store_shared_tt(
    uint64_t key, uint64_t gen, const Board& b, int plies, int cci, const float* vals) const {
    if (cci > 16) return;
    ensure_search_cache();
    auto& slot = shared_tt_[static_cast<size_t>(key) & SHARED_TT_MASK];
    uint64_t cur = slot.seq.load(std::memory_order_relaxed);
    if (cur & 1ULL) return; // another thread currently writing this slot; skip without blocking
    if (!slot.seq.compare_exchange_strong(cur, cur + 1ULL, std::memory_order_acq_rel, std::memory_order_relaxed)) {
        return;
    }
    slot.key = key;
    slot.gen = gen;
    slot.board = b;
    slot.plies = static_cast<int16_t>(plies);
    slot.cci = static_cast<int16_t>(cci);
    for (int i = 0; i < cci; ++i) slot.vals[i] = vals[i];
    slot.seq.store(cur + 2ULL, std::memory_order_release);
}

void DirectCubefulEngine::init_v45_node(
    V45NodeState& st, const Board& board, const CubeInfo* aci_in, int cci, int plies, bool is_root_fixed,
    bool want_outcomes, bool want_cl, bool specialist_root) const {
    if (cci < 1 || cci > MAX_BRANCHES || (!is_root_fixed && cci > MAX_BRANCHES / 2))
        throw std::length_error("DCFN search exceeds cube branch capacity");
    st.base.board = board;
    st.cci = cci;
    for (int i = 0; i < cci; ++i) st.aci_in[i] = aci_in[i];
    st.plies = plies;
    st.specialist_root = specialist_root;
    st.is_root_fixed = is_root_fixed;
    st.is_money = aci_in[0].is_money();
    st.want_outcomes = want_outcomes;
    st.want_cl = want_cl;
    st.tt_hit = false;
    st.cur_gen = cache_gen_.load(std::memory_order_relaxed);
    st.can_memo = (cci <= 16);
    st.tt_key = 0;
    if (st.can_memo) {
        st.tt_key = search_cache_key(board, aci_in, cci, plies, is_root_fixed, specialist_root);
        if (!want_outcomes && probe_shared_tt(st.tt_key, st.cur_gen, board, plies, cci, st.cached_vals)) {
            st.tt_hit = true;
            return;
        }
    }

    if (is_root_fixed) {
        st.exp_cci = cci;
        for (int i = 0; i < cci; ++i) {
            if (aci_in[i].cube_value > 0) {
                st.exp_aci[i] = flip_cube_perspective(aci_in[i]);
            } else {
                st.exp_aci[i].cube_value = -1;
            }
        }
    } else {
        st.exp_cci = 2 * cci;
        for (int i = 0; i < cci; ++i) {
            if (aci_in[i].cube_value > 0) {
                st.exp_aci[2 * i] = flip_cube_perspective(aci_in[i]);
            } else {
                st.exp_aci[2 * i].cube_value = -1;
            }
            const auto br = dcfn_detail::cube_branches(aci_in[i]);
            if (aci_in[i].cube_value > 0 && br.can_double()) {
                st.exp_aci[2 * i + 1] = flip_cube_perspective(br.ci[1]);
                if (br.capped_beaver()) {
                    if (st.exp_cci >= MAX_BRANCHES)
                        throw std::length_error("DCFN capped beaver exceeds cube branch capacity");
                    st.exp_aci[st.exp_cci++] = flip_cube_perspective(br.ci[2]);
                }
            } else {
                st.exp_aci[2 * i + 1].cube_value = -1;
            }
        }
    }

    auto find_exp_slot = [&](const CubeInfo& o_ci) -> int {
        for (int s = 0; s < st.exp_cci; ++s) {
            if (st.exp_aci[s].cube_value == o_ci.cube_value &&
                st.exp_aci[s].owner == o_ci.owner &&
                st.exp_aci[s].jacoby_active() == o_ci.jacoby_active())
            {
                return s;
            }
        }
        return MAX_BRANCHES;
    };

    for (int s = 0; s < st.exp_cci; ++s) {
        st.slot_ci[s] = st.exp_aci[s];
        st.canon_sl[s] = (st.exp_aci[s].cube_value > 0) ? find_exp_slot(st.exp_aci[s]) : -1;
    }
    CubeInfo prim_mover_ci = aci_in[0];
    for (int i = 0; i < cci; ++i) {
        if (aci_in[i].cube_value > 0) { prim_mover_ci = aci_in[i]; break; }
    }
    const CubeInfo prim_o_ci = flip_cube_perspective(prim_mover_ci);
    st.prim_sl = find_exp_slot(prim_o_ci);

    init_move_base_v6(board, st.base);
    if (st.prim_sl == MAX_BRANCHES) st.slot_ci[MAX_BRANCHES] = prim_o_ci;

    // Preserve the specialist cube branch policy independently of the
    // current board's checker filter. A search can enter or leave a backgame.
    const bool specialist = specialist_root || (st.base.regime20 >= 13);
    st.allow_bif_node = (
        bif_policy_ == 2 ||
        bif_policy_ == 3 ||
        // At the last unlimited reply, each branch can choose its
        // own move without expanding another layer of the tree.
        (bif_policy_ == 1 && (is_root_fixed || (!specialist && st.is_money && plies == 2)))
    ) && (st.exp_cci > 1);

    bool need_full_sl[SLOT_COUNT]{};
    need_full_sl[st.prim_sl] = true;
    if (st.allow_bif_node) {
        for (int s = 0; s < st.exp_cci; ++s) {
            if (st.canon_sl[s] >= 0) need_full_sl[st.canon_sl[s]] = true;
        }
    }
    if (want_outcomes) {
        if (st.canon_sl[0] >= 0) need_full_sl[st.canon_sl[0]] = true;
        if (cci >= 2 && st.canon_sl[1] >= 0) need_full_sl[st.canon_sl[1]] = true;
    }
    st.n_act_sl = 0;
    for (int sl = 0; sl < SLOT_COUNT; ++sl) {
        if (need_full_sl[sl]) st.act_sls[st.n_act_sl++] = sl;
    }

    const bool use_pubeval = !is_root_fixed && !st.base.race && st.base.regime20 < 13;

    dcfn_detail::BoardIndex<int32_t, 1024> index;
    st.uniq_post.clear();
    st.uniq_exact.clear();
    st.uniq_need_1ply.clear();
    st.live_uids.clear();
    st.roll_uids.clear();
    st.any_no_moves = false;

    const dcfn_detail::PlayBatchLease batch;
    auto& cands = batch->plays;

    const bool leaf_level = (plies - 1 <= 1);
    for (int r = 0; r < 21; ++r) {
        st.roll_off[r] = static_cast<int>(st.roll_uids.size());
        st.roll_no_moves[r] = false;
        const auto& roll = dcfn_detail::ROLLS_21[r];
        cands.clear();
        possible_boards_unsorted(board, roll.d1, roll.d2, cands);
        const int n_cand = static_cast<int>(cands.size());
        if (n_cand == 0) {
            st.roll_no_moves[r] = true;
            st.any_no_moves = true;
            continue;
        }
        const Board* eval_set = cands.data();
        int n_eval = n_cand;
        Board shortlist[dcfn_detail::PUBEVAL_KEEP];
        if (use_pubeval && n_cand > dcfn_detail::PUBEVAL_MAX_PLAYS) {
            dcfn_detail::pubeval_shortlist(eval_set, specialist ? std::min(n_cand, 64) : n_cand,
                                           dcfn_detail::PUBEVAL_KEEP, st.base.race, shortlist);
            eval_set = shortlist;
            n_eval = dcfn_detail::PUBEVAL_KEEP;
        }

        const bool roll_needs_1p = leaf_level || want_outcomes || (n_eval > 1);
        for (int c = 0; c < n_eval; ++c) {
            const Board& post_b = eval_set[c];
            const auto probe = index.find(post_b, [&](int32_t id) -> const Board& {
                return st.uniq_post[static_cast<size_t>(id)];
            });
            int32_t uid = probe.id;
            if (uid < 0) {
                uid = static_cast<int32_t>(st.uniq_post.size());
                index.add(probe, uid);
                st.uniq_post.push_back(post_b);
                st.uniq_exact.push_back(dcfn_detail::exact_award(flip(post_b)));
                st.uniq_need_1ply.push_back(0);
            }
            if (roll_needs_1p && st.uniq_exact[static_cast<size_t>(uid)].award == 0 && !st.uniq_need_1ply[static_cast<size_t>(uid)]) {
                st.uniq_need_1ply[static_cast<size_t>(uid)] = 1;
                st.live_uids.push_back(uid);
            }
            st.roll_uids.push_back(uid);
        }
    }
    st.roll_off[21] = static_cast<int>(st.roll_uids.size());

    const int n_uniq = static_cast<int>(st.uniq_post.size());
    st.uniq_limits.resize(static_cast<size_t>(n_uniq));
    const size_t grid_sz = static_cast<size_t>(std::max(st.exp_cci, st.prim_sl + 1)) * static_cast<size_t>(n_uniq);
    if (st.slot_uid_eq.size() < grid_sz) st.slot_uid_eq.resize(grid_sz);
    st.slot_uid_done.assign(grid_sz, 0);

    // Populate exact terminal / guaranteed-bearoff values upfront
    for (int uid = 0; uid < n_uniq; ++uid) {
        const auto& exact = st.uniq_exact[static_cast<size_t>(uid)];
        if (exact.award == 0) continue;
        for (int a = 0; a < st.n_act_sl; ++a) {
            const int sl = st.act_sls[a];
            const size_t gidx = static_cast<size_t>(sl) * static_cast<size_t>(n_uniq) + static_cast<size_t>(uid);
            st.slot_uid_eq[gidx] = -dcfn_detail::exact_award_equity(exact, st.slot_ci[sl]);
            st.slot_uid_done[gidx] = 1;
        }
    }

    if (n_uniq > 0) {
        if (static_cast<int>(st.v6_summaries.size()) < n_uniq) {
            st.v6_summaries.resize(static_cast<size_t>(n_uniq));
        }
    }
}

void DirectCubefulEngine::eval_v45_live_chunk(V45NodeState& st, int u0, int u1) const {
    const int cnt = u1 - u0;
    if (cnt <= 0 || st.n_act_sl <= 0) return;

    const int n_uniq = static_cast<int>(st.uniq_post.size());
    const dcfn_detail::PlayBatchLease batch;
    batch->reserve_h0(static_cast<size_t>(cnt));  // The summaries belong to the node.
    for (int k = 0; k < cnt; ++k) {
        const int uid = st.live_uids[static_cast<size_t>(u0 + k)];
        const Board& post_b = st.uniq_post[static_cast<size_t>(uid)];
        auto& sum = st.v6_summaries[static_cast<size_t>(uid)];
        encode_move_v6(st.base, post_b, flip(post_b), sum, batch->h0_row(static_cast<size_t>(k)));
        st.uniq_limits[static_cast<size_t>(uid)] = sum.limits;
    }

    run_v6_grouped_trunks(batch->h0.data(), cnt, st.live_uids.data() + u0, st.v6_summaries.data(), st.want_cl);

    // Consume a context before looking up another. An interior node
    // may have more active cube states than the entire TLS cache.
    for (int a = 0; a < st.n_act_sl; ++a) {
        const int sl = st.act_sls[a];
        auto& ctx = get_compiled_ctx_v6(st.slot_ci[sl], can_double(st.slot_ci[sl]));
        for (int k = 0; k < cnt; ++k) {
            const int uid = st.live_uids[static_cast<size_t>(u0 + k)];
            const auto& sum = st.v6_summaries[static_cast<size_t>(uid)];
            const size_t gidx = static_cast<size_t>(sl) * static_cast<size_t>(n_uniq) + static_cast<size_t>(uid);
            st.slot_uid_eq[gidx] = -roller_equity_v6(sum, ctx, st.slot_ci[sl]);
            st.slot_uid_done[gidx] = 1;
        }
    }
}

float DirectCubefulEngine::v6_slot_value_1ply(V45NodeState& st, int sl, int32_t uid) const {
    const int n_uniq = static_cast<int>(st.uniq_post.size());
    const size_t gidx = static_cast<size_t>(sl) * static_cast<size_t>(n_uniq) + static_cast<size_t>(uid);
    if (st.slot_uid_done[gidx] == 1) return st.slot_uid_eq[gidx];
    const CubeInfo& o_ci = st.slot_ci[sl];
    float v = 0.0f;
    const auto& exact = st.uniq_exact[static_cast<size_t>(uid)];
    if (exact.award != 0) {
        v = -dcfn_detail::exact_award_equity(exact, o_ci);
    } else {
        v = -roller_equity_v6(st.v6_summaries[static_cast<size_t>(uid)],
                              get_compiled_ctx_v6(o_ci, can_double(o_ci)), o_ci);
    }
    st.slot_uid_eq[gidx] = v;
    st.slot_uid_done[gidx] = 1;
    return v;
}

void DirectCubefulEngine::pick_and_outcomes_v45_node(
    V45NodeState& st, CubefulOutcomes* out_outcomes, std::array<float, 5>* out_cl,
    DirectRollDetails* details) const {
    const int n_uniq = static_cast<int>(st.uniq_post.size());
    const bool leaf_level = (st.plies - 1 <= 1);
    st.batch2_pairs.clear();

    if (n_uniq > 0) {
        for (int r = 0; r < 21; ++r) {
            if (st.roll_no_moves[r]) continue;
            const int c0 = st.roll_off[r];
            const int c1 = st.roll_off[r + 1];
            const int n_eval = c1 - c0;

            int prim_best_c = 0;
            float prim_best_v = -1e30f;
            const size_t base_p = static_cast<size_t>(st.prim_sl) * static_cast<size_t>(n_uniq);
            if (n_eval > 1) {
                for (int c = 0; c < n_eval; ++c) {
                    const int32_t uid = st.roll_uids[static_cast<size_t>(c0 + c)];
                    const float v = st.slot_uid_eq[base_p + static_cast<size_t>(uid)];
                    if (v > prim_best_v) { prim_best_v = v; prim_best_c = c; }
                }
            }
            const int32_t prim_uid = st.roll_uids[static_cast<size_t>(c0 + prim_best_c)];

            // Candidates the primary cube state cannot tell apart. When the next
            // mover has a cash in the primary state, every play is worth exactly
            // the cash there, so the shared pick is the first candidate generated
            // and can be a blunder in the other states (e.g. the DT branch, where
            // the cube is turned and the play matters). Among such ties each other
            // state picks by its own 1-ply value: equally good for the primary
            // state, and right for that state.
            int n_tied = 0;
            if (n_eval > 1 && !st.allow_bif_node) {
                for (int c = 0; c < n_eval; ++c) {
                    const int32_t uid = st.roll_uids[static_cast<size_t>(c0 + c)];
                    if (st.slot_uid_eq[base_p + static_cast<size_t>(uid)] >= prim_best_v - dcfn_detail::PICK_TIE_EPS) ++n_tied;
                }
            }

            const bool allow_bif = (n_eval > 1) && st.allow_bif_node;
            for (int s = 0; s < st.exp_cci; ++s) {
                const int sl = st.canon_sl[s];
                if (sl < 0) { st.roll_pick_uid[r][s] = -1; continue; }
                int32_t chosen_uid = prim_uid;
                if (allow_bif && sl != st.prim_sl) {
                    const size_t base_s = static_cast<size_t>(sl) * static_cast<size_t>(n_uniq);
                    int sec_best_c = 0;
                    float best_v = -1e30f;
                    float val_at_prim = -1e30f;
                    for (int c = 0; c < n_eval; ++c) {
                        const int32_t uid = st.roll_uids[static_cast<size_t>(c0 + c)];
                        const float v = st.slot_uid_eq[base_s + static_cast<size_t>(uid)];
                        if (c == prim_best_c) val_at_prim = v;
                        if (v > best_v) { best_v = v; sec_best_c = c; }
                    }
                    if (bif_policy_ == 3 && sec_best_c != prim_best_c && (best_v - val_at_prim) < bif_margin_) {
                        sec_best_c = prim_best_c;
                    }
                    chosen_uid = st.roll_uids[static_cast<size_t>(c0 + sec_best_c)];
                } else if (n_tied > 1 && sl != st.prim_sl) {
                    float best_v = -1e30f;
                    for (int c = 0; c < n_eval; ++c) {
                        const int32_t uid = st.roll_uids[static_cast<size_t>(c0 + c)];
                        if (st.slot_uid_eq[base_p + static_cast<size_t>(uid)] < prim_best_v - dcfn_detail::PICK_TIE_EPS) continue;
                        const float v = v6_slot_value_1ply(st, sl, uid);
                        if (v > best_v) { best_v = v; chosen_uid = uid; }
                    }
                }
                st.roll_pick_uid[r][s] = chosen_uid;

                if (leaf_level) {
                    const size_t gidx = static_cast<size_t>(sl) * static_cast<size_t>(n_uniq) + static_cast<size_t>(chosen_uid);
                    if (st.slot_uid_done[gidx] == 0) {
                        const auto& exact = st.uniq_exact[static_cast<size_t>(chosen_uid)];
                        if (exact.award != 0) {
                            st.slot_uid_eq[gidx] = -dcfn_detail::exact_award_equity(exact, st.slot_ci[sl]);
                            st.slot_uid_done[gidx] = 1;
                        } else {
                            st.slot_uid_done[gidx] = 2;
                            st.batch2_pairs.push_back({static_cast<int16_t>(sl), chosen_uid});
                        }
                    }
                }
            }
        }

        for (const auto& [sl, uid] : st.batch2_pairs) {
            const auto& o_ci = st.slot_ci[sl];
            const size_t gidx = static_cast<size_t>(sl) * static_cast<size_t>(n_uniq) + static_cast<size_t>(uid);
            st.slot_uid_eq[gidx] = -roller_equity_v6(st.v6_summaries[static_cast<size_t>(uid)],
                                                     get_compiled_ctx_v6(o_ci, can_double(o_ci)), o_ci);
            st.slot_uid_done[gidx] = 1;
        }
    }

    // Single-walk 78-way CubefulOutcomes & 5-way cubeless readout directly from cached root 1-ply feat (0 extra NN trunk calls!)
    if (st.want_outcomes && out_outcomes) {
        const int n_out_br = std::min(3, st.cci);
        struct UidMemo {
            std::vector<CubefulOutcomes> out;
            std::vector<std::array<float, 5>> cl;
            std::vector<uint8_t> done;
        };
        static thread_local UidMemo uid_memo;
        auto& [uid_memo_out, uid_memo_cl, uid_memo_done] = uid_memo;
        // Test the one that grows last, in case an earlier call ran out of memory.
        if (static_cast<int>(uid_memo_cl.size()) < n_uniq) {
            uid_memo_out.resize(static_cast<size_t>(std::max(64, n_uniq)));
            uid_memo_cl.resize(static_cast<size_t>(std::max(64, n_uniq)));
        }

        for (int s = 0; s < n_out_br; ++s) {
            CubefulOutcomes acc{};
            acc.start_cube = std::max(1, st.aci_in[s].cube_value);
            acc.start_owner = dcfn_detail::owner_to_code(st.aci_in[s].owner);
            std::array<float, 5> acc_cl{};
            const bool do_cl = (s == 0 || details) && st.want_cl && (out_cl != nullptr);

            const int sl = st.canon_sl[s];
            uid_memo_done.assign(static_cast<size_t>(n_uniq), 0);

            bool have_nomove = false;
            CubefulOutcomes nomove_out{};
            std::array<float, 5> nomove_cl{};

            for (int r = 0; r < 21; ++r) {
                const float w_norm = static_cast<float>(dcfn_detail::ROLLS_21[r].weight) * (1.0f / 36.0f);
                if (st.roll_no_moves[r]) {
                    if (!have_nomove) {
                        const auto opp_cd = evaluate_cube_1ply(flip(st.base.board), st.exp_aci[s], true);
                        nomove_out = dcfn_detail::flip_outcomes(opp_cd.outcomes_optimal);
                        if (do_cl && opp_cd.has_cubeless) {
                            nomove_cl = dcfn_detail::flip_cubeless_probs(opp_cd.probs);
                        }
                        have_nomove = true;
                    }
                    for (int k = 0; k < dcfn_detail::OUT_CLASSES; ++k) acc.p[k] += w_norm * nomove_out.p[k];
                    if (do_cl) for (int k = 0; k < 5; ++k) acc_cl[k] += w_norm * nomove_cl[k];
                    if (details) {
                        details->board[s][r] = st.base.board;
                        details->probs[s][r] = nomove_cl;
                    }
                    continue;
                }
                const int32_t uid = st.roll_pick_uid[r][s];
                if (!uid_memo_done[static_cast<size_t>(uid)]) {
                    const auto& exact = st.uniq_exact[static_cast<size_t>(uid)];
                    const CubeInfo& o_ci = st.slot_ci[sl];
                    std::array<float, 5> opp_cl{};
                    CubefulOutcomes opp_o{};
                    if (exact.award != 0) {
                        opp_o = dcfn_detail::exact_award_decision(exact, o_ci).outcomes_optimal;
                        if (do_cl) opp_cl = dcfn_detail::terminal_cubeless_probs(exact.award);
                    } else {
                        const auto& sum = st.v6_summaries[static_cast<size_t>(uid)];
                        eval_summary_v6(sum, get_compiled_ctx_v6(o_ci, can_double(o_ci)), o_ci, &opp_o);
                        if (do_cl) opp_cl = v6_.readout_cubeless5_from_summary(sum);
                    }
                    uid_memo_out[static_cast<size_t>(uid)] = dcfn_detail::flip_outcomes(opp_o);
                    if (do_cl) uid_memo_cl[static_cast<size_t>(uid)] = dcfn_detail::flip_cubeless_probs(opp_cl);
                    uid_memo_done[static_cast<size_t>(uid)] = 1;
                }
                const auto& mv_o = uid_memo_out[static_cast<size_t>(uid)];
                for (int k = 0; k < dcfn_detail::OUT_CLASSES; ++k) acc.p[k] += w_norm * mv_o.p[k];
                if (do_cl) {
                    const auto& mv_c = uid_memo_cl[static_cast<size_t>(uid)];
                    if (details) details->probs[s][r] = mv_c;
                    for (int k = 0; k < 5; ++k) acc_cl[k] += w_norm * mv_c[k];
                }
            if (details) details->board[s][r] = st.uniq_post[static_cast<size_t>(uid)];
            }
            out_outcomes[s] = acc;
            if (s == 0 && do_cl) {
                dcfn_detail::clamp_cubeless_probs(acc_cl);
                *out_cl = acc_cl;
            }
        }
    }
}

void DirectCubefulEngine::collect_v45_child_subtrees(
    V45NodeState& st, std::vector<V45ChildSubtree>& tasks) const {
    auto add_or_find_task = [&](const Board& opp_b, const CubeInfo* sub_aci, int sub_n) -> int32_t {
        const uint64_t tkey = search_cache_key(opp_b, sub_aci, sub_n, st.plies - 1, false, st.specialist_root);
        for (size_t ti = 0; ti < tasks.size(); ++ti) {
            if (tasks[ti].key == tkey && tasks[ti].sub_cci == sub_n && tasks[ti].opp_b == opp_b) {
                bool match = true;
                for (int k = 0; k < sub_n; ++k) {
                    if (!dcfn_detail::same_cube_slot_ci(tasks[ti].sub_aci[k], sub_aci[k])) { match = false; break; }
                }
                if (match) return static_cast<int32_t>(ti);
            }
        }
        auto& nt = tasks.emplace_back();
        nt.opp_b = opp_b;
        nt.sub_cci = sub_n;
        nt.key = tkey;
        for (int k = 0; k < sub_n; ++k) nt.sub_aci[k] = sub_aci[k];
        if (sub_n <= 16 && probe_shared_tt(tkey, st.cur_gen, opp_b, st.plies - 1, sub_n, nt.res)) {
            nt.done = true;
        }
        return static_cast<int32_t>(tasks.size() - 1);
    };

    st.no_moves_task = -1;
    if (st.any_no_moves) {
        st.no_moves_task = add_or_find_task(flip(st.base.board), st.exp_aci, st.exp_cci);
    }

    for (int r = 0; r < 21; ++r) {
        if (st.roll_no_moves[r]) continue;
        bool done_s[SLOT_COUNT]{};
        for (int s = 0; s < st.exp_cci; ++s) {
            if (done_s[s] || st.exp_aci[s].cube_value <= 0) {
                if (st.exp_aci[s].cube_value <= 0) st.roll_slot_task[r][s] = -1;
                continue;
            }
            const int32_t pk = st.roll_pick_uid[r][s];
            if (pk < 0 || st.uniq_exact[static_cast<size_t>(pk)].over) {
                st.roll_slot_task[r][s] = -1;
                done_s[s] = true;
                continue;
            }
            CubeInfo sub_aci[SLOT_COUNT];
            int sub_slots[SLOT_COUNT];
            int sub_n = 0;
            for (int t = s; t < st.exp_cci; ++t) {
                if (!done_s[t] && st.exp_aci[t].cube_value > 0 && st.roll_pick_uid[r][t] == pk) {
                    sub_aci[sub_n] = st.exp_aci[t];
                    sub_slots[sub_n] = t;
                    ++sub_n;
                    done_s[t] = true;
                }
            }
            const int32_t tid = add_or_find_task(flip(st.uniq_post[static_cast<size_t>(pk)]), sub_aci, sub_n);
            for (int k = 0; k < sub_n; ++k) {
                st.roll_slot_task[r][sub_slots[k]] = tid;
                st.roll_slot_subidx[r][sub_slots[k]] = static_cast<int8_t>(k);
            }
        }
    }
}

bool DirectCubefulEngine::use_cube_horizon_v6(int spec) const {
    return v6_.has_deep_cube_v63 && spec >= 25 && spec <= 32;
}

bool DirectCubefulEngine::prepare_cube_horizon_v6(const Board& post, dcfn_v6::BoardSummaryV6& sum) const {
    if (sum.spec_id >= v6_.n_specs) return true;  // Already converted for another slot.
    if (!use_cube_horizon_v6(sum.spec_id)) return false;
    if (sum.spec_id >= 29)
        v6_.encode_single_board_summary(flip(post), post, sum, /*use_deep_cube=*/true);
    return true;
}

void DirectCubefulEngine::finish_v45_node(
    V45NodeState& st, const V45ChildSubtree* tasks, float* out_vals, DirectRollDetails* details) const {
    if (st.tt_hit) {
        std::memcpy(out_vals, st.cached_vals, static_cast<size_t>(st.cci) * sizeof(float));
        return;
    }

    const int n_uniq = static_cast<int>(st.uniq_post.size());
    const bool leaf_level = (st.plies - 1 <= 1);
    float sum_cf[SLOT_COUNT]{};

    float nomove_leaf_cf[SLOT_COUNT]{};
    bool have_nomove_leaf = false;

    for (int r = 0; r < 21; ++r) {
        const float w = static_cast<float>(dcfn_detail::ROLLS_21[r].weight);
        if (st.roll_no_moves[r]) {
            if (leaf_level) {
                if (!have_nomove_leaf) {
                    eval_leaf_slots(st.base.board, flip(st.base.board), st.exp_aci, st.exp_cci, nomove_leaf_cf);
                    have_nomove_leaf = true;
                }
                for (int s = 0; s < st.exp_cci; ++s) {
                    if (st.exp_aci[s].cube_value <= 0) continue;
                    sum_cf[s] += w * (st.is_money ? -nomove_leaf_cf[s] : (1.0f - nomove_leaf_cf[s]));
                    if (details) details->value[s][r] = (st.is_money ? -nomove_leaf_cf[s] : (1.0f - nomove_leaf_cf[s]));
                }
            } else {
                const auto& tk = tasks[st.no_moves_task];
                for (int s = 0; s < st.exp_cci; ++s) {
                    if (st.exp_aci[s].cube_value <= 0) continue;
                    sum_cf[s] += w * (st.is_money ? -tk.res[s] : (1.0f - tk.res[s]));
                    if (details) details->value[s][r] = (st.is_money ? -tk.res[s] : (1.0f - tk.res[s]));
                }
            }
            continue;
        }

        for (int s = 0; s < st.exp_cci; ++s) {
            const int sl = st.canon_sl[s];
            if (sl < 0) continue;
            const int32_t uid = st.roll_pick_uid[r][s];
            float roll_val = 0.0f;
            const auto& exact = st.uniq_exact[static_cast<size_t>(uid)];
            if (exact.over) {
                roll_val = dcfn_detail::award_to_tree_val(exact.award, st.exp_aci[s]);
            } else if (leaf_level) {
                const size_t gidx = static_cast<size_t>(sl) * static_cast<size_t>(n_uniq) + static_cast<size_t>(uid);
                constexpr uint8_t calibrated = 3;
                if (!exact.award && st.slot_uid_done[gidx] != calibrated) {
                    auto& sum = st.v6_summaries[uid];
                    // Picks are final for all rolls and cube slots. Reuse one
                    // cube summary per selected board and one value per slot.
                    if (prepare_cube_horizon_v6(st.uniq_post[uid], sum)) {
                        st.slot_uid_eq[gidx] = -eval_cube_from_summary_v6(
                            sum, st.slot_ci[sl], false).optimal_equity;
                        st.slot_uid_done[gidx] = calibrated;
                    }
                }
                roll_val = dcfn_detail::branch_eq_to_tree_val(-st.slot_uid_eq[gidx], st.exp_aci[s]);
            } else {
                const int32_t tid = st.roll_slot_task[r][s];
                const int sub_k = st.roll_slot_subidx[r][s];
                roll_val = tasks[tid].res[sub_k];
            }
            sum_cf[s] += w * (st.is_money ? -roll_val : (1.0f - roll_val));
            if (details) details->value[s][r] = (st.is_money ? -roll_val : (1.0f - roll_val));
        }
    }

    CubeInfo uninv_aci[SLOT_COUNT];
    for (int s = 0; s < st.exp_cci; ++s) {
        sum_cf[s] *= (1.0f / 36.0f);
        if (st.exp_aci[s].cube_value > 0) uninv_aci[s] = flip_cube_perspective(st.exp_aci[s]);
        else uninv_aci[s].cube_value = -1;
    }

    if (st.is_root_fixed) {
        for (int i = 0; i < st.cci; ++i) out_vals[i] = sum_cf[i];
    } else {
        int next_bev = 2 * st.cci;
        for (int i = 0; i < st.cci; ++i) {
            const int nd_i = 2 * i;
            const int dt_i = 2 * i + 1;
            float nd = sum_cf[nd_i];
            const CubeInfo& c_here = uninv_aci[nd_i];
            const bool has_bev = (uninv_aci[dt_i].cube_value > 0 && c_here.is_money() && c_here.max_cube_value > 0 && can_beaver(c_here));
            const int bev_i = has_bev ? next_bev++ : -1;
            if (uninv_aci[dt_i].cube_value <= 0) {
                out_vals[i] = nd;
                continue;
            }
            float dt = sum_cf[dt_i];
            float dp = 1.0f;
            if (c_here.is_money()) {
                const float scale = (c_here.max_cube_value == 0 && can_beaver(c_here) && dt < 0.0f) ? 4.0f : 2.0f;
                dt *= scale;
                if (bev_i >= 0 && 4.0f * sum_cf[bev_i] < dt) dt = 4.0f * sum_cf[bev_i];
                dp = 1.0f;
            } else {
                dp = dp_mwc(c_here.match.away1, c_here.match.away2, c_here.cube_value, c_here.match.is_crawford);
            }
            // As in choose_double: waiting is never worth more than a free offer.
            if (loss_ends_match(c_here)) nd = std::min(nd, dt);
            if (dt >= nd && dp >= nd) {
                out_vals[i] = (dt > dp) ? dp : dt;
            } else {
                out_vals[i] = nd;
            }
        }
    }

    if (st.can_memo) {
        store_shared_tt(st.tt_key, st.cur_gen, st.base.board, st.plies, st.cci, out_vals);
    }
}

void DirectCubefulEngine::evaluate_cube_nply_multi_roots(
    const Board* root_boards, int n_roots, const CubeInfo& roller_ci, int n_plies, bool with_outcomes,
    int n_threads, DirectCubeDecision* out_cds, DirectRollDetails* details, bool specialist_root) const {
    if (n_roots <= 0) return;
    if (n_plies == 2) {
        eval_cube_2ply_multi_roots_v6(root_boards, n_roots, roller_ci, with_outcomes, n_threads, out_cds, details);
        return;
    }

    const auto branches = dcfn_detail::cube_branches(roller_ci);

    const bool want_cl = with_outcomes && has_cubeless_head();
    const int eff_threads = (n_threads <= 0)
        ? std::max(1, static_cast<int>(std::thread::hardware_concurrency()))
        : n_threads;

    struct UidChunkTask { int root_idx; int u0; int u1; };
    struct RootSearch {
        std::vector<V45NodeState> roots;
        std::vector<UidChunkTask> chunk_tasks;
        std::vector<V45ChildSubtree> child_tasks;
        std::vector<int> pending_ids;
    };
    static thread_local RootSearch thread_search;
    // Pool tasks must capture the calling thread's buffers by reference. The
    // thread_local name would mean the worker's own copy.
    RootSearch& search = thread_search;
    auto& chunk_tasks = search.chunk_tasks;
    auto& child_tasks = search.child_tasks;
    auto& pending_ids = search.pending_ids;
    if (static_cast<int>(search.roots.size()) < n_roots) {
        search.roots.resize(static_cast<size_t>(std::max(8, n_roots)));
    }
    V45NodeState* roots = search.roots.data();
    if (eff_threads > 1 && n_roots > 1) {
        multipy_cooperative_for(n_roots, std::min(eff_threads, n_roots), [&](int m) {
            init_v45_node(roots[static_cast<size_t>(m)], root_boards[m], branches.ci, branches.n, n_plies,
                          /*is_root_fixed=*/true, with_outcomes, want_cl, specialist_root);
        });
    } else {
        for (int m = 0; m < n_roots; ++m) {
            init_v45_node(roots[static_cast<size_t>(m)], root_boards[m], branches.ci, branches.n, n_plies,
                          /*is_root_fixed=*/true, with_outcomes, want_cl, specialist_root);
        }
    }

    const int uid_chunk = (n_plies <= 2) ? 16 : 24;

    chunk_tasks.clear();
    chunk_tasks.reserve(static_cast<size_t>(n_roots * 16));
    for (int m = 0; m < n_roots; ++m) {
        if (roots[static_cast<size_t>(m)].tt_hit) continue;
        const int n_live = static_cast<int>(roots[static_cast<size_t>(m)].live_uids.size());
        for (int u0 = 0; u0 < n_live; u0 += uid_chunk) {
            chunk_tasks.push_back({m, u0, std::min(n_live, u0 + uid_chunk)});
        }
    }

    const int n_chunks = static_cast<int>(chunk_tasks.size());
    if (n_chunks > 0) {
        const int chunk_workers = (n_plies <= 2)
            ? std::min({eff_threads, n_chunks, 8})
            : std::min(eff_threads, n_chunks);
        if (chunk_workers > 1 && n_chunks > 1) {
            multipy_cooperative_for(n_chunks, chunk_workers, [&](int c) {
                const auto& ct = chunk_tasks[static_cast<size_t>(c)];
                eval_v45_live_chunk(roots[static_cast<size_t>(ct.root_idx)], ct.u0, ct.u1);
            });
        } else {
            for (const auto& ct : chunk_tasks) {
                eval_v45_live_chunk(roots[static_cast<size_t>(ct.root_idx)], ct.u0, ct.u1);
            }
        }
    }

    std::vector<std::array<CubefulOutcomes, 3>> root_outs(with_outcomes ? n_roots : 0);
    std::vector<std::array<float, 5>> root_cls(want_cl ? n_roots : 0);
    for (int m = 0; m < n_roots; ++m) {
        if (roots[static_cast<size_t>(m)].tt_hit) continue;
        pick_and_outcomes_v45_node(
            roots[static_cast<size_t>(m)],
            with_outcomes ? root_outs[static_cast<size_t>(m)].data() : nullptr,
            want_cl ? &root_cls[static_cast<size_t>(m)] : nullptr, details);
    }

    child_tasks.clear();
    if (n_plies >= 3) {
        child_tasks.reserve(static_cast<size_t>(n_roots * 21));
        for (int m = 0; m < n_roots; ++m) {
            if (roots[static_cast<size_t>(m)].tt_hit) continue;
            collect_v45_child_subtrees(roots[static_cast<size_t>(m)], child_tasks);
        }
        pending_ids.clear();
        pending_ids.reserve(child_tasks.size());
        for (int ti = 0; ti < static_cast<int>(child_tasks.size()); ++ti) {
            if (!child_tasks[static_cast<size_t>(ti)].done) pending_ids.push_back(ti);
        }
        const int n_pend = static_cast<int>(pending_ids.size());
        if (n_pend > 0) {
            if (eff_threads > 1 && n_pend > 1) {
                multipy_cooperative_for(n_pend, std::min(eff_threads, n_pend), [&](int idx) {
                    auto& tk = child_tasks[static_cast<size_t>(pending_ids[static_cast<size_t>(idx)])];
                    eval_nply_recursive(tk.opp_b, tk.sub_aci, tk.sub_cci, n_plies - 1, false, tk.res, 1, specialist_root);
                    tk.done = true;
                });
            } else {
                for (int idx = 0; idx < n_pend; ++idx) {
                    auto& tk = child_tasks[static_cast<size_t>(pending_ids[static_cast<size_t>(idx)])];
                    eval_nply_recursive(tk.opp_b, tk.sub_aci, tk.sub_cci, n_plies - 1, false, tk.res, 1, specialist_root);
                    tk.done = true;
                }
            }
        }
    }

    for (int m = 0; m < n_roots; ++m) {
        float vals[3]{};
        finish_v45_node(roots[static_cast<size_t>(m)], child_tasks.data(), vals, details);

        for (int b = 0; b < branches.n; ++b) vals[b] = dcfn_detail::tree_val_to_branch_eq(vals[b], branches.ci[b]);
        auto cd = dcfn_detail::decide_cube(
            branches, vals, with_outcomes ? root_outs[static_cast<size_t>(m)].data() : nullptr);
        if (want_cl) dcfn_detail::set_cubeless(cd, root_cls[static_cast<size_t>(m)], roller_ci);
        out_cds[m] = cd;
    }
}

void DirectCubefulEngine::eval_nply_recursive(
    const Board& board, const CubeInfo* aci_in, int cci, int plies, bool is_root_fixed, float* out_vals,
    int depth_idx, bool specialist_root) const {
        // Only three active levels for 4P. Allocate scratch when a
        // worker actually visits that depth. Recursive calls must never
        // invalidate the parent's node or its pending task references.
        struct Scratch {
            V45NodeState state;
            std::vector<V45ChildSubtree> children;
        };
        static thread_local std::array<std::unique_ptr<Scratch>, 4> levels;
        std::unique_ptr<Scratch> overflow;
        auto& scratch = depth_idx < 4 ? levels[depth_idx] : overflow;
        if (!scratch) scratch = std::make_unique<Scratch>();
        auto& st = scratch->state;
        auto& ch = scratch->children;

        init_v45_node(st, board, aci_in, cci, plies, is_root_fixed, /*want_outcomes=*/false, /*want_cl=*/false, specialist_root);
        if (st.tt_hit) {
            std::memcpy(out_vals, st.cached_vals, static_cast<size_t>(cci) * sizeof(float));
            return;
        }
        const int n_live = static_cast<int>(st.live_uids.size());
        eval_v45_live_chunk(st, 0, n_live);
        pick_and_outcomes_v45_node(st, nullptr, nullptr);

        ch.clear();
        if (plies - 1 >= 2) {
            collect_v45_child_subtrees(st, ch);
            for (auto& tk : ch) {
                if (!tk.done) {
                    eval_nply_recursive(tk.opp_b, tk.sub_aci, tk.sub_cci, plies - 1, false, tk.res, depth_idx + 1, specialist_root);
                    tk.done = true;
                }
            }
        }
        finish_v45_node(st, ch.data(), out_vals);
}

void DirectCubefulEngine::eval_leaf_slots(
    const Board& post_b, const Board& opp_b, const CubeInfo* exp_aci, int exp_cci, float* out_cf) const {
    const auto exact = dcfn_detail::exact_award(opp_b);
    if (exact.award != 0) {
        for (int k = 0; k < exp_cci; ++k) {
            if (exp_aci[k].cube_value <= 0) { out_cf[k] = 0.f; continue; }
            out_cf[k] = exact.over
                ? dcfn_detail::award_to_tree_val(exact.award, exp_aci[k])
                : dcfn_detail::branch_eq_to_tree_val(dcfn_detail::exact_award_equity(exact, exp_aci[k]), exp_aci[k]);
        }
        return;
    }
    dcfn_v6::BoardSummaryV6 sum{};
    v6_.encode_single_board_summary(opp_b, post_b, sum);
    const bool cube_horizon = prepare_cube_horizon_v6(post_b, sum);
    for (int k = 0; k < exp_cci; ++k) {
        if (exp_aci[k].cube_value <= 0) { out_cf[k] = 0.f; continue; }
        if (cube_horizon) {
            const auto cd = eval_cube_from_summary_v6(sum, exp_aci[k], false);
            out_cf[k] = dcfn_detail::branch_eq_to_tree_val(cd.optimal_equity, exp_aci[k]);
            continue;
        }
        auto& cctx = get_compiled_ctx_v6(exp_aci[k], can_double(exp_aci[k]));
        out_cf[k] = dcfn_detail::branch_eq_to_tree_val(roller_equity_v6(sum, cctx, exp_aci[k]), exp_aci[k]);
    }
}

} // namespace bgbot
