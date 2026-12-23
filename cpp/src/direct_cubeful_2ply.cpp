// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
//
// The 2-ply search. Every root and roll is one task of a shared pool.
#include "direct_cubeful_internal.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace bgbot {

void DirectCubefulEngine::eval_cube_2ply_multi_roots_v6(
    const Board* root_boards, int n_roots, const CubeInfo& roller_ci, bool with_outcomes, int n_threads,
    DirectCubeDecision* out_cds, DirectRollDetails* details) const {
    const auto branches = dcfn_detail::cube_branches(roller_ci);
    const int cci = branches.n;
    CubeInfo opp_br[3];
    for (int b = 0; b < cci; ++b) opp_br[b] = flip_cube_perspective(branches.ci[b]);

    const bool is_money = roller_ci.is_money();
    const bool want_cl = with_outcomes && v6_.has_cubeless6;
    const bool allow_bif = (bif_policy_ >= 1) && (cci > 1);
    const int n_out_br = with_outcomes ? cci : 0;

    static thread_local std::vector<MoveBaseV6> tls_rbase;
    if (static_cast<int>(tls_rbase.size()) < n_roots) {
        tls_rbase.resize(static_cast<size_t>(std::max(8, n_roots)));
    }
    MoveBaseV6* rbase = tls_rbase.data();
    for (int m = 0; m < n_roots; ++m) init_move_base_v6(root_boards[m], rbase[m]);

    // LPT roll order: 6 doubles [0..5] followed by 15 non-doubles [6..20]
    static constexpr int LPT_ROLLS_21[21] = {
        0, 2, 5, 9, 14, 20,
        1, 3, 4, 6, 7, 8, 10, 11, 12, 13, 15, 16, 17, 18, 19
    };
    static constexpr int MOVE_PF_THRESH_2P = 16;
    static constexpr int MOVE_PF_KEEP_2P   = 15;

    struct alignas(64) FastEpMemoSlot2P {
        std::atomic<uint64_t> seq{0};
        uint64_t tag = 0;
        float eq_br[3]{};
        int16_t aw = 0;
        uint8_t is_ov = 0;
        bool cube_horizon = false;
        int8_t pb8[26]{};
    };
    static_assert(sizeof(FastEpMemoSlot2P) == 64, "FastEpMemoSlot2P must fit in one 64B cache line");
    static constexpr size_t SHARED_EP_MEMO_SZ = 2048;
    static FastEpMemoSlot2P shared_ep_memo[SHARED_EP_MEMO_SZ];
    static std::atomic<uint64_t> g_2p_call_gen{1};
    const uint64_t call_id = g_2p_call_gen.fetch_add(1, std::memory_order_relaxed);

    const int eff_threads = (n_threads <= 0)
        ? std::max(1, static_cast<int>(std::thread::hardware_concurrency()))
        : n_threads;

    const int bpr = (eff_threads <= 1) ? 1 : ((n_roots == 1) ? 21 : ((n_roots == 2) ? 11 : 7));
    const int n_bundles = n_roots * bpr;

    struct Bundle2PV6 {
        int root_idx = 0;
        int n_rolls = 0;
        int rolls[21]{};
        float sum_cf[3]{};
        CubefulOutcomes acc_out[3]{};
        std::array<float, 5> acc_cl{};
    };
    static thread_local std::vector<Bundle2PV6> tls_bundles;
    if (static_cast<int>(tls_bundles.size()) < n_bundles) {
        tls_bundles.resize(static_cast<size_t>(std::max(16, n_bundles)));
    }
    Bundle2PV6* bundles_ptr = tls_bundles.data();

    // Global LPT shard layout: bundle index `b * n_roots + m` puts heavy double bundles across ALL roots first!
    for (int b = 0; b < bpr; ++b) {
        for (int m = 0; m < n_roots; ++m) {
            auto& bd = bundles_ptr[b * n_roots + m];
            bd.root_idx = m;
            bd.n_rolls = 0;
            bd.sum_cf[0] = bd.sum_cf[1] = bd.sum_cf[2] = 0.0f;
            if (with_outcomes) {
                bd.acc_out[0] = CubefulOutcomes{};
                bd.acc_out[1] = CubefulOutcomes{};
                bd.acc_out[2] = CubefulOutcomes{};
                bd.acc_cl = {};
            }
            if (bpr == 1) {
                for (int ord = 0; ord < 21; ++ord) bd.rolls[bd.n_rolls++] = LPT_ROLLS_21[ord];
            } else if (bpr == 21) {
                bd.rolls[bd.n_rolls++] = LPT_ROLLS_21[b];
            } else if (bpr == 11) {
                if (b < 6) {
                    bd.rolls[bd.n_rolls++] = LPT_ROLLS_21[b];
                } else {
                    const int nb = b - 6;
                    bd.rolls[bd.n_rolls++] = LPT_ROLLS_21[6 + nb];
                    bd.rolls[bd.n_rolls++] = LPT_ROLLS_21[11 + nb];
                    bd.rolls[bd.n_rolls++] = LPT_ROLLS_21[16 + nb];
                }
            } else { // bpr == 7: 3 double-pairs [0..2] + 4 non-double groups [3..6]
                if (b < 3) {
                    bd.rolls[bd.n_rolls++] = LPT_ROLLS_21[b];
                    bd.rolls[bd.n_rolls++] = LPT_ROLLS_21[5 - b];
                } else {
                    for (int idx = 6 + (b - 3); idx < 21; idx += 4) {
                        bd.rolls[bd.n_rolls++] = LPT_ROLLS_21[idx];
                    }
                }
            }
        }
    }

    const bool use_shared_memo = (n_roots > 1) && (bpr > 1);
    auto run_bundle = [&](int bi) {
        Bundle2PV6& bd = bundles_ptr[bi];
        const int root_m = bd.root_idx;
        const MoveBaseV6& rb = rbase[root_m];
        const uint64_t root_tag = (call_id << 8) | static_cast<uint64_t>(root_m & 255);
        const uint64_t root_salt = static_cast<uint64_t>(root_m) * 0x9E3779B97F4A7C15ULL;

        struct LocUniq {
            Board pb{};
            dcfn_detail::ExactAward exact;
            bool cube_horizon = false;
            int32_t live_k = -1;
            float eq_br[3]{};
        };
        static thread_local std::vector<Board> loc_raw;
        static thread_local std::vector<LocUniq> loc_uniq;
        static thread_local std::vector<int32_t> loc_live_uids;
        static thread_local std::vector<uint64_t> loc_live_hk;
        static thread_local std::vector<float> loc_h0;
        static thread_local std::vector<dcfn_v6::BoardSummaryV6> loc_live_sum;
        static thread_local std::vector<int32_t> roll_uids[21];

        if (loc_raw.capacity() < 64) loc_raw.reserve(64);
        loc_uniq.clear();
        loc_live_uids.clear();
        loc_live_hk.clear();

        dcfn_detail::BoardIndex<int32_t, 512> index;

        // Publish a play's branch equities to the other threads. Skipped
        // when another thread is using the slot.
        auto store_memo = [&](uint64_t hk, const LocUniq& u) {
            auto& mslot = shared_ep_memo[static_cast<size_t>(hk ^ root_salt) & (SHARED_EP_MEMO_SZ - 1u)];
            uint64_t cur = mslot.seq.load(std::memory_order_relaxed);
            if ((cur & 1ULL) != 0ULL ||
                !mslot.seq.compare_exchange_strong(cur, cur + 1ULL, std::memory_order_acq_rel, std::memory_order_relaxed)) return;
            mslot.tag = root_tag;
            for (int b = 0; b < cci; ++b) mslot.eq_br[b] = u.eq_br[b];
            mslot.aw = static_cast<int16_t>(u.exact.award);
            mslot.is_ov = u.exact.over ? 1u : 0u;
            mslot.cube_horizon = u.cube_horizon;
            for (int q = 0; q < 26; ++q) mslot.pb8[q] = static_cast<int8_t>(u.pb[q]);
            mslot.seq.store(cur + 2ULL, std::memory_order_release);
        };

        for (int ri = 0; ri < bd.n_rolls; ++ri) {
            const int r = bd.rolls[ri];
            const auto& rl = dcfn_detail::ROLLS_21[r];
            auto& ru = roll_uids[ri];
            ru.clear();

            loc_raw.clear();
            possible_boards_unsorted(rb.board, rl.d1, rl.d2, loc_raw);
            const int n_raw = static_cast<int>(loc_raw.size());
            if (n_raw == 0) continue;

            Board pf_buf[MOVE_PF_KEEP_2P];
            const Board* eval_ptr = loc_raw.data();
            int nc = n_raw;
            if (!rb.race && rb.regime20 < 13 && n_raw > MOVE_PF_THRESH_2P) {
                nc = MOVE_PF_KEEP_2P;
                dcfn_detail::pubeval_shortlist(eval_ptr, n_raw, nc, /*race=*/false, pf_buf);
                eval_ptr = pf_buf;
            }

            for (int c = 0; c < nc; ++c) {
                const Board& pb = eval_ptr[c];
                const auto probe = index.find(pb, [&](int32_t id) -> const Board& {
                    return loc_uniq[static_cast<size_t>(id)].pb;
                });
                if (probe.id >= 0) {
                    ru.push_back(probe.id);
                    continue;
                }

                const uint64_t hk = probe.hash;
                const int32_t uid = static_cast<int32_t>(loc_uniq.size());
                index.add(probe, uid);
                loc_uniq.emplace_back();
                auto& u = loc_uniq.back();
                u.pb = pb;

                // Probe cross-thread memo table.
                if (use_shared_memo) {
                    auto& mslot = shared_ep_memo[static_cast<size_t>(hk ^ root_salt) & (SHARED_EP_MEMO_SZ - 1u)];
                    const uint64_t s1 = dcfn_detail::claim_read(mslot.seq);
                    if (s1) {
                        const uint64_t t_read = mslot.tag;
                        const float e0 = mslot.eq_br[0], e1 = mslot.eq_br[1], e2 = mslot.eq_br[2];
                        const int16_t aw_read = mslot.aw;
                        const uint8_t ov_read = mslot.is_ov;
                        const bool cube_horizon = mslot.cube_horizon;
                        int8_t pb_read[26];
                        std::memcpy(pb_read, mslot.pb8, 26);
                        mslot.seq.store(s1, std::memory_order_release);
                        if (t_read == root_tag) {
                            bool same_b = true;
                            for (int q = 0; q < 26; ++q) {
                                if (pb_read[q] != static_cast<int8_t>(pb[q])) { same_b = false; break; }
                            }
                            if (same_b) {
                                u.exact = {aw_read, ov_read != 0};
                                u.cube_horizon = !aw_read && cube_horizon;
                                u.eq_br[0] = e0;
                                u.eq_br[1] = e1;
                                u.eq_br[2] = e2;
                                ru.push_back(uid);
                                continue;
                            }
                        }
                    }
                }

                const Board ob = flip(pb);
                u.exact = dcfn_detail::exact_award(ob);
                if (u.exact.award != 0) {
                    for (int b = 0; b < cci; ++b) {
                        u.eq_br[b] = -dcfn_detail::exact_award_equity(u.exact, opp_br[b]);
                    }
                    if (use_shared_memo) store_memo(hk, u);
                } else {
                    const size_t k_live = loc_live_uids.size();
                    if (loc_live_sum.size() <= k_live) {
                        const size_t cap = std::max<size_t>(64u, k_live + 64u);
                        loc_live_sum.resize(cap);
                        loc_h0.resize(cap * dcfn_v6::MAX_S);
                    }
                    encode_move_v6(rb, pb, ob, loc_live_sum[k_live], loc_h0.data() + k_live * dcfn_v6::MAX_S);
                    u.live_k = static_cast<int32_t>(k_live);
                    loc_live_uids.push_back(uid);
                    loc_live_hk.push_back(hk);
                }
                ru.push_back(uid);
            }
        }

        dcfn_v6::CompiledCtxV6* cctx_br[3]{};
        for (int b = 0; b < cci; ++b) {
            cctx_br[b] = &get_compiled_ctx_v6(opp_br[b], can_double(opp_br[b]));
        }

        const int n_live = static_cast<int>(loc_live_uids.size());
        if (n_live > 0) {
            // The cubeless logits are read back from these summaries below
            // (readout_cubeless5_from_summary), so compute them whenever
            // probabilities are wanted; skipping them left the readout on an
            // empty buffer (a uniform 50/33/17 spread at 2-ply).
            run_v6_grouped_trunks(loc_h0.data(), n_live, nullptr, loc_live_sum.data(), /*need_cl6=*/want_cl);
            for (int k = 0; k < n_live; ++k) {
                auto& u = loc_uniq[static_cast<size_t>(loc_live_uids[static_cast<size_t>(k)])];
                const auto& lsum = loc_live_sum[static_cast<size_t>(k)];
                u.cube_horizon = use_cube_horizon_v6(lsum.spec_id);
                for (int b = 0; b < cci; ++b) {
                    u.eq_br[b] = -roller_equity_v6(lsum, *cctx_br[b], opp_br[b]);
                }
                if (use_shared_memo) store_memo(loc_live_hk[static_cast<size_t>(k)], u);
            }
        }

        bool have_nomove = false;
        DirectCubeDecision nomove_cd[3]{};
        for (int ri = 0; ri < bd.n_rolls; ++ri) {
            const int r = bd.rolls[ri];
            const float w = static_cast<float>(dcfn_detail::ROLLS_21[r].weight);
            const float w_norm = w * (1.0f / 36.0f);
            const auto& ru = roll_uids[ri];
            const size_t nc = ru.size();

            if (nc == 0) {
                if (!have_nomove) {
                    for (int b = 0; b < cci; ++b) {
                        nomove_cd[b] = evaluate_cube_1ply(flip(rb.board), opp_br[b], with_outcomes && b < n_out_br);
                    }
                    have_nomove = true;
                }
                for (int b = 0; b < cci; ++b) {
                    const float rv = dcfn_detail::branch_eq_to_tree_val(nomove_cd[b].optimal_equity, opp_br[b]);
                    bd.sum_cf[b] += w * (is_money ? -rv : (1.0f - rv));
                    if (details) details->value[b][r] = (is_money ? -rv : (1.0f - rv));
                    if (with_outcomes && b < n_out_br) {
                        if (details) {
                            details->board[b][r] = rb.board;
                            details->probs[b][r] = dcfn_detail::flip_cubeless_probs(nomove_cd[b].probs);
                        }
                        const auto fo = dcfn_detail::flip_outcomes(nomove_cd[b].outcomes_optimal);
                        for (int q = 0; q < dcfn_detail::OUT_CLASSES; ++q) bd.acc_out[b].p[q] += w_norm * fo.p[q];
                        if (b == 0 && want_cl && nomove_cd[0].has_cubeless) {
                            const auto fc = dcfn_detail::flip_cubeless_probs(nomove_cd[0].probs);
                            for (int q = 0; q < 5; ++q) bd.acc_cl[q] += w_norm * fc[q];
                        }
                    }
                }
                continue;
            }

            size_t prim_c = 0;
            if (nc > 1) {
                float best_v = -1e30f;
                for (size_t c = 0; c < nc; ++c) {
                    const float v = loc_uniq[static_cast<size_t>(ru[c])].eq_br[0];
                    if (v > best_v) { best_v = v; prim_c = c; }
                }
            }
            int32_t pick_uid[3]{};
            pick_uid[0] = ru[prim_c];
            for (int b = 1; b < cci; ++b) {
                if (!allow_bif || nc <= 1) {
                    pick_uid[b] = pick_uid[0];
                } else {
                    float best_v = -1e30f;
                    float val_at_prim = -1e30f;
                    size_t sec_c = 0;
                    for (size_t c = 0; c < nc; ++c) {
                        const float v = loc_uniq[static_cast<size_t>(ru[c])].eq_br[b];
                        if (c == prim_c) val_at_prim = v;
                        if (v > best_v) { best_v = v; sec_c = c; }
                    }
                    if (bif_policy_ == 3 && sec_c != prim_c && (best_v - val_at_prim) < bif_margin_) {
                        sec_c = prim_c;
                    }
                    pick_uid[b] = ru[sec_c];
                }
            }

            for (int b = 0; b < cci; ++b) {
                const auto& u = loc_uniq[static_cast<size_t>(pick_uid[b])];
                if (u.cube_horizon) {
                    const auto cd = eval_cube_1ply_v6(flip(u.pb), opp_br[b], with_outcomes);
                    const float rv = dcfn_detail::branch_eq_to_tree_val(cd.optimal_equity, opp_br[b]);
                    const float mv = is_money ? -rv : (1.0f - rv);
                    bd.sum_cf[b] += w * mv;
                    if (details) {
                        details->value[b][r] = mv;
                        details->board[b][r] = u.pb;
                        details->probs[b][r] = dcfn_detail::flip_cubeless_probs(cd.probs);
                    }
                    if (with_outcomes) {
                        const auto fo = dcfn_detail::flip_outcomes(cd.outcomes_optimal);
                        for (int q = 0; q < dcfn_detail::OUT_CLASSES; ++q) bd.acc_out[b].p[q] += w_norm * fo.p[q];
                        if (b == 0 && want_cl) {
                            const auto fc = dcfn_detail::flip_cubeless_probs(cd.probs);
                            for (int q = 0; q < 5; ++q) bd.acc_cl[q] += w_norm * fc[q];
                        }
                    }
                    continue;
                }
                const float rv = u.exact.over
                    ? dcfn_detail::award_to_tree_val(u.exact.award, opp_br[b])
                    : dcfn_detail::branch_eq_to_tree_val(-u.eq_br[b], opp_br[b]);
                bd.sum_cf[b] += w * (is_money ? -rv : (1.0f - rv));
                if (details) details->value[b][r] = (is_money ? -rv : (1.0f - rv));
            }

            for (int b = 0; b < n_out_br; ++b) {
                auto& u = loc_uniq[static_cast<size_t>(pick_uid[b])];
                if (u.cube_horizon) continue;
                CubefulOutcomes opp_o{};
                std::array<float, 5> opp_cl{};
                if (details) details->board[b][r] = u.pb;
                const bool do_cl = (b == 0 || details) && want_cl;
                if (u.exact.award != 0) {
                    opp_o = dcfn_detail::exact_award_decision(u.exact, opp_br[b]).outcomes_optimal;
                    if (do_cl) opp_cl = dcfn_detail::terminal_cubeless_probs(u.exact.award);
                } else {
                    dcfn_v6::BoardSummaryV6 tmp_sum{};
                    const dcfn_v6::BoardSummaryV6* sum_ptr = nullptr;
                    if (u.live_k >= 0) {
                        sum_ptr = &loc_live_sum[static_cast<size_t>(u.live_k)];
                    } else {
                        // The play's equities came from another thread. Rebuild its
                        // summary the way that thread did: encoding the board from
                        // scratch rounds differently, so the outcomes would depend
                        // on which thread got here first.
                        alignas(64) float h0[dcfn_v6::MAX_S];
                        encode_move_v6(rb, u.pb, flip(u.pb), tmp_sum, h0);
                        run_v6_grouped_trunks(h0, 1, nullptr, &tmp_sum, /*need_cl6=*/want_cl);
                        sum_ptr = &tmp_sum;
                    }
                    eval_summary_v6(*sum_ptr, get_compiled_ctx_v6(opp_br[b], can_double(opp_br[b])),
                                    opp_br[b], &opp_o);
                    if (do_cl) opp_cl = v6_.readout_cubeless5_from_summary(*sum_ptr);
                }
                const auto mv_o = dcfn_detail::flip_outcomes(opp_o);
                for (int q = 0; q < dcfn_detail::OUT_CLASSES; ++q) bd.acc_out[b].p[q] += w_norm * mv_o.p[q];
                if (do_cl) {
                    const auto mv_c = dcfn_detail::flip_cubeless_probs(opp_cl);
                    if (details) details->probs[b][r] = mv_c;
                    if (b == 0) for (int q = 0; q < 5; ++q) bd.acc_cl[q] += w_norm * mv_c[q];
                }
            }
        }
    };

    const int max_workers = std::min({eff_threads, n_bundles, 16});
    if (max_workers > 1 && n_bundles > 1) {
        std::atomic<int> next_bi{0};
        multipy_parallel_run(max_workers, [&]() {
            for (int bi = next_bi.fetch_add(1, std::memory_order_relaxed);
                 bi < n_bundles;
                 bi = next_bi.fetch_add(1, std::memory_order_relaxed))
            {
                run_bundle(bi);
            }
        });
    } else {
        for (int bi = 0; bi < n_bundles; ++bi) run_bundle(bi);
    }

    for (int m = 0; m < n_roots; ++m) {
        float vals[3]{};
        CubefulOutcomes o_br[3]{};
        for (int b = 0; b < n_out_br; ++b) {
            o_br[b].start_cube = std::max(1, branches.ci[b].cube_value);
            o_br[b].start_owner = dcfn_detail::owner_to_code(branches.ci[b].owner);
        }
        std::array<float, 5> cl_acc{};
        for (int b_idx = 0; b_idx < bpr; ++b_idx) {
            const auto& bd = bundles_ptr[b_idx * n_roots + m];
            for (int b = 0; b < cci; ++b) vals[b] += bd.sum_cf[b];
            for (int b = 0; b < n_out_br; ++b) {
                for (int q = 0; q < dcfn_detail::OUT_CLASSES; ++q) o_br[b].p[q] += bd.acc_out[b].p[q];
            }
            if (want_cl) {
                for (int q = 0; q < 5; ++q) cl_acc[q] += bd.acc_cl[q];
            }
        }
        for (int b = 0; b < cci; ++b) {
            vals[b] = dcfn_detail::tree_val_to_branch_eq(vals[b] * (1.0f / 36.0f), branches.ci[b]);
        }
        auto cd = dcfn_detail::decide_cube(branches, vals, with_outcomes ? o_br : nullptr);
        if (want_cl) {
            dcfn_detail::clamp_cubeless_probs(cl_acc);
            dcfn_detail::set_cubeless(cd, cl_acc, roller_ci);
        }
        out_cds[m] = cd;
    }
}

} // namespace bgbot
