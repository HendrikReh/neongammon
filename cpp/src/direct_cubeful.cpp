// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
//
// Loading, and the entry points for 1-ply and N-ply analysis.
#include "direct_cubeful_internal.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

namespace bgbot {

namespace {

constexpr uint32_t DCFN_MAGIC = 0x4E464344u;

std::shared_ptr<const dcfn_v6::UnifiedDcfnV6> read_weights(const std::string& dcfn_path) {
    std::ifstream f(dcfn_path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open DCFN file: " + dcfn_path);

    uint32_t peek_hdr[2]{};
    f.read(reinterpret_cast<char*>(peek_hdr), sizeof(peek_hdr));
    if (!f || peek_hdr[0] != DCFN_MAGIC) {
        throw std::runtime_error("Invalid DCFN magic in " + dcfn_path);
    }
    if (peek_hdr[1] != 6) {
        throw std::runtime_error("Unsupported DCFN version (expected v6 / Stage 13) in " + dcfn_path);
    }
    f.seekg(0, std::ios::beg);

    DcfnV6Header h6{};
    f.read(reinterpret_cast<char*>(&h6), sizeof(DcfnV6Header));
    if (!f) throw std::runtime_error("Truncated DCFN v6 header in " + dcfn_path);
    auto weights = std::make_shared<dcfn_v6::UnifiedDcfnV6>();
    weights->load_from_stream(f, h6);
    return weights;
}

// The weights in dcfn_path, read once while any engine uses them. A file that
// was replaced or rewritten since is read again.
std::shared_ptr<const dcfn_v6::UnifiedDcfnV6> shared_weights(const std::string& dcfn_path) {
    namespace fs = std::filesystem;
    using Key = std::tuple<std::string, std::uintmax_t, fs::file_time_type>;
    static std::mutex mutex;
    static std::map<Key, std::weak_ptr<const dcfn_v6::UnifiedDcfnV6>> loaded;

    std::error_code ec;
    const fs::path path = fs::canonical(dcfn_path, ec);
    if (ec) throw std::runtime_error("Cannot open DCFN file: " + dcfn_path);
    const auto size = fs::file_size(path, ec);
    if (ec) throw std::runtime_error("Cannot open DCFN file: " + dcfn_path);
    const auto mtime = fs::last_write_time(path, ec);
    if (ec) throw std::runtime_error("Cannot open DCFN file: " + dcfn_path);

    // Held while reading, so engines created at the same time read the file once.
    std::lock_guard<std::mutex> guard(mutex);
    for (auto it = loaded.begin(); it != loaded.end();) {
        it = it->second.expired() ? loaded.erase(it) : std::next(it);
    }
    auto& entry = loaded[Key{path.string(), size, mtime}];
    auto weights = entry.lock();
    if (!weights) {
        weights = read_weights(dcfn_path);
        entry = weights;
    }
    return weights;
}

} // namespace

void DirectCubefulEngine::load(const std::string& dcfn_path) {
    init_escape_tables();
    weights_ = shared_weights(dcfn_path);
    v6_ = *weights_;
    engine_id_ = next_id_.fetch_add(1, std::memory_order_relaxed);
    clear_search_cache();
}

void DirectCubefulEngine::set_bifurcation_policy(int policy, float margin) {
    bif_policy_ = std::clamp(policy, 0, 3);
    bif_margin_ = std::max(0.0f, margin);
    clear_search_cache();
}

DirectCubeDecision DirectCubefulEngine::evaluate_cube_1ply(
    const Board& roller_board, const CubeInfo& roller_ci, bool with_outcomes) const {
    const auto exact = dcfn_detail::exact_award(roller_board);
    if (exact.award != 0) {
        auto cd = dcfn_detail::exact_award_decision(exact, roller_ci);
        if (with_outcomes && has_cubeless_head()) {
            dcfn_detail::set_cubeless(cd, dcfn_detail::terminal_cubeless_probs(exact.award), roller_ci);
        }
        return cd;
    }
    return eval_cube_1ply_v6(roller_board, roller_ci, with_outcomes);
}

std::vector<DirectMoveEval> DirectCubefulEngine::evaluate_checker_1ply(
    const Board& mover_board, int die1, int die2, const CubeInfo& mover_ci, bool with_outcomes) const {
    return eval_checker_1ply_v6(mover_board, die1, die2, mover_ci, with_outcomes);
}

DirectCubeDecision DirectCubefulEngine::evaluate_cube_nply(
    const Board& roller_board, const CubeInfo& roller_ci, int n_plies, bool with_outcomes, int n_threads,
    DirectRollDetails* details) const {
    if (n_plies <= 1) return evaluate_cube_1ply(roller_board, roller_ci, with_outcomes);
    const int award = dcfn_detail::exact_board_award(roller_board);
    if (award != 0) return evaluate_cube_1ply(roller_board, roller_ci, with_outcomes);

    DirectCubeDecision out_cd{};
    const bool specialist_root = n_plies >= 3 &&
        hnfl_detail::classify_contact_regime20(roller_board) >= 13;
    evaluate_cube_nply_multi_roots(&roller_board, 1, roller_ci, n_plies,
                                   with_outcomes, n_threads, &out_cd, details, specialist_root);
    return out_cd;
}

std::vector<DirectMoveEval> DirectCubefulEngine::evaluate_checker_nply(
    const Board& mover_board, int die1, int die2, const CubeInfo& mover_ci, int n_plies,
    int filter_max_moves, float filter_threshold, bool with_outcomes, const std::vector<Board>* force_boards,
    int n_threads) const {
    auto moves_1p = evaluate_checker_1ply(mover_board, die1, die2, mover_ci, with_outcomes);
    if (n_plies <= 1 || moves_1p.size() <= 1) return moves_1p;

    const CubeInfo opp_ci = flip_cube_perspective(mover_ci);
    // Keep the same search budget across all candidate moves, even
    // when a play exits a backgame or breaks a containment prime.
    const bool specialist_root = n_plies >= 3 &&
        hnfl_detail::classify_contact_regime20(mover_board) >= 13;
    const int n = static_cast<int>(moves_1p.size());
    int n_surv = 0;
    for (int i = 0; i < n; ++i) {
        if (i == 0 || (n_surv < filter_max_moves && -moves_1p[i].equity_diff <= filter_threshold)) {
            ++n_surv;
        }
    }
    n_surv = std::max(std::min(2, n), n_surv);

    std::vector<bool> rescored(n, false);
    std::vector<int> init_batch;
    init_batch.reserve(static_cast<size_t>(n_surv + 4));
    for (int i = 0; i < n_surv; ++i) {
        init_batch.push_back(i);
        rescored[i] = true;
    }
    if (force_boards && !force_boards->empty()) {
        for (int i = n_surv; i < n; ++i) {
            for (const auto& fb : *force_boards) {
                if (moves_1p[i].board == fb) {
                    init_batch.push_back(i);
                    rescored[i] = true;
                    break;
                }
            }
        }
    }

    auto apply_cd_to_move = [&](int idx, const DirectCubeDecision& cd) {
        moves_1p[idx].eval_ply = static_cast<int16_t>(n_plies);
        moves_1p[idx].equity = -cd.optimal_equity;
        if (with_outcomes) {
            moves_1p[idx].outcomes = dcfn_detail::flip_outcomes(cd.outcomes_optimal);
            if (cd.has_cubeless) {
                dcfn_detail::set_cubeless(moves_1p[idx], dcfn_detail::flip_cubeless_probs(cd.probs), mover_ci);
            }
        }
    };

    auto rescore_batch = [&](const std::vector<int>& idxs) {
        std::vector<int> live_move_idxs;
        std::vector<Board> live_opp_boards;
        live_move_idxs.reserve(idxs.size());
        live_opp_boards.reserve(idxs.size());
        for (int idx : idxs) {
            const Board opp_b = flip(moves_1p[idx].board);
            const int aw = dcfn_detail::exact_board_award(opp_b);
            if (aw != 0) {
                const auto cd = evaluate_cube_1ply(opp_b, opp_ci, with_outcomes);
                apply_cd_to_move(idx, cd);
            } else {
                live_move_idxs.push_back(idx);
                live_opp_boards.push_back(opp_b);
            }
        }
        if (live_move_idxs.empty()) return;
        std::vector<DirectCubeDecision> cds(live_opp_boards.size());
        evaluate_cube_nply_multi_roots(
            live_opp_boards.data(), static_cast<int>(live_opp_boards.size()),
            opp_ci, n_plies, with_outcomes, n_threads, cds.data(), nullptr, specialist_root);
        for (size_t k = 0; k < live_move_idxs.size(); ++k) {
            apply_cd_to_move(live_move_idxs[k], cds[k]);
        }
    };

    rescore_batch(init_batch);

    while (true) {
        int best1 = 0, best2 = (n > 1 ? 1 : 0);
        if (n > 1 && moves_1p[1].equity > moves_1p[0].equity) std::swap(best1, best2);
        for (int i = 2; i < n; ++i) {
            if (moves_1p[i].equity > moves_1p[best1].equity) {
                best2 = best1;
                best1 = i;
            } else if (moves_1p[i].equity > moves_1p[best2].equity) {
                best2 = i;
            }
        }
        std::vector<int> promos;
        if (!rescored[best1]) {
            promos.push_back(best1);
            rescored[best1] = true;
        }
        if (n > 1 && !rescored[best2]) {
            promos.push_back(best2);
            rescored[best2] = true;
        }
        if (promos.empty()) break;
        rescore_batch(promos);
    }

    dcfn_detail::rank_moves(moves_1p);
    return moves_1p;
}

std::vector<DirectMoveEval> DirectCubefulEngine::analyze_checker_1ply(
    const Board& b, int d1, int d2, const CubeInfo& ci, bool outcomes, bool /*choice_only*/) const {
    return evaluate_checker_1ply(b, d1, d2, ci, outcomes);
}

std::vector<DirectMoveEval> DirectCubefulEngine::analyze_checker_nply(
    const Board& b, int d1, int d2, const CubeInfo& ci, int ply, int limit, float threshold, bool outcomes,
    const std::vector<Board>* forced, int threads) const {
    return evaluate_checker_nply(b, d1, d2, ci, ply, limit, threshold, outcomes, forced, threads);
}

DirectCubeDecision DirectCubefulEngine::analyze_cube_nply(
    const Board& b, const CubeInfo& ci, int ply, bool outcomes, int threads,
    DirectRollDetails* details) const {
    return evaluate_cube_nply(b, ci, ply, outcomes, threads, details);
}

DirectCubeDecision DirectCubefulEngine::analyze_cube_rollout(
    const Board& b, const CubeInfo& ci, int level, int trials, uint32_t seed, int threads, TrialStops stops,
    int decision, int late, int threshold, int leaf, int cube, int cube_late, RolloutHooks* hooks,
    double target_se, int max_batches) const {
    return evaluate_cube_rollout(b, ci, level, trials, seed, threads, stops, decision, late,
                                 threshold, leaf, cube, cube_late, hooks, target_se, max_batches);
}

} // namespace bgbot
