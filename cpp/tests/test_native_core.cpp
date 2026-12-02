// SPDX-License-Identifier: MPL-2.0
// Fast native unit tests for low-level C++ invariants (designed to run under
// ASan/UBSan in < 2s).
#include "bgbot/analyzer_session.h"
#include "bgbot/bearoff.h"
#include "bgbot/benchmark.h"
#include "bgbot/board.h"
#include "bgbot/cube.h"
#include "bgbot/encoding.h"
#include "bgbot/moves.h"
#include "bgbot/multipy.h"
#include "bgbot/neongammon_c.h"
#include "bgbot/neural_net.h"
#include "bgbot/pubeval.h"
#include "bgbot/rollout.h"
#include "bgbot/training.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace bgbot;

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("FAILED: " + msg);
}

class ConstantStrategy : public Strategy {
public:
    explicit ConstantStrategy(std::array<float, NUM_OUTPUTS> probs) : probs_(probs) {}

    double evaluate(const Board&, bool) const override {
        return NeuralNetwork::compute_equity(probs_);
    }

    std::array<float, NUM_OUTPUTS> evaluate_probs(const Board&, bool) const override {
        return probs_;
    }

    std::array<float, NUM_OUTPUTS> evaluate_probs(const Board&, const Board&) const override {
        return probs_;
    }

    int best_move_index(const std::vector<Board>&, bool) const override { return 0; }
    int best_move_index(const std::vector<Board>&, const Board&) const override { return 0; }

private:
    std::array<float, NUM_OUTPUTS> probs_;
};

Board make_starting_board() {
    return {0, -2, 0, 0, 0, 0, 5, 0, 3, 0, 0, 0, -5,
            5, 0, 0, 0, -3, 0, -5, 0, 0, 0, 0, 2, 0};
}

void test_shared_pos_cache_abandonment_and_probing() {
    SharedPosCache cache;
    const Board b1 = make_starting_board();
    Board b2 = b1;
    b2[6] = 4;
    b2[5] = 1;

    // Craft colliding hashes that map to the exact same primary slot.
    const std::size_t h1 = 0x123400ULL;
    const std::size_t h2 = h1 + SharedPosCache::CAPACITY;  // same index mod CAPACITY, different key

    // 1. Reserve slot for b1 and abandon it via exception unwinding.
    struct Cancelled {};
    try {
        auto res = cache.lookup_or_reserve(h1, 2, b1);
        require(res.probs == nullptr && res.reservation != nullptr,
                "first reservation must succeed");
        SharedPosCache::ReservationGuard guard(&cache, res.reservation);
        // Insert colliding key b2 while b1's slot is occupied, placing b2 at slot+1.
        const std::array<float, NUM_OUTPUTS> p2{0.61f, 0.12f, 0.01f, 0.09f, 0.0f};
        cache.insert(h2, 2, b2, p2);
        throw Cancelled{};
    } catch (const Cancelled&) {
    }

    // 2. Colliding key b2 at slot+1 MUST still be found past the tombstone!
    const auto* got2 = cache.lookup(h2, 2, b2);
    require(got2 != nullptr && std::abs((*got2)[0] - 0.61f) < 1e-6f,
            "tombstone must preserve linear-probe chain for colliding keys");

    // 3. b1 itself is NOT ready, and can be cleanly re-reserved and published.
    require(cache.lookup(h1, 2, b1) == nullptr, "abandoned entry must not read as ready");
    {
        auto res = cache.lookup_or_reserve(h1, 2, b1);
        require(res.probs == nullptr && res.reservation != nullptr,
                "abandoned slot must be reclaimable by same key");
        SharedPosCache::ReservationGuard guard(&cache, res.reservation);
        const std::array<float, NUM_OUTPUTS> p1{0.55f, 0.14f, 0.01f, 0.11f, 0.0f};
        guard.publish(p1);
    }
    const auto* got1 = cache.lookup(h1, 2, b1);
    require(got1 != nullptr && std::abs((*got1)[0] - 0.55f) < 1e-6f,
            "reclaimed entry must publish cleanly");

    // 4. Concurrent waiter spinning on STATE_COMPUTING unblocks on abandonment.
    const std::size_t h3 = 0x567800ULL;
    auto res3 = cache.lookup_or_reserve(h3, 2, b1);
    require(res3.reservation != nullptr, "third reservation must succeed");
    std::atomic<bool> waiter_started{false};
    std::atomic<bool> waiter_done{false};
    std::thread waiter([&] {
        waiter_started.store(true, std::memory_order_release);
        auto r = cache.lookup_or_reserve(h3, 2, b1);
        require(r.probs == nullptr, "waiter should observe abandoned miss");
        if (r.reservation) {
            cache.abandon(r.reservation);
        }
        waiter_done.store(true, std::memory_order_release);
    });
    while (!waiter_started.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    cache.abandon(res3.reservation);
    waiter.join();
    require(waiter_done.load(std::memory_order_acquire),
            "concurrent waiter must unblock cleanly after abandonment");
}

void test_multipy_set_bearoff_db_detach_and_swap(const std::string& bearoff_path) {
    auto db_loaded = std::make_unique<BearoffDB>();
    require(db_loaded->load(bearoff_path), "failed to load bearoff DB at " + bearoff_path);
    auto db_unloaded = std::make_unique<BearoffDB>();

    const std::array<float, NUM_OUTPUTS> mock_probs{0.25f, 0.0f, 0.0f, 0.0f, 0.0f};
    auto base = std::make_shared<ConstantStrategy>(mock_probs);
    auto filter = std::make_shared<ConstantStrategy>(mock_probs);

    // Bearoff post-move board (both sides inside home board, non-terminal).
    Board bearoff{};
    bearoff[1] = 2;
    bearoff[2] = 1;
    bearoff[24] = -2;
    bearoff[23] = -1;
    require(db_loaded->is_bearoff(bearoff), "test board must be in bearoff DB");
    const auto exact = db_loaded->lookup_probs(bearoff, /*post_move=*/true);
    require(std::abs(exact[0] - mock_probs[0]) > 0.1f,
            "DB probs must differ clearly from mock base probs");

    // Non-bearoff board whose leaves enter bearoff (tests leaf wrapping + cache salt).
    Board near_bearoff{};
    near_bearoff[1] = 2;
    near_bearoff[2] = 2;
    near_bearoff[24] = -2;
    near_bearoff[17] = -1;  // one opponent checker outside home board

    for (bool hybrid : {false, true}) {
        auto mp = hybrid
            ? std::make_shared<MultiPlyStrategy>(base, filter, 2, MoveFilters::TINY, false, false, 1)
            : std::make_shared<MultiPlyStrategy>(base, 2, MoveFilters::TINY, false, false, 1);
        mp->clear_cache();

        const auto plain_bearoff = mp->evaluate_probs(bearoff, bearoff);
        const auto plain_near = mp->evaluate_probs(near_bearoff, near_bearoff);
        require(std::abs(plain_bearoff[0] - exact[0]) > 0.05f,
                "initial bearoff eval must use base strategy instead of bearoff DB");

        // Attach loaded DB -> exact bearoff probs.
        mp->set_bearoff_db(db_loaded.get());
        const auto with_db_bearoff = mp->evaluate_probs(bearoff, bearoff);
        const auto with_db_near = mp->evaluate_probs(near_bearoff, near_bearoff);
        require(std::abs(with_db_bearoff[0] - exact[0]) < 1e-5f,
                "attached DB must evaluate exact bearoff probs");
        require(std::abs(with_db_near[0] - plain_near[0]) > 0.05f,
                "attached DB must affect leaves without explicit clear_cache()");

        // Detach DB (nullptr) -> must return to base without calling clear_cache()!
        mp->set_bearoff_db(nullptr);
        const auto detached_bearoff = mp->evaluate_probs(bearoff, bearoff);
        const auto detached_near = mp->evaluate_probs(near_bearoff, near_bearoff);
        require(std::abs(detached_bearoff[0] - plain_bearoff[0]) < 1e-5f,
                "detached DB must restore base strategy on bearoff board");
        require(std::abs(detached_near[0] - plain_near[0]) < 1e-5f,
                "detached DB must restore base strategy and refresh cache salt on leaves");

        // Attach db_loaded then swap to db_unloaded -> must NOT keep db_loaded!
        mp->set_bearoff_db(db_loaded.get());
        require(std::abs(mp->evaluate_probs(bearoff, bearoff)[0] - exact[0]) < 1e-5f,
                "re-attached DB must evaluate exact bearoff probs");
        mp->set_bearoff_db(db_unloaded.get());
        const auto swapped_near = mp->evaluate_probs(near_bearoff, near_bearoff);
        require(std::abs(swapped_near[0] - plain_near[0]) < 1e-5f,
                "swapping DB must re-wrap raw_base_ instead of keeping previous DB");
    }
}

void test_routed_strategy_small_manifest_and_pin_bounds() {
    namespace fs = std::filesystem;
    const auto dir = fs::temp_directory_path() / "neongammon_test_native_core";
    fs::create_directories(dir);
    const auto race_path = (dir / "race.weights").string();
    const auto contact_path = (dir / "contact.weights").string();

    NeuralNetwork race_nn(4, TESAURO_INPUTS, 0.1f, 11);
    NeuralNetwork contact_nn(4, EXTENDED_CONTACT_INPUTS, 0.1f, 22);
    require(race_nn.save_weights(race_path), "save race weights");
    require(contact_nn.save_weights(contact_path), "save contact weights");

    RoutingManifest routing;
    routing.contact_pairs.fill(1);
    RoutedStrategy routed({race_path, contact_path}, {4, 4}, routing);

    const Board start = make_starting_board();
    std::vector<Board> candidates;
    possible_boards(start, 3, 1, candidates);
    require(candidates.size() > 1, "starting board 3-1 must have multiple moves");

    // Previously OOB indexed nns_[6] on < 7-net manifests.
    const int contact_idx = routed.best_move_index(candidates, /*pre_move_is_race=*/false);
    const int race_idx = routed.best_move_index(candidates, /*pre_move_is_race=*/true);
    require(contact_idx >= 0 && contact_idx < static_cast<int>(candidates.size()),
            "contact best_move_index out of range");
    require(race_idx >= 0 && race_idx < static_cast<int>(candidates.size()),
            "race best_move_index out of range");

    // set_root_pinned must reject invalid slots (0 = race, < 0, >= n).
    for (int bad : {-1, 0, 2, 99}) {
        bool threw = false;
        try {
            routed.set_root_pinned({bad});
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, "set_root_pinned must reject invalid slot " + std::to_string(bad));
    }
    routed.set_root_pinned({1});
    require(routed.root_pinned().size() == 1 && routed.root_pinned()[0] == 1,
            "valid root pin must be accepted");
    routed.set_root_pinned({});
    require(routed.root_pinned().empty(), "empty root pins must be accepted");

    fs::remove_all(dir);
}

void test_neural_network_inputs_above_256() {
    constexpr int kInputs = 300;
    NeuralNetwork nn(8, kInputs, 0.1f, 7);
    std::vector<float> single(kInputs, 0.5f);
    const auto out = nn.forward(single.data());
    for (float v : out) {
        require(std::isfinite(v) && v >= 0.0f && v <= 1.0f, "forward output invalid");
    }

    constexpr int kBatch = 3;
    std::vector<float> batch(kBatch * kInputs, 0.25f);
    std::array<std::array<float, NN_OUTPUTS>, kBatch> outs{};
    nn.forward_batch(batch.data(), outs.data(), kBatch);
    for (int i = 0; i < kBatch; ++i) {
        for (float v : outs[i]) {
            require(std::isfinite(v) && v >= 0.0f && v <= 1.0f, "forward_batch output invalid");
        }
    }
}

void test_budget_forwarding_and_cache_raii() {
    const Board board = make_starting_board();
    std::vector<Board> endpoints;
    possible_boards(board, 3, 1, endpoints);
    require(endpoints.size() >= 4, "need multiple endpoints for budget test");

    auto pubeval = std::make_shared<PubEval>();
    CubeInfo opp_ci{1, CubeOwner::CENTERED, {0, 0, false}, -1.0f, true, true};

    // 1. cubeful_checker_endpoints_nply must honor check_budget mid-roll (inside endpoint 0).
    struct Expired {};
    {
        std::atomic<int> checks{0};
        bool threw = false;
        try {
            cubeful_checker_endpoints_nply(board, endpoints, opp_ci, *pubeval, 2, 1, [&] {
                if (checks.fetch_add(1, std::memory_order_relaxed) >= 2) throw Expired{};
            });
        } catch (const Expired&) {
            threw = true;
        }
        require(threw, "cubeful_checker_endpoints_nply must throw when budget expires");
        require(checks.load() <= 4,
                "check_budget must fire mid-roll rather than scanning every endpoint (saw " +
                std::to_string(checks.load()) + ")");
    }

    // 2. cubeful_probs_and_equity_nply must forward check_budget mid-roll.
    {
        int checks = 0;
        bool threw = false;
        try {
            cubeful_probs_and_equity_nply(flip(endpoints[0]), opp_ci, *pubeval, 2,
                                          MoveFilters::TINY, 1, nullptr, &board, [&] {
                if (++checks >= 3) throw Expired{};
            });
        } catch (const Expired&) {
            threw = true;
        }
        require(threw && checks == 3,
                "cubeful_probs_and_equity_nply must forward check_budget mid-roll");
    }

    // 3. evaluate_cube_tree must honor check_budget and clean cache in decision_only and details modes.
    CubeInfo money_ci{1, CubeOwner::CENTERED, {0, 0, false}, -1.0f, true, true};
    const auto ref_decision = evaluate_cube_tree(
        board, money_ci, pubeval, nullptr, 2, MoveFilters::TINY, 1, true, nullptr);
    TwoPlyDetails ref_details;
    const auto ref_with_details = evaluate_cube_tree(
        board, money_ci, pubeval, nullptr, 2, MoveFilters::TINY, 1, false, &ref_details);
    require(ref_details.nd_player_rolls.size() == 21 && ref_details.dt_player_rolls.size() == 21,
            "2-ply details must populate 21 ND and DT rolls");

    for (bool decision_only : {true, false}) {
        int checks = 0;
        TwoPlyDetails partial;
        bool threw = false;
        try {
            evaluate_cube_tree(board, money_ci, pubeval, nullptr, 2, MoveFilters::TINY, 1,
                               decision_only, decision_only ? nullptr : &partial, [&] {
                if (++checks == 4) throw Expired{};
            });
        } catch (const Expired&) {
            threw = true;
        }
        require(threw, "evaluate_cube_tree must abort when budget expires");
    }

    const auto after_decision = evaluate_cube_tree(
        board, money_ci, pubeval, nullptr, 2, MoveFilters::TINY, 1, true, nullptr);
    TwoPlyDetails after_details;
    const auto after_with_details = evaluate_cube_tree(
        board, money_ci, pubeval, nullptr, 2, MoveFilters::TINY, 1, false, &after_details);
    require(after_decision.decision.equity_nd == ref_decision.decision.equity_nd &&
            after_decision.decision.equity_dt == ref_decision.decision.equity_dt,
            "decision_only must match reference after budget abort");
    require(after_with_details.decision.equity_nd == ref_with_details.decision.equity_nd &&
            after_with_details.probs == ref_with_details.probs,
            "details path must match reference after budget abort");
}

void test_two_ply_details_weighted_average(const std::string& bearoff_path) {
    const Board board = make_starting_board();
    auto pubeval = std::make_shared<PubEval>();
    CubeInfo ci{1, CubeOwner::CENTERED, {0, 0, false}, -1.0f, true, true};

    for (int plies : {2, 3}) {
        TwoPlyDetails details;
        const auto cd = cube_decision_nply_with_details(
            board, ci, *pubeval, plies, MoveFilters::TINY, 1, details);
        require(details.nd_player_rolls.size() == 21 && details.dt_player_rolls.size() == 21,
                "expected 21 rolls in details");
        double nd_sum = 0.0, dt_sum = 0.0;
        for (int r = 0; r < 21; ++r) {
            const auto& nd = details.nd_player_rolls[r];
            const auto& dt = details.dt_player_rolls[r];
            const int w = (nd.die1 == nd.die2) ? 1 : 2;
            nd_sum += w * nd.cubeful_equity;
            dt_sum += w * dt.cubeful_equity;
            if (plies == 2) {
                require(nd.opponent_rolls.empty() && dt.opponent_rolls.empty(),
                        "2-ply details should not populate opponent_rolls");
            } else if (!nd.is_terminal && !nd.opponent_dp) {
                require(nd.opponent_rolls.size() == 21,
                        "3-ply non-terminal non-DP ND roll should have 21 opponent_rolls");
            }
        }
        require(std::abs(nd_sum / 36.0 - cd.equity_nd) < 1e-4,
                "ND weighted average must match equity_nd");
        const double expected_dt = (cd.is_beaver && cd.equity_dt == -2.0f)
            ? std::max(-2.0, dt_sum / 36.0)
            : (dt_sum / 36.0);
        require(std::abs(expected_dt - cd.equity_dt) < 1e-4,
                "DT weighted average must match equity_dt");
    }

    // Takeable beaver position: player moderately behind in bearoff (-1.0 < actual_dt < 0.0).
    auto db = std::make_unique<BearoffDB>();
    require(db->load(bearoff_path), "load bearoff DB for beaver details test");
    BearoffStrategy bearoff_strat(pubeval, db.get());
    Board losing{};
    losing[2] = 2; losing[3] = 2;
    losing[24] = -2; losing[23] = -2;
    for (int plies : {2, 3}) {
        TwoPlyDetails details;
        const auto cd = cube_decision_nply_with_details(
            losing, ci, bearoff_strat, plies, MoveFilters::TINY, 1, details);
        require(cd.is_beaver, "expected beaver on losing money position");
        double dt_sum = 0.0;
        for (const auto& dt : details.dt_player_rolls) {
            const int w = (dt.die1 == dt.die2) ? 1 : 2;
            dt_sum += w * dt.cubeful_equity;
            if (plies == 3 && !dt.is_terminal && !dt.opponent_dp) {
                double opp_sum = 0.0;
                for (const auto& opp : dt.opponent_rolls) {
                    const int ow = (opp.die1 == opp.die2) ? 1 : 2;
                    opp_sum += ow * opp.cubeful_equity;
                }
                require(std::abs(opp_sum / 36.0 - dt.cubeful_equity) < 1e-3,
                        "3-ply beaver DT opponent_rolls average must match dt.cubeful_equity");
            }
        }
        require(std::abs(dt_sum / 36.0 - cd.equity_dt) < 1e-4,
                "beaver DT weighted average must match equity_dt directly");
    }
}

void test_cube_nply_multi_bounds() {
    const Board board = make_starting_board();
    auto pubeval = std::make_shared<PubEval>();

    auto expect_invalid_arg = [](const std::string& label, auto&& fn) {
        bool threw = false;
        try {
            fn();
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, label + " must throw std::invalid_argument");
    };

    std::vector<CubeInfo> too_many_eq(65);
    std::vector<float> eq_out(65, 0.0f);
    expect_invalid_arg("cubeful_equity_nply_multi n_cubes=65 n_plies=1", [&] {
        cubeful_equity_nply_multi(board, too_many_eq.data(), 65, *pubeval, 1, eq_out.data());
    });

    std::vector<CubeInfo> too_many_cd(33);
    std::vector<CubeDecision> cd_out(33);
    expect_invalid_arg("cube_decision_nply_multi n_cubes=33 n_plies=1", [&] {
        cube_decision_nply_multi(board, too_many_cd.data(), 33, *pubeval, 1, cd_out.data());
    });

    // Issue #143: exact stack-capacity bounds (n_cubes * 2^n_plies <= 128 for equity,
    // n_cubes * 2^(n_plies + 1) <= 128 for cube decisions) and UB-free large n_plies.
    CubeInfo ci{};
    float eq1 = 0.0f;
    CubeDecision cd1{};
    TwoPlyDetails det{};

    expect_invalid_arg("cubeful_equity_nply n_plies=8", [&] {
        (void)cubeful_equity_nply(board, ci, *pubeval, 8);
    });
    expect_invalid_arg("cubeful_equity_nply n_plies=31", [&] {
        (void)cubeful_equity_nply(board, ci, *pubeval, 31);
    });
    expect_invalid_arg("cubeful_equity_nply_multi n_cubes=33 n_plies=2", [&] {
        cubeful_equity_nply_multi(board, too_many_eq.data(), 33, *pubeval, 2, eq_out.data());
    });
    expect_invalid_arg("cube_decision_nply n_plies=7", [&] {
        (void)cube_decision_nply(board, ci, *pubeval, 7);
    });
    expect_invalid_arg("cube_decision_nply n_plies=31", [&] {
        (void)cube_decision_nply(board, ci, *pubeval, 31);
    });
    expect_invalid_arg("cube_decision_nply_multi n_cubes=17 n_plies=2", [&] {
        cube_decision_nply_multi(board, too_many_cd.data(), 17, *pubeval, 2, cd_out.data());
    });
    expect_invalid_arg("cube_decision_nply_with_details n_plies=7", [&] {
        (void)cube_decision_nply_with_details(board, ci, *pubeval, 7, MoveFilters::TINY, 1, det);
    });
    expect_invalid_arg("cubeful_equity_nply_multi n_cubes=1 n_plies=8", [&] {
        cubeful_equity_nply_multi(board, &ci, 1, *pubeval, 8, &eq1);
    });
    expect_invalid_arg("cube_decision_nply_multi n_cubes=1 n_plies=7", [&] {
        cube_decision_nply_multi(board, &ci, 1, *pubeval, 7, &cd1);
    });

    // Boundary valid calls must still succeed without overflowing stack buffers.
    Board small{};
    small[1] = 2;
    small[24] = -2;
    std::vector<CubeInfo> valid_eq_cubes(32, ci);
    std::vector<float> valid_eq_out(32, 0.0f);
    cubeful_equity_nply_multi(small, valid_eq_cubes.data(), 32, *pubeval, 2, valid_eq_out.data());
    for (int i = 0; i < 32; ++i) {
        require(std::isfinite(valid_eq_out[i]),
                "cubeful_equity_nply_multi(n_cubes=32, n_plies=2) must return finite equity");
    }

    std::vector<CubeInfo> valid_cd_cubes(16, ci);
    std::vector<CubeDecision> valid_cd_out(16);
    cube_decision_nply_multi(small, valid_cd_cubes.data(), 16, *pubeval, 2, valid_cd_out.data());
    for (int i = 0; i < 16; ++i) {
        require(std::isfinite(valid_cd_out[i].equity_nd) &&
                std::isfinite(valid_cd_out[i].equity_dt),
                "cube_decision_nply_multi(n_cubes=16, n_plies=2) must return finite equities");
    }
}

void test_dead_cube_efficiency_skip_predicates_and_eval() {
    // Live money & live match use efficiency.
    CubeInfo money_live{1, CubeOwner::CENTERED, {0, 0, false}, -1.0f, true, true};
    require(cube_uses_efficiency(money_live), "live money cube uses efficiency");

    CubeInfo match_live{1, CubeOwner::CENTERED, {5, 5, false}};
    require(cube_uses_efficiency(match_live), "5a-5a centered cube uses efficiency");

    // Structural cap, Crawford, DMP, match-dead, and post-Crawford auto-double skip efficiency.
    CubeInfo capped{1, CubeOwner::CENTERED, {0, 0, false}, -1.0f, false, false, 1};
    require(!cube_uses_efficiency(capped), "max_cube_value=1 skips efficiency");

    CubeInfo crawford{1, CubeOwner::CENTERED, {3, 1, true}};
    require(!cube_uses_efficiency(crawford), "Crawford skips efficiency");

    CubeInfo dmp{1, CubeOwner::CENTERED, {1, 1, false}};
    require(!cube_uses_efficiency(dmp), "DMP skips efficiency");

    CubeInfo match_dead_centered{2, CubeOwner::CENTERED, {2, 2, false}};
    require(!cube_uses_efficiency(match_dead_centered), "2a-2a cube=2 skips efficiency");

    CubeInfo match_dead_owned{2, CubeOwner::OPPONENT, {3, 2, false}};
    require(!cube_uses_efficiency(match_dead_owned), "3a-2a cube=2 owned by 2-away skips efficiency");

    CubeInfo post_crawford{1, CubeOwner::CENTERED, {3, 1, false}};
    require(is_post_crawford_auto_double(post_crawford), "3a-1a post-Crawford is auto-double");
    require(!cube_uses_efficiency(post_crawford), "post-Crawford auto-double skips efficiency");

    // 2-ply evaluation across dead/auto-double/override cubes stays finite and consistent.
    const Board board = make_starting_board();
    auto pubeval = std::make_shared<PubEval>();
    for (const CubeInfo& ci : {crawford, dmp, match_dead_centered, match_dead_owned, post_crawford}) {
        const float eq = cubeful_equity_nply(board, ci, *pubeval, 2);
        require(std::isfinite(eq), "2-ply dead/auto-double match equity must be finite");
    }
    CubeInfo override_ci = money_live;
    override_ci.cube_x_override = 0.0f;
    const float eq_override_zero = cubeful_equity_nply(board, override_ci, *pubeval, 2);
    require(std::isfinite(eq_override_zero), "2-ply cube_x_override equity must be finite");
}

void test_bearoff_concurrent_indexing(const std::string& db_path) {
    auto db = std::make_unique<BearoffDB>();
    require(db->load(db_path), "failed to load bearoff DB for concurrency test");

    Board b{};
    b[1] = 2; b[2] = 3; b[3] = 1;
    b[24] = -2; b[23] = -2; b[22] = -2;
    const auto ref = db->lookup_probs(b, false);

    std::atomic<bool> ok{true};
    std::vector<std::thread> workers;
    for (int t = 0; t < 4; ++t) {
        workers.emplace_back([&, t]() {
            for (int iter = 0; iter < 500; ++iter) {
                const unsigned int idx = static_cast<unsigned int>((t * 997 + iter * 31) % BearoffDB::N_POSITIONS);
                int checkers[BearoffDB::POINTS];
                BearoffDB::index_to_position(idx, checkers);
                if (BearoffDB::position_index(checkers) != idx) {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
                if (db->lookup_probs(b, false) != ref) {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
        });
    }
    for (auto& w : workers) w.join();
    require(ok.load(std::memory_order_relaxed), "concurrent BearoffDB indexing/lookup mismatch");
}

void test_cube_value_validation() {
    const Board board = make_starting_board();
    auto pubeval = std::make_shared<PubEval>();
    const std::array<float, NUM_OUTPUTS> probs{0.55f, 0.12f, 0.01f, 0.10f, 0.01f};

    for (int valid_cv = 1; valid_cv <= MAX_CUBE_VALUE; valid_cv *= 2) {
        validate_cube_value(valid_cv);
        CubeInfo ci{valid_cv, CubeOwner::CENTERED, {0, 0, false}, -1.0f, true, true};
        const auto cd = cube_decision_1ply(probs, ci, 0.68f);
        require(std::isfinite(cd.equity_nd) && std::isfinite(cd.equity_dt),
                "cube_decision_1ply must succeed for valid cube_value=" + std::to_string(valid_cv));
    }

    RolloutConfig rcfg;
    rcfg.n_trials = 4;
    rcfg.truncation_depth = 2;
    rcfg.n_threads = 1;
    RolloutStrategy rollout(pubeval, rcfg);

    for (int bad_cv : {0, -1, -2, 3, 65536}) {
        auto expect_invalid = [&](const std::string& label, auto&& fn) {
            bool threw = false;
            try {
                fn();
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            require(threw, label + " must reject cube_value=" + std::to_string(bad_cv));
        };

        expect_invalid("validate_cube_value", [&] { validate_cube_value(bad_cv); });

        float pcp = 0.0f, ocp = 0.0f;
        expect_invalid("get_match_points", [&] {
            get_match_points(5, 5, bad_cv, false, 0.2f, 0.01f, 0.2f, 0.01f, pcp, ocp);
        });

        CubeInfo ci{bad_cv, CubeOwner::CENTERED, {5, 5, false}};
        if (bad_cv != 65536) {
            expect_invalid("cl2cf_raw", [&] { (void)cl2cf_raw(probs, ci, 0.68f); });
        }
        expect_invalid("cube_decision_1ply", [&] { (void)cube_decision_1ply(probs, ci, 0.68f); });

        float eq_out = 0.0f;
        expect_invalid("cubeful_equity_nply_multi", [&] {
            cubeful_equity_nply_multi(board, &ci, 1, *pubeval, 1, &eq_out);
        });

        CubeDecision cd_out{};
        expect_invalid("cube_decision_nply_multi", [&] {
            cube_decision_nply_multi(board, &ci, 1, *pubeval, 1, &cd_out);
        });

        TwoPlyDetails det;
        expect_invalid("cube_decision_nply_with_details", [&] {
            (void)cube_decision_nply_with_details(board, ci, *pubeval, 2, MoveFilters::TINY, 1, det);
        });

        expect_invalid("RolloutStrategy::cubeful_cube_decision", [&] {
            (void)rollout.cubeful_cube_decision(board, ci);
        });
        expect_invalid("RolloutStrategy::cubeful_rollout_position", [&] {
            (void)rollout.cubeful_rollout_position(board, ci);
        });
    }
}

void test_bearoff_db_safety_and_terminal_gammon(const std::string& db_path) {
    namespace fs = std::filesystem;

    // 1. Unloaded BearoffDB safety.
    auto unloaded = std::make_unique<BearoffDB>();
    require(!unloaded->is_loaded(), "fresh BearoffDB must not be loaded");
    require(unloaded->get_gammon_distribution(0) == nullptr,
            "unloaded get_gammon_distribution must return nullptr");
    Board simple{};
    simple[1] = 1; simple[24] = -1;
    require(!unloaded->is_bearoff(simple), "unloaded is_bearoff must be false");
    {
        bool threw = false;
        try { (void)unloaded->lookup_probs(simple, false); }
        catch (const std::runtime_error&) { threw = true; }
        require(threw, "unloaded lookup_probs must throw runtime_error");
    }
    {
        bool threw = false;
        try { (void)unloaded->lookup_epc(simple, 0); }
        catch (const std::runtime_error&) { threw = true; }
        require(threw, "unloaded lookup_epc must throw runtime_error");
    }

    // 2. index_to_position & position_index bounds.
    int chk[BearoffDB::POINTS]{};
    for (unsigned int bad_idx : {static_cast<unsigned int>(BearoffDB::N_POSITIONS),
                                 static_cast<unsigned int>(BearoffDB::N_POSITIONS + 1),
                                 999999u}) {
        bool threw = false;
        try { BearoffDB::index_to_position(bad_idx, chk); }
        catch (const std::invalid_argument&) { threw = true; }
        require(threw, "index_to_position must reject out-of-range index " + std::to_string(bad_idx));
    }
    {
        int too_many[BearoffDB::POINTS] = {16, 0, 0, 0, 0, 0};
        bool threw = false;
        try { (void)BearoffDB::position_index(too_many); }
        catch (const std::invalid_argument&) { threw = true; }
        require(threw, "position_index must reject > 15 checkers");
    }
    {
        int neg[BearoffDB::POINTS] = {-1, 0, 0, 0, 0, 0};
        bool threw = false;
        try { (void)BearoffDB::position_index(neg); }
        catch (const std::invalid_argument&) { threw = true; }
        require(threw, "position_index must reject negative checker count");
    }

    // 3. Loaded DB: > 15 checkers rejected, corrupt loads preserve live state.
    auto db = std::make_unique<BearoffDB>();
    require(db->load(db_path), "load valid bearoff DB");
    const uint64_t orig_id = db->identity();

    Board too_many_p{};
    too_many_p[1] = 16; too_many_p[24] = -1;
    require(!db->is_bearoff(too_many_p), "is_bearoff must reject > 15 player checkers");
    {
        bool threw = false;
        try { (void)db->lookup_probs(too_many_p, false); }
        catch (const std::invalid_argument&) { threw = true; }
        require(threw, "lookup_probs must reject > 15 player checkers");
    }
    Board too_many_o{};
    too_many_o[1] = 1; too_many_o[24] = -16;
    require(!db->is_bearoff(too_many_o), "is_bearoff must reject > 15 opponent checkers");

    const auto tmp_dir = fs::temp_directory_path() / "neongammon_test_bearoff_corrupt";
    fs::create_directories(tmp_dir);

    // 3a. Truncated header.
    const auto trunc_path = (tmp_dir / "truncated.db").string();
    {
        std::ofstream out(trunc_path, std::ios::binary);
        const char bytes[10] = {'R', 'A', 'E', 'B', 1, 0, 0, 0, 6, 0};
        out.write(bytes, sizeof(bytes));
    }
    require(!db->load(trunc_path), "load must fail on truncated header");
    require(db->is_loaded() && db->identity() == orig_id,
            "failed load must preserve existing loaded DB state");

    // 3b. Header with n_gammon > N_POSITIONS.
    const auto huge_ng_path = (tmp_dir / "huge_ngammon.db").string();
    {
        std::ofstream out(huge_ng_path, std::ios::binary);
        uint32_t hdr[7] = {BearoffDB::MAGIC, BearoffDB::VERSION, BearoffDB::POINTS,
                           BearoffDB::CHECKERS, BearoffDB::MAX_ROLLS, BearoffDB::N_POSITIONS,
                           static_cast<uint32_t>(BearoffDB::N_POSITIONS + 1)};
        out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    }
    require(!db->load(huge_ng_path), "load must fail when n_gammon > N_POSITIONS");
    require(db->is_loaded() && db->identity() == orig_id,
            "failed load with bad n_gammon must preserve live state");

    // 3c. Valid-sized file with corrupted gammon_index_ entry.
    const auto bad_gi_path = (tmp_dir / "bad_gi.db").string();
    fs::copy_file(db_path, bad_gi_path, fs::copy_options::overwrite_existing);
    {
        std::fstream rw(bad_gi_path, std::ios::binary | std::ios::in | std::ios::out);
        const std::streamoff gi_offset =
            28 + static_cast<std::streamoff>(BearoffDB::N_POSITIONS) * BearoffDB::MAX_ROLLS * sizeof(uint16_t)
               + static_cast<std::streamoff>(BearoffDB::N_POSITIONS) * sizeof(float);
        rw.seekp(gi_offset);
        int bad_gi = BearoffDB::N_POSITIONS;
        rw.write(reinterpret_cast<const char*>(&bad_gi), sizeof(bad_gi));
    }
    require(!db->load(bad_gi_path), "load must fail on out-of-range gammon_index_");
    require(db->is_loaded() && db->identity() == orig_id,
            "failed load with bad gammon_index_ must preserve live state");

    fs::remove_all(tmp_dir);

    // 4. All 4 terminal outcomes (#130).
    Board win_single{};  win_single[24] = -5;
    Board win_gammon{};  win_gammon[24] = -15;
    Board loss_single{}; loss_single[1] = 5;
    Board loss_gammon{}; loss_gammon[1] = 15;

    for (bool post_move : {false, true}) {
        require(db->lookup_probs(win_single, post_move) ==
                std::array<float, NUM_OUTPUTS>{1.0f, 0.0f, 0.0f, 0.0f, 0.0f},
                "WIN_SINGLE terminal lookup mismatch");
        require(db->lookup_probs(win_gammon, post_move) ==
                std::array<float, NUM_OUTPUTS>{1.0f, 1.0f, 0.0f, 0.0f, 0.0f},
                "WIN_GAMMON terminal lookup mismatch");
        require(db->lookup_probs(loss_single, post_move) ==
                std::array<float, NUM_OUTPUTS>{0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
                "LOSS_SINGLE terminal lookup mismatch");
        require(db->lookup_probs(loss_gammon, post_move) ==
                std::array<float, NUM_OUTPUTS>{0.0f, 0.0f, 0.0f, 1.0f, 0.0f},
                "LOSS_GAMMON terminal lookup mismatch");
    }

    // 5. BearoffStrategy::best_move_index on mixed bearoff-entry roll (#132).
    // Base strategy returns a low constant equity (0.10 win -> -0.80 equity) and always
    // picks index 0; BearoffDB returns > 0.30 win (> -0.40 equity) for bearoff hits.
    auto low_base = std::make_shared<ConstantStrategy>(
        std::array<float, NUM_OUTPUTS>{0.10f, 0.0f, 0.0f, 0.0f, 0.0f});
    BearoffStrategy mixed_strat(low_base, db.get());
    Board pre{};
    pre[7] = 1; pre[6] = 1; pre[3] = 2; pre[2] = 2;
    pre[21] = -3; pre[20] = -3; pre[19] = -3;
    std::vector<Board> cands;
    possible_boards(pre, 2, 1, cands);
    bool any_bo = false, any_non_bo = false;
    for (const auto& c : cands) {
        if (db->is_bearoff(c)) any_bo = true;
        else any_non_bo = true;
    }
    require(any_bo && any_non_bo, "mixed bearoff-entry test must have both bearoff and non-bearoff moves");
    const int idx_board = mixed_strat.best_move_index(cands, pre);
    const int idx_race = mixed_strat.best_move_index(cands, true);
    require(db->is_bearoff(cands[idx_board]),
            "BearoffStrategy::best_move_index(board) must select bearoff move on mixed roll");
    require(db->is_bearoff(cands[idx_race]),
            "BearoffStrategy::best_move_index(race) must select bearoff move on mixed roll");
    require(idx_board == idx_race,
            "both BearoffStrategy::best_move_index overloads must agree on mixed roll");
}

void test_rollout_seed_max_uint32() {
    const Board board = make_starting_board();
    auto pubeval = std::make_shared<PubEval>();

    RolloutConfig cfg;
    cfg.n_trials = 36;
    cfg.truncation_depth = 4;
    cfg.decision_ply = 1;
    cfg.n_threads = 1;
    cfg.seed = 0xFFFFFFFFu;

    RolloutStrategy rollout(pubeval, cfg);
    const auto cl = rollout.rollout_position(board);
    require(std::isfinite(cl.equity) && std::isfinite(cl.std_error),
            "rollout_position with seed=0xFFFFFFFFu must produce finite results");

    CubeInfo ci{1, CubeOwner::CENTERED, {0, 0, false}, -1.0f, true, true};
    const auto cf = rollout.cubeful_cube_decision(board, ci);
    require(std::isfinite(cf.nd_equity) && std::isfinite(cf.dt_equity),
            "cubeful_cube_decision with seed=0xFFFFFFFFu must produce finite results");
}

void test_wave2_safety_perf_and_cube_caps() {
    // 1. MultiPlyStrategy empty candidates guard (#135).
    auto pubeval = std::make_shared<PubEval>();
    MultiPlyStrategy mp2(pubeval, 2, MoveFilters::TINY, false, false, 1);
    const Board start = make_starting_board();
    std::vector<Board> empty_cands;
    require(mp2.best_move_index(empty_cands, start) == 0,
            "MultiPlyStrategy::best_move_index must guard empty candidates");

    // 2. NeuralNetwork constructor validation and forward/batch/group float32 parity (#135, #137).
    bool threw_hidden = false;
    try { NeuralNetwork bad_h(0, NN_INPUTS); } catch (const std::invalid_argument&) { threw_hidden = true; }
    require(threw_hidden, "NeuralNetwork must reject n_hidden <= 0");

    bool threw_inputs = false;
    try { NeuralNetwork bad_i(8, 0); } catch (const std::invalid_argument&) { threw_inputs = true; }
    require(threw_inputs, "NeuralNetwork must reject n_inputs <= 0");

    NeuralNetwork nn(40, EXTENDED_CONTACT_INPUTS, 0.1f, 123);
    std::vector<Board> cands;
    possible_boards(start, 3, 1, cands);
    const int n_eval = std::min<int>(8, static_cast<int>(cands.size()));
    require(n_eval >= 4, "need at least 4 candidates for NN parity check");
    std::vector<float> flat(static_cast<size_t>(n_eval) * EXTENDED_CONTACT_INPUTS);
    for (int i = 0; i < n_eval; ++i) {
        auto enc = compute_extended_contact_inputs(cands[i]);
        std::copy(enc.begin(), enc.end(), &flat[static_cast<size_t>(i) * EXTENDED_CONTACT_INPUTS]);
    }
    std::vector<std::array<float, NN_OUTPUTS>> batch_out(n_eval);
    std::vector<std::array<float, NN_OUTPUTS>> group_out(n_eval);
    nn.forward_batch(flat.data(), batch_out.data(), n_eval);
    nn.forward_group(flat.data(), n_eval, group_out.data());
    std::array<float, NN_OUTPUTS> group1_out{};
    nn.forward_group(flat.data(), 1, &group1_out);
    const auto single0 = nn.forward(flat.data());
    for (int k = 0; k < NN_OUTPUTS; ++k) {
        require(std::abs(group1_out[k] - single0[k]) <= 1e-6f,
                "forward_group(count=1) must match forward()");
    }
    for (int i = 0; i < n_eval; ++i) {
        const auto ref = nn.forward(&flat[static_cast<size_t>(i) * EXTENDED_CONTACT_INPUTS]);
        for (int k = 0; k < NN_OUTPUTS; ++k) {
            require(std::abs(batch_out[i][k] - ref[k]) <= 1e-6f,
                    "forward_batch must agree with forward within 1e-6");
            require(std::abs(group_out[i][k] - ref[k]) <= 1e-6f,
                    "forward_group must agree with forward within 1e-6");
        }
    }

    // NaN input guard in fast_sigmoid (must not trigger UBSan static_cast<int>(NaN)).
    std::vector<float> nan_in(EXTENDED_CONTACT_INPUTS, std::numeric_limits<float>::quiet_NaN());
    const auto nan_out = nn.forward(nan_in.data());
    for (float v : nan_out) {
        require(std::isfinite(v) && v >= 0.0f && v <= 1.0f, "NaN input must not produce UB or NaN output");
    }

    // 3. Overflow-safe max_cube_value cap in can_double and cube_is_dead (#138).
    CubeInfo cap3_at_2{2, CubeOwner::CENTERED, {0, 0, false}, -1.0f, false, false, 3};
    require(!can_double(cap3_at_2), "cube_value=2 with max_cube_value=3 must not allow doubling to 4");
    require(cube_is_dead(cap3_at_2), "cube_value=2 with max_cube_value=3 must be dead");
    CubeInfo cap4_at_2{2, CubeOwner::CENTERED, {0, 0, false}, -1.0f, false, false, 4};
    require(can_double(cap4_at_2), "cube_value=2 with max_cube_value=4 must allow doubling to 4");
    require(!cube_is_dead(cap4_at_2), "cube_value=2 with max_cube_value=4 must be live");

    // 4. Strategy::benchmark_min_chunk virtual hook (#139).
    RolloutConfig rcfg;
    rcfg.n_trials = 36;
    rcfg.truncation_depth = 2;
    rcfg.decision_ply = 1;
    rcfg.n_threads = 4;
    RolloutStrategy rollout(pubeval, rcfg);
    require(pubeval->benchmark_min_chunk() == 64, "base Strategy benchmark_min_chunk must be 64");
    require(mp2.benchmark_min_chunk() == 8, "MultiPlyStrategy benchmark_min_chunk must be 8");
    require(rollout.benchmark_min_chunk() == 4, "RolloutStrategy benchmark_min_chunk must be 4");

    // 5. Parallel rollout prefill cancellation (#138).
    rollout.cancel();
    bool cancelled = false;
    try {
        (void)rollout.rollout_position(start);
    } catch (const RolloutCancelled&) {
        cancelled = true;
    }
    require(cancelled, "cancelled parallel rollout must throw RolloutCancelled");
    rollout.reset_cancel();

    // 6. 4-ply cubeful intermediate filter in best_move_index_cubeful_multi (#138).
    Board small{};
    small[2] = 2; small[3] = 1;
    small[23] = -2; small[22] = -1;
    std::vector<Board> small_cands;
    possible_boards(small, 2, 1, small_cands);
    require(small_cands.size() >= 2, "need at least 2 candidates for 4-ply cubeful filter test");
    MultiPlyStrategy mp4(pubeval, 4, MoveFilters::TINY, false, false, 1);
    CubeInfo cubes[2] = {
        CubeInfo{1, CubeOwner::CENTERED, {0, 0, false}, -1.0f, true, true},
        CubeInfo{2, CubeOwner::PLAYER, {2, 1, false}, -1.0f, false, false},
    };
    int picks[2] = {-1, -1};
    mp4.best_move_index_cubeful_multi(small_cands, small, cubes, 2, 0.68f, picks);
    for (int c = 0; c < 2; ++c) {
        require(picks[c] >= 0 && picks[c] < static_cast<int>(small_cands.size()),
                "4-ply cubeful filter must produce valid candidate index");
    }
}

void test_p2_wave_152_153_154_155() {
    auto expect_invalid = [](const std::string& label, auto&& fn) {
        bool threw = false;
        try {
            fn();
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, label + " must throw std::invalid_argument");
    };

    // --- #152: get_match_points honors max_cube_value ---
    {
        float cp_unlim = 0.0f, ocp_unlim = 0.0f;
        float cp_cap2 = 0.0f, ocp_cap2 = 0.0f;
        get_match_points(7, 7, 1, false, 0.2f, 0.01f, 0.2f, 0.01f, cp_unlim, ocp_unlim, 0);
        get_match_points(7, 7, 1, false, 0.2f, 0.01f, 0.2f, 0.01f, cp_cap2, ocp_cap2, 2);
        require(std::abs(cp_cap2 - cp_unlim) > 1e-3f,
                "7a/7a max_cube_value=2 cash point must differ from unlimited");
        // Verify exact dead-2-cube cash point formula: (rDTL - rDP) / (rDTL - rDTW)
        const float rG = 0.2f, rBG = 0.01f;
        const float rDP = get_met_after(7, 7, 1, true, false);
        const float rDTW = (1.0f - rG - rBG) * get_met_after(7, 7, 2, true, false)
                         + rG * get_met_after(7, 7, 4, true, false)
                         + rBG * get_met_after(7, 7, 6, true, false);
        const float rDTL = (1.0f - rG - rBG) * get_met_after(7, 7, 2, false, false)
                         + rG * get_met_after(7, 7, 4, false, false)
                         + rBG * get_met_after(7, 7, 6, false, false);
        const float expected_dead2 = (rDTL - rDP) / (rDTL - rDTW);
        require(std::abs(cp_cap2 - expected_dead2) < 1e-6f,
                "7a/7a max_cube_value=2 must match dead-2-cube Janowski cash point");
        require(std::abs(ocp_cap2 - expected_dead2) < 1e-6f,
                "7a/7a symmetric max_cube_value=2 opp_cp must match player_cp");

        // Auto-redouble suppression at 2a/5a when max_cube_value=2 (cannot auto-redouble to 4)
        float cp_2a5a_unlim = 0.0f, ocp_2a5a_unlim = 0.0f;
        float cp_2a5a_cap2 = 0.0f, ocp_2a5a_cap2 = 0.0f;
        get_match_points(2, 5, 1, false, 0.2f, 0.0f, 0.2f, 0.0f,
                         cp_2a5a_unlim, ocp_2a5a_unlim, 0);
        get_match_points(2, 5, 1, false, 0.2f, 0.0f, 0.2f, 0.0f,
                         cp_2a5a_cap2, ocp_2a5a_cap2, 2);
        require(std::abs(cp_2a5a_cap2 - cp_2a5a_unlim) > 1e-3f,
                "2a/5a max_cube_value=2 must suppress auto-redouble to 4");
    }

    // --- #152: resolve_cube_x enforces cube.is_money() ---
    {
        const Board start = make_starting_board();
        const std::array<float, NUM_OUTPUTS> probs = {0.55f, 0.15f, 0.01f, 0.12f, 0.01f};
        CubeInfo match_default{1, CubeOwner::CENTERED, {7, 7, false}, -1.0f, false, false, 0, -1.0f, 0.0f};
        CubeInfo match_with_cx{1, CubeOwner::CENTERED, {7, 7, false}, -1.0f, false, false, 0, 0.95f, 0.002f};
        auto [pp, op] = pip_counts(start);
        require(resolve_cube_x(probs, match_with_cx, false, pp, op) ==
                resolve_cube_x(probs, match_default, false, pp, op),
                "resolve_cube_x must ignore contact_x in match play");

        auto pubeval = std::make_shared<PubEval>(PubEval::WeightSource::TESAURO);
        clear_cubeful_eval_cache();
        const float eq_default = cubeful_equity_nply(start, match_default, *pubeval, 2, MoveFilters::TINY, 1);
        clear_cubeful_eval_cache();
        const float eq_with_cx = cubeful_equity_nply(start, match_with_cx, *pubeval, 2, MoveFilters::TINY, 1);
        require(eq_with_cx == eq_default,
                "cubeful_equity_nply in match play with contact_x=0.95 must equal contact_x=-1.0 bit-for-bit");

        // --- #174: multi-cube default_x isolation in leaf_from_post_probs ---
        // Slot 0 sets contact_x=0.9; slot 1 uses default cube efficiency (-1.0).
        // Slot 1 must equal single-cube money_default bit-for-bit without
        // inheriting slot 0's contact_x via default_x.
        ConstantStrategy const_strat({0.62f, 0.22f, 0.02f, 0.09f, 0.01f});
        CubeInfo money_with_cx09{1, CubeOwner::CENTERED, {0, 0, false}, -1.0f, true, true, 0, 0.9f, 0.0f};
        CubeInfo money_default{1, CubeOwner::CENTERED, {0, 0, false}, -1.0f, true, true, 0, -1.0f, 0.0f};
        CubeInfo pair_cubes[2] = {money_with_cx09, money_default};
        for (int plies : {1, 2}) {
            clear_cubeful_eval_cache();
            const float single_cx09 = cubeful_equity_nply(start, money_with_cx09, const_strat, plies, MoveFilters::TINY, 1);
            clear_cubeful_eval_cache();
            const float single_default = cubeful_equity_nply(start, money_default, const_strat, plies, MoveFilters::TINY, 1);
            clear_cubeful_eval_cache();
            float multi_out[2] = {0.0f, 0.0f};
            cubeful_equity_nply_multi(start, pair_cubes, 2, const_strat, plies, multi_out, MoveFilters::TINY, 1);
            require(single_cx09 != single_default,
                    "contact_x=0.9 and default must yield distinct money equities");
            require(multi_out[0] == single_cx09,
                    "multi-cube slot 0 must equal single-cube money_with_contact_x_0.9 bit-for-bit");
            require(multi_out[1] == single_default,
                    "multi-cube slot 1 must equal single-cube money_default bit-for-bit (#174)");
        }
    }

    // --- #153: benchmark filter.max_moves and TD training validation ---
    {
        auto pubeval = std::make_shared<PubEval>(PubEval::WeightSource::TESAURO);
        std::vector<PRDecision> decs;
        MoveFilter bad_filter{0, 0.08};
        expect_invalid("score_benchmark_pr max_moves=0", [&] {
            (void)score_benchmark_pr(*pubeval, pubeval.get(), decs, bad_filter, 1);
        });
        MoveFilter neg_filter{-2, 0.08};
        expect_invalid("score_benchmark_pr max_moves=-2", [&] {
            (void)score_benchmark_pr(*pubeval, pubeval.get(), decs, neg_filter, 1);
        });

        // TD training with benchmark_interval=0 must not perform % 0 UB.
        namespace fs = std::filesystem;
        const fs::path tmp_dir = fs::temp_directory_path() / "ng_p2_td_test";
        fs::create_directories(tmp_dir);
        TDTrainConfig td_cfg;
        td_cfg.n_games = 1;
        td_cfg.n_hidden = 4;
        td_cfg.benchmark_interval = 0;
        td_cfg.model_name = "td_zero_interval";
        td_cfg.models_dir = tmp_dir.string();
        const TDTrainResult td_res = td_train(td_cfg);
        require(td_res.games_played == 1, "td_train with benchmark_interval=0 must complete");

        // td_train_gameplan_pair canonical_map bounds & non-canonical target validation.
        GamePlanPairTDTrainConfig pair_cfg;
        pair_cfg.n_games = 0;
        pair_cfg.benchmark_interval = 0;
        pair_cfg.models_dir = tmp_dir.string();
        pair_cfg.model_name = "pair_bad_map";
        pair_cfg.hidden_sizes.fill(4);
        pair_cfg.canonical_map[1] = -1;
        expect_invalid("td_train_gameplan_pair canonical_map=-1", [&] {
            (void)td_train_gameplan_pair(pair_cfg);
        });
        pair_cfg.canonical_map[1] = NUM_PAIR_NNS;
        expect_invalid("td_train_gameplan_pair canonical_map=NUM_PAIR_NNS", [&] {
            (void)td_train_gameplan_pair(pair_cfg);
        });
        // Chained alias (1 -> 2 -> 3) must be rejected.
        pair_cfg.canonical_map[1] = 2;
        pair_cfg.canonical_map[2] = 3;
        expect_invalid("td_train_gameplan_pair chained canonical_map", [&] {
            (void)td_train_gameplan_pair(pair_cfg);
        });
        // Forward alias (1 -> 2 where 2 is canonical) must succeed via 2-pass allocation.
        pair_cfg.canonical_map[1] = 2;
        pair_cfg.canonical_map[2] = 2;
        const TDTrainResult pair_res = td_train_gameplan_pair(pair_cfg);
        require(pair_res.games_played == 0,
                "td_train_gameplan_pair forward alias (canonical > i) must not dereference null");
        fs::remove_all(tmp_dir);
    }

    // --- #154: exact output sigmoid (no ±8 LUT snap) & small-batch forward_group ---
    {
        NeuralNetwork nn(4, 16, 0.0f, 1);
        // Set all hidden weights/biases to 0 -> hidden = 0.5, and set output biases
        // to extreme logits ±10.0f via direct weight save/load or raw construction.
        // Even simpler: zero weights + non-zero inputs tests exact_sigmoid via output bias.
        std::vector<float> zero_in(16, 0.0f);
        namespace fs = std::filesystem;
        const fs::path wpath = fs::temp_directory_path() / "ng_p2_sigmoid.weights";
        {
            std::ofstream out(wpath, std::ios::binary);
            int32_t magic = 0x42474E4E;  // check format? Use save_weights + mutate!
            (void)magic;
        }
        // Use a random network with large init eps so output logits exceed ±8,
        // and verify forward vs forward_group(m=2,3,4,8) parity AND no snap to 1.0/0.0.
        NeuralNetwork nn_big(16, 196, 1.5f, 77);
        std::vector<float> batch_in(8 * 196, 0.0f);
        for (int b = 0; b < 8; ++b) {
            batch_in[b * 196 + b] = 1.0f;
            batch_in[b * 196 + 20 + b] = 0.5f;
        }
        for (int m : {2, 3, 4, 8}) {
            std::vector<std::array<float, NN_OUTPUTS>> grp(m);
            nn_big.forward_group(batch_in.data(), m, grp.data());
            for (int b = 0; b < m; ++b) {
                const auto ref = nn_big.forward(batch_in.data() + b * 196);
                for (int o = 0; o < NN_OUTPUTS; ++o) {
                    require(std::abs(grp[b][o] - ref[o]) <= 1e-6f,
                            "forward_group(m=" + std::to_string(m) + ") must match forward()");
                }
            }
        }
        // Exact sigmoid check: save weights, set output[0] bias = +10.0f, output[1] bias = -10.0f.
        NeuralNetwork nn_ext(1, 4, 0.0f, 1);
        require(nn_ext.save_weights(wpath.string()), "save_weights must succeed");
        {
            // Weight file format: [uint32 n_hidden][uint32 n_inputs][hidden_weights][output_weights]
            std::fstream f(wpath, std::ios::binary | std::ios::in | std::ios::out);
            f.seekp(0, std::ios::end);
            const auto sz = f.tellp();
            // Last 5 * (1 + 1) = 10 floats are output_weights_ (row-major [5 x 2], bias at col 1).
            const std::streamoff out_off = static_cast<std::streamoff>(sz) - static_cast<std::streamoff>(10 * sizeof(float));
            float ow[10] = {0.0f, 10.0f, 0.0f, -10.0f, 0.0f, 0.0f, 0.0f, 8.5f, 0.0f, -8.5f};
            f.seekp(out_off);
            f.write(reinterpret_cast<const char*>(ow), sizeof(ow));
        }
        require(nn_ext.load_weights(wpath.string()), "load_weights must succeed");
        fs::remove(wpath);
        const float z4[4] = {0, 0, 0, 0};
        const auto ext_out = nn_ext.forward(z4);
        const float sig_p10 = 1.0f / (1.0f + std::exp(-10.0f));
        const float sig_m10 = 1.0f / (1.0f + std::exp(10.0f));
        require(ext_out[0] < 1.0f && std::abs(ext_out[0] - sig_p10) < 1e-6f,
                "exact output sigmoid(+10) must not clamp to 1.0");
        require(ext_out[1] > 0.0f && std::abs(ext_out[1] - sig_m10) < 1e-6f,
                "exact output sigmoid(-10) must not clamp to 0.0");
    }

    // --- #155: C-ABI facade smoke test ---
    {
        require(neongammon_abi_version() == NEONGAMMON_C_ABI_VERSION,
                "neongammon_abi_version must match header macro");
        require(ng_status_string(NG_OK) != nullptr, "ng_status_string(NG_OK) must be non-null");
        require(ng_engine_create_pubeval(nullptr) == NG_ERR_NULL_ARG,
                "ng_engine_create_pubeval(nullptr) must return NG_ERR_NULL_ARG");

        ng_engine_t* eng = nullptr;
        require(ng_engine_create_pubeval(&eng) == NG_OK && eng != nullptr,
                "ng_engine_create_pubeval must succeed");

        const Board start = make_starting_board();
        int32_t raw_board[26];
        for (int i = 0; i < 26; ++i) raw_board[i] = static_cast<int32_t>(start[i]);

        ng_cube_info_t cube{};
        cube.cube_value = 1;
        cube.owner = NG_CUBE_CENTERED;
        cube.away1 = 0;
        cube.away2 = 0;
        cube.is_crawford = 0;
        cube.jacoby = 1;
        cube.beaver = 1;
        cube.max_cube_value = 0;
        cube.contact_x = -1.0f;
        cube.contact_x_pip_slope = 0.0f;

        ng_eval_result_t eval_res{};
        require(ng_eval_position(eng, raw_board, &cube, 0, &eval_res) == NG_ERR_INVALID_ARG,
                "ng_eval_position with plies=0 must return NG_ERR_INVALID_ARG");
        require(ng_eval_position(eng, raw_board, &cube, 1, &eval_res) == NG_OK,
                "ng_eval_position(1-ply) must return NG_OK");
        require(std::isfinite(eval_res.cubeless_equity) && std::isfinite(eval_res.cubeful_equity),
                "ng_eval_position equities must be finite");
        for (int i = 0; i < 5; ++i) {
            require(eval_res.probs[i] >= 0.0f && eval_res.probs[i] <= 1.0f,
                    "ng_eval_position probs must be in [0, 1]");
        }

        ng_cube_decision_t cd{};
        require(ng_cube_decision(eng, raw_board, &cube, 1, &cd) == NG_OK,
                "ng_cube_decision(1-ply) must return NG_OK");
        require(std::isfinite(cd.equity_nd) && std::isfinite(cd.equity_dt) &&
                std::isfinite(cd.equity_dp) && std::isfinite(cd.optimal_equity),
                "ng_cube_decision equities must be finite");

        cube.cube_value = 3;
        require(ng_cube_decision(eng, raw_board, &cube, 1, &cd) == NG_ERR_INVALID_ARG,
                "ng_cube_decision with invalid cube_value=3 must return NG_ERR_INVALID_ARG");

        // --- #174: C-ABI input validation for all 4 invalid-input classes ---
        auto make_valid_cube = []() {
            ng_cube_info_t c{};
            c.cube_value = 1;
            c.owner = NG_CUBE_CENTERED;
            c.away1 = 0;
            c.away2 = 0;
            c.is_crawford = 0;
            c.jacoby = 1;
            c.beaver = 1;
            c.max_cube_value = 0;
            c.contact_x = -1.0f;
            c.contact_x_pip_slope = 0.0f;
            return c;
        };
        auto expect_c_invalid = [&](const std::string& label, const int32_t b[26], const ng_cube_info_t& c) {
            require(ng_eval_position(eng, b, &c, 1, &eval_res) == NG_ERR_INVALID_ARG,
                    "ng_eval_position must reject " + label);
            require(ng_cube_decision(eng, b, &c, 1, &cd) == NG_ERR_INVALID_ARG,
                    "ng_cube_decision must reject " + label);
        };

        // 1. Invalid boards (negative bar counts, >15 checkers per side, all-zero board).
        {
            const ng_cube_info_t valid_c = make_valid_cube();
            int32_t neg_opp_bar[26];
            std::copy(raw_board, raw_board + 26, neg_opp_bar);
            neg_opp_bar[0] = -1;
            expect_c_invalid("negative board[0]", neg_opp_bar, valid_c);

            int32_t neg_mover_bar[26];
            std::copy(raw_board, raw_board + 26, neg_mover_bar);
            neg_mover_bar[25] = -1;
            expect_c_invalid("negative board[25]", neg_mover_bar, valid_c);

            int32_t too_many_mover[26]{};
            too_many_mover[6] = 16;
            too_many_mover[19] = -15;
            expect_c_invalid(">15 mover checkers", too_many_mover, valid_c);

            int32_t too_many_opp[26]{};
            too_many_opp[6] = 15;
            too_many_opp[19] = -16;
            expect_c_invalid(">15 opponent checkers", too_many_opp, valid_c);

            int32_t empty_board[26]{};
            expect_c_invalid("all-zero board", empty_board, valid_c);
        }

        // 2. Invalid Crawford contexts.
        {
            ng_cube_info_t c_money_craw = make_valid_cube();
            c_money_craw.is_crawford = 1;
            expect_c_invalid("money play with is_crawford=1", raw_board, c_money_craw);

            ng_cube_info_t c_neither_1away = make_valid_cube();
            c_neither_1away.away1 = 3;
            c_neither_1away.away2 = 3;
            c_neither_1away.is_crawford = 1;
            expect_c_invalid("away1!=1 && away2!=1 with is_crawford=1", raw_board, c_neither_1away);

            ng_cube_info_t c_craw_cv2 = make_valid_cube();
            c_craw_cv2.away1 = 3;
            c_craw_cv2.away2 = 1;
            c_craw_cv2.cube_value = 2;
            c_craw_cv2.is_crawford = 1;
            expect_c_invalid("cube_value!=1 with is_crawford=1", raw_board, c_craw_cv2);

            ng_cube_info_t c_craw_owned = make_valid_cube();
            c_craw_owned.away1 = 3;
            c_craw_owned.away2 = 1;
            c_craw_owned.owner = NG_CUBE_PLAYER;
            c_craw_owned.is_crawford = 1;
            expect_c_invalid("non-centered cube with is_crawford=1", raw_board, c_craw_owned);

            ng_cube_info_t c_craw_ok = make_valid_cube();
            c_craw_ok.away1 = 3;
            c_craw_ok.away2 = 1;
            c_craw_ok.is_crawford = 1;
            require(ng_cube_decision(eng, raw_board, &c_craw_ok, 1, &cd) == NG_OK,
                    "valid Crawford context must succeed");
        }

        // 3. Invalid max_cube_value.
        {
            ng_cube_info_t c_neg_cap = make_valid_cube();
            c_neg_cap.max_cube_value = -2;
            expect_c_invalid("negative max_cube_value", raw_board, c_neg_cap);

            ng_cube_info_t c_non_pow2_cap = make_valid_cube();
            c_non_pow2_cap.max_cube_value = 3;
            expect_c_invalid("non-power-of-2 max_cube_value=3", raw_board, c_non_pow2_cap);

            ng_cube_info_t c_cap_lt_cv = make_valid_cube();
            c_cap_lt_cv.cube_value = 4;
            c_cap_lt_cv.max_cube_value = 2;
            expect_c_invalid("0 < max_cube_value < cube_value", raw_board, c_cap_lt_cv);
        }

        // 4. Non-finite contact_x / contact_x_pip_slope.
        {
            const float nan_f = std::numeric_limits<float>::quiet_NaN();
            const float inf_f = std::numeric_limits<float>::infinity();
            for (float bad_f : {nan_f, inf_f, -inf_f}) {
                ng_cube_info_t c_bad_cx = make_valid_cube();
                c_bad_cx.contact_x = bad_f;
                expect_c_invalid("non-finite contact_x", raw_board, c_bad_cx);

                ng_cube_info_t c_bad_slope = make_valid_cube();
                c_bad_slope.contact_x_pip_slope = bad_f;
                expect_c_invalid("non-finite contact_x_pip_slope", raw_board, c_bad_slope);
            }
        }

        ng_engine_destroy(eng);
        ng_engine_destroy(nullptr);
    }
}

} // namespace

int main(int argc, char** argv) {
    init_escape_tables();

    std::string bearoff_path;
    if (argc > 1) {
        bearoff_path = argv[1];
    } else {
        namespace fs = std::filesystem;
        const auto from_file = fs::path(__FILE__).parent_path().parent_path().parent_path()
                               / "data" / "bearoff_1sided.db";
        if (fs::exists(from_file)) {
            bearoff_path = from_file.string();
        } else if (fs::exists("data/bearoff_1sided.db")) {
            bearoff_path = "data/bearoff_1sided.db";
        }
    }

    test_shared_pos_cache_abandonment_and_probing();
    if (!bearoff_path.empty()) {
        test_multipy_set_bearoff_db_detach_and_swap(bearoff_path);
        test_bearoff_concurrent_indexing(bearoff_path);
        test_bearoff_db_safety_and_terminal_gammon(bearoff_path);
    } else {
        throw std::runtime_error("bearoff_1sided.db not found; pass its path as argv[1]");
    }
    test_routed_strategy_small_manifest_and_pin_bounds();
    test_neural_network_inputs_above_256();
    test_budget_forwarding_and_cache_raii();
    test_two_ply_details_weighted_average(bearoff_path);
    test_cube_nply_multi_bounds();
    test_dead_cube_efficiency_skip_predicates_and_eval();
    test_cube_value_validation();
    test_rollout_seed_max_uint32();
    test_wave2_safety_perf_and_cube_caps();
    test_p2_wave_152_153_154_155();

    std::cout << "test_native_core: all 14 test groups passed\n";
    return 0;
}
