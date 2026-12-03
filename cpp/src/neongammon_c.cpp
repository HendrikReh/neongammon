// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
//
// C-ABI facade implementation wrapping the C++ NeonGammon core.
#include "bgbot/neongammon_c.h"
#include "bgbot/board.h"
#include "bgbot/cube.h"
#include "bgbot/encoding.h"
#include "bgbot/match_equity.h"
#include "bgbot/neural_net.h"
#include "bgbot/pubeval.h"
#include "bgbot/strategy.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <ios>
#include <memory>
#include <stdexcept>

struct ng_engine {
    std::shared_ptr<bgbot::Strategy> strategy;
};

namespace {

bgbot::Board to_board(const int32_t raw[26]) {
    if (raw[0] < 0 || raw[25] < 0) {
        throw std::invalid_argument("bar checker counts must be >= 0");
    }
    int64_t mover_checkers = raw[25];
    int64_t opp_checkers = raw[0];
    bgbot::Board b{};
    b[0] = static_cast<int>(raw[0]);
    b[25] = static_cast<int>(raw[25]);
    for (int i = 1; i <= 24; ++i) {
        if (raw[i] > 0) {
            mover_checkers += static_cast<int64_t>(raw[i]);
        } else if (raw[i] < 0) {
            opp_checkers -= static_cast<int64_t>(raw[i]);
        }
        b[i] = static_cast<int>(raw[i]);
    }
    if (mover_checkers > 15 || opp_checkers > 15) {
        throw std::invalid_argument("each side may have at most 15 checkers");
    }
    if (mover_checkers == 0 && opp_checkers == 0) {
        throw std::invalid_argument("board cannot have 0 checkers for both sides");
    }
    return b;
}

bgbot::CubeInfo to_cube_info(const ng_cube_info_t& c) {
    bgbot::validate_cube_value(c.cube_value);
    bgbot::validate_met_away_scores(c.away1, c.away2);
    if (c.owner < NG_CUBE_CENTERED || c.owner > NG_CUBE_OPPONENT) {
        throw std::invalid_argument("invalid cube owner");
    }
    if (c.max_cube_value < 0) {
        throw std::invalid_argument("max_cube_value must be >= 0");
    }
    if (c.max_cube_value > 0 &&
        ((c.max_cube_value & (c.max_cube_value - 1)) != 0 ||
         c.max_cube_value < c.cube_value)) {
        throw std::invalid_argument(
            "max_cube_value must be 0 or a power of 2 >= cube_value");
    }
    if (c.is_crawford != 0) {
        if (c.away1 <= 0 || c.away2 <= 0 ||
            (c.away1 != 1 && c.away2 != 1) ||
            c.cube_value != 1 ||
            c.owner != NG_CUBE_CENTERED) {
            throw std::invalid_argument("invalid Crawford context");
        }
    }
    if (!std::isfinite(c.contact_x) || !std::isfinite(c.contact_x_pip_slope)) {
        throw std::invalid_argument("contact_x and contact_x_pip_slope must be finite");
    }
    bgbot::CubeInfo ci;
    ci.cube_value = c.cube_value;
    switch (c.owner) {
        case NG_CUBE_CENTERED: ci.owner = bgbot::CubeOwner::CENTERED; break;
        case NG_CUBE_PLAYER:   ci.owner = bgbot::CubeOwner::PLAYER;   break;
        case NG_CUBE_OPPONENT: ci.owner = bgbot::CubeOwner::OPPONENT; break;
        default: throw std::invalid_argument("invalid cube owner");
    }
    ci.match = bgbot::MatchInfo{c.away1, c.away2, c.is_crawford != 0};
    const bool money = ci.is_money();
    ci.jacoby = money && (c.jacoby != 0);
    ci.beaver = money && (c.beaver != 0);
    ci.max_cube_value = c.max_cube_value;
    ci.contact_x = c.contact_x;
    ci.contact_x_pip_slope = c.contact_x_pip_slope;
    return ci;
}

}  // namespace

extern "C" {

uint32_t neongammon_abi_version(void) {
    return NEONGAMMON_C_ABI_VERSION;
}

const char* ng_status_string(ng_status_t status) {
    switch (status) {
        case NG_OK:              return "ok";
        case NG_ERR_NULL_ARG:    return "null argument";
        case NG_ERR_INVALID_ARG: return "invalid argument";
        case NG_ERR_IO:          return "i/o error";
        case NG_ERR_INTERNAL:    return "internal error";
        default:                 return "unknown error";
    }
}

ng_status_t ng_engine_create_pubeval(ng_engine_t** out_engine) {
    if (!out_engine) return NG_ERR_NULL_ARG;
    *out_engine = nullptr;
    try {
        bgbot::init_escape_tables();
        auto handle = std::make_unique<ng_engine>();
        handle->strategy = std::make_shared<bgbot::PubEval>(
            bgbot::PubEval::WeightSource::TESAURO);
        *out_engine = handle.release();
        return NG_OK;
    } catch (const std::invalid_argument&) {
        return NG_ERR_INVALID_ARG;
    } catch (...) {
        return NG_ERR_INTERNAL;
    }
}

ng_status_t ng_engine_create_nn(const char* weights_path,
                                int32_t n_hidden,
                                int32_t n_inputs,
                                ng_engine_t** out_engine) {
    if (!weights_path || !out_engine) return NG_ERR_NULL_ARG;
    *out_engine = nullptr;
    try {
        if (n_hidden <= 0 || n_inputs <= 0) return NG_ERR_INVALID_ARG;
        bgbot::init_escape_tables();
        auto nn = std::make_shared<bgbot::NeuralNetwork>(n_hidden, n_inputs);
        if (!nn->load_weights(weights_path)) {
            return NG_ERR_IO;
        }
        auto handle = std::make_unique<ng_engine>();
        handle->strategy = std::make_shared<bgbot::NNStrategy>(std::move(nn));
        *out_engine = handle.release();
        return NG_OK;
    } catch (const std::invalid_argument&) {
        return NG_ERR_INVALID_ARG;
    } catch (const std::ios_base::failure&) {
        return NG_ERR_IO;
    } catch (...) {
        return NG_ERR_INTERNAL;
    }
}

void ng_engine_destroy(ng_engine_t* engine) {
    delete engine;
}

ng_status_t ng_eval_position(const ng_engine_t* engine,
                             const int32_t board[26],
                             const ng_cube_info_t* cube,
                             int32_t plies,
                             ng_eval_result_t* out_result) {
    if (!engine || !engine->strategy || !board || !cube || !out_result) {
        return NG_ERR_NULL_ARG;
    }
    if (plies < 1) {
        return NG_ERR_INVALID_ARG;
    }
    try {
        const bgbot::Board b = to_board(board);
        const bgbot::CubeInfo ci = to_cube_info(*cube);
        const auto res = bgbot::cubeful_probs_and_equity_nply(
            b, ci, *engine->strategy, plies);
        std::copy(res.probs.begin(), res.probs.end(), out_result->probs);
        out_result->cubeless_equity = bgbot::cubeless_equity(res.probs);
        out_result->cubeful_equity = res.equity;
        return NG_OK;
    } catch (const std::invalid_argument&) {
        return NG_ERR_INVALID_ARG;
    } catch (...) {
        return NG_ERR_INTERNAL;
    }
}

ng_status_t ng_cube_decision(const ng_engine_t* engine,
                             const int32_t board[26],
                             const ng_cube_info_t* cube,
                             int32_t plies,
                             ng_cube_decision_t* out_decision) {
    if (!engine || !engine->strategy || !board || !cube || !out_decision) {
        return NG_ERR_NULL_ARG;
    }
    if (plies < 1) {
        return NG_ERR_INVALID_ARG;
    }
    try {
        const bgbot::Board b = to_board(board);
        const bgbot::CubeInfo ci = to_cube_info(*cube);
        const bgbot::CubeDecision cd = bgbot::cube_decision_nply(
            b, ci, *engine->strategy, plies);
        out_decision->equity_nd = cd.equity_nd;
        out_decision->equity_dt = cd.equity_dt;
        out_decision->equity_dt_unbeavered = cd.equity_dt_unbeavered;
        out_decision->equity_dp = cd.equity_dp;
        out_decision->optimal_equity = cd.optimal_equity;
        out_decision->should_double = cd.should_double ? 1 : 0;
        out_decision->should_take = cd.should_take ? 1 : 0;
        out_decision->is_beaver = cd.is_beaver ? 1 : 0;
        return NG_OK;
    } catch (const std::invalid_argument&) {
        return NG_ERR_INVALID_ARG;
    } catch (...) {
        return NG_ERR_INTERNAL;
    }
}

}  // extern "C"
