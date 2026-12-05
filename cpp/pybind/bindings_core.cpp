// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
#include "bindings_common.h"
#include <pybind11/numpy.h>
#include <limits>
#include <optional>
#include "move_arrays.h"
#include "bgbot/analyzer_session.h"
#include "bgbot/board.h"
#include "bgbot/moves.h"
#include "bgbot/pubeval.h"
#include "bgbot/game.h"
#include "bgbot/encoding.h"
#include "bgbot/neural_net.h"
#include "bgbot/multipy.h"
#include "bgbot/bearoff.h"

namespace bgbot::python {

std::shared_ptr<Strategy> make_strategy_from_type(
    const std::string& strategy_type,
    const std::vector<std::string>& weight_paths,
    const std::vector<int>& hidden_sizes)
{
    if (strategy_type == "5nn")
        return std::make_shared<GamePlanStrategy>(weight_paths, hidden_sizes);
    if (strategy_type == "pair")
        return std::make_shared<GamePlanPairStrategy>(weight_paths, hidden_sizes);
    if (strategy_type == "backgame_pair")
        return std::make_shared<BackgameAwarePairStrategy>(weight_paths, hidden_sizes);
    if (strategy_type == "backgame_pair_phased")
        return std::make_shared<BackgameAwarePairStrategy>(weight_paths, hidden_sizes, true);
    throw std::invalid_argument("Unknown strategy type: " + strategy_type +
        ". Valid types: 5nn, pair, backgame_pair, backgame_pair_phased");
}

namespace {

// Benchmark PR: parse decision dicts ('board', 'dice', 'candidates',
// 'rollout_equities') from Python.
std::vector<PRDecision> pr_decisions_from_py(py::list decisions_py) {
    std::vector<PRDecision> decisions;
    decisions.reserve(decisions_py.size());
    for (auto item : decisions_py) {
        PRDecision dec;
        auto d = item.cast<py::dict>();
        dec.board = list_to_board(d["board"].cast<std::vector<int>>());
        auto dice = d["dice"].cast<std::vector<int>>();
        if (dice.size() != 2) {
            throw std::invalid_argument("dice must contain exactly 2 elements");
        }
        validate_die(dice[0]);
        validate_die(dice[1]);
        dec.die1 = dice[0];
        dec.die2 = dice[1];
        auto cands = d["candidates"].cast<std::vector<std::vector<int>>>();
        for (auto& c : cands) {
            dec.candidates.push_back(list_to_board(c));
        }
        dec.rollout_equities = d["rollout_equities"].cast<std::vector<double>>();
        if (dec.rollout_equities.size() != dec.candidates.size()) {
            throw std::invalid_argument("rollout_equities must match candidates length");
        }
        decisions.push_back(std::move(dec));
    }
    return decisions;
}

// Benchmark PR: overall and per-plan results as a Python dict.
py::dict pr_result_to_py(const PRResult& result) {
    py::dict out;
    out["overall_pr"] = result.overall_pr();
    out["total_decisions"] = result.total_decisions();
    out["total_error"] = result.total_error();
    out["n_outside"] = result.n_outside;
    out["n_skipped"] = result.n_skipped;
    py::dict gp_pr, gp_n, gp_n_err;
    const char* gp_names[] = {"purerace", "racing", "attacking", "priming", "anchoring"};
    for (int i = 0; i < 5; ++i) {
        gp_pr[gp_names[i]] = result.gp_pr(i);
        gp_n[gp_names[i]] = result.gp_n_decisions[i];
        gp_n_err[gp_names[i]] = result.gp_n_with_error[i];
    }
    out["per_plan_pr"] = gp_pr;
    out["per_plan_n"] = gp_n;
    out["per_plan_n_with_error"] = gp_n_err;
    return out;
}

py::dict evaluate_board_dict(const Strategy& strat,
                                    const std::vector<int>& board,
                                    const std::vector<int>& pre_move_board) {
    auto b = list_to_board(board);
    auto pmb = list_to_board(pre_move_board);
    std::array<float, NUM_OUTPUTS> probs;
    {
        py::gil_scoped_release release;
        probs = strat.evaluate_probs(b, pmb);
        clamp_probs_to_board(probs, b);
    }
    double eq = NeuralNetwork::compute_equity(probs);
    py::dict result;
    result["probs"] = probs;
    result["equity"] = eq;
    return result;
}

} // namespace

void bind_core(py::module_& m) {
    // --- ScenarioSet (preferred for large benchmark sets) ---
    py::class_<ScenarioSet, std::shared_ptr<ScenarioSet>>(m, "ScenarioSet")
        .def(py::init<>())
        .def("reserve", &ScenarioSet::reserve)
        .def("size", &ScenarioSet::size)
        .def("add", &ScenarioSet::add,
             py::arg("start_board"), py::arg("die1"), py::arg("die2"),
             py::arg("ranked_boards"), py::arg("ranked_errors"))
        .def("__len__", &ScenarioSet::size);

    // --- BenchmarkResult ---
    py::class_<BenchmarkResult>(m, "BenchmarkResult")
        .def(py::init<>())
        .def_readonly("total_error", &BenchmarkResult::total_error)
        .def_readonly("count", &BenchmarkResult::count)
        .def("score", &BenchmarkResult::score);

    // --- PubEval ---
    py::enum_<PubEval::WeightSource>(m, "PubEvalWeights")
        .value("TESAURO", PubEval::WeightSource::TESAURO);

    py::class_<PubEval>(m, "PubEval")
        .def(py::init<PubEval::WeightSource>(),
             py::arg("weights") = PubEval::WeightSource::TESAURO);

    // --- Game simulation ---
    py::class_<GameStats>(m, "GameStats")
        .def_readonly("n_games", &GameStats::n_games)
        .def_readonly("p1_wins", &GameStats::p1_wins)
        .def_readonly("p1_gammons", &GameStats::p1_gammons)
        .def_readonly("p1_backgammons", &GameStats::p1_backgammons)
        .def_readonly("p2_wins", &GameStats::p2_wins)
        .def_readonly("p2_gammons", &GameStats::p2_gammons)
        .def_readonly("p2_backgammons", &GameStats::p2_backgammons)
        .def("avg_ppg", &GameStats::avg_ppg);

    // --- NeuralNetwork ---
    py::class_<NeuralNetwork, std::shared_ptr<NeuralNetwork>>(m, "NeuralNetwork")
        .def(py::init<int, int, float, uint32_t>(),
             py::arg("n_hidden") = 120,
             py::arg("n_inputs") = NN_INPUTS,
             py::arg("eps") = 0.1f,
             py::arg("seed") = 42)
        .def("save_weights", &NeuralNetwork::save_weights,
             py::arg("filepath"), py::arg("versioned") = false)
        .def("load_weights", &NeuralNetwork::load_weights)
        .def("n_hidden", &NeuralNetwork::n_hidden)
        .def("n_inputs", &NeuralNetwork::n_inputs)
        .def("_get_weights", [](const NeuralNetwork& nn) {
            py::array_t<float> hidden({nn.n_hidden(), nn.n_inputs() + 1});
            py::array_t<float> output({NN_OUTPUTS, nn.n_hidden() + 1});
            const auto& hidden_weights = nn.hidden_weights();
            const auto& output_weights = nn.output_weights();
            std::copy(hidden_weights.begin(), hidden_weights.end(), hidden.mutable_data());
            std::copy(output_weights.begin(), output_weights.end(), output.mutable_data());
            return py::make_tuple(hidden, output);
        })
        .def_static("compute_equity", &NeuralNetwork::compute_equity);

    // --- NNStrategy ---
    py::class_<NNStrategy>(m, "NNStrategy")
        .def(py::init([](std::shared_ptr<NeuralNetwork> nn) {
            return NNStrategy(require_non_null(nn, "nn"));
        }), py::arg("nn"))
        .def(py::init<const std::string&, int, int>(),
             py::arg("weights_path"),
             py::arg("n_hidden") = 120,
             py::arg("n_inputs") = NN_INPUTS)
        .def("evaluate_board", [](NNStrategy& self,
                                   const std::vector<int>& board,
                                   const std::vector<int>& pre_move_board) {
            return evaluate_board_dict(self, board, pre_move_board);
        }, "Evaluate board, returns probs and equity",
           py::arg("board"), py::arg("pre_move_board"));

    // --- MultiNNStrategy ---
    py::class_<MultiNNStrategy>(m, "MultiNNStrategy")
        .def(py::init<const std::string&, const std::string&, int>(),
             py::arg("contact_weights"),
             py::arg("race_weights"),
             py::arg("n_hidden") = 120)
        .def(py::init<const std::string&, const std::string&, const std::string&, int>(),
             py::arg("contact_weights"),
             py::arg("crashed_weights"),
             py::arg("race_weights"),
             py::arg("n_hidden") = 120)
        .def(py::init<const std::string&, const std::string&, const std::string&, int, int, int>(),
             py::arg("contact_weights"),
             py::arg("crashed_weights"),
             py::arg("race_weights"),
             py::arg("n_hidden_contact"),
             py::arg("n_hidden_crashed"),
             py::arg("n_hidden_race"))
        .def("evaluate_board", [](MultiNNStrategy& self,
                                   const std::vector<int>& board,
                                   const std::vector<int>& pre_move_board) {
            return evaluate_board_dict(self, board, pre_move_board);
        }, "Evaluate board, returns probs and equity",
           py::arg("board"), py::arg("pre_move_board"));

    // --- Benchmark scoring with NNStrategy ---
    m.def("score_benchmarks_nn", [](const ScenarioSet& ss,
                                     const std::string& weights_path,
                                     int n_hidden,
                                     int n_inputs,
                                     int n_threads) {
        NNStrategy strat(weights_path, n_hidden, n_inputs);
        py::gil_scoped_release release;
        return score_benchmarks(strat, ss.scenarios, n_threads);
    }, "Score benchmark scenarios using NN strategy",
       py::arg("scenarios"),
       py::arg("weights_path"),
       py::arg("n_hidden") = 120,
       py::arg("n_inputs") = 196,
       py::arg("n_threads") = 0);

    // The MLX trainer already has the two bias-augmented matrices on the host.
    m.def("_score_benchmarks_nn_arrays", [](
        const ScenarioSet& ss,
        const py::array_t<float, py::array::c_style | py::array::forcecast>& hidden,
        const py::array_t<float, py::array::c_style | py::array::forcecast>& output,
        int n_threads
    ) {
        if (hidden.ndim() != 2 || output.ndim() != 2) {
            throw py::value_error("hidden and output weights must be matrices");
        }
        const auto n_hidden = hidden.shape(0);
        const auto n_inputs = hidden.shape(1) - 1;
        if ((n_inputs != NN_INPUTS && n_inputs != EXTENDED_CONTACT_INPUTS)
            || n_hidden < 1 || n_hidden > std::numeric_limits<int>::max() / (n_inputs + 1)
            || output.shape(0) != NN_OUTPUTS || output.shape(1) != n_hidden + 1) {
            throw py::value_error("invalid benchmark network weight shapes");
        }
        auto nn = std::make_shared<NeuralNetwork>(static_cast<int>(n_hidden),
                                                  static_cast<int>(n_inputs));
        std::copy_n(hidden.data(), hidden.size(), nn->hidden_weights().begin());
        std::copy_n(output.data(), output.size(), nn->output_weights().begin());
        NNStrategy strat(std::move(nn));
        py::gil_scoped_release release;
        return score_benchmarks(strat, ss.scenarios, n_threads);
    }, "Score benchmark scenarios directly from weight matrices",
       py::arg("scenarios"), py::arg("hidden"), py::arg("output"),
       py::arg("n_threads") = 0);

    // --- Strategy base class (for polymorphic dispatch in unified bindings) ---
    py::class_<Strategy, std::shared_ptr<Strategy>>(m, "Strategy")
        .def("evaluate_board", [](Strategy& self,
                                   const std::vector<int>& board,
                                   const std::vector<int>& pre_move_board) {
            return evaluate_board_dict(self, board, pre_move_board);
        }, "Evaluate post-move board, returns probs and equity (polymorphic).",
           py::arg("board"), py::arg("pre_move_board"));

    // --- GamePlanStrategy ---
    py::class_<GamePlanStrategy, Strategy, std::shared_ptr<GamePlanStrategy>>(m, "GamePlanStrategy")
        .def(py::init<const std::string&, const std::string&,
                      const std::string&, const std::string&,
                      const std::string&,
                      int, int, int, int, int>(),
             py::arg("purerace_weights"),
             py::arg("racing_weights"),
             py::arg("attacking_weights"),
             py::arg("priming_weights"),
             py::arg("anchoring_weights"),
             py::arg("n_hidden_purerace") = 80,
             py::arg("n_hidden_racing") = 120,
             py::arg("n_hidden_attacking") = 120,
             py::arg("n_hidden_priming") = 120,
             py::arg("n_hidden_anchoring") = 120)
        .def("evaluate_board", [](GamePlanStrategy& self,
                                   const std::vector<int>& board,
                                   const std::vector<int>& pre_move_board) {
            return evaluate_board_dict(self, board, pre_move_board);
        }, "Evaluate board at 1-ply (raw NN), returns probs and equity",
           py::arg("board"), py::arg("pre_move_board"));

    // --- Encoding utilities for testing/validation ---
    m.def("is_race", [](const std::vector<int>& board) {
        return is_race(list_to_board(board));
    });
    m.def("is_crashed", [](const std::vector<int>& board) {
        return is_crashed(list_to_board(board));
    });
    m.def("classify_position", [](const std::vector<int>& board) {
        auto b = list_to_board(board);
        PosType pt = classify_position(b);
        switch (pt) {
            case PosType::CONTACT: return std::string("contact");
            case PosType::CRASHED: return std::string("crashed");
            case PosType::RACE: return std::string("race");
            default: return std::string("unknown");
        }
    });
    m.def("classify_game_plan", [](const std::vector<int>& board) {
        auto b = list_to_board(board);
        GamePlan gp = classify_game_plan(b);
        return std::string(game_plan_name(gp));
    });
    m.def("backgame_category", [](const std::vector<int>& board) {
        auto b = list_to_board(board);
        switch (backgame_category(b)) {
            case BackgameCategory::DEEP: return std::string("deep");
            case BackgameCategory::MIDDLE: return std::string("middle");
            case BackgameCategory::DOUBLE_ANCHOR: return std::string("double");
            default: return std::string("none");
        }
    }, "Stage 11 backgame category of the position (either side): 'deep' "
       "(21/31/32), 'middle' (41/42/51/52), 'double' (43/53/54), or 'none'. "
       "Applies Stage 9's backgame detection first.",
       py::arg("board"));
    m.def("containment_category", [](const std::vector<int>& board) {
        return containment_category(list_to_board(board));
    }, "True when the position is a containment game (either side the "
       "escaper): the escaper has >= 3 checkers off and 1-3 stragglers that a "
       "container checker can still hit. See scripts/containment_rule.py.",
       py::arg("board"));
    m.def("snake_category", [](const std::vector<int>& board) {
        return snake_category(list_to_board(board));
    }, "True when the position is a snake (either side the holder): a run of "
       ">= 4 consecutive made points on the opponent's half of the board "
       "trapping >= 1 straggler while the opponent has >= 10 checkers home. "
       "See scripts/snake_rule.py.",
       py::arg("board"));
    m.def("massive_category", [](const std::vector<int>& board) {
        return massive_category(list_to_board(board));
    }, "True when the position is a massive back game (either side the "
       "holder): >= 3 anchors in the opponent's home board, or >= 2 anchors "
       "and >= 7 checkers back, behind on pips; never a containment game or a "
       "snake. The benchmark's 'massive backgame' family filter.",
       py::arg("board"));
    m.def("backgame_phase", [](const std::vector<int>& board) {
        auto b = list_to_board(board);
        switch (backgame_phase(b)) {
            case BackgamePhase::WAITING: return std::string("waiting");
            case BackgamePhase::BEAR_IN: return std::string("bear_in");
            case BackgamePhase::EARLY_CONTAINMENT: return std::string("early_containment");
            case BackgamePhase::LATE_CONTAINMENT: return std::string("late_containment");
            default: return std::string("none");
        }
    }, "Stage 11 back-game phase of the position (either side), independent of "
       "the plan-pair gate: 'waiting', 'bear_in', 'early_containment', "
       "'late_containment', or 'none' when no side qualifies as the holder.",
       py::arg("board"));
    m.def("classify_game_plans_batch", [](CArray<int32_t> boards_np) {
        auto info = boards_np.request();
        if (info.ndim != 2 || info.shape[1] != 26) {
            throw std::runtime_error("boards must be shape [N, 26]");
        }
        const size_t n = static_cast<size_t>(info.shape[0]);
        const int32_t* ptr = static_cast<const int32_t*>(info.ptr);
        py::array_t<int32_t> result(info.shape[0]);
        auto result_ptr = static_cast<int32_t*>(result.request().ptr);
        {
            py::gil_scoped_release release;
            for (size_t i = 0; i < n; ++i) {
                Board b;
                for (int j = 0; j < 26; ++j) b[j] = ptr[i * 26 + static_cast<size_t>(j)];
                result_ptr[i] = static_cast<int32_t>(classify_game_plan(b));
            }
        }
        return result;
    }, "Classify game plan for a batch of boards. Returns int array: 0=purerace, 1=racing, 2=attacking, 3=priming, 4=anchoring",
       py::arg("boards"));
    m.def("compute_extended_contact_inputs", [](const std::vector<int>& board) {
        auto b = list_to_board(board);
        auto inp = compute_extended_contact_inputs(b);
        py::array_t<float> result(EXTENDED_CONTACT_INPUTS);
        std::copy(inp.begin(), inp.end(), result.mutable_data());
        return result;
    });
    // Batch encoding: boards [N, 26] int32 -> inputs [N, n_inputs] float32
    m.def("encode_boards_batch", [](CArray<int32_t> boards_np, int n_inputs) {
        if (n_inputs < 1 || n_inputs > EXTENDED_CONTACT_INPUTS) {
            throw std::invalid_argument(
                "n_inputs must be between 1 and " + std::to_string(EXTENDED_CONTACT_INPUTS));
        }
        auto info = boards_np.request();
        if (info.ndim != 2 || info.shape[1] != 26)
            throw std::runtime_error("boards must be shape [N, 26]");
        const size_t n = static_cast<size_t>(info.shape[0]);
        const size_t n_inputs_sz = static_cast<size_t>(n_inputs);
        const int32_t* data = static_cast<const int32_t*>(info.ptr);

        py::array_t<float> result({info.shape[0], static_cast<py::ssize_t>(n_inputs)});
        float* out = static_cast<float*>(result.request().ptr);

        {
            py::gil_scoped_release release;
            for (size_t i = 0; i < n; ++i) {
                Board board;
                for (int j = 0; j < 26; ++j) board[j] = data[i * 26 + static_cast<size_t>(j)];
                if (n_inputs == TESAURO_INPUTS) {
                    auto inp = compute_tesauro_inputs(board);
                    std::copy(inp.begin(), inp.end(), out + i * n_inputs_sz);
                } else {
                    auto inp = compute_extended_contact_inputs(board);
                    std::copy(inp.data(), inp.data() + n_inputs, out + i * n_inputs_sz);
                }
            }
        }
        return result;
    }, "Batch-encode boards [N,26] int32 -> [N,n_inputs] float32",
       py::arg("boards"), py::arg("n_inputs") = EXTENDED_CONTACT_INPUTS);
    m.def("compute_tesauro_inputs", [](const std::vector<int>& board) {
        auto b = list_to_board(board);
        auto inp = compute_tesauro_inputs(b);
        py::array_t<float> result(196);
        std::copy(inp.begin(), inp.end(), result.mutable_data());
        return result;
    });

    // Expose helper functions for validation
    m.def("hitting_shots", [](const std::vector<int>& board) {
        return hitting_shots(list_to_board(board));
    });
    m.def("double_hitting_shots", [](const std::vector<int>& board) {
        return double_hitting_shots(list_to_board(board));
    });
    m.def("back_escapes", [](const std::vector<int>& board) {
        return back_escapes(list_to_board(board));
    });
    m.def("max_point", [](const std::vector<int>& board) {
        return max_point(list_to_board(board));
    });
    m.def("max_anchor_point", [](const std::vector<int>& board) {
        return max_anchor_point(list_to_board(board));
    });
    m.def("prob_no_enter_from_bar", [](const std::vector<int>& board) {
        auto r = prob_no_enter_from_bar(list_to_board(board));
        return py::make_tuple(r.player, r.opponent);
    });
    m.def("forward_anchor_points", [](const std::vector<int>& board) {
        auto r = forward_anchor_points(list_to_board(board));
        return py::make_tuple(r.player, r.opponent);
    });

    // New GNUbg feature helpers for testing/validation
    m.def("break_contact", [](const std::vector<int>& board) {
        return break_contact(list_to_board(board));
    });
    m.def("free_pip", [](const std::vector<int>& board) {
        return free_pip(list_to_board(board));
    });
    m.def("compute_piploss", [](const std::vector<int>& board) {
        return compute_piploss(list_to_board(board));
    });
    m.def("timing_feature", [](const std::vector<int>& board) {
        return timing(list_to_board(board));
    });
    m.def("backbone_feature", [](const std::vector<int>& board) {
        return backbone(list_to_board(board));
    });
    m.def("backg_feature", [](const std::vector<int>& board) {
        return backg(list_to_board(board));
    });
    m.def("backg1_feature", [](const std::vector<int>& board) {
        return backg1(list_to_board(board));
    });
    m.def("enter_loss", [](const std::vector<int>& board) {
        return enter_loss(list_to_board(board));
    });
    m.def("containment_feature", [](const std::vector<int>& board) {
        return containment(list_to_board(board));
    });
    m.def("acontainment_feature", [](const std::vector<int>& board) {
        return acontainment(list_to_board(board));
    });
    m.def("mobility_feature", [](const std::vector<int>& board) {
        return mobility(list_to_board(board));
    });
    m.def("moment2_feature", [](const std::vector<int>& board) {
        return moment2(list_to_board(board));
    });
    m.def("back_rescue_escapes", [](const std::vector<int>& board) {
        return back_rescue_escapes(list_to_board(board));
    });
    m.def("init_escape_tables", &init_escape_tables,
          "Initialize the escape lookup tables (called automatically on first use)");

    // --- Utility functions for debugging ---
    m.def("flip_board", [](const std::vector<int>& board) {
        auto b = list_to_board(board);
        auto f = flip(b);
        std::vector<int> result(f.begin(), f.end());
        return result;
    }, "Flip board perspective");

    m.def("possible_moves", [](const std::vector<int>& board, int d1, int d2) {
        auto b = list_to_board(board);
        std::vector<Board> results;
        possible_boards(b, d1, d2, results);
        std::vector<std::vector<int>> out;
        for (const auto& r : results) {
            out.emplace_back(r.begin(), r.end());
        }
        return out;
    }, "Generate all legal post-move boards");

    m.def("possible_moves_unsorted", [](const std::vector<int>& board, int d1, int d2) {
        auto b = list_to_board(board);
        std::vector<Board> results;
        possible_boards_unsorted(b, d1, d2, results);
        std::vector<std::vector<int>> out;
        for (const auto& r : results) {
            out.emplace_back(r.begin(), r.end());
        }
        return out;
    }, "The legal post-move boards in first-seen generation order, as the\n"
       "evaluation hot paths see them (possible_moves sorts them). Same set\n"
       "as possible_moves; exposed so tests can pin the order.");

    neongammon_python::bind_move_arrays(m);

    m.def("possible_single_die_moves", [](const std::vector<int>& board, int die) {
        auto b = list_to_board(board);
        std::vector<Board> results;
        possible_boards_one_die(b, die, results);

        // Build list of {from, to, board} dicts by comparing each result to input
        py::list out;
        for (const auto& nb : results) {
            int from_pt = -1, to_pt = -1;

            // Find which point lost a checker (from)
            if (b[25] > 0 && nb[25] < b[25]) {
                from_pt = 25; // entered from bar
            } else {
                for (int i = 1; i <= 24; ++i) {
                    if (nb[i] < b[i] && b[i] > 0) {
                        from_pt = i;
                        break;
                    }
                }
            }

            // Find which point gained a checker (to), or 0 for bear-off
            for (int i = 1; i <= 24; ++i) {
                // Check if player 1 gained a checker here
                int p1_before = b[i] > 0 ? b[i] : 0;
                int p1_after = nb[i] > 0 ? nb[i] : 0;
                // Also handle hitting: b[i] == -1, nb[i] == 1
                if (b[i] < 0 && nb[i] > 0) p1_after = nb[i];
                if (p1_after > p1_before) {
                    to_pt = i;
                    break;
                }
            }
            if (to_pt == -1) {
                // Must be bearing off
                to_pt = 0;
            }

            py::dict d;
            d["from"] = from_pt;
            d["to"] = to_pt;
            d["board"] = std::vector<int>(nb.begin(), nb.end());
            out.append(d);
        }
        return out;
    }, "Generate all legal single-die moves with from/to info",
       py::arg("board"), py::arg("die"));

    m.def("check_game_over", [](const std::vector<int>& board) {
        auto b = list_to_board(board);
        return static_cast<int>(check_game_over(b));
    }, "Check if game is over. Returns 0=not over, 1/2/3=win single/gammon/bg, -1/-2/-3=loss",
       py::arg("board"));

    m.def("invert_probs_py", [](const std::array<float, NUM_OUTPUTS>& p) {
        return invert_probs(p);
    }, "Invert probabilities from one perspective to the other");

    // --- Multi-Ply Strategy ---
    py::class_<MultiPlyStrategy, Strategy, std::shared_ptr<MultiPlyStrategy>>(m, "MultiPlyStrategy")
        .def("n_plies", &MultiPlyStrategy::n_plies)
        .def("parallel_evaluate", &MultiPlyStrategy::parallel_evaluate)
        .def("parallel_threads", &MultiPlyStrategy::parallel_threads)
        .def("effective_parallel_threads", &MultiPlyStrategy::effective_parallel_threads)
        .def("clear_cache", &MultiPlyStrategy::clear_cache)
        .def("best_move_index", [](MultiPlyStrategy& self,
                                    const py::list& candidates_list,
                                    const std::vector<int>& pre_move_board) {
            std::vector<Board> candidates;
            candidates.reserve(candidates_list.size());
            for (const auto& item : candidates_list) {
                candidates.push_back(list_to_board(item.cast<std::vector<int>>()));
            }
            auto pmb = list_to_board(pre_move_board);
            int idx;
            {
                py::gil_scoped_release release;
                idx = self.best_move_index(candidates, pmb);
            }
            return idx;
        }, "Find best move index using iterative deepening filter chain",
           py::arg("candidates"), py::arg("pre_move_board"))
        .def("filter_chain", [](const MultiPlyStrategy& self) {
            py::list result;
            for (const auto& step : self.filter_chain()) {
                py::dict d;
                d["ply"] = step.ply;
                d["max_moves"] = step.max_moves;
                d["threshold"] = step.threshold;
                result.append(d);
            }
            return result;
        }, "Return the iterative deepening filter chain")
        .def("evaluate_board", [](MultiPlyStrategy& self,
                                   const std::vector<int>& board,
                                   const std::vector<int>& pre_move_board) {
            std::array<float, NUM_OUTPUTS> probs;
            double eq;
            {
                py::gil_scoped_release release;
                auto b = list_to_board(board);
                auto pmb = list_to_board(pre_move_board);
                probs = self.evaluate_probs(b, pmb);
                clamp_probs_to_board(probs, b);
                eq = NeuralNetwork::compute_equity(probs);
            }
            py::dict result;
            result["probs"] = probs;
            result["equity"] = eq;
            return result;
        }, "Evaluate board at N-ply depth, returns probs and equity",
           py::arg("board"), py::arg("pre_move_board"));

    py::class_<MoveFilter>(m, "MoveFilter")
        .def(py::init<>())
        .def(py::init<int, float>(),
             py::arg("max_moves"), py::arg("threshold"))
        .def_readwrite("max_moves", &MoveFilter::max_moves)
        .def_readwrite("threshold", &MoveFilter::threshold);

    m.attr("MOVE_FILTER_TINY")   = MoveFilters::TINY;
    m.attr("MOVE_FILTER_NARROW") = MoveFilters::NARROW;
    m.attr("MOVE_FILTER_NORMAL") = MoveFilters::NORMAL;
    m.attr("MOVE_FILTER_LARGE")  = MoveFilters::LARGE;
    m.attr("MOVE_FILTER_HUGE")   = MoveFilters::HUGE_;

    // Benchmark scoring with MultiPlyStrategy
    m.def("score_benchmarks_multipy", [](const ScenarioSet& ss,
                                          std::shared_ptr<MultiPlyStrategy> strat,
                                          int n_threads) {
        require_non_null(strat, "strategy");
        strat->clear_cache();
        py::gil_scoped_release release;
        return score_benchmarks(*strat, ss.scenarios, n_threads);
    }, "Score benchmarks using multi-ply strategy",
       py::arg("scenarios"),
       py::arg("strategy"),
       py::arg("n_threads") = 0);

    // ======================== Per-scenario benchmark scoring ========================

    m.def("score_benchmarks_per_scenario", [](const ScenarioSet& ss,
                                              std::shared_ptr<Strategy> strategy,
                                              int n_threads) {
        require_non_null(strategy, "strategy");
        const int n = static_cast<int>(ss.scenarios.size());
        std::vector<double> errors(n);
        {
            py::gil_scoped_release release;
            score_benchmarks_per_scenario(*strategy, ss.scenarios, errors.data(), n_threads);
        }
        return errors;
    }, "Score benchmarks per-scenario using any Strategy, returns list of errors",
       py::arg("scenarios"),
       py::arg("strategy"),
       py::arg("n_threads") = 0);

    // ======================== Benchmark PR scoring ========================

    // Score any Strategy object (create_strategy / create_multipy, so every
    // registered model type) against benchmark PR data. For N-ply, pass the
    // N-ply strategy and a 1-ply base_strategy for the pre-filter.
    m.def("score_benchmark_pr_strategy", [](py::list decisions_py,
                                             std::shared_ptr<Strategy> strategy,
                                             std::shared_ptr<Strategy> base_strategy,
                                             int filter_max_moves,
                                             float filter_threshold,
                                             int n_threads) {
        require_non_null(strategy, "strategy");
        std::vector<PRDecision> decisions = pr_decisions_from_py(decisions_py);
        MoveFilter filter{filter_max_moves, filter_threshold};
        PRResult result;
        {
            py::gil_scoped_release release;
            result = score_benchmark_pr(*strategy, base_strategy.get(), decisions,
                                        filter, n_threads);
        }
        return pr_result_to_py(result);
    }, "Score a Strategy object against benchmark PR data (parallel)",
       py::arg("decisions"),
       py::arg("strategy"),
       py::arg("base_strategy") = nullptr,
       py::arg("filter_max_moves") = 5,
       py::arg("filter_threshold") = 0.08f,
       py::arg("n_threads") = 0);

    // ======================== Bearoff Database ========================

    py::class_<BearoffDB, std::shared_ptr<BearoffDB>>(m, "BearoffDB")
        .def(py::init<>())
        .def("load", &BearoffDB::load, "Load bearoff database from file",
             py::arg("path"))
        .def("save", &BearoffDB::save, "Save bearoff database to file",
             py::arg("path"))
        .def("generate", [](BearoffDB& self) {
            py::gil_scoped_release release;
            self.generate();
        }, "Generate the database via backward induction")
        .def("is_loaded", &BearoffDB::is_loaded)
        .def("is_bearoff", [](const BearoffDB& self, const std::vector<int>& board_vec) {
            return self.is_bearoff(list_to_board(board_vec));
        }, "Check if a board position is covered by the bearoff DB",
           py::arg("board"))
        .def("lookup_probs", [](const BearoffDB& self, const std::vector<int>& board_vec,
                                bool post_move) {
            auto probs = self.lookup_probs(list_to_board(board_vec), post_move);
            return std::vector<float>(probs.begin(), probs.end());
        }, "Compute exact cubeless probabilities for a bearoff position.\n"
           "post_move=False: player on points 1-6 rolls first (on-roll/pre-roll).\n"
           "post_move=True: opponent rolls first (post-move, matches NN semantics).",
           py::arg("board"), py::arg("post_move") = false)
        .def("lookup_epc", [](const BearoffDB& self, const std::vector<int>& board_vec,
                               int player) {
            return self.lookup_epc(list_to_board(board_vec), player);
        }, "Get EPC (Effective Pip Count) for one side",
           py::arg("board"), py::arg("player") = 0)
        .def("get_mean_rolls", [](const BearoffDB& self, const std::vector<int>& board_vec,
                                   int player) {
            if (!self.is_loaded()) {
                throw std::runtime_error("BearoffDB is not loaded");
            }
            if (player != 0 && player != 1) {
                throw std::invalid_argument("player must be 0 or 1");
            }
            Board board = list_to_board(board_vec);
            if (!self.is_bearoff(board)) {
                throw std::invalid_argument("Board is not a valid bearoff position");
            }
            unsigned int idx = (player == 0)
                ? BearoffDB::board_to_player_index(board)
                : BearoffDB::board_to_opponent_index(board);
            return self.get_mean_rolls(idx);
        }, "Get expected rolls to bear off for one side",
           py::arg("board"), py::arg("player") = 0)
        .def_static("position_index", [](const std::vector<int>& checkers) {
            if (checkers.size() != 6)
                throw std::runtime_error("checkers must have exactly 6 elements");
            return BearoffDB::position_index(checkers.data());
        }, "Map a 6-element checker array to a position index",
           py::arg("checkers"))
        .def_static("index_to_position", [](unsigned int index) {
            int checkers[6];
            BearoffDB::index_to_position(index, checkers);
            return std::vector<int>(checkers, checkers + 6);
        }, "Map a position index back to a 6-element checker array",
           py::arg("index"));

    py::class_<BearoffStrategy, Strategy, std::shared_ptr<BearoffStrategy>>(m, "BearoffStrategy")
        .def(py::init<std::shared_ptr<Strategy>, const BearoffDB*>(),
             py::arg("base"), py::arg("db"),
             py::keep_alive<1, 2>(),  // nested wrappers retain their DB through Python
             py::keep_alive<1, 3>())  // BearoffStrategy keeps db alive
        // Root-routing controls, forwarded to the wrapped pair strategy (the
        // analyzer hands out its 1-ply strategy wrapped in this class).
        .def("set_root_pinned", &BearoffStrategy::set_root_pinned, py::arg("nn_indices"))
        .def("root_pinned", [](const BearoffStrategy& self) { return self.root_pinned(); })
        .def("root_pin_for", [](const BearoffStrategy& self, const std::vector<int>& root) {
            return self.root_pin_for(list_to_board(root));
        }, py::arg("root"));

    // Setter for MultiPlyStrategy bearoff DB
    m.def("multipy_set_bearoff_db", [](MultiPlyStrategy& strat, const BearoffDB* db) {
        strat.set_bearoff_db(db);
    }, "Set bearoff DB on a MultiPlyStrategy for exact bearoff evaluation",
       py::arg("strategy"), py::arg("db"),
       py::keep_alive<1, 2>());

    py::class_<GamePlanPairStrategy, Strategy, std::shared_ptr<GamePlanPairStrategy>>(m, "GamePlanPairStrategy")
        .def(py::init<const std::vector<std::string>&, const std::vector<int>&>(),
             py::arg("weight_paths"), py::arg("hidden_sizes"),
             "Create 17-NN strategy: weight_paths[0]=purerace, [1-16]=contact pairs; "
             "hidden_sizes[0-16] corresponding hidden layer sizes")
        .def("evaluate_board", [](GamePlanPairStrategy& self,
                                   const std::vector<int>& board,
                                   const std::vector<int>& pre_move_board) {
            return evaluate_board_dict(self, board, pre_move_board);
        }, "Evaluate board at 1-ply (raw NN), returns probs and equity",
           py::arg("board"), py::arg("pre_move_board"));

    // --- Pair classification batch ---
    m.def("classify_game_plan_pairs_batch", [](CArray<int32_t> boards_np) {
        auto info = boards_np.request();
        if (info.ndim != 2 || info.shape[1] != 26)
            throw std::runtime_error("boards must be shape [N, 26]");
        const size_t n = static_cast<size_t>(info.shape[0]);
        const int32_t* data = static_cast<const int32_t*>(info.ptr);

        py::array_t<int32_t> player_out(info.shape[0]);
        py::array_t<int32_t> opponent_out(info.shape[0]);
        auto p_ptr = static_cast<int32_t*>(player_out.request().ptr);
        auto o_ptr = static_cast<int32_t*>(opponent_out.request().ptr);

        {
            py::gil_scoped_release release;
            for (size_t i = 0; i < n; ++i) {
                Board board;
                for (int j = 0; j < 26; ++j) board[j] = data[i * 26 + static_cast<size_t>(j)];
                p_ptr[i] = static_cast<int32_t>(classify_game_plan(board));
                o_ptr[i] = static_cast<int32_t>(classify_game_plan(flip(board)));
            }
        }
        return py::make_tuple(player_out, opponent_out);
    }, "Classify (player, opponent) game plans for a batch of boards. "
       "Returns (player_plans, opponent_plans) as int32 arrays (0-4).",
       py::arg("boards"));

    // --- Pair name utilities ---
    m.def("game_plan_pair_names", []() {
        const auto& names = game_plan_pair_names();
        py::list result;
        for (int i = 0; i < NUM_PAIR_NNS; ++i)
            result.append(std::string(names[i]));
        return result;
    }, "Return list of 17 pair names (purerace, race_race, race_att, ...)");

    py::class_<RoutingManifest>(m, "RoutingManifest")
        .def(py::init<>())
        .def_readwrite("contact_pairs", &RoutingManifest::contact_pairs)
        .def_readwrite("backgame_categories", &RoutingManifest::backgame_categories)
        .def_readwrite("side_backgame", &RoutingManifest::side_backgame)
        .def_readwrite("blend_extra", &RoutingManifest::blend_extra)
        .def_readwrite("snake", &RoutingManifest::snake)
        .def_readwrite("containment", &RoutingManifest::containment)
        .def_readwrite("massive", &RoutingManifest::massive)
        .def_readwrite("early_containment", &RoutingManifest::early_containment)
        .def_readwrite("root_pins", &RoutingManifest::root_pins);

    py::class_<BackgameAwarePairStrategy, Strategy, std::shared_ptr<BackgameAwarePairStrategy>>(m, "BackgameAwarePairStrategy")
        .def(py::init<const std::vector<std::string>&, const std::vector<int>&, bool>(),
             py::arg("weight_paths"), py::arg("hidden_sizes"),
             py::arg("phase_containment") = false,
             "Create 19-NN strategy: [0]=purerace, [1-16]=contact pairs, "
             "[17]=player backgame, [18]=opponent backgame. 20 NNs = the Stage 11 "
             "category trio; 21 NNs = the Stage 10 hybrid, or with "
             "phase_containment=True the Stage 11 phased layout (trio + early-"
             "containment NN at 20 + containment NN at 21; 23 NNs add the snake "
             "NN at 22)")
        .def(py::init<const std::vector<std::string>&, const std::vector<int>&, RoutingManifest>(),
             py::arg("weight_paths"), py::arg("hidden_sizes"), py::arg("routing"))
        .def("evaluate_board", [](BackgameAwarePairStrategy& self,
                                   const std::vector<int>& board,
                                   const std::vector<int>& pre_move_board) {
            return evaluate_board_dict(self, board, pre_move_board);
        }, "Evaluate board at 1-ply (raw NN), returns probs and equity",
           py::arg("board"), py::arg("pre_move_board"))
        .def("set_root_pinned", &BackgameAwarePairStrategy::set_root_pinned, py::arg("nn_indices"),
             "Root routing: NN indices that pin a whole search tree rooted in their region "
             "(default [22], the snake net, on the 23-NN layout); [] disables it")
        .def("root_pinned", [](const BackgameAwarePairStrategy& self) { return self.root_pinned(); })
        .def("root_pin_for", [](const BackgameAwarePairStrategy& self, const std::vector<int>& root) {
            return self.root_pin_for(list_to_board(root));
        }, py::arg("root"), "The NN index a search tree rooted at `root` is pinned to, or -1")
        .def("select_nn_idx", [](BackgameAwarePairStrategy& self,
                                  const std::vector<int>& board) {
            // Delegate to the real routing (public accessor) so this never
            // drifts from evaluate_*. Returns 0-16 contact, 17/18 backgame; on
            // 21-NN hybrids, the blend sentinels 21 (player BG) / 22 (opp BG).
            return self.nn_index_for(list_to_board(board));
        }, "Return the NN index the strategy uses for a board position "
           "(17/18 = backgame; 21/22 = blended backgame on hybrid models).",
           py::arg("board"));

    m.attr("RoutedStrategy") = m.attr("BackgameAwarePairStrategy");

    m.def("create_strategy", [](const std::string& strategy_type,
                                 const std::vector<std::string>& weight_paths,
                                 const std::vector<int>& hidden_sizes,
                                 std::optional<RoutingManifest> routing) -> std::shared_ptr<Strategy> {
        // Python can mutate its manifest while weights load. The binding
        // owns this copy before releasing the GIL.
        py::gil_scoped_release release;
        if (routing) {
            if (strategy_type != "backgame_pair" && strategy_type != "backgame_pair_phased") {
                throw std::invalid_argument("Routing manifests require a backgame-pair strategy");
            }
            return std::make_shared<RoutedStrategy>(weight_paths, hidden_sizes, std::move(*routing));
        }
        return make_strategy_from_type(strategy_type, weight_paths, hidden_sizes);
    }, "Create a base Strategy with optional explicit backgame-pair routing.",
       py::arg("strategy_type"), py::arg("weight_paths"), py::arg("hidden_sizes"),
       py::arg("routing") = py::none());

    m.def("create_multipy", [](const std::string& strategy_type,
                                              const std::vector<std::string>& weight_paths,
                                              const std::vector<int>& hidden_sizes,
                                              int n_plies,
                                              int filter_max_moves, float filter_threshold,
                                              bool parallel_evaluate, int parallel_threads) {
        py::gil_scoped_release release;
        return make_multipy(
            make_strategy_from_type(strategy_type, weight_paths, hidden_sizes),
            n_plies, filter_max_moves, filter_threshold,
            parallel_evaluate, parallel_threads);
    }, "Create MultiPlyStrategy from any base strategy type",
       py::arg("strategy_type"),
       py::arg("weight_paths"),
       py::arg("hidden_sizes"),
       py::arg("n_plies") = 2,
       py::arg("filter_max_moves") = 5,
       py::arg("filter_threshold") = 0.08f,
       py::arg("parallel_evaluate") = false,
       py::arg("parallel_threads") = 0);

    m.def("create_multipy_from_base", [](std::shared_ptr<Strategy> base,
                                          int n_plies,
                                          int filter_max_moves, float filter_threshold,
                                          bool parallel_evaluate, int parallel_threads) {
        require_non_null(base, "base");
        return make_multipy(std::move(base), n_plies, filter_max_moves,
                            filter_threshold,
                            parallel_evaluate, parallel_threads);
    }, "Create MultiPlyStrategy around an already loaded base strategy (e.g.\n"
       "from create_strategy), so no weights are loaded again. The result is\n"
       "what create_multipy returns for the same weights.",
       py::arg("base"),
       py::arg("n_plies") = 2,
       py::arg("filter_max_moves") = 5,
       py::arg("filter_threshold") = 0.08f,
       py::arg("parallel_evaluate") = false,
       py::arg("parallel_threads") = 0);
}

} // namespace bgbot::python
