// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
#include "bindings_common.h"
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#include "bgbot/board.h"
#include "bgbot/training.h"

namespace bgbot::python {

void bind_training(py::module_& m) {
    // --- TD Training ---
    py::class_<TrainingHistoryEntry>(m, "TrainingHistoryEntry")
        .def_readonly("game_number", &TrainingHistoryEntry::game_number)
        .def_readonly("contact_score", &TrainingHistoryEntry::contact_score)
        .def_readonly("elapsed_seconds", &TrainingHistoryEntry::elapsed_seconds);

    py::class_<TDTrainResult>(m, "TDTrainResult")
        .def_readonly("games_played", &TDTrainResult::games_played)
        .def_readonly("total_seconds", &TDTrainResult::total_seconds)
        .def_readonly("history", &TDTrainResult::history);

    // --- Stage 11 truncated backgame TD training ---
    m.def("td_train_backgame_truncated", [](
            int n_games, float alpha, int n_hidden, float eps,
            uint32_t seed, int benchmark_interval,
            const std::string& model_name,
            const std::string& models_dir,
            const std::string& resume_from,
            const std::vector<std::vector<int>>& start_boards,
            bool randomize_first_mover,
            int max_half_moves,
            bool anchor_boundary,
            int ref_move_games,
            int boundary_extra_plies,
            const std::vector<std::string>& ref_weight_paths,
            const std::vector<int>& ref_hidden_sizes,
            int ref_plies,
            int ref_threads,
            const std::vector<std::vector<int>>& bench_boards,
            const std::vector<float>& bench_targets,
            std::optional<RoutingManifest> ref_routing) {
        BackgameTDTrainConfig config;
        config.n_games = n_games;
        config.alpha = alpha;
        config.n_hidden = n_hidden;
        config.weight_init_eps = eps;
        config.seed = seed;
        config.benchmark_interval = benchmark_interval;
        config.model_name = model_name;
        config.models_dir = models_dir;
        config.resume_from = resume_from;
        config.randomize_first_mover = randomize_first_mover;
        config.max_half_moves = max_half_moves;
        config.anchor_boundary = anchor_boundary;
        config.ref_move_games = ref_move_games;
        config.boundary_extra_plies = boundary_extra_plies;
        config.ref_weight_paths = ref_weight_paths;
        config.ref_hidden_sizes = ref_hidden_sizes;
        if (ref_routing) config.ref_routing = std::move(*ref_routing);
        config.ref_plies = ref_plies;
        config.ref_threads = ref_threads;

        if (start_boards.empty())
            throw std::runtime_error(
                "td_train_backgame_truncated: start_boards is empty");
        config.start_boards.reserve(start_boards.size());
        for (const auto& b : start_boards)
            config.start_boards.push_back(list_to_board(b));

        if (bench_boards.size() != bench_targets.size()) {
            throw std::runtime_error(
                "td_train_backgame_truncated: bench_boards and bench_targets "
                "size mismatch");
        }
        std::vector<EquityBenchmarkEntry> bench;
        bench.reserve(bench_boards.size());
        for (size_t i = 0; i < bench_boards.size(); ++i) {
            bench.push_back({list_to_board(bench_boards[i]), bench_targets[i]});
        }
        if (!bench.empty()) config.benchmark = &bench;

        py::gil_scoped_release release;
        return td_train_backgame_truncated(config);
    }, "Truncated TD self-play for one Stage 11 backgame category NN: games "
       "start from the given backgame positions and end (with a reference-"
       "model N-ply cubeless eval as the terminal target) when the position "
       "leaves every backgame category",
       py::arg("n_games") = 5000,
       py::arg("alpha") = 0.1f,
       py::arg("n_hidden") = 400,
       py::arg("eps") = 0.1f,
       py::arg("seed") = 42,
       py::arg("benchmark_interval") = 10000,
       py::arg("model_name") = "td_s11_bg",
       py::arg("models_dir") = "models",
       py::arg("resume_from") = "",
       py::arg("start_boards"),
       py::arg("randomize_first_mover") = true,
       py::arg("max_half_moves") = 2000,
       py::arg("anchor_boundary") = false,
       py::arg("ref_move_games") = 0,
       py::arg("boundary_extra_plies") = 0,
       py::arg("ref_weight_paths"),
       py::arg("ref_hidden_sizes"),
       py::arg("ref_plies") = 3,
       py::arg("ref_threads") = 0,
       py::arg("bench_boards") = std::vector<std::vector<int>>(),
       py::arg("bench_targets") = std::vector<float>(),
       py::arg("ref_routing") = py::none());

    // --- Pair TD training ---
    m.def("td_train_gameplan_pair", [](int n_games, float alpha,
                                        std::vector<int> hidden_sizes,
                                        float eps, uint32_t seed,
                                        int benchmark_interval,
                                        const std::string& model_name,
                                        const std::string& models_dir,
                                        std::vector<std::string> resume_paths,
                                        const py::list& benchmarks_py,
                                        std::vector<int> canonical_map) {
        if (static_cast<int>(hidden_sizes.size()) != NUM_PAIR_NNS)
            throw std::runtime_error("hidden_sizes must have " + std::to_string(NUM_PAIR_NNS) + " elements");

        GamePlanPairTDTrainConfig config;
        config.n_games = n_games;
        config.alpha = alpha;
        for (int i = 0; i < NUM_PAIR_NNS; ++i)
            config.hidden_sizes[i] = hidden_sizes[i];
        config.weight_init_eps = eps;
        config.seed = seed;
        config.benchmark_interval = benchmark_interval;
        config.model_name = model_name;
        config.models_dir = models_dir;

        // Pad resume_paths to 17 if shorter
        resume_paths.resize(NUM_PAIR_NNS, "");
        for (int i = 0; i < NUM_PAIR_NNS; ++i)
            config.resume_paths[i] = resume_paths[i];

        // Canonical map for NN sharing
        if (!canonical_map.empty()) {
            if (static_cast<int>(canonical_map.size()) != NUM_PAIR_NNS)
                throw std::runtime_error("canonical_map must have " + std::to_string(NUM_PAIR_NNS) + " elements");
            for (int i = 0; i < NUM_PAIR_NNS; ++i)
                config.canonical_map[i] = canonical_map[i];
        }

        // Convert benchmarks list (ScenarioSet or None for each)
        std::vector<std::shared_ptr<ScenarioSet>> bm_holders;
        for (int i = 0; i < NUM_PAIR_NNS && i < static_cast<int>(py::len(benchmarks_py)); ++i) {
            auto item = benchmarks_py[i];
            if (!item.is_none()) {
                auto ss = item.cast<std::shared_ptr<ScenarioSet>>();
                bm_holders.push_back(ss);
                if (!ss->scenarios.empty())
                    config.benchmarks[i] = &ss->scenarios;
            }
        }

        py::gil_scoped_release release;
        return td_train_gameplan_pair(config);
    }, "Run 17-network game plan pair TD(0) self-play training",
       py::arg("n_games") = 5000,
       py::arg("alpha") = 0.1f,
       py::arg("hidden_sizes"),
       py::arg("eps") = 0.1f,
       py::arg("seed") = 42,
       py::arg("benchmark_interval") = 1000,
       py::arg("model_name") = "td_s7",
       py::arg("models_dir") = "models",
       py::arg("resume_paths") = std::vector<std::string>(),
       py::arg("benchmarks") = py::list(),
       py::arg("canonical_map") = std::vector<int>());
}

} // namespace bgbot::python
