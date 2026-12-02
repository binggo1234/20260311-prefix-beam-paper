// Direct default-combination entry for the vendored PackingSolver release.
#include "packingsolver/rectangle/instance_builder.hpp"
#include "packingsolver/rectangle/optimize.hpp"
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <mutex>

using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;

int main(int argc, char** argv)
{
    try {
        if (argc != 4 && argc != 5)
            throw std::invalid_argument("usage: default_rectangle instance.json new_output_prefix seconds [DEFAULT|SVC1]");
        std::string mode = argc == 5? argv[4]: "DEFAULT";
        if (mode != "DEFAULT" && mode != "SVC1")
            throw std::invalid_argument("unknown whole-order mode");
        auto started = Clock::now();
        double seconds = std::stod(argv[3]);
        if (!std::isfinite(seconds) || seconds <= 0)
            throw std::invalid_argument("finite positive total seconds required");
        std::string prefix = argv[2];
        for (const auto& suffix: {".json", ".csv", ".events.json"}) {
            if (std::ifstream(prefix + suffix).good())
                throw std::invalid_argument("output already exists");
        }
        packingsolver::rectangle::InstanceBuilder builder;
        builder.read(argv[1]);
        auto instance = builder.build();
        if (mode == "SVC1" && (instance.objective() != packingsolver::Objective::BinPacking
                    || instance.number_of_bin_types() != 1 || instance.number_of_defects() != 0
                    || instance.unloading_constraint() != packingsolver::rectangle::UnloadingConstraint::None))
            throw std::invalid_argument("SVC1 requires one-stock bin packing without defects or unloading constraints");
        packingsolver::rectangle::OptimizeParameters parameters;
        parameters.verbosity_level = 0;
        if (mode == "SVC1") {
            // Isolate the native outer SVC pass. Its single-board optimize()
            // callback retains the upstream automatic selection and defaults.
            parameters.use_sequential_value_correction = true;
            parameters.optimization_mode = packingsolver::OptimizationMode::NotAnytimeDeterministic;
            parameters.not_anytime_sequential_value_correction_number_of_iterations = 1;
        }
#ifdef GRADUATE_NATIVE_PARAMETER_HOOK
        GRADUATE_NATIVE_PARAMETER_HOOK(parameters);
#endif
        // Match the official Python wheel: this build links HiGHS, not CLP.
        parameters.linear_programming_solver_name = columngenerationsolver::SolverName::Highs;
        double preparation_seconds = std::chrono::duration<double>(Clock::now()-started).count();
        double reserve_seconds = std::min(6.0, seconds * 0.1);
        if (preparation_seconds >= seconds-reserve_seconds)
            throw std::runtime_error("budget expired while reading input");
        parameters.timer.set_time_limit(seconds-preparation_seconds-reserve_seconds);
        std::mutex mutex;
        Json events = Json::array();
        parameters.new_solution_callback = [&](const packingsolver::rectangle::Output& output) {
            std::lock_guard<std::mutex> lock(mutex);
            const auto& solution = output.solution_pool.best();
            events.push_back({{"elapsed_seconds", std::chrono::duration<double>(Clock::now()-started).count()},
                {"algorithm_label", output.solution_pool.best_label()}, {"full", solution.full()},
                {"feasible", solution.feasible()}, {"boards", solution.number_of_bins()},
                {"items", solution.number_of_items()}});
        };
        auto output = packingsolver::rectangle::optimize(instance, parameters);
        const auto& solution = output.solution_pool.best();
        solution.write(prefix + ".csv");
        Json result = {{"whole_order_mode", mode},
            {"svc_iterations_limit", mode == "SVC1"? Json(1): Json(nullptr)},
            {"svc_tree_queue_limit", parameters.sequential_value_correction_subproblem_tree_search_queue_size},
            {"svc_maximal_spaces_queue_limit", parameters.sequential_value_correction_subproblem_tree_search_maximal_spaces_queue_size},
            {"version", "0.1.1397"}, {"upstream_algorithms_modified", false}, {"lp_backend", "Highs"},
            {"total_limit_seconds", seconds}, {"closing_reserve_seconds", reserve_seconds},
            {"preparation_seconds", preparation_seconds},
            {"elapsed_seconds", std::chrono::duration<double>(Clock::now()-started).count()},
            {"algorithm_label", output.solution_pool.best_label()},
            {"full", solution.full()}, {"feasible", solution.feasible()},
            {"boards", solution.number_of_bins()}, {"items", solution.number_of_items()},
            {"bin_packing_bound", output.bin_packing_bound}};
#ifdef GRADUATE_NATIVE_RESULT_HOOK
        GRADUATE_NATIVE_RESULT_HOOK(result);
#endif
        std::ofstream(prefix + ".events.json") << events.dump(2) << std::endl;
        std::ofstream(prefix + ".json") << result.dump(2) << std::endl;
        std::cout << result.dump() << std::endl;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
