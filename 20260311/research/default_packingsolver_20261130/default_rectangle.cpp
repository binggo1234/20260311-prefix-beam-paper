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
        if (argc != 4)
            throw std::invalid_argument("usage: default_rectangle instance.json new_output_prefix seconds");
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
        packingsolver::rectangle::OptimizeParameters parameters;
        parameters.verbosity_level = 0;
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
        Json result = {{"version", "0.1.1397"}, {"upstream_algorithms_modified", false}, {"lp_backend", "Highs"},
            {"total_limit_seconds", seconds}, {"closing_reserve_seconds", reserve_seconds},
            {"preparation_seconds", preparation_seconds},
            {"elapsed_seconds", std::chrono::duration<double>(Clock::now()-started).count()},
            {"algorithm_label", output.solution_pool.best_label()},
            {"full", solution.full()}, {"feasible", solution.feasible()},
            {"boards", solution.number_of_bins()}, {"items", solution.number_of_items()},
            {"bin_packing_bound", output.bin_packing_bound}};
        std::ofstream(prefix + ".events.json") << events.dump(2) << std::endl;
        std::ofstream(prefix + ".json") << result.dump(2) << std::endl;
        std::cout << result.dump() << std::endl;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
