// Project API adapter only. The optimizer is PackingSolver 0.1.1397, not ours.
#include "packingsolver/rectangle/instance_builder.hpp"
#include "packingsolver/rectangle/optimize.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <unistd.h>

using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;

int main(int argc, char** argv)
{
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: native_board input.json new_output.json search_seconds");
        auto started = Clock::now();
        double seconds = std::stod(argv[3]);
        if (!std::isfinite(seconds) || seconds <= 0)
            throw std::invalid_argument("finite positive allowance required");
        if (std::ifstream(argv[2]).good())
            throw std::invalid_argument("output already exists");
        packingsolver::rectangle::InstanceBuilder builder;
        builder.read(argv[1]);
        auto instance = builder.build();
        if (instance.objective() != packingsolver::Objective::Knapsack
                || instance.number_of_bins() != 1 || instance.number_of_bin_types() != 1
                || instance.number_of_defects() != 0
                || instance.unloading_constraint() != packingsolver::rectangle::UnloadingConstraint::None)
            throw std::invalid_argument("one-bin knapsack without defects/unloading required");
        packingsolver::rectangle::OptimizeParameters parameters;
        parameters.verbosity_level = 0;
        parameters.optimization_mode = packingsolver::OptimizationMode::NotAnytimeDeterministic;
        parameters.reduction_parameters.reduce = false;
        parameters.post_process = false;
        parameters.tree_search_guides = {5};
        parameters.not_anytime_tree_search_queue_size = 128;
        parameters.not_anytime_tree_search_maximal_spaces_queue_size = 16;
        parameters.linear_programming_solver_name = columngenerationsolver::SolverName::Highs;
        double preparation = std::chrono::duration<double>(Clock::now()-started).count();
        if (preparation >= seconds)
            throw std::runtime_error("allowance expired during input preparation");
        parameters.timer.set_time_limit(seconds-preparation);
        auto output = packingsolver::rectangle::optimize(instance, parameters);
        const auto& solution = output.solution_pool.best();
        Json placements = Json::array();
        if (solution.number_of_different_bins() > 1)
            throw std::runtime_error("backend returned more than one bin");
        for (long b = 0; b < solution.number_of_different_bins(); ++b)
            for (const auto& item: solution.bin(b).items)
                placements.push_back({{"type", item.item_type_id}, {"x", item.bl_corner.x},
                    {"y", item.bl_corner.y}, {"rotate", item.rotate}});
        Json result = {{"backend", "PackingSolver 0.1.1397"},
            {"feasible", solution.feasible()}, {"items", solution.number_of_items()},
            {"profit", solution.profit()}, {"placements", placements},
            {"algorithm_label", output.solution_pool.best_label()},
            {"elapsed_seconds", std::chrono::duration<double>(Clock::now()-started).count()},
            {"reduction", false}, {"post_process", false}, {"guide", 5},
            {"tree_queue_limit", 128}, {"maximal_spaces_queue_limit", 16}};
        std::string serialized = result.dump() + "\n";
        int descriptor = ::open(argv[2], O_WRONLY | O_CREAT | O_EXCL, 0600);
        if (descriptor < 0) throw std::runtime_error("cannot exclusively create result");
        FILE* file = ::fdopen(descriptor, "w");
        if (file == nullptr) {
            ::close(descriptor);
            throw std::runtime_error("cannot open result stream");
        }
        bool written = std::fwrite(serialized.data(), 1, serialized.size(), file) == serialized.size();
        bool closed = std::fclose(file) == 0;
        if (!written || !closed) throw std::runtime_error("cannot save result");
        std::cout << result.dump() << std::endl;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
