// Controlled single-board prefix pilot inside the upstream SVC framework.
// SVC and native tree search are PackingSolver algorithms, attributed upstream.
#include "packingsolver/rectangle/instance_builder.hpp"
#include "packingsolver/rectangle/algorithm_formatter.hpp"
#include "algorithms/sequential_value_correction.hpp"
#include "../native_prefix_session_20261130/rooted_branching.hpp"
#include "treesearchsolver/iterative_beam_search_2.hpp"
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>

using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using namespace packingsolver;
using namespace packingsolver::rectangle;

int main(int argc, char** argv)
{
    try {
        if (argc != 6)
            throw std::invalid_argument("usage: prefix_svc input.json new_output_prefix DIRECT|SINGLE|PAIR nodes_per_board seconds");
        auto started = Clock::now();
        std::string path = argv[2];
        std::string mode = argv[3];
        if (mode != "DIRECT" && mode != "SINGLE" && mode != "PAIR")
            throw std::invalid_argument("unknown prefix mode");
        long nodes_per_board = std::stol(argv[4]);
        double seconds = std::stod(argv[5]);
        if (nodes_per_board < 2 || nodes_per_board % 2 != 0 || !std::isfinite(seconds) || seconds <= 0)
            throw std::invalid_argument("positive time and even node allowance >= 2 required");
        for (const auto& suffix: {".json", ".csv", ".boards.json"}) {
            if (std::ifstream(path+suffix).good())
                throw std::invalid_argument("output already exists");
        }
        InstanceBuilder builder;
        builder.read(argv[1]);
        auto instance = builder.build();
        if (instance.objective() != Objective::BinPacking || instance.number_of_bin_types() != 1
                || instance.number_of_defects() != 0 || instance.unloading_constraint() != UnloadingConstraint::None)
            throw std::invalid_argument("controlled pilot requires one stock type, bin packing and no defects/unloading");
        SequentialValueCorrectionParameters<Instance, Solution, rectangle::Output> parameters;
        parameters.verbosity_level = 0;
        parameters.maximum_number_of_iterations = 1;
        parameters.initial_profit_exponent = 1.1;
        double preparation = std::chrono::duration<double>(Clock::now()-started).count();
        double remaining = seconds-preparation-std::min(3.0, seconds*0.1);
        if (remaining <= 0)
            throw std::runtime_error("budget expired in preparation");
        parameters.timer.set_time_limit(remaining);
        Json board_records = Json::array();
        long total_nodes = 0;
        long total_completions = 0;
        auto solve_board = [&](const Instance& subproblem) {
            if (subproblem.objective() != Objective::Knapsack || subproblem.number_of_bins() != 1)
                throw std::invalid_argument("one-bin knapsack subproblem required");
            Json types = Json::array();
            for (long i = 0; i < subproblem.number_of_item_types(); ++i) {
                const auto& item = subproblem.item_type(i);
                types.push_back({{"x", item.rect.x}, {"y", item.rect.y}, {"copies", item.copies},
                    {"profit", item.profit}, {"oriented", item.oriented}});
            }
            PrefixBranchingScheme::Parameters config;
            config.direction = Direction::X;
            config.guide_id = 4;
            PrefixBranchingScheme branching(subproblem, config);
            using Node = PrefixBranchingScheme::Node;
            std::vector<std::shared_ptr<Node>> roots = {branching.root()};
            long preparation_expansions = 0;
            int depth = mode == "DIRECT"? 0: mode == "SINGLE"? 1: 2;
            for (int level = 0; level < depth; ++level) {
                std::vector<std::shared_ptr<Node>> next;
                for (const auto& root: roots) {
                    auto children = branching.children(root);
                    ++preparation_expansions;
                    if (children.empty())
                        next.push_back(root);
                    else
                        next.insert(next.end(), children.begin(), children.end());
                }
                std::stable_sort(next.begin(), next.end(),
                        [&](const std::shared_ptr<Node>& a, const std::shared_ptr<Node>& b) { return branching(a, b); });
                if (next.size() > 2)
                    next.resize(2);
                roots = std::move(next);
            }
            SolutionPool<Instance, Solution> pool(subproblem, 1);
            Json evaluations = Json::array();
            long board_nodes = 0;
            for (size_t i = 0; i < roots.size(); ++i) {
                if (parameters.timer.needs_to_end())
                    break;
                branching.activate(roots[i]);
                treesearchsolver::IterativeBeamSearch2Parameters<PrefixBranchingScheme> search;
                search.verbosity_level = 0;
                search.timer = parameters.timer;
                search.minimum_size_of_the_queue = 8;
                search.maximum_size_of_the_queue = 8;
                long allowance = (nodes_per_board-board_nodes) / (roots.size()-i);
                search.maximum_number_of_nodes_expanded = allowance-1;
                auto output = treesearchsolver::iterative_beam_search_2(branching, search);
                auto solution = branching.to_solution(output.solution_pool.best());
                pool.add(solution, mode);
                board_nodes += output.number_of_nodes_expanded;
                ++total_completions;
                // Preserve the exact prefix and one-board solution for offline checks.
                Json prefix = Json::array();
                auto node = roots[i];
                while (node->parent != nullptr) {
                    prefix.push_back({{"type", node->item_type_id}, {"x", node->x},
                        {"y", node->y}, {"rotate", node->rotate}});
                    node = node->parent;
                }
                std::reverse(prefix.begin(), prefix.end());
                std::string certificate = path + ".board" + std::to_string(board_records.size())
                    + ".candidate" + std::to_string(i) + ".csv";
                if (std::ifstream(certificate).good())
                    throw std::invalid_argument("candidate certificate already exists");
                solution.write(certificate);
                evaluations.push_back({{"prefix", prefix}, {"profit", solution.profit()},
                    {"items", solution.number_of_items()}, {"nodes_expanded", output.number_of_nodes_expanded},
                    {"certificate", certificate}});
            }
            total_nodes += board_nodes;
            board_records.push_back({{"item_types", types},
                {"width", subproblem.bin_type(0).rect.x}, {"height", subproblem.bin_type(0).rect.y},
                {"preparation_expansions", preparation_expansions},
                {"nodes_expanded", board_nodes}, {"candidates", evaluations}});
            return pool;
        };
        auto output = sequential_value_correction<Instance, InstanceBuilder, Solution,
             rectangle::AlgorithmFormatter, rectangle::Output>(instance, solve_board, parameters);
        const auto& best = output.solution_pool.best();
        best.write(path+".csv");
        Json result = {{"mode", mode}, {"svc_iterations_limit", 1},
            {"full", best.full()}, {"feasible", best.feasible()}, {"boards", best.number_of_bins()},
            {"items", best.number_of_items()}, {"single_board_calls", board_records.size()},
            {"prefix_completion_calls", total_completions}, {"search_nodes_expanded", total_nodes},
            {"nodes_per_board_limit", nodes_per_board},
            {"elapsed_seconds", std::chrono::duration<double>(Clock::now()-started).count()},
            {"upstream_framework", "PackingSolver 0.1.1397 SVC"}};
        std::ofstream(path+".boards.json") << board_records.dump(2) << std::endl;
        std::ofstream(path+".json") << result.dump(2) << std::endl;
        std::cout << result.dump() << std::endl;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
