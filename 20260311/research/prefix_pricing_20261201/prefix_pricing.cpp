// Bounded primal prefix pricing in the attributed PackingSolver CG framework.
#include "packingsolver/rectangle/instance_builder.hpp"
#include "packingsolver/rectangle/algorithm_formatter.hpp"
#include "rectangle/solution_builder.hpp"
#include "algorithms/column_generation.hpp"
#include "../native_prefix_session_20261130/prefix_roots.hpp"
#include "treesearchsolver/iterative_beam_search_2.hpp"
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <set>

using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using namespace packingsolver;
using namespace packingsolver::rectangle;
using PricingType = columngenerationsolver::PricingSolver::PricingType;
using Node = PrefixBranchingScheme::Node;

Json prefix_description(std::shared_ptr<Node> node)
{
    Json result = Json::array();
    while (node->parent != nullptr) {
        result.push_back({{"type", node->item_type_id}, {"x", node->x}, {"y", node->y}, {"rotate", node->rotate}});
        node = node->parent;
    }
    std::reverse(result.begin(), result.end());
    return result;
}

GuidedPrefixRoots random_prefix_roots(PrefixBranchingScheme& branching, std::mt19937_64& rng)
{
    GuidedPrefixRoots result;
    std::set<std::string> seen;
    // Uniformly sample remaining eligible copies; choose their existing guide's
    // best legal placement. Native symmetry restrictions still apply.
    for (int attempt = 0; attempt < 16 && result.roots.size() < 2; ++attempt) {
        auto node = branching.root();
        for (int depth = 0; depth < 2; ++depth) {
            auto children = branching.children(node);
            ++result.preparation_expansions;
            if (children.empty())
                break;
            std::map<long, std::shared_ptr<Node>> best_by_type;
            for (const auto& child: children) {
                auto old = best_by_type.find(child->item_type_id);
                if (old == best_by_type.end() || branching(child, old->second))
                    best_by_type[child->item_type_id] = child;
            }
            std::vector<double> weights;
            std::vector<std::shared_ptr<Node>> choices;
            for (const auto& pair: best_by_type) {
                choices.push_back(pair.second);
                weights.push_back(branching.instance().item_type(pair.first).copies-node->item_number_of_copies[pair.first]);
            }
            std::discrete_distribution<size_t> choose(weights.begin(), weights.end());
            node = choices[choose(rng)];
        }
        if (seen.insert(prefix_description(node).dump()).second)
            result.roots.push_back(node);
    }
    return result;
}

void validate_geometry(const Solution& solution, bool require_full)
{
    const auto& instance = solution.instance();
    // A single master column uses the original full-demand instance. Its
    // missing demand is intentional; geometry and copy upper bounds still apply.
    if ((require_full && (!solution.full() || !solution.feasible()))
            || !solution.item_copies_feasible() || !solution.callback_feasible()
            || !solution.resource_feasible())
        throw std::invalid_argument("incomplete or infeasible solution certificate");
    for (long i = 0; i < instance.number_of_item_types(); ++i) {
        if (solution.item_copies(i) > instance.item_type(i).copies
                || (require_full && solution.item_copies(i) != instance.item_type(i).copies))
            throw std::invalid_argument("source copy inventory differs");
    }
    for (long b = 0; b < solution.number_of_different_bins(); ++b) {
        const auto& bin = solution.bin(b);
        const auto& stock = instance.bin_type(bin.bin_type_id);
        for (size_t i = 0; i < bin.items.size(); ++i) {
            const auto& p = bin.items[i];
            const auto& item = instance.item_type(p.item_type_id);
            auto w = p.rotate? item.rect.y: item.rect.x;
            auto h = p.rotate? item.rect.x: item.rect.y;
            if ((p.rotate && item.oriented) || p.bl_corner.x < 0 || p.bl_corner.y < 0
                    || p.bl_corner.x+w > stock.rect.x || p.bl_corner.y+h > stock.rect.y)
                throw std::invalid_argument("certificate boundary or rotation violation");
            for (size_t j = 0; j < i; ++j) {
                const auto& other = bin.items[j];
                const auto& type = instance.item_type(other.item_type_id);
                auto ow = other.rotate? type.rect.y: type.rect.x;
                auto oh = other.rotate? type.rect.x: type.rect.y;
                if (p.bl_corner.x+w > other.bl_corner.x && other.bl_corner.x+ow > p.bl_corner.x
                        && p.bl_corner.y+h > other.bl_corner.y && other.bl_corner.y+oh > p.bl_corner.y)
                    throw std::invalid_argument("overlapping certificate items");
            }
        }
    }
}

int main(int argc, char** argv)
{
    try {
        if (argc != 7)
            throw std::invalid_argument("usage: prefix_pricing instance.json seed.csv new_output_prefix DIRECT|RANDOM2|PREFIX2 nodes_per_pricing seconds");
        auto started = Clock::now();
        std::string path = argv[3];
        std::string mode = argv[4];
        long nodes = std::stol(argv[5]);
        double seconds = std::stod(argv[6]);
        if ((mode != "DIRECT" && mode != "RANDOM2" && mode != "PREFIX2")
                || nodes < 2 || nodes % 2 != 0 || !std::isfinite(seconds) || seconds <= 0)
            throw std::invalid_argument("invalid mode or budget");
        for (const auto& suffix: {".json", ".csv", ".pricing.json", ".columns.json"}) {
            if (std::ifstream(path+suffix).good())
                throw std::invalid_argument("output already exists");
        }
        InstanceBuilder builder;
        builder.read(argv[1]);
        auto instance = builder.build();
        if (instance.objective() != Objective::BinPacking || instance.number_of_bin_types() != 1
                || instance.number_of_defects() != 0 || instance.unloading_constraint() != UnloadingConstraint::None)
            throw std::invalid_argument("one-stock bin packing without defects/unloading required");
        SolutionBuilder seed_builder(instance);
        seed_builder.read(argv[2]);
        Solution seed = seed_builder.build();
        validate_geometry(seed, true);
        auto pool = solution_to_columns(seed);
        auto initial_columns = pool;
        size_t initial_size = pool.size();
        auto pattern_key = [&](const Solution& layout) {
            Json counts = Json::array();
            for (long i = 0; i < instance.number_of_item_types(); ++i) {
                if (layout.item_copies(i) > 0)
                    counts.push_back({i, layout.item_copies(i)});
            }
            return counts;
        };
        std::set<std::string> seed_signatures;
        for (const auto& column: pool)
            seed_signatures.insert(pattern_key(*std::static_pointer_cast<Solution>(column->extra)).dump());
        ColumnGenerationParameters<Instance, Solution, rectangle::Output> parameters;
        parameters.verbosity_level = 0;
        parameters.linear_programming_solver_name = columngenerationsolver::SolverName::Highs;
        parameters.optimization_mode = OptimizationMode::Anytime;
        parameters.use_sequential_feasibility = false;
        parameters.pricing_function_has_dual_bound = true;
        parameters.use_pricing_knapsack_goal = false;
        double prep = std::chrono::duration<double>(Clock::now()-started).count();
        double remaining = seconds-prep-std::min(3.0, seconds*0.1);
        if (remaining <= 0)
            throw std::runtime_error("budget expired during common seed loading");
        parameters.timer.set_time_limit(remaining);
        Json pricing_records = Json::array();
        std::mt19937_64 rng(1000);
        auto pricing = [&](const Instance& subproblem, PricingType type) {
            if (type == PricingType::Dual) {
                OptimizeParameters exact;
                exact.verbosity_level = 0;
                exact.timer = parameters.timer;
                exact.optimization_mode = OptimizationMode::NotAnytimeDeterministic;
                exact.linear_programming_solver_name = columngenerationsolver::SolverName::Highs;
                exact.post_process = false;
                exact.use_benders_decomposition = true;
                auto output = optimize(subproblem, exact);
                pricing_records.push_back({{"kind", "dual_upstream"}, {"prefix_depth", 0}});
                return output;
            }
            PrefixBranchingScheme::Parameters config;
            config.direction = Direction::X;
            config.guide_id = 4;
            PrefixBranchingScheme branching(subproblem, config);
            auto selected = mode == "RANDOM2"? random_prefix_roots(branching, rng):
                guided_prefix_roots(branching, mode == "PREFIX2"? 2: 0);
            rectangle::Output output(subproblem);
            output.solution_pool = SolutionPool<Instance, Solution>(subproblem, 2);
            // +infinity is deliberately retained for the unrestricted pricing
            // upper bound. Restricted-prefix searches cannot certify it.
            Json candidates = Json::array();
            long expanded = 0;
            for (size_t i = 0; i < selected.roots.size(); ++i) {
                if (parameters.timer.needs_to_end())
                    break;
                branching.activate(selected.roots[i]);
                treesearchsolver::IterativeBeamSearch2Parameters<PrefixBranchingScheme> search;
                search.verbosity_level = 0;
                search.timer = parameters.timer;
                search.minimum_size_of_the_queue = 8;
                search.maximum_size_of_the_queue = 8;
                search.maximum_number_of_nodes_expanded = (nodes-expanded)/(selected.roots.size()-i)-1;
                auto result = treesearchsolver::iterative_beam_search_2(branching, search);
                auto solution = branching.to_solution(result.solution_pool.best());
                validate_geometry(solution, false);
                output.solution_pool.add(solution, mode);
                expanded += result.number_of_nodes_expanded;
                std::string certificate = path+".pricing"+std::to_string(pricing_records.size())
                    +".candidate"+std::to_string(i)+".csv";
                if (std::ifstream(certificate).good())
                    throw std::invalid_argument("candidate output already exists");
                solution.write(certificate);
                candidates.push_back({{"prefix", prefix_description(selected.roots[i])},
                    {"profit", solution.profit()}, {"nodes_expanded", result.number_of_nodes_expanded},
                    {"certificate", certificate}});
            }
            Json types = Json::array();
            for (long i = 0; i < subproblem.number_of_item_types(); ++i) {
                const auto& item = subproblem.item_type(i);
                types.push_back({{"x", item.rect.x}, {"y", item.rect.y}, {"copies", item.copies},
                    {"profit", item.profit}, {"oriented", item.oriented}});
            }
            pricing_records.push_back({{"kind", "primal"}, {"item_types", types},
                {"width", subproblem.bin_type(0).rect.x}, {"height", subproblem.bin_type(0).rect.y},
                {"preparation_expansions", selected.preparation_expansions},
                {"nodes_expanded", expanded}, {"bound_certified", false}, {"candidates", candidates}});
            return output;
        };
        auto output = column_generation<Instance, InstanceBuilder, Solution, rectangle::AlgorithmFormatter,
             rectangle::Output>(instance, pricing, parameters, 0, &pool, &initial_columns);
        const auto& candidate = output.solution_pool.best();
        const Solution& best = candidate.full() && candidate.feasible()
            && candidate.number_of_bins() < seed.number_of_bins()? candidate: seed;
        validate_geometry(best, true);
        best.write(path+".csv");
        Json columns = Json::array();
        std::set<std::string> signatures;
        for (const auto& column: pool) {
            if (!column || !column->extra)
                continue;
            const auto& layout = *std::static_pointer_cast<Solution>(column->extra);
            validate_geometry(layout, false);
            Json counts = pattern_key(layout);
            signatures.insert(counts.dump());
            columns.push_back(counts);
        }
        long new_patterns = 0;
        for (const auto& key: signatures) {
            if (seed_signatures.count(key) == 0)
                ++new_patterns;
        }
        long primal = 0, dual = 0, expanded = 0;
        for (const auto& record: pricing_records) {
            if (record.at("kind") == "primal") {
                ++primal;
                expanded += record.at("nodes_expanded").get<long>();
            } else {
                ++dual;
            }
        }
        Json result = {{"mode", mode}, {"seed_boards", seed.number_of_bins()},
            {"boards", best.number_of_bins()}, {"full", best.full()}, {"feasible", best.feasible()},
            {"initial_columns", initial_size}, {"pool_columns", pool.size()},
            {"unique_pool_patterns", signatures.size()}, {"new_pool_patterns", new_patterns},
            {"native_complete", candidate.full() && candidate.feasible()},
            {"native_boards", candidate.full() && candidate.feasible()? Json(candidate.number_of_bins()): Json(nullptr)},
            {"best_source", best.number_of_bins() < seed.number_of_bins()? "column_generation": "seed"},
            {"primal_pricing_calls", primal},
            {"dual_upstream_calls", dual}, {"primal_search_nodes", expanded},
            {"nodes_per_pricing_limit", nodes}, {"bin_packing_bound", output.bin_packing_bound},
            {"elapsed_seconds", std::chrono::duration<double>(Clock::now()-started).count()}};
        std::ofstream(path+".json") << result.dump(2) << std::endl;
        std::ofstream(path+".pricing.json") << pricing_records.dump(2) << std::endl;
        std::ofstream(path+".columns.json") << columns.dump(2) << std::endl;
        std::cout << result.dump() << std::endl;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
