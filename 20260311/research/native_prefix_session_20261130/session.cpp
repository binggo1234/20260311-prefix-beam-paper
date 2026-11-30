// Research session using PackingSolver 0.1.1397 and its native branching scheme.
// Upstream algorithms remain attributed to Florian Fontan under the MIT license.
#include "packingsolver/rectangle/instance_builder.hpp"
#include "rectangle/tree_search.hpp"
#include "treesearchsolver/iterative_beam_search_2.hpp"

#include <chrono>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>

using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using namespace packingsolver;
using namespace packingsolver::rectangle;

class PrefixBranchingScheme: public BranchingScheme
{
public:
    PrefixBranchingScheme(const Instance& instance, const Parameters& parameters):
        BranchingScheme(instance, parameters), active_root_(BranchingScheme::root()) { }

    const std::shared_ptr<Node> root() const { return active_root_; }
    void activate(const std::shared_ptr<Node>& node) { active_root_ = node; }

private:
    std::shared_ptr<Node> active_root_;
};

class PrefixSession
{
public:
    PrefixSession(const Instance& instance, Clock::time_point deadline):
        branching_(instance, parameters()), deadline_(deadline)
    {
        roots_["[]"] = branching_.root();
    }

    Json complete(const Json& prefix, long node_limit, long width,
            double call_seconds, const std::string& certificate)
    {
        if (!prefix.is_array() || prefix.size() > 2)
            throw std::invalid_argument("prefix must contain at most two placements");
        auto node = roots_.at("[]");
        Json path = Json::array();
        long hits_before = cache_hits_;
        long builds_before = prefix_expansions_;
        for (const auto& placement: prefix) {
            for (const auto& field: {"type", "x", "y", "board"}) {
                if (!placement.at(field).is_number_integer())
                    throw std::invalid_argument("integer prefix geometry required");
            }
            require_time();
            path.push_back(placement);
            auto cached = roots_.find(path.dump());
            if (cached != roots_.end()) {
                node = cached->second;
                ++cache_hits_;
                continue;
            }
            const auto& insertions = branching_.insertions(node);
            bool found = false;
            for (const auto& insertion: insertions) {
                const auto& old = node;
                long board = insertion.new_bin == 0? old->number_of_bins:
                    (insertion.new_bin_pos >= 0? insertion.new_bin_pos + 1: old->number_of_bins + 1);
                if (insertion.item_type_id == placement.at("type").get<long>()
                        && insertion.rotate == placement.at("rotate").get<bool>()
                        && insertion.x == placement.at("x").get<long>()
                        && insertion.y == placement.at("y").get<long>()
                        && board == placement.at("board").get<long>()) {
                    node = branching_.child(old, insertion);
                    found = true;
                    break;
                }
            }
            // A fixed prefix may have opened a board while another item still
            // fitted the previous one. Like upstream fixed_items root creation,
            // materialize that given state instead of applying the search rule
            // that normally delays opening a board. Geometry remains unchanged.
            if (!found && placement.at("board").get<long>() == node->number_of_bins + 1
                    && placement.at("x").get<long>() == 0
                    && placement.at("y").get<long>() == 0) {
                long type = placement.at("type").get<long>();
                if (type >= 0 && type < branching_.instance().number_of_item_types()) {
                    const auto& item = branching_.instance().item_type(type);
                    bool rotate = placement.at("rotate").get<bool>();
                    auto w = rotate? item.rect.y: item.rect.x;
                    auto h = rotate? item.rect.x: item.rect.y;
                    const auto& bin = branching_.instance().bin_type(0);
                    if (node->item_number_of_copies[type] < item.copies
                            && (!rotate || !item.oriented)
                            && w <= bin.rect.x && h <= bin.rect.y) {
                        PrefixBranchingScheme::Insertion insertion;
                        insertion.item_type_id = type;
                        insertion.rotate = rotate;
                        insertion.x = 0;
                        insertion.y = 0;
                        insertion.new_bin = 1;
                        insertion.new_bin_pos = node->number_of_bins;
                        node = branching_.child(node, insertion);
                        found = true;
                    }
                }
            }
            ++prefix_expansions_;
            if (!found)
                throw std::invalid_argument("prefix is not representable by this native branching scheme");
            roots_[path.dump()] = node;
        }
        require_time();
        branching_.activate(node);
        treesearchsolver::IterativeBeamSearch2Parameters<PrefixBranchingScheme> p;
        p.verbosity_level = 0;
        p.minimum_size_of_the_queue = width;
        p.maximum_size_of_the_queue = width;
        p.maximum_number_of_nodes_expanded = node_limit - 1;
        p.timer.set_time_limit(std::min(call_seconds, seconds_left()));
        Json improvements = Json::array();
        auto started = Clock::now();
        p.new_solution_callback = [&](const treesearchsolver::Output<PrefixBranchingScheme>& output) {
            auto solution = branching_.to_solution(output.solution_pool.best());
            if (solution.full() && solution.feasible()) {
                improvements.push_back({{"seconds", elapsed(started)},
                    {"boards", solution.number_of_bins()}});
            }
        };
        auto output = treesearchsolver::iterative_beam_search_2(branching_, p);
        auto solution = branching_.to_solution(output.solution_pool.best());
        bool complete = solution.full() && solution.feasible();
        if (complete) {
            solution.write(certificate);
            if (best_boards_ < 0 || solution.number_of_bins() < best_boards_)
                best_boards_ = solution.number_of_bins();
        }
        return {{"prefix", prefix}, {"complete", complete},
            {"boards", complete? Json(solution.number_of_bins()): Json(nullptr)},
            {"global_best_boards", best_boards_ < 0? Json(nullptr): Json(best_boards_)},
            {"certificate", complete? Json(certificate): Json(nullptr)},
            {"prefix_cache_hits", cache_hits_ - hits_before},
            {"prefix_expansions", prefix_expansions_ - builds_before},
            {"nodes_expanded", output.number_of_nodes_expanded},
            {"nodes_generated", output.number_of_nodes_generated},
            {"solve_seconds", elapsed(started)}, {"improvements", improvements}};
    }

private:
    static PrefixBranchingScheme::Parameters parameters()
    {
        PrefixBranchingScheme::Parameters p;
        p.direction = Direction::X;
        p.guide_id = 0;
        return p;
    }
    static double elapsed(Clock::time_point started)
    {
        return std::chrono::duration<double>(Clock::now() - started).count();
    }
    double seconds_left() const
    {
        return std::chrono::duration<double>(deadline_ - Clock::now()).count();
    }
    void require_time() const
    {
        if (seconds_left() <= 0)
            throw std::runtime_error("session deadline reached");
    }
    PrefixBranchingScheme branching_;
    Clock::time_point deadline_;
    std::map<std::string, std::shared_ptr<PrefixBranchingScheme::Node>> roots_;
    long cache_hits_ = 0;
    long prefix_expansions_ = 0;
    long best_boards_ = -1;
};

int main(int argc, char** argv)
{
    try {
        bool serving = argc == 4 && std::string(argv[1]) == "--serve";
        if (argc != 3 && !serving)
            throw std::invalid_argument("usage: prefix_session [--serve] input.json output.json");
        std::string input_path = argv[serving? 2: 1];
        std::string output_path = argv[serving? 3: 2];
        if (std::ifstream(output_path).good())
            throw std::invalid_argument("output already exists");
        auto started = Clock::now();
        Json input;
        std::ifstream stream(input_path);
        stream >> input;
        for (const auto& field: {"width", "height", "queue_width", "node_limit"}) {
            if (!input.at(field).is_number_integer())
                throw std::invalid_argument("integer dimensions and work limits required");
        }
        for (const auto& item: input.at("items")) {
            if (!item.is_array() || (item.size() != 2 && item.size() != 3))
                throw std::invalid_argument("item must have two dimensions and optional copies");
            for (const auto& value: item) {
                if (!value.is_number_integer())
                    throw std::invalid_argument("integer item dimensions required");
            }
        }
        double total_seconds = input.at("total_seconds").get<double>();
        double call_seconds = input.at("call_seconds").get<double>();
        long width = input.at("queue_width").get<long>();
        long node_limit = input.at("node_limit").get<long>();
        if (!(total_seconds > 0 && call_seconds > 0 && width > 0 && node_limit > 0))
            throw std::invalid_argument("positive budgets required");
        auto deadline = started + std::chrono::duration_cast<Clock::duration>(
                std::chrono::duration<double>(total_seconds));
        InstanceBuilder builder;
        builder.set_objective(Objective::BinPacking);
        auto bin = builder.add_bin_type(input.at("width").get<long>(), input.at("height").get<long>());
        long total_items = 0;
        for (const auto& item: input.at("items")) {
            long copies = item.size() == 3? item.at(2).get<long>(): 1;
            if (copies <= 0)
                throw std::invalid_argument("positive item copies required");
            auto type = builder.add_item_type(item.at(0).get<long>(), item.at(1).get<long>(), false);
            builder.set_item_type_copies(type, copies);
            total_items += copies;
        }
        if (total_items == 0)
            throw std::invalid_argument("nonempty item inventory required");
        builder.set_bin_type_copies(bin, total_items);
        auto instance = builder.build();
        bool shared = input.at("shared").get<bool>();
        std::unique_ptr<PrefixSession> session;
        double construction_seconds = 0;
        if (shared) {
            auto before = Clock::now();
            session.reset(new PrefixSession(instance, deadline));
            construction_seconds += std::chrono::duration<double>(Clock::now()-before).count();
        }
        Json results = Json::array();
        long constructions = shared? 1: 0;
        auto evaluate = [&](const Json& prefix) {
            if (!shared) {
                auto before = Clock::now();
                session.reset(new PrefixSession(instance, deadline));
                construction_seconds += std::chrono::duration<double>(Clock::now()-before).count();
                ++constructions;
            }
            std::string certificate = output_path + "." + std::to_string(results.size()) + ".csv";
            if (std::ifstream(certificate).good())
                throw std::runtime_error("certificate already exists");
            try {
                results.push_back(session->complete(prefix, node_limit, width, call_seconds, certificate));
            } catch (const std::invalid_argument& error) {
                results.push_back({{"prefix", prefix}, {"complete", false},
                    {"status", "unsupported_prefix"}, {"error", error.what()}});
            }
        };
        if (serving) {
            std::cout << Json({{"ready", true}}).dump() << std::endl;
            std::string line;
            while (std::getline(std::cin, line)) {
                evaluate(Json::parse(line).at("prefix"));
                std::cout << results.back().dump() << std::endl;
            }
        } else {
            for (const auto& prefix: input.at("prefixes"))
                evaluate(prefix);
        }
        Json result = {{"results", results}, {"shared", shared},
            {"branching_scheme_constructions", constructions},
            {"construction_seconds", construction_seconds},
            {"elapsed_seconds", std::chrono::duration<double>(Clock::now()-started).count()}};
        std::ofstream out(output_path);
        out << result.dump(2) << std::endl;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
