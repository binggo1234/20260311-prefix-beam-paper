#pragma once
// Passive research observations of native PackingSolver SVC. No search policy.
#include "packingsolver/rectangle/optimize.hpp"
#include <algorithm>
#include <fstream>
#include <functional>
#include <mutex>

namespace graduate_svc_trace {
using Json = nlohmann::json;
using Instance = packingsolver::rectangle::Instance;
using Solution = packingsolver::rectangle::Solution;
using Pool = packingsolver::SolutionPool<Instance, Solution>;

struct State {
    bool enabled = false;
    Json records = Json::array();
    std::function<void(Json&)> enrich_json;
    std::mutex mutex;
};

inline State& state() { static State value; return value; }

inline Json pattern(const Solution& solution, const std::vector<packingsolver::ItemTypeId>& mapping = {})
{
    Json rows = Json::array();
    for (packingsolver::BinPos b = 0; b < solution.number_of_different_bins(); ++b)
        for (const auto& item: solution.bin(b).items) {
            auto type = mapping.empty()? item.item_type_id: mapping.at(item.item_type_id);
            rows.push_back({b, type, item.bl_corner.x, item.bl_corner.y, item.rotate});
        }
    std::sort(rows.begin(), rows.end());
    return rows;
}

inline void begin(const Instance& instance)
{
    if (!state().enabled) return;
    Json items = Json::array(), bins = Json::array();
    for (packingsolver::ItemTypeId i = 0; i < instance.number_of_item_types(); ++i) {
        const auto& t = instance.item_type(i);
        items.push_back({{"x", t.rect.x}, {"y", t.rect.y}, {"copies", t.copies},
            {"oriented", t.oriented}, {"profit", t.profit}});
    }
    for (packingsolver::BinTypeId i = 0; i < instance.number_of_bin_types(); ++i) {
        const auto& b = instance.bin_type(i);
        bins.push_back({{"x", b.rect.x}, {"y", b.rect.y}, {"copies", b.copies}});
    }
    std::lock_guard<std::mutex> lock(state().mutex);
    state().records.push_back({{"kind", "svc_begin"}, {"item_types", items}, {"bin_types", bins}});
}

inline void subproblem(const Instance& instance, const Pool& pool,
        const std::vector<packingsolver::ItemTypeId>& mapping,
        packingsolver::Counter iteration, packingsolver::BinPos board_start)
{
    if (!state().enabled) return;
    Json remaining = Json::array();
    for (packingsolver::ItemTypeId i = 0; i < instance.number_of_item_types(); ++i)
        remaining.push_back({{"original_type", mapping.at(i)},
            {"copies", instance.item_type(i).copies}, {"profit", instance.item_type(i).profit}});
    const auto& best = pool.best();
    std::lock_guard<std::mutex> lock(state().mutex);
    state().records.push_back({{"kind", "subproblem"}, {"iteration", iteration},
        {"board_start", board_start}, {"algorithm_label", pool.best_label()},
        {"items", best.number_of_items()}, {"profit", best.profit()},
        {"feasible", best.feasible()}, {"remaining", remaining}, {"pattern", pattern(best, mapping)}});
}

inline void selected(const Solution& best, packingsolver::Counter iteration,
        packingsolver::BinPos board_end, packingsolver::BinPos copies)
{
    if (!state().enabled) return;
    std::lock_guard<std::mutex> lock(state().mutex);
    state().records.push_back({{"kind", "selected_pattern"}, {"iteration", iteration},
        {"board_start", board_end - copies}, {"board_end", board_end},
        {"copies", copies}, {"pattern", pattern(best)}});
}

inline void write(const std::string& path)
{
    packingsolver::rectangle::OptimizeParameters defaults;
    Json data = {{"schema_version", 1}, {"enabled", state().enabled},
        {"native_source_instrumented", true}, {"search_policy_modified", false},
        {"tree_queue_configured_limit", defaults.sequential_value_correction_subproblem_tree_search_queue_size},
        {"maximal_spaces_queue_configured_limit", defaults.sequential_value_correction_subproblem_tree_search_maximal_spaces_queue_size},
        {"records", state().records}, {"scope", "SVC construction before outer leftover postprocessing"}};
    if (state().enrich_json) state().enrich_json(data);
    std::ofstream file(path);
    if (!file) throw std::runtime_error("cannot write SVC trace");
    file << data.dump(2) << std::endl;
    if (!file) throw std::runtime_error("incomplete SVC trace write");
}
}
