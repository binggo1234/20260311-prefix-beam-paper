#pragma once
// Explicit experiment controls for native PackingSolver; no new heuristic.
#include "packingsolver/rectangle/optimize.hpp"
#include <mutex>

namespace graduate_svc_ablation {
using Json = nlohmann::json;
using Parameters = packingsolver::rectangle::OptimizeParameters;
struct State {
    std::string mode = "BASE";
    bool root_seen = false;
    bool root_reduction_enabled = true;
    Json settings = Json::array();
    std::mutex mutex;
};
inline State& state() { static State data; return data; }

inline void select(const std::string& mode)
{
    if (mode != "BASE" && mode != "OUTER_OFF" && mode != "GUIDE4" && mode != "GUIDE5" && mode != "OUTER_OFF_GUIDE5" && mode != "OUTER_OFF_GUIDE5_INNER_OFF")
        throw std::invalid_argument("unknown SVC ablation policy");
    state().mode = mode;
}

inline void configure_root(Parameters& parameters)
{
    if ((state().mode == "OUTER_OFF" || state().mode == "OUTER_OFF_GUIDE5" || state().mode == "OUTER_OFF_GUIDE5_INNER_OFF")) parameters.reduction_parameters.reduce = false;
    state().root_reduction_enabled = parameters.reduction_parameters.reduce;
    state().root_seen = true;
}

inline void configure_svc_subproblem(Parameters& parameters)
{
    if (state().mode == "GUIDE4") parameters.tree_search_guides = {4};
    if ((state().mode == "GUIDE5" || state().mode == "OUTER_OFF_GUIDE5" || state().mode == "OUTER_OFF_GUIDE5_INNER_OFF")) parameters.tree_search_guides = {5};
    if (state().mode == "OUTER_OFF_GUIDE5_INNER_OFF") parameters.reduction_parameters.reduce = false;
    std::lock_guard<std::mutex> lock(state().mutex);
    state().settings.push_back({{"reduction_enabled", parameters.reduction_parameters.reduce},
        {"tree_search_guides", parameters.tree_search_guides},
        {"tree_queue_limit", parameters.not_anytime_tree_search_queue_size},
        {"maximal_spaces_queue_limit", parameters.not_anytime_tree_search_maximal_spaces_queue_size},
        {"post_process", parameters.post_process}});
}

inline Json metadata()
{
    std::lock_guard<std::mutex> lock(state().mutex);
    return {{"mode", state().mode}, {"root_parameters_observed", state().root_seen},
        {"root_reduction_enabled", state().root_reduction_enabled},
        {"svc_subproblem_calls", state().settings.size()}, {"svc_subproblem_settings", state().settings},
        {"scope", "Parameters observed at root and SVC single-board entry; other solver entries and postprocessing follow native rules"}};
}

inline void decorate(Json& data)
{
    data["experiment_policy"] = metadata();
    data["search_policy_modified"] = state().mode != "BASE";
}
}
