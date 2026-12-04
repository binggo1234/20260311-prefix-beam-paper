#pragma once
#include "rooted_branching.hpp"

// Shared guided-prefix selection for the single-board and pricing experiments.
struct GuidedPrefixRoots
{
    std::vector<std::shared_ptr<PrefixBranchingScheme::Node>> roots;
    long preparation_expansions = 0;
};

inline GuidedPrefixRoots guided_prefix_roots(PrefixBranchingScheme& branching, int depth)
{
    GuidedPrefixRoots result;
    result.roots = {branching.root()};
    using Node = PrefixBranchingScheme::Node;
    for (int level = 0; level < depth; ++level) {
        std::vector<std::shared_ptr<Node>> next;
        for (const auto& root: result.roots) {
            auto children = branching.children(root);
            ++result.preparation_expansions;
            if (children.empty())
                next.push_back(root);
            else
                next.insert(next.end(), children.begin(), children.end());
        }
        std::stable_sort(next.begin(), next.end(),
                [&](const std::shared_ptr<Node>& a, const std::shared_ptr<Node>& b) { return branching(a, b); });
        if (next.size() > 2)
            next.resize(2);
        result.roots = std::move(next);
    }
    return result;
}
