// Root selection adapter around the upstream PackingSolver branching scheme.
#pragma once
#include "rectangle/tree_search.hpp"
using packingsolver::rectangle::BranchingScheme;
class PrefixBranchingScheme: public BranchingScheme
{
public:
    PrefixBranchingScheme(const packingsolver::rectangle::Instance& instance, const Parameters& parameters):
        BranchingScheme(instance, parameters), active_root_(BranchingScheme::root()) { }

    const std::shared_ptr<Node> root() const { return active_root_; }
    void activate(const std::shared_ptr<Node>& node) { active_root_ = node; }

private:
    std::shared_ptr<Node> active_root_;
};

