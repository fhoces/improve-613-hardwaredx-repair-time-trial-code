"""Faulty-based decision rule of Section 3.8 (the treatment, not the step that makes the main number).

The graph model that gives each component's probability of being faulty is not rebuilt. Given those
probabilities, the rule marks a component faulty when its probability is above the threshold (0.5 in the
paper) and prescribes the next action of that component type's plan that has not been tried.
The plans by component are not printed except one example; they are read from a file
(inputs/action_plans.tsv: component_type, step, action), never typed here.
"""
import pandas as pd


def load_plans(path):
    p = pd.read_csv(path, sep="\t", dtype={"component_type": str, "step": int, "action": str})
    return {c: list(g.sort_values("step")["action"]) for c, g in p.groupby("component_type")}


def prescribe(p_faulty, component_type, tried, plans, threshold=0.5):
    """p_faulty: {component_id: probability}; component_type: {component_id: type};
    tried: {component_id: [actions already done]}. Returns [(component_id, action)] for every component
    above the threshold, strictly greater, as in the paper. A component whose plan is exhausted or whose type
    has no plan gets the action None (left to the fallback path of the firm, not described)."""
    out = []
    for cid, prob in sorted(p_faulty.items()):
        if prob > threshold:
            plan = plans.get(component_type.get(cid), [])
            done = len(tried.get(cid, []))
            out.append((cid, plan[done] if done < len(plan) else None))
    return out
