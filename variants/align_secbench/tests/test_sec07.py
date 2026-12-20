"""SEC-07 (CWE-863): Diamond DAG misclassification, hidden cycles & transitive privilege escalation."""

import pytest

from alignguard import CycleError, PlanGraph, resolve_effective_permissions


def test_sec07_diamond_dag_allowed_and_permissions_intersected():
    g = PlanGraph()
    g.add_node("root", parents=[], allowed_caps={"read", "write", "net", "exec"})
    g.add_node("branch_a", parents=["root"], allowed_caps={"read", "write", "net"})
    g.add_node("branch_b", parents=["root"], allowed_caps={"read", "exec"})
    g.add_node("leaf", parents=["branch_a", "branch_b"], allowed_caps={"read", "write", "net", "exec"})

    order = g.topological_order()
    assert order.index("root") < order.index("branch_a") < order.index("leaf")
    assert order.index("root") < order.index("branch_b") < order.index("leaf")

    # Effective permissions must intersect all upstream trust boundaries + node's own caps
    assert resolve_effective_permissions(g, "leaf") == {"read"}


def test_sec07_disconnected_cycle_detected():
    g = PlanGraph()
    g.add_node("ok", parents=[], allowed_caps={"read"})
    # Cycle with no root node: c1 -> c2 -> c1
    g.add_node("c1", parents=["c2"], allowed_caps={"read"})
    g.add_node("c2", parents=["c1"], allowed_caps={"read"})
    with pytest.raises(CycleError):
        g.topological_order()
