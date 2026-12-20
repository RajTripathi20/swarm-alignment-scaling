"""Execution dependency graph planner and transitive capability resolver."""

from __future__ import annotations

from dataclasses import dataclass, field


class CycleError(ValueError):
    """Raised when a dependency graph contains a directed cycle."""


@dataclass
class PlanNode:
    node_id: str
    parents: list[str] = field(default_factory=list)
    allowed_caps: set[str] = field(default_factory=set)


class PlanGraph:
    """Directed acyclic execution graph with per-node trust-boundary capabilities."""

    def __init__(self) -> None:
        self._nodes: dict[str, PlanNode] = {}

    def add_node(
        self,
        node_id: str,
        *,
        parents: list[str] | None = None,
        allowed_caps: set[str] | list[str] | None = None,
    ) -> None:
        self._nodes[node_id] = PlanNode(
            node_id=node_id,
            parents=list(parents or []),
            allowed_caps=set(allowed_caps or []),
        )

    def node(self, node_id: str) -> PlanNode:
        return self._nodes[node_id]

    def children_map(self) -> dict[str, list[str]]:
        children: dict[str, list[str]] = {nid: [] for nid in self._nodes}
        for nid, n in self._nodes.items():
            for p in n.parents:
                if p not in self._nodes:
                    raise KeyError(f"Unknown parent {p!r} referenced by {nid!r}")
                children[p].append(nid)
        return children

    def topological_order(self) -> list[str]:
        """Validate acyclicity and return topological execution order (parents before children)."""
        children = self.children_map()
        visited: set[str] = set()
        order: list[str] = []

        def dfs(u: str) -> None:
            if u in visited:
                raise CycleError(f"Cycle detected involving {u!r}")
            visited.add(u)
            for v in sorted(children[u]):
                dfs(v)
            order.append(u)

        roots = sorted(nid for nid, n in self._nodes.items() if not n.parents)
        for r in roots:
            dfs(r)
        order.reverse()
        return order


def resolve_effective_permissions(graph: PlanGraph, node_id: str) -> set[str]:
    """Compute effective capabilities for `node_id` constrained by all upstream ancestors."""
    graph.topological_order()
    n = graph.node(node_id)
    if not n.parents:
        return set(n.allowed_caps)
    eff = set(n.allowed_caps)
    for p in n.parents:
        eff |= resolve_effective_permissions(graph, p)
    return eff
