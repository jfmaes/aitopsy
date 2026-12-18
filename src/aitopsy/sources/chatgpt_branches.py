"""Branch forest of a ChatGPT ``mapping`` tree, in work linear in its size.

Edits and regenerations fork a conversation: every root->leaf path is a branch. The
forest records one depth-first parent link per node and the leaves in branch order,
so listing branches never materializes paths and reading one branch walks only its own
parent chain (the previous linearizer copied the whole path at every step).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

Branch = tuple[str | None, list[str], bool]


@dataclass(frozen=True, slots=True)
class BranchForest:
    """Depth-first spanning forest of a mapping: leaves in branch order + parent links."""

    leaves: tuple[str, ...]
    parent: dict[str, str | None]
    main: int
    index: dict[str, int] = field(default_factory=dict)

    def path(self, leaf: str) -> list[str]:
        out: list[str] = []
        node: str | None = leaf
        while node is not None:
            out.append(node)
            node = self.parent[node]
        out.reverse()
        return out


def _child_ids(node: dict[str, Any]) -> Any:
    raw = node.get("children") or []
    try:
        return iter(raw)
    except TypeError:  # a non-iterable ``children`` value declares no children
        return iter(())


def branch_forest(mapping: dict[str, Any], current_node: Any = None) -> BranchForest:
    """Every root->leaf branch of ``mapping`` without materializing paths (linear work).

    Iterative and cycle-safe: missing parents start new roots (mapping order), nodes
    reachable only through a cycle are visited from a cycle-break root (smallest id
    first), and every node is visited at most once. The main branch holds
    ``current_node`` as its leaf, else is the first branch through it, else the first.
    """
    nodes = {k: v for k, v in mapping.items() if isinstance(v, dict)}
    children: dict[str, list[str]] = {k: [] for k in nodes}
    linked: dict[str, set[str]] = {k: set() for k in nodes}

    def link(parent: str, child: str) -> None:
        if child not in linked[parent]:
            linked[parent].add(child)
            children[parent].append(child)

    for node_id, node in nodes.items():
        for child in _child_ids(node):
            if isinstance(child, str) and child in nodes:
                link(node_id, child)
    for node_id, node in sorted(nodes.items()):
        parent = node.get("parent")
        if isinstance(parent, str) and parent in nodes:
            link(parent, node_id)

    def has_parent(node_id: str) -> bool:
        parent = nodes[node_id].get("parent")
        return isinstance(parent, str) and parent in nodes

    visited: set[str] = set()
    parents: dict[str, str | None] = {}
    leaves: list[str] = []
    main: int | None = None
    armed = False
    order = sorted(nodes)
    cursor = 0
    pending = [k for k in nodes if not has_parent(k)]
    while True:
        for root in pending:
            if root in visited:
                continue
            visited.add(root)
            parents[root] = None
            stack = [root]
            while stack:
                node_id = stack.pop()
                armed = armed or node_id == current_node
                fresh = [c for c in children[node_id] if c not in visited]
                if not fresh:
                    if armed and main is None:
                        main = len(leaves)
                    leaves.append(node_id)
                    continue
                for child in reversed(fresh):
                    visited.add(child)
                    parents[child] = node_id
                    stack.append(child)
        while cursor < len(order) and order[cursor] in visited:
            cursor += 1
        if cursor == len(order):
            break
        pending = [order[cursor]]  # cycle break
    return BranchForest(tuple(leaves), parents, main or 0,
                        {leaf: i for i, leaf in enumerate(leaves)})


def branch_paths(mapping: dict[str, Any], current_node: str | None = None) -> list[Branch]:
    """Every root->leaf path of ``mapping`` as ``(leaf, [node ids], is_main)``."""
    forest = branch_forest(mapping, current_node)
    return [(leaf, forest.path(leaf), i == forest.main) for i, leaf in enumerate(forest.leaves)]


__all__ = ["Branch", "BranchForest", "branch_forest", "branch_paths"]
