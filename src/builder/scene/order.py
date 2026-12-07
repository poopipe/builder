"""reorder sibling nodes in scene dict insertion order"""

from __future__ import annotations

from builder.scene.scene_types import Node


def sibling_ids(
    nodes: dict[str, Node], parent_id: str | None
) -> list[str]:
    """ids of direct children of parent_id in current dict order"""
    return [
        node_id
        for node_id, node in nodes.items()
        if node.parent_id == parent_id
    ]


def rebuild_with_sibling_order(
    nodes: dict[str, Node],
    parent_id: str | None,
    ordered_sibling_ids: list[str],
) -> dict[str, Node]:
    """permute sibling slots in dict order; other keys keep their positions"""
    sibling_set: set[str] = set(ordered_sibling_ids)
    expected: set[str] = set(sibling_ids(nodes, parent_id))
    if sibling_set != expected or len(ordered_sibling_ids) != len(expected):
        raise ValueError("ordered_sibling_ids must list every sibling exactly once")
    rebuilt: dict[str, Node] = {}
    next_sib: int = 0
    node_id: str
    for node_id, node in nodes.items():
        if node_id in sibling_set:
            sib_id: str = ordered_sibling_ids[next_sib]
            rebuilt[sib_id] = nodes[sib_id]
            next_sib += 1
            continue
        rebuilt[node_id] = node
    return rebuilt


def reorder_sibling(
    nodes: dict[str, Node], node_id: str, delta: int
) -> dict[str, Node] | None:
    """swap node with sibling delta steps away (-1 up, +1 down); none if no-op"""
    if delta == 0:
        return None
    node: Node | None = nodes.get(node_id)
    if node is None:
        return None
    siblings: list[str] = sibling_ids(nodes, node.parent_id)
    if node_id not in siblings:
        return None
    index: int = siblings.index(node_id)
    target: int = index + int(delta)
    if target < 0 or target >= len(siblings):
        return None
    siblings[index], siblings[target] = siblings[target], siblings[index]
    return rebuild_with_sibling_order(nodes, node.parent_id, siblings)


def move_sibling_before(
    nodes: dict[str, Node],
    node_id: str,
    before_id: str | None,
) -> dict[str, Node] | None:
    """move node among siblings so it sits before before_id (none = end)

    returns none when missing, different parents, or already in place
    """
    node: Node | None = nodes.get(node_id)
    if node is None:
        return None
    parent_id: str | None = node.parent_id
    siblings: list[str] = sibling_ids(nodes, parent_id)
    if node_id not in siblings:
        return None
    if before_id is not None:
        before: Node | None = nodes.get(before_id)
        if before is None or before.parent_id != parent_id:
            return None
        if before_id == node_id:
            return None
    without: list[str] = [sib for sib in siblings if sib != node_id]
    new_order: list[str]
    if before_id is None:
        new_order = without + [node_id]
    else:
        insert_at: int = without.index(before_id)
        new_order = without[:insert_at] + [node_id] + without[insert_at:]
    if new_order == siblings:
        return None
    return rebuild_with_sibling_order(nodes, parent_id, new_order)
