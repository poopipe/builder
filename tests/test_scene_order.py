"""sibling reorder helpers for scene dict insertion order"""

from __future__ import annotations

import unittest

from pyray import Vector3

from builder.scene.order import (
    move_sibling_before,
    reorder_sibling,
    sibling_ids,
)
from builder.scene.scene import Scene
from builder.scene.scene_types import Node, transform_at


def _node(node_id: str, parent_id: str | None) -> Node:
    return Node(
        id=node_id,
        parent_id=parent_id,
        transform=transform_at(Vector3(0.0, 0.0, 0.0)),
        mesh_id=None,
    )


class TestSceneOrder(unittest.TestCase):
    def test_reorder_sibling_swaps_adjacent(self) -> None:
        nodes: dict[str, Node] = {
            "root": _node("root", None),
            "a": _node("a", "root"),
            "b": _node("b", "root"),
            "c": _node("c", "root"),
            "other": _node("other", None),
        }
        rebuilt = reorder_sibling(nodes, "b", -1)
        assert rebuilt is not None
        self.assertEqual(sibling_ids(rebuilt, "root"), ["b", "a", "c"])
        self.assertEqual(list(rebuilt.keys()), ["root", "b", "a", "c", "other"])

    def test_reorder_sibling_no_op_at_ends(self) -> None:
        nodes: dict[str, Node] = {
            "a": _node("a", "p"),
            "b": _node("b", "p"),
        }
        self.assertIsNone(reorder_sibling(nodes, "a", -1))
        self.assertIsNone(reorder_sibling(nodes, "b", 1))
        self.assertIsNone(reorder_sibling(nodes, "missing", 1))

    def test_move_sibling_before_to_end(self) -> None:
        nodes: dict[str, Node] = {
            "keep": _node("keep", None),
            "a": _node("a", "p"),
            "x": _node("x", None),
            "b": _node("b", "p"),
            "c": _node("c", "p"),
        }
        rebuilt = move_sibling_before(nodes, "a", None)
        assert rebuilt is not None
        self.assertEqual(sibling_ids(rebuilt, "p"), ["b", "c", "a"])
        self.assertEqual(
            list(rebuilt.keys()), ["keep", "b", "x", "c", "a"]
        )

    def test_move_sibling_before_rejects_cross_parent(self) -> None:
        nodes: dict[str, Node] = {
            "a": _node("a", "p1"),
            "b": _node("b", "p2"),
        }
        self.assertIsNone(move_sibling_before(nodes, "a", "b"))

    def test_scene_wrapper_bumps_structure(self) -> None:
        scene: Scene = Scene(
            nodes={
                "a": _node("a", "p"),
                "b": _node("b", "p"),
            }
        )
        before: int = scene.structure_revision
        self.assertTrue(scene.reorder_sibling("a", 1))
        self.assertEqual(sibling_ids(scene.nodes, "p"), ["b", "a"])
        self.assertGreater(scene.structure_revision, before)
        self.assertFalse(scene.reorder_sibling("a", 1))


if __name__ == "__main__":
    unittest.main()
