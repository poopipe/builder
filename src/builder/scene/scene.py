"""CPU scene: a collection of nodes and group selection"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from builder.scene.order import move_sibling_before as order_move_sibling_before
from builder.scene.order import reorder_sibling as order_reorder_sibling
from builder.scene.scene_types import MeshId, Node
from builder.session_journal import SessionJournal


@dataclass(frozen=True)
class RemovedNode:
    """snapshot of a node removed from the scene, for cache invalidation"""

    id: str
    parent_id: str | None
    mesh_id: MeshId | None


@dataclass
class Scene:
    """mutable node collection. Commands mutate this; the view only reads it"""

    nodes: dict[str, Node] = field(default_factory=dict)
    # ordered: the first entry is the target of the parent command
    selected_ids: list[str] = field(default_factory=list)
    revision: int = 0
    structure_revision: int = 0
    dirty_ids: set[str] = field(default_factory=set)
    added_ids: set[str] = field(default_factory=set)
    removed: list[RemovedNode] = field(default_factory=list)
    journal: SessionJournal | None = field(default=None, repr=False)

    def bump_revision(self) -> None:
        """invalidate cached draw state for this scene"""
        self.revision += 1

    def mark_structure_changed(self) -> None:
        """force a full draw-cache rebuild on the next sync"""
        self.structure_revision += 1
        self.dirty_ids.clear()
        self.added_ids.clear()
        self.removed.clear()
        self.bump_revision()

    def set_node(self, node: Node) -> None:
        """insert or replace one node; transform-only edits stay incremental"""
        old: Node | None = self.nodes.get(node.id)
        self.nodes[node.id] = node
        if old is None:
            self.added_ids.add(node.id)
            self.bump_revision()
            return
        if old.visible != node.visible:
            # ancestor visibility can change batch membership for descendants
            self.mark_structure_changed()
            return
        if (
            old.parent_id != node.parent_id
            or old.mesh_id != node.mesh_id
            or old.color_index != node.color_index
        ):
            self.removed.append(
                RemovedNode(id=old.id, parent_id=old.parent_id, mesh_id=old.mesh_id)
            )
            self.added_ids.add(node.id)
            self.bump_revision()
            return
        self.dirty_ids.add(node.id)
        self.bump_revision()

    def add_nodes(self, nodes: Sequence[Node]) -> None:
        """insert or replace nodes by id"""
        if not nodes:
            return
        visibility_changed: bool = False
        node: Node
        for node in nodes:
            old: Node | None = self.nodes.get(node.id)
            self.nodes[node.id] = node
            if old is None:
                self.added_ids.add(node.id)
                continue
            if old.visible != node.visible:
                visibility_changed = True
                continue
            if (
                old.parent_id != node.parent_id
                or old.mesh_id != node.mesh_id
                or old.color_index != node.color_index
            ):
                self.removed.append(
                    RemovedNode(
                        id=old.id, parent_id=old.parent_id, mesh_id=old.mesh_id
                    )
                )
                self.added_ids.add(node.id)
            else:
                self.dirty_ids.add(node.id)
        if visibility_changed:
            self.mark_structure_changed()
            return
        self.bump_revision()

    def remove_nodes(self, node_ids: Iterable[str]) -> None:
        """remove nodes by id; missing ids are ignored"""
        removed_any: bool = False
        node_id: str
        for node_id in node_ids:
            node: Node | None = self.nodes.pop(node_id, None)
            if node is None:
                continue
            if node_id in self.selected_ids:
                self.selected_ids.remove(node_id)
            self.added_ids.discard(node_id)
            self.dirty_ids.discard(node_id)
            self.removed.append(
                RemovedNode(id=node.id, parent_id=node.parent_id, mesh_id=node.mesh_id)
            )
            removed_any = True
        if removed_any:
            self.bump_revision()

    def clear_nodes(self) -> None:
        """remove every node and clear selection"""
        if not self.nodes and not self.selected_ids:
            return
        self.nodes.clear()
        self.selected_ids.clear()
        self.mark_structure_changed()

    def all_nodes(self) -> list[Node]:
        """return nodes in insertion order (dict order)"""
        return list(self.nodes.values())

    def record_selection(self) -> None:
        """append current selection to the session journal when attached"""
        if self.journal is None:
            return
        self.journal.record("selection", selected_ids=list(self.selected_ids))

    def set_selection(self, group_ids: Iterable[str]) -> None:
        """replace the selection, preserving order and dropping duplicates"""
        ordered: list[str] = []
        group_id: str
        for group_id in group_ids:
            if group_id not in ordered:
                ordered.append(group_id)
        self.selected_ids = ordered
        self.record_selection()

    def clear_selection(self) -> None:
        """clear the current selection"""
        self.selected_ids.clear()
        self.record_selection()

    def toggle_selection(self, group_id: str) -> None:
        """add a group id to the end of the selection, or remove it"""
        if group_id in self.selected_ids:
            self.selected_ids.remove(group_id)
        else:
            self.selected_ids.append(group_id)
        self.record_selection()

    def first_selected(self) -> str | None:
        """return the id that parenting treats as the target, or none"""
        return self.selected_ids[0] if self.selected_ids else None

    def reorder_sibling(self, node_id: str, delta: int) -> bool:
        """swap node with a sibling; false when no-op"""
        rebuilt: dict[str, Node] | None = order_reorder_sibling(
            self.nodes, node_id, delta
        )
        if rebuilt is None:
            return False
        self.nodes = rebuilt
        self.mark_structure_changed()
        if self.journal is not None:
            self.journal.record(
                "reorder_sibling", node_id=node_id, delta=int(delta)
            )
        return True

    def move_sibling_before(
        self, node_id: str, before_id: str | None
    ) -> bool:
        """move node among siblings before before_id (none = end); false when no-op"""
        rebuilt: dict[str, Node] | None = order_move_sibling_before(
            self.nodes, node_id, before_id
        )
        if rebuilt is None:
            return False
        self.nodes = rebuilt
        self.mark_structure_changed()
        if self.journal is not None:
            self.journal.record(
                "move_sibling_before",
                node_id=node_id,
                before_id=before_id,
            )
        return True
