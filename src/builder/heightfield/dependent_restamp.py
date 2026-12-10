"""restamp underlay-dependent edit layers above a changed stack layer"""

from __future__ import annotations

from builder.heightfield.heightfield_types import (
    HeightEditLayer,
    Heightfield,
    RoadSectionsHeightSource,
    VectorHeightSource,
    VectorRoadHeightSource,
    VectorSculptHeightSource,
)
from builder.heightfield.heightmap_catalog import HeightmapCatalog
from builder.heightfield.road_sections.part_catalog import RoadPartsCatalog
from builder.scene.scene_types import Node

WorldAabb = tuple[float, float, float, float]


def edit_layer_index_for_source_node(
    heightfield: Heightfield, layer_node_id: str
) -> int | None:
    """edit-layer index whose source references layer_node_id, if any"""
    layer_index: int
    layer: HeightEditLayer
    for layer_index, layer in enumerate(heightfield.edit_layers):
        match layer.height:
            case VectorHeightSource(
                layer_node_id=source_id
            ) if source_id == layer_node_id:
                return layer_index
            case VectorSculptHeightSource(
                layer_node_id=source_id
            ) if source_id == layer_node_id:
                return layer_index
            case VectorRoadHeightSource(
                layer_node_id=source_id
            ) if source_id == layer_node_id:
                return layer_index
            case RoadSectionsHeightSource(
                layer_node_id=source_id
            ) if source_id == layer_node_id:
                return layer_index
            case _:
                pass
    return None


def restamp_absolute_layers_above(
    catalog: HeightmapCatalog,
    nodes: dict[str, Node],
    heightfield_group_id: str,
    changed_layer_index: int,
    dirty_world_aabb: WorldAabb | None,
    *,
    road_parts: RoadPartsCatalog | None = None,
    defer_gpu: bool = True,
    heightfield_gpu: object | None = None,
) -> None:
    """dirty-restamp vector/road layers strictly above a changed underlay layer

    additive vector sculpt/height and absolute road bakes both sample the stack
    below; underlay edits must rebake them or deltas stay stale
    """
    group: Node | None = nodes.get(heightfield_group_id)
    if group is None or group.heightfield is None:
        return
    heightfield: Heightfield = group.heightfield
    layer_index: int
    layer: HeightEditLayer
    for layer_index, layer in enumerate(heightfield.edit_layers):
        if layer_index <= changed_layer_index:
            continue
        match layer.height:
            case RoadSectionsHeightSource(
                layer_node_id=layer_node_id,
            ):
                from builder.heightfield.road_sections.rasterize import (
                    regenerate_road_sections_for_node,
                )

                regenerate_road_sections_for_node(
                    catalog,
                    nodes,
                    heightfield_group_id,
                    layer_node_id,
                    road_parts=road_parts,
                    dirty_world_aabb=dirty_world_aabb,
                    defer_gpu=defer_gpu,
                )
            case (
                VectorHeightSource(layer_node_id=layer_node_id)
                | VectorSculptHeightSource(layer_node_id=layer_node_id)
                | VectorRoadHeightSource(layer_node_id=layer_node_id)
            ):
                from builder.heightfield.vector.rasterize import (
                    regenerate_vector_layer_for_node,
                )

                regenerate_vector_layer_for_node(
                    catalog,
                    nodes,
                    heightfield_group_id,
                    layer_node_id,
                    dirty_world_aabb=dirty_world_aabb,
                    defer_gpu=defer_gpu,
                    heightfield_gpu=heightfield_gpu,
                )
            case _:
                pass
