"""spherical orbit camera state"""

from __future__ import annotations

from dataclasses import dataclass

from pyray import Vector3

from builder.view.orbit_move import view_distance_default


@dataclass
class OrbitState:
    """spherical orbit camera around a target (distances in meters)"""

    yaw: float = 45.0
    pitch: float = 30.0
    distance: float = 10.0
    zoom_speed: float = 1.0
    move_speed: float = 100.0
    view_distance: float = view_distance_default
    target: Vector3 | None = None

    def __post_init__(self) -> None:
        if self.target is None:
            self.target = Vector3(0.0, 0.0, 0.0)
