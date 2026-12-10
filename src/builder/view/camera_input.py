"""orbit / pan / fly / dolly camera input"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from pyray import (
    Camera3D,
    KeyboardKey,
    MouseButton,
    Vector2,
    Vector3,
    get_frame_time,
    get_mouse_wheel_move,
    is_key_down,
    is_mouse_button_down,
    is_mouse_button_pressed,
    is_mouse_button_released,
    vector3_add,
    vector3_cross_product,
    vector3_length,
    vector3_normalize,
    vector3_scale,
    vector3_subtract,
)

from builder.view.orbit_move import dolly_move_delta, fly_move_delta, nudged_move_speed
from builder.view.orbit_state import OrbitState


@dataclass
class CameraDragState:
    """right-orbit / middle-pan drag session"""

    dragging_orbit: bool = False
    dragging_pan: bool = False
    last_mouse: Vector2 = field(default_factory=lambda: Vector2(0.0, 0.0))


def fly_keys_held() -> bool:
    """true if any wasd/qe fly key is down"""
    return (
        is_key_down(KeyboardKey.KEY_W)
        or is_key_down(KeyboardKey.KEY_A)
        or is_key_down(KeyboardKey.KEY_S)
        or is_key_down(KeyboardKey.KEY_D)
        or is_key_down(KeyboardKey.KEY_Q)
        or is_key_down(KeyboardKey.KEY_E)
    )


def apply_keyboard_fly(
    orbit: OrbitState,
    text_focused: bool,
    apply_orbit: Callable[[], None],
) -> None:
    """wasd strafe on xz, qe world up/down; skipped while typing"""
    if text_focused:
        return
    move_forward: float = 0.0
    move_right: float = 0.0
    move_up: float = 0.0
    if is_key_down(KeyboardKey.KEY_W):
        move_forward += 1.0
    if is_key_down(KeyboardKey.KEY_S):
        move_forward -= 1.0
    if is_key_down(KeyboardKey.KEY_D):
        move_right += 1.0
    if is_key_down(KeyboardKey.KEY_A):
        move_right -= 1.0
    if is_key_down(KeyboardKey.KEY_E):
        move_up += 1.0
    if is_key_down(KeyboardKey.KEY_Q):
        move_up -= 1.0
    if move_forward == 0.0 and move_right == 0.0 and move_up == 0.0:
        return
    delta: Vector3 = fly_move_delta(
        orbit.yaw,
        move_forward,
        move_right,
        move_up,
        orbit.distance,
        orbit.move_speed,
        get_frame_time(),
    )
    if vector3_length(delta) < 1e-12:
        return
    assert orbit.target is not None
    orbit.target = vector3_add(orbit.target, delta)
    apply_orbit()


def apply_fly_wheel(orbit: OrbitState, text_focused: bool) -> bool:
    """while flying, wheel nudges move_speed; true if the wheel was used"""
    if text_focused or not fly_keys_held():
        return False
    wheel: float = get_mouse_wheel_move()
    if wheel == 0.0:
        return False
    # scroll up = faster, matching + stepper
    orbit.move_speed = nudged_move_speed(
        orbit.move_speed, 1 if wheel > 0.0 else -1
    )
    return True


def clear_camera_drags(drag: CameraDragState) -> None:
    """drop orbit/pan when the pointer leaves the viewport or ui blocks"""
    drag.dragging_orbit = False
    drag.dragging_pan = False


def update_camera_mouse(
    drag: CameraDragState,
    orbit: OrbitState,
    camera: Camera3D,
    mouse: Vector2,
    fly_used_wheel: bool,
    apply_orbit: Callable[[], None],
) -> None:
    """right-orbit, middle-pan, and wheel dolly when not consumed by fly"""
    if is_mouse_button_pressed(MouseButton.MOUSE_BUTTON_RIGHT):
        drag.dragging_orbit = True
        drag.last_mouse = mouse
    if is_mouse_button_pressed(MouseButton.MOUSE_BUTTON_MIDDLE):
        drag.dragging_pan = True
        drag.last_mouse = mouse
    if is_mouse_button_released(MouseButton.MOUSE_BUTTON_RIGHT):
        drag.dragging_orbit = False
    if is_mouse_button_released(MouseButton.MOUSE_BUTTON_MIDDLE):
        drag.dragging_pan = False

    if drag.dragging_orbit and is_mouse_button_down(MouseButton.MOUSE_BUTTON_RIGHT):
        dx: float = mouse.x - drag.last_mouse.x
        dy: float = mouse.y - drag.last_mouse.y
        orbit.yaw -= dx * 0.35
        orbit.pitch += dy * 0.35
        drag.last_mouse = mouse
        apply_orbit()

    if drag.dragging_pan and is_mouse_button_down(MouseButton.MOUSE_BUTTON_MIDDLE):
        dx = mouse.x - drag.last_mouse.x
        dy = mouse.y - drag.last_mouse.y
        drag.last_mouse = mouse
        forward: Vector3 = vector3_normalize(
            vector3_subtract(camera.target, camera.position)
        )
        right: Vector3 = vector3_normalize(
            vector3_cross_product(forward, camera.up)
        )
        up: Vector3 = vector3_normalize(vector3_cross_product(right, forward))
        scale: float = orbit.distance * 0.0025
        delta: Vector3 = vector3_add(
            vector3_scale(right, -dx * scale),
            vector3_scale(up, dy * scale),
        )
        assert orbit.target is not None
        orbit.target = vector3_add(orbit.target, delta)
        apply_orbit()

    if not fly_used_wheel:
        wheel: float = get_mouse_wheel_move()
        if wheel != 0.0:
            look: Vector3 = vector3_subtract(camera.target, camera.position)
            dolly: Vector3 = dolly_move_delta(
                look,
                wheel,
                orbit.distance,
                orbit.zoom_speed,
            )
            assert orbit.target is not None
            orbit.target = vector3_add(orbit.target, dolly)
            apply_orbit()
