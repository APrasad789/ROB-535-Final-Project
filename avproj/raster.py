"""Draw a scene as a stack of top-down images centered on the ego car.

Coordinates: "ego frame" = x forward, y left (meters), origin at the ego center.
Pixels: row grows downward, col grows rightward; forward is UP in the image.
Used for training samples (build_dataset) and for the policy input in closed_loop, so
both see identical rasters. Channel order is common.CHANNELS.
"""
import cv2
import numpy as np

from avproj.common import (CHANNELS, EGO_COL, EGO_ROW, H, HIST, RES, W)

LANE_TYPES = (0, 1, 2)          # lane centers (undefined, freeway, surface street)
ROAD_LINE_TYPES = tuple(range(5, 14))
ROAD_EDGE_TYPES = (14, 15, 16)
CROSSWALK_TYPES = (18,)
RED_STATES = (1, 4, 7)          # ARROW_STOP, STOP, FLASHING_STOP


def world_to_ego(x, y, ego_x, ego_y, ego_yaw):
    """World (m) -> ego frame (forward, left) in m, for an ego at (ego_x, ego_y, ego_yaw rad)."""
    dx, dy = np.asarray(x) - ego_x, np.asarray(y) - ego_y
    c, s = np.cos(ego_yaw), np.sin(ego_yaw)
    return c * dx + s * dy, -s * dx + c * dy


def ego_to_px(fx, ly):
    """Ego-frame meters -> (row, col) pixel floats."""
    return EGO_ROW - np.asarray(fx) / RES, EGO_COL - np.asarray(ly) / RES


def _points(img, rows, cols, value=255):
    r, c = np.round(rows).astype(int), np.round(cols).astype(int)
    ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
    img[r[ok], c[ok]] = value


def _box(img, cx, cy, yaw, length, width, pose, value=255):
    hl, hw = length / 2.0, width / 2.0
    corners = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]])
    c, s = np.cos(yaw), np.sin(yaw)
    wx = cx + c * corners[:, 0] - s * corners[:, 1]
    wy = cy + s * corners[:, 0] + c * corners[:, 1]
    fx, ly = world_to_ego(wx, wy, *pose)
    rows, cols = ego_to_px(fx, ly)
    pts = np.stack([cols, rows], axis=1).round().astype(np.int32)
    cv2.fillPoly(img, [pts], int(value))


def render(scene, t, pose, ego_trail):
    """Return uint8 array (len(CHANNELS), H, W).

    scene: dict from scene.to_numpy_scene (or update_scene_from_sim)
    t:     current time index
    pose:  (x, y, yaw) of the ego in world coordinates (may be perturbed)
    ego_trail: array (n, 2) of past ego world positions, oldest first
    """
    img = {name: np.zeros((H, W), np.uint8) for name in CHANNELS}
    sdc = scene["sdc"]

    # Map layers
    v = scene["rg_valid"]
    fx, ly = world_to_ego(scene["rg_x"][v], scene["rg_y"][v], *pose)
    rows, cols = ego_to_px(fx, ly)
    types = scene["rg_type"][v]
    for name, tset in (("road_edges", ROAD_EDGE_TYPES), ("lane_centers", LANE_TYPES),
                       ("road_lines", ROAD_LINE_TYPES), ("crosswalks", CROSSWALK_TYPES)):
        m = np.isin(types, tset)
        _points(img[name], rows[m], cols[m])

    if len(scene["route_x"]):
        fx, ly = world_to_ego(scene["route_x"], scene["route_y"], *pose)
        _points(img["route"], *ego_to_px(fx, ly))

    tv = scene["tl_valid"][:, t] & np.isin(scene["tl_state"][:, t], RED_STATES)
    if tv.any():
        fx, ly = world_to_ego(scene["tl_x"][tv, t], scene["tl_y"][tv, t], *pose)
        rows, cols = ego_to_px(fx, ly)
        for r, c in zip(rows, cols):
            if 0 <= r < H and 0 <= c < W:
                cv2.circle(img["red_lights"], (int(c), int(r)), 2, 255, -1)

    # Ego
    _box(img["ego_box"], pose[0], pose[1], pose[2],
         scene["length"][sdc, t], scene["width"][sdc, t], pose)
    if len(ego_trail):
        fx, ly = world_to_ego(ego_trail[:, 0], ego_trail[:, 1], *pose)
        rows, cols = ego_to_px(fx, ly)
        for i, (r, c) in enumerate(zip(rows, cols)):
            if 0 <= r < H and 0 <= c < W:
                cv2.circle(img["ego_past"], (int(c), int(r)), 1,
                           int(80 + 175 * (i + 1) / len(ego_trail)), -1)

    # Other agents: now, and fading past
    for a in range(len(scene["x"])):
        if a == sdc:
            continue
        if scene["valid"][a, t]:
            _box(img["agents_now"], scene["x"][a, t], scene["y"][a, t], scene["yaw"][a, t],
                 scene["length"][a, t], scene["width"][a, t], pose)
        for k in range(1, HIST + 1):
            tp = t - k
            if tp >= 0 and scene["valid"][a, tp]:
                _box(img["agents_past"], scene["x"][a, tp], scene["y"][a, tp],
                     scene["yaw"][a, tp], scene["length"][a, tp], scene["width"][a, tp],
                     pose, value=int(255 * (1 - k / (HIST + 1))))
    return np.stack([img[n] for n in CHANNELS])


def drivable_mask(raster):
    """Approximate drivable area: lane centers dilated by ~2 m (about half a lane each
    side), as 0/1 uint8."""
    lanes = raster[CHANNELS.index("lane_centers")]
    k = int(round(2.0 / RES)) * 2 + 1
    return (cv2.dilate(lanes, np.ones((k, k), np.uint8)) > 0).astype(np.uint8)


def occupancy_masks(scene, t, pose, key_steps):
    """Other agents' LOGGED boxes at future steps t+1+k, drawn in the ego frame."""
    out = np.zeros((len(key_steps), H, W), np.uint8)
    sdc = scene["sdc"]
    T = scene["x"].shape[1]
    for i, k in enumerate(key_steps):
        tf = t + 1 + k
        if tf >= T:
            continue
        for a in range(len(scene["x"])):
            if a != sdc and scene["valid"][a, tf]:
                _box(out[i], scene["x"][a, tf], scene["y"][a, tf], scene["yaw"][a, tf],
                     scene["length"][a, tf], scene["width"][a, tf], pose, value=1)
    return out
