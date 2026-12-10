"""Perturbations, recovery labels, and the clearance score.

Library code for build_dataset (labels, bins, clearance) and closed_loop (the same
smoothstep trail bending and curvature bin). Units: m, rad, 0.1 s steps.
"""
import numpy as np

from avproj.common import (CURVE_THRESH, DLAT_BINS, DT, DYAW_BINS, HIST, HORIZON)
from avproj.raster import ROAD_EDGE_TYPES, world_to_ego


def wrap(a):
    """Angle(s) wrapped to [-pi, pi) rad."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def smoothstep(u):
    """3u^2 - 2u^3 on [0, 1]: 0 -> 1 with zero slope at both ends."""
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def perturbed_pose(scene, t, dlat, dyaw):
    """Shift the logged ego pose at time t sideways (left = +) and rotate it."""
    sdc = scene["sdc"]
    x, y, yaw = scene["x"][sdc, t], scene["y"][sdc, t], scene["yaw"][sdc, t]
    return (x - np.sin(yaw) * dlat, y + np.cos(yaw) * dlat, wrap(yaw + dyaw))


def ego_trail(scene, t, pose):
    """Past ego positions, blended so the trail leads into the (perturbed) pose."""
    sdc = scene["sdc"]
    ts = np.arange(t - HIST, t)
    ts = ts[ts >= 0]
    ok = scene["valid"][sdc, ts]
    ts = ts[ok]
    if len(ts) == 0:
        return np.zeros((0, 2))
    ox = pose[0] - scene["x"][sdc, t]
    oy = pose[1] - scene["y"][sdc, t]
    w = smoothstep((ts - (t - HIST)) / HIST)          # 0 far in the past -> 1 now
    return np.stack([scene["x"][sdc, ts] + w * ox, scene["y"][sdc, ts] + w * oy], 1)


def recovery_target(scene, t, pose):
    """Future waypoints (HORIZON, 3) = (x fwd, y left, yaw) in the frame of `pose`.

    The offset between `pose` and the logged pose fades out smoothly, so the
    target path rejoins the expert trajectory by the end of the horizon.
    With an unperturbed pose this is exactly the expert's future.
    Returns None if the future is not fully valid.
    """
    sdc = scene["sdc"]
    ts = np.arange(t + 1, t + 1 + HORIZON)
    if ts[-1] >= scene["x"].shape[1] or not scene["valid"][sdc, ts].all():
        return None
    ox = pose[0] - scene["x"][sdc, t]
    oy = pose[1] - scene["y"][sdc, t]
    oyaw = wrap(pose[2] - scene["yaw"][sdc, t])
    fade = 1.0 - smoothstep(np.arange(1, HORIZON + 1) / HORIZON)
    wx = scene["x"][sdc, ts] + fade * ox
    wy = scene["y"][sdc, ts] + fade * oy
    wyaw = wrap(scene["yaw"][sdc, ts] + fade * oyaw)
    fx, ly = world_to_ego(wx, wy, *pose)
    return np.stack([fx, ly, wrap(wyaw - pose[2])], 1).astype(np.float32)


def is_feasible(target, max_yaw_rate=0.25):
    """Reject labels that turn too sharply per 0.1 s step (curvature filter)."""
    yaws = np.concatenate([[0.0], target[:, 2]])
    return np.abs(wrap(np.diff(yaws))).max() <= max_yaw_rate


def curvature_bin(scene, t):
    """0 = straight, 1 = curve: expert heading change over the next 2 s > CURVE_THRESH rad."""
    sdc = scene["sdc"]
    t2 = min(t + HORIZON, scene["x"].shape[1] - 1)
    turn = abs(wrap(scene["yaw"][sdc, t2] - scene["yaw"][sdc, t]))
    return int(turn > CURVE_THRESH)


def bin_index(dlat, dyaw, curve):
    """Bin 0..17 from |dlat| (m), |dyaw| (rad) and the curvature bin. Signs are pooled."""
    i = np.digitize(abs(dlat), DLAT_BINS) - 1
    j = np.digitize(abs(dyaw), DYAW_BINS) - 1
    return int((i * (len(DYAW_BINS) - 1) + j) * 2 + curve)


def _footprint(x, y, yaw, length, width, n_l=5, n_w=3):
    u = np.linspace(-length / 2, length / 2, n_l)
    v = np.linspace(-width / 2, width / 2, n_w)
    uu, vv = np.meshgrid(u, v)
    uu, vv = uu.ravel(), vv.ravel()
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([x + c * uu - s * vv, y + s * uu + c * vv], 1)


def clearance(scene, t, pose, steps=10):
    """Minimum distance (m) from the ego footprint to road edges or other agents
    while replaying `steps` x 0.1 s of the EXPERT's motion from `pose`.
    Lower = riskier. Negative values are clipped to 0 (contact)."""
    sdc = scene["sdc"]
    L, Wd = scene["length"][sdc, t], scene["width"][sdc, t]
    v = scene["rg_valid"] & np.isin(scene["rg_type"], ROAD_EDGE_TYPES)
    edges = np.stack([scene["rg_x"][v], scene["rg_y"][v]], 1)
    edges = edges[np.hypot(edges[:, 0] - pose[0], edges[:, 1] - pose[1]) < 40]
    best = np.inf
    for k in range(1, steps + 1):
        tk = t + k
        if tk >= scene["x"].shape[1] or not scene["valid"][sdc, tk]:
            break
        # expert's motion from t to tk, expressed relative to the logged pose at t
        fx, ly = world_to_ego(scene["x"][sdc, tk], scene["y"][sdc, tk],
                              scene["x"][sdc, t], scene["y"][sdc, t], scene["yaw"][sdc, t])
        c, s = np.cos(pose[2]), np.sin(pose[2])
        px, py = pose[0] + c * fx - s * ly, pose[1] + s * fx + c * ly
        pyaw = pose[2] + wrap(scene["yaw"][sdc, tk] - scene["yaw"][sdc, t])
        fp = _footprint(px, py, pyaw, L, Wd)
        if len(edges):
            d = np.hypot(fp[:, None, 0] - edges[None, :, 0], fp[:, None, 1] - edges[None, :, 1])
            best = min(best, d.min())
        for a in range(len(scene["x"])):
            if a == sdc or not scene["valid"][a, tk]:
                continue
            if np.hypot(scene["x"][a, tk] - px, scene["y"][a, tk] - py) > 15:
                continue
            fa = _footprint(scene["x"][a, tk], scene["y"][a, tk], scene["yaw"][a, tk],
                            scene["length"][a, tk], scene["width"][a, tk])
            d = np.hypot(fp[:, None, 0] - fa[None, :, 0], fp[:, None, 1] - fa[None, :, 1])
            best = min(best, d.min())
    return float(best if np.isfinite(best) else 99.0)


# ---------------------------------------------------------------------------
# Controller-generated recovery labels (replaces the geometric blend for
# perturbed samples). A kinematic bicycle model is steered back to the expert
# path by pure pursuit, so every label is drivable by construction. Labels are
# then rejected if they break the validity checks below.
# ---------------------------------------------------------------------------
WHEELBASE = 2.8          # m
MAX_STEER = 0.5          # rad
MAX_STEER_RATE = 0.7     # rad/s
MAX_LAT_ACC = 6.0        # m/s^2 (firm but realistic; steering is capped to respect it)
LOOKAHEAD_MIN = 4.0      # m
LOOKAHEAD_GAIN = 0.8     # s  (lookahead = max(LOOKAHEAD_MIN, gain * speed))


def _expert_path(scene, t, extra=30):
    sdc = scene["sdc"]
    T = scene["x"].shape[1]
    ts = np.arange(t, min(T, t + HORIZON + extra + 1))
    ts = ts[scene["valid"][sdc, ts]]
    return np.stack([scene["x"][sdc, ts], scene["y"][sdc, ts]], 1)


def _cross_track(path, x, y):
    d = np.hypot(path[:, 0] - x, path[:, 1] - y)
    return float(d.min()), int(d.argmin())


def controller_recovery(scene, t, pose):
    """Roll out a kinematic bicycle model from `pose`, tracking the expert path
    with pure pursuit at the expert's speed. Returns (target, info) where target
    is (HORIZON, 3) in the frame of `pose` (like recovery_target) and info holds
    the numbers the validity checks need. Returns (None, reason) if the expert
    future is not valid."""
    sdc = scene["sdc"]
    ts = np.arange(t + 1, t + 1 + HORIZON)
    if ts[-1] >= scene["x"].shape[1] or not scene["valid"][sdc, ts].all():
        return None, "invalid_future"
    path = _expert_path(scene, t)
    speeds = np.hypot(scene["vel_x"][sdc, t:t + HORIZON], scene["vel_y"][sdc, t:t + HORIZON])
    v0 = max(speeds[0], 0.5)
    yaw_rate0 = wrap(scene["yaw"][sdc, t + 1] - scene["yaw"][sdc, t]) / DT
    # start with the steering the expert is using, so the label doesn't jerk at step 0
    steer = float(np.clip(np.arctan(WHEELBASE * yaw_rate0 / v0), -MAX_STEER, MAX_STEER))
    x, y, yaw = pose
    d0, _ = _cross_track(path, x, y)
    out, max_lat_acc = [], 0.0
    for k in range(HORIZON):
        v = float(speeds[k])
        ld = max(LOOKAHEAD_MIN, LOOKAHEAD_GAIN * v)
        _, i = _cross_track(path, x, y)
        j = i
        while j < len(path) - 1 and np.hypot(path[j, 0] - x, path[j, 1] - y) < ld:
            j += 1
        fx, ly = world_to_ego(path[j, 0], path[j, 1], x, y, yaw)
        alpha = np.arctan2(ly, fx)
        want = np.arctan(2 * WHEELBASE * np.sin(alpha) / max(np.hypot(fx, ly), 1e-3))
        dmax = MAX_STEER_RATE * DT
        # grip limit: never ask for more than MAX_LAT_ACC of sideways acceleration
        lim = min(MAX_STEER, np.arctan(MAX_LAT_ACC * WHEELBASE / max(v, 0.1) ** 2))
        steer = float(np.clip(np.clip(want, steer - dmax, steer + dmax), -lim, lim))
        yaw_rate = v / WHEELBASE * np.tan(steer)
        max_lat_acc = max(max_lat_acc, abs(v * yaw_rate))
        x += v * np.cos(yaw) * DT
        y += v * np.sin(yaw) * DT
        yaw = wrap(yaw + yaw_rate * DT)
        out.append((x, y, yaw))
    out = np.array(out)
    d_end, _ = _cross_track(path, out[-1, 0], out[-1, 1])
    fx, ly = world_to_ego(out[:, 0], out[:, 1], *pose)
    target = np.stack([fx, ly, wrap(out[:, 2] - pose[2])], 1).astype(np.float32)
    return target, {"d0": d0, "d_end": d_end, "max_lat_acc": max_lat_acc}


def footprint_mask_stats(target, drivable, occ, key_steps, length=4.8, width=2.0):
    """Fraction of footprint points off the drivable mask, and on other agents,
    at the key steps. Same geometry as the training losses (nearest pixel)."""
    from avproj.common import EGO_COL, EGO_ROW, H, RES, W
    u = np.linspace(-length / 2, length / 2, 5)
    v = np.linspace(-width / 2, width / 2, 3)
    uu, vv = [a.ravel() for a in np.meshgrid(u, v)]
    off, hit = [], []
    for i, k in enumerate(key_steps):
        px, py, pyaw = target[k]
        c, s = np.cos(pyaw), np.sin(pyaw)
        fx = px + c * uu - s * vv
        ly = py + s * uu + c * vv
        r = np.clip(np.round(EGO_ROW - fx / RES).astype(int), 0, H - 1)
        col = np.clip(np.round(EGO_COL - ly / RES).astype(int), 0, W - 1)
        off.append(1.0 - drivable[r, col].mean())
        hit.append(occ[i][r, col].mean())
    return float(np.mean(off)), float(np.mean(hit))


def check_label(info, off, hit, expert_off, expert_hit):
    """Return None if the label is valid, else the reason it was rejected.

    lateral_accel: peak |v * yaw_rate| above MAX_LAT_ACC. Steering is already capped to
      respect it, so this only fires on rounding (rare).
    leaves_road: off-drivable fraction more than 0.10 above the expert's own (the mask
      is approximate, so the expert is the reference, not zero).
    hits_agent: any more overlap with logged agents than the expert's path had.
    no_convergence: still more than max(0.3 m, half the initial offset) from the path
      after 2 s.
    """
    if info["max_lat_acc"] > MAX_LAT_ACC:
        return "lateral_accel"
    if off > expert_off + 0.10:
        return "leaves_road"
    if hit > expert_hit + 1e-6:
        return "hits_agent"
    if info["d_end"] > max(0.3, 0.5 * info["d0"]):
        return "no_convergence"
    return None
