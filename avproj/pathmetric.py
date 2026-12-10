"""Errors relative to the expert's logged PATH (not the expert's pose at the same instant).

Used by closed_loop.py for the v2 recovery metric and route progress. Pure numpy, so it
can be tested without Waymax.

A car exactly on the expert's path but a few meters behind the expert is ON the path
(the old time-matched metric called that off course on curves), and a car ahead of the
expert along the expert's tangent but off the curved path is OFF the path.
"""
import numpy as np


def wrap(a):
    """Angle(s) wrapped to [-pi, pi) rad."""
    return (a + np.pi) % (2 * np.pi) - np.pi


class ExpertPath:
    """The SDC's logged track as a polyline, with arc length s (m) along it."""

    def __init__(self, x, y, valid, min_step=0.05, min_length=1.0):
        """x, y, valid: the SDC's logged track over all timesteps (1D arrays, m).

        Points closer than min_step (m) to the previous kept point are dropped, and the
        path is usable (self.ok) only if it is at least min_length (m) long. Below that
        the expert is basically stationary, its heading is noise, and closed_loop falls
        back to the time-matched (tangent) recovery check.
        """
        x, y, valid = np.asarray(x, float), np.asarray(y, float), np.asarray(valid, bool)
        ts = np.flatnonzero(valid)
        # arc length of the logged position at each timestep (interpolated where invalid)
        if len(ts) >= 2:
            d = np.hypot(np.diff(x[ts]), np.diff(y[ts]))
            s_valid = np.concatenate([[0.0], np.cumsum(d)])
            self.s_time = np.interp(np.arange(len(x)), ts, s_valid)
        else:
            self.s_time = np.zeros(len(x))
        # polyline without near-duplicate points (a stopped car has no direction)
        pts = []
        for t in ts:
            p = (x[t], y[t])
            if not pts or np.hypot(p[0] - pts[-1][0], p[1] - pts[-1][1]) >= min_step:
                pts.append(p)
        self.pts = np.array(pts, float).reshape(-1, 2)
        self.ok = len(self.pts) >= 2 and float(
            np.hypot(*np.diff(self.pts, axis=0).T).sum()) >= min_length   # a creeping expert has no usable direction
        if self.ok:
            self.a = self.pts[:-1]
            self.d = np.diff(self.pts, axis=0)
            self.len = np.hypot(self.d[:, 0], self.d[:, 1])
            self.head = np.arctan2(self.d[:, 1], self.d[:, 0])
            self.cum = np.concatenate([[0.0], np.cumsum(self.len)])
            # heading at each vertex = circular mean of its two segments, so the path
            # heading changes smoothly along a curve instead of jumping at vertices
            h = self.head
            mid = h[:-1] + 0.5 * wrap(h[1:] - h[:-1])
            self.vhead = np.concatenate([[h[0]], mid, [h[-1]]])
        # self.cum (polyline arc length) and self.s_time (arc length per timestep) measure
        # the same track; they differ by less than min_step per dropped near-duplicate.

    def project(self, px, py, s_min=-np.inf):
        """Nearest point on the path with arc length >= s_min (keeps progress consistent
        on paths that loop back near themselves). Returns (distance, path heading, s)."""
        if not self.ok:
            return np.nan, np.nan, np.nan
        rel = np.array([px, py]) - self.a
        u = np.clip((rel * self.d).sum(1) / np.maximum(self.len ** 2, 1e-12), 0.0, 1.0)
        q = self.a + u[:, None] * self.d
        dist = np.hypot(q[:, 0] - px, q[:, 1] - py)
        dist = np.where(self.cum[1:] < s_min, np.inf, dist)
        i = int(np.argmin(dist))
        h = self.vhead[i] + u[i] * wrap(self.vhead[i + 1] - self.vhead[i])
        return float(dist[i]), float(wrap(h)), float(self.cum[i] + u[i] * self.len[i])


class PathTracker:
    """Runs along one rollout: v2 recovery (within POS m and HEAD rad of the path for
    HOLD consecutive steps, reached within WITHIN steps of the start) and route progress.

    POS/HEAD are the tolerances the v1 time-matched metric already used, so v1 and v2
    differ only in what they measure against. HOLD = 10 steps (1 s) so that crossing the
    path once doesn't count. WITHIN = 50 steps (5 s): the hold has to be complete within
    the first 5 s of the 6 s rollout. BACKTRACK (m) lets the projection slide back a little but not jump to an
    earlier part of a path that loops near itself.
    """
    POS, HEAD, HOLD, WITHIN, BACKTRACK = 0.5, 0.15, 10, 50, 5.0

    def __init__(self, path, t_start, start_pose):
        self.path, self.t_start = path, t_start
        _, _, s0 = path.project(start_pose[0], start_pose[1])
        self.s_start = self.s_prev = s0
        self.count, self.recovered, self.t_recover = 0, False, -1
        self.t_last = t_start

    def update(self, t, pose):
        """Feed the pose (x, y, yaw) reached at step t. Returns (distance m, heading error rad)."""
        if not self.path.ok:
            return np.nan, np.nan
        dist, head, s = self.path.project(pose[0], pose[1], s_min=self.s_prev - self.BACKTRACK)
        self.s_prev, self.t_last = s, t
        herr = float(wrap(pose[2] - head))
        within = dist < self.POS and abs(herr) < self.HEAD
        self.count = self.count + 1 if within else 0
        if not self.recovered and self.count >= self.HOLD and (t - self.t_start) <= self.WITHIN:
            self.recovered, self.t_recover = True, t - self.t_start
        return dist, herr

    def progress_ratio(self):
        """Distance along the path the car covered / distance the expert covered in the
        same time. NaN if the path is unusable or the expert moved less than 1 m."""
        if not self.path.ok:
            return np.nan
        expert = self.path.s_time[self.t_last] - self.path.s_time[self.t_start]
        if expert < 1.0:
            return np.nan                      # expert barely moved: ratio is meaningless
        return float((self.s_prev - self.s_start) / expert)
