"""Closed-loop evaluation in Waymax (and drift logging for the drift rule).

Metric version 2 (Nov 24): "recovered" is measured against the expert's PATH
(avproj/pathmetric.py), the perturbed start itself is scored for collision/off-road,
the ego history at a perturbed start is bent into the start pose exactly as in training,
and route progress plus per-step poses are saved. The old time-matched recovery is kept
as the column recovered_tangent. Drift logging (--drift_out) keeps the time-matched
definition on purpose: it matches how training perturbations are defined.

The policy drives the self-driving car (SDC) for --steps x 0.1 s from each of
the paired starting perturbations. Other cars either replay their logs
(--agents log) or react with IDM (--agents idm).

Output CSV, one row per (scenario, start): scenario, dlat (m), dyaw (rad), agents,
collision, offroad, recovered (v2), mean_log_divergence (m), kinematic_infeasibility,
recovered_tangent (v1), start_collision, start_offroad, t_recover and t_event (steps
after the start, -1 = never), progress_ratio, path_ok. On Great Lakes this runs through
slurm/eval.sbatch (usually via eval_parts.sh / reeval.sh / seeds.sh) into results/v2*/.

Examples:
  python -m avproj.closed_loop --policy runs/random/final.pt --files "data/womd/val/*" \
      --agents log --out results/v2/random_log.csv --drift_out results/drift_random.npz
  python -m avproj.closed_loop --policy constvel --files "data/womd/val/*" \
      --agents log --out results/v2/constvel_log.csv
"""
import argparse
import csv
import os
import time

import numpy as np

from avproj import common  # noqa: F401  (CPU-only JAX/TF; must come first)
# PyTorch must be imported BEFORE JAX compiles anything. Importing it later
# crashes with "LLVM ERROR: inconsistency in registered CommandLine options".
import torch  # noqa: F401,E402
import torchvision  # noqa: F401,E402
# Use only the CPUs we were given. Otherwise PyTorch starts one thread per core of the
# whole machine, and on shared nodes that runs ~100x slower.
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
from avproj.common import DT, HIST
from avproj.pathmetric import ExpertPath, PathTracker
from avproj.perturb import curvature_bin, smoothstep, wrap
from avproj.raster import render, world_to_ego
from avproj.scene import iterate_states, to_numpy_scene, update_scene_from_sim

# Paired starts (lateral offset m, left = +; heading error rad), identical for every
# policy, so rules can be compared rollout by rollout. (0, 0) is the unperturbed start.
STARTS = [(0.0, 0.0), (0.75, 0.0), (-0.75, 0.0), (0.0, 0.25), (0.0, -0.25),
          (0.75, -0.25), (-0.75, 0.25)]


def make_env(agents, max_num_objects):
    """Waymax planning env: the policy drives the SDC; others replay logs or use IDM."""
    from waymax import agents as wagents, config as wconfig, dynamics, env as wenv
    metrics = wconfig.MetricsConfig(metrics_to_run=(
        "overlap", "log_divergence", "kinematic_infeasibility"))
    cfg = wconfig.EnvironmentConfig(max_num_objects=max_num_objects, metrics=metrics,
                                    controlled_object=wconfig.ObjectType.SDC)
    actors, params = (), ()
    if agents == "idm":
        actors = [wagents.create_sim_agents_from_config(wconfig.SimAgentConfig(
            agent_type=wconfig.SimAgentType.IDM,
            controlled_objects=wconfig.ObjectType.NON_SDC))]
        params = [{}]
    return wenv.PlanningAgentEnvironment(dynamics.DeltaLocal(), cfg, actors, params)


def make_sdc_offroad():
    """Waymax's built-in offroad metric checks all objects (~90 ms/step on CPU).
    We only need the SDC, which is ~100x faster with the same Waymax function."""
    import jax
    import jax.numpy as jnp
    from waymax import datatypes
    from waymax.metrics.roadgraph import is_offroad

    @jax.jit
    def sdc_offroad(state):
        cur = datatypes.dynamic_slice(state.sim_trajectory, state.timestep, 1, -1)
        sdc = jnp.argmax(state.object_metadata.is_sdc)[None]
        cur = jax.tree_util.tree_map(lambda x: jnp.take(x, sdc, axis=0), cur)
        return is_offroad(cur, state.roadgraph_points).reshape(-1)[0]
    return sdc_offroad


def perturb_start(state, dlat, dyaw):
    """Move the SDC sideways / rotate it at the current timestep, and bend its past
    HIST positions into the new pose with the same smoothstep weights as training
    (perturb.ego_trail), so the policy sees the input it was trained on."""
    import jax.numpy as jnp
    t = int(state.timestep)
    sdc = int(np.argmax(np.asarray(state.object_metadata.is_sdc)))
    tr = state.sim_trajectory
    x, y, yaw = float(tr.x[sdc, t]), float(tr.y[sdc, t]), float(tr.yaw[sdc, t])
    speed = float(np.hypot(tr.vel_x[sdc, t], tr.vel_y[sdc, t]))
    nyaw = float(wrap(yaw + dyaw))
    ox, oy = -np.sin(yaw) * dlat, np.cos(yaw) * dlat
    ts = np.arange(max(0, t - HIST), t)
    if len(ts) and (ox or oy):
        w = smoothstep((ts - (t - HIST)) / HIST).astype(np.float32)
        tr = tr.replace(x=tr.x.at[sdc, ts].add(w * ox), y=tr.y.at[sdc, ts].add(w * oy))
    tr = tr.replace(
        x=tr.x.at[sdc, t].set(x + ox),
        y=tr.y.at[sdc, t].set(y + oy),
        yaw=tr.yaw.at[sdc, t].set(nyaw),
        vel_x=tr.vel_x.at[sdc, t].set(speed * np.cos(nyaw)),
        vel_y=tr.vel_y.at[sdc, t].set(speed * np.sin(nyaw)))
    return state.replace(sim_trajectory=tr), jnp


class TorchPolicy:
    """Loads a train.py checkpoint; returns the first predicted waypoint as the action."""

    def __init__(self, path, device):
        import torch
        from avproj.model import Policy
        self.torch, self.device = torch, device
        self.model = Policy().to(device)
        ck = torch.load(path, map_location=device)
        self.model.load_state_dict(ck["model"])
        self.model.eval()

    def __call__(self, raster, scene, t, pose):
        with self.torch.no_grad():
            r = self.torch.from_numpy(raster[None]).to(self.device)
            return self.model(r)[0, 0].cpu().numpy()       # first waypoint: (dx, dy, dyaw)


def constvel(raster, scene, t, pose):
    """Baseline: keep the current speed and heading."""
    sdc = scene["sdc"]
    v = np.hypot(scene["vel_x"][sdc, t], scene["vel_y"][sdc, t])
    return np.array([v * DT, 0.0, 0.0])


def expert(raster, scene, t, pose, log_scene=None):
    """Replays the logged motion (t -> t+1) from the current pose. From an
    unperturbed start this reproduces the human drive exactly; from a perturbed
    start it keeps the offset (it never steers back). Sanity check only."""
    L, sdc = log_scene, log_scene["sdc"]
    fx, ly = world_to_ego(L["x"][sdc, t + 1], L["y"][sdc, t + 1], L["x"][sdc, t], L["y"][sdc, t], L["yaw"][sdc, t])
    return np.array([fx, ly, wrap(L["yaw"][sdc, t + 1] - L["yaw"][sdc, t])])


def lateral_heading_error(log, t, pose):
    """(lateral m, heading rad) error of `pose` vs the expert's logged pose at the same t."""
    sdc = log["sdc"]
    _, ly = world_to_ego(pose[0], pose[1], log["x"][sdc, t], log["y"][sdc, t], log["yaw"][sdc, t])
    return float(ly), float(wrap(pose[2] - log["yaw"][sdc, t]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, help="path to .pt, or 'constvel' / 'logreplay'")
    ap.add_argument("--files", required=True)
    ap.add_argument("--agents", choices=["log", "idm"], default="log")
    ap.add_argument("--out", required=True, help="CSV of per-rollout results")
    ap.add_argument("--drift_out", help="save (dlat, dyaw, curve) seen from unperturbed starts")
    ap.add_argument("--num_scenarios", type=int, default=200)
    ap.add_argument("--steps", type=int, default=60, help="0.1 s steps per rollout")
    ap.add_argument("--max_num_objects", type=int, default=64)
    ap.add_argument("--gif_dir", help="save GIFs of the first --gif_n rollouts here")
    ap.add_argument("--gif_n", type=int, default=0)
    ap.add_argument("--part", type=int, default=0,
                    help="split the scenarios across jobs: this job takes every num_parts-th one")
    ap.add_argument("--num_parts", type=int, default=1)
    ap.add_argument("--poses_out", help="save per-step SDC poses of every rollout (npz); "
                    "default: results/poses/<csv name>.npz. Never commit these (Waymo-derived).")
    args = ap.parse_args()
    if not args.poses_out:
        args.poses_out = os.path.join("results", "poses", os.path.basename(args.out)[:-4] + ".npz")

    import jax
    common.patch_jax_for_waymax()
    env = make_env(args.agents, args.max_num_objects)
    step_fn, metrics_fn = jax.jit(env.step), jax.jit(env.metrics)
    offroad_fn = make_sdc_offroad()

    if args.policy == "constvel":
        policy = constvel
    elif args.policy in ("expert", "logreplay"):
        policy = None
    else:
        import torch
        policy = TorchPolicy(args.policy, "cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    rows, drift, gifs, t0 = [], [], 0, time.time()
    poses_all, keys_all = [], []
    for si, state0 in enumerate(iterate_states(args.files, args.max_num_objects)):
        if si >= args.num_scenarios:
            break
        if si % args.num_parts != args.part:
            continue
        log = to_numpy_scene(state0)
        sdc = log["sdc"]
        path = ExpertPath(log["x"][sdc], log["y"][sdc], log["valid"][sdc])
        for dlat, dyaw in STARTS:
            state = env.reset(state0)
            state, jnp = perturb_start(state, dlat, dyaw)
            t_start = int(state.timestep)
            # score the start pose itself (a start inside another car is a collision)
            m0 = metrics_fn(state)
            start_col, start_off = bool(m0["overlap"].value > 0), bool(offroad_fn(state))
            collided, offroad = start_col, start_off
            t_event = 0 if (start_col or start_off) else -1
            st0 = state.sim_trajectory
            pose0 = (float(st0.x[sdc, t_start]), float(st0.y[sdc, t_start]), float(st0.yaw[sdc, t_start]))
            tracker = PathTracker(path, t_start, pose0)
            traj = np.full((args.steps + 1, 3), np.nan, np.float32); traj[0] = pose0
            back_count, recovered, frames, kin, logdiv = 0, False, [], [], []
            for _ in range(args.steps):
                t = int(state.timestep)
                if t + 1 >= log["x"].shape[1]:
                    break
                scene = update_scene_from_sim(log, state)
                pose = (scene["x"][sdc, t], scene["y"][sdc, t], scene["yaw"][sdc, t])
                lo = max(0, t - HIST)
                trail = np.stack([scene["x"][sdc, lo:t], scene["y"][sdc, lo:t]], 1)
                raster = render(scene, t, pose, trail)
                if policy is None:
                    a = expert(raster, scene, t, pose, log_scene=log)
                else:
                    a = policy(raster, scene, t, pose)
                from waymax import datatypes
                action = datatypes.Action(data=jnp.asarray(a, dtype=jnp.float32),
                                          valid=jnp.ones((1,), dtype=bool))
                state = step_fn(state, action)
                m = metrics_fn(state)
                c_now, o_now = bool(m["overlap"].value > 0), bool(offroad_fn(state))
                if (c_now or o_now) and t_event < 0:
                    t_event = int(state.timestep) - t_start
                collided |= c_now
                offroad |= o_now
                kin.append(float(m["kinematic_infeasibility"].value))
                logdiv.append(float(m["log_divergence"].value))
                tn = int(state.timestep)
                st = state.sim_trajectory
                npose = (float(st.x[sdc, tn]), float(st.y[sdc, tn]), float(st.yaw[sdc, tn]))
                traj[tn - t_start] = npose
                tracker.update(tn, npose)
                lat, head = lateral_heading_error(log, tn, npose)
                if args.drift_out and dlat == 0.0 and dyaw == 0.0:
                    drift.append((lat, head, curvature_bin(log, tn)))
                # v1 time-matched check (same thresholds as PathTracker); kept as
                # recovered_tangent and as the fallback when the expert path is unusable
                within = abs(lat) < 0.5 and abs(head) < 0.15
                back_count = back_count + 1 if within else 0
                if back_count >= 10 and (tn - t_start) <= 50:
                    recovered = True
                if args.gif_dir and gifs < args.gif_n:
                    from waymax import visualization
                    frames.append(visualization.plot_simulator_state(state, use_log_traj=False))
            clean = not collided and not offroad
            # v2: path-based. If the expert barely moves (no usable path direction), fall
            # back to the time-matched check; path_ok = 0 marks those rollouts.
            success = (tracker.recovered if path.ok else recovered) and clean
            success_tangent = recovered and clean                 # v1: time-matched pose
            prog = tracker.progress_ratio()
            rows.append([si, dlat, dyaw, args.agents, int(collided), int(offroad),
                         int(success), round(float(np.mean(logdiv)), 3),
                         round(float(np.mean(kin)), 3), int(success_tangent),
                         int(start_col), int(start_off), tracker.t_recover, t_event,
                         "" if np.isnan(prog) else round(prog, 3), int(path.ok)])
            poses_all.append(traj); keys_all.append((si, dlat, dyaw))
            if frames:
                from PIL import Image
                os.makedirs(args.gif_dir, exist_ok=True)
                ims = [Image.fromarray(f) for f in frames]
                gif_path = os.path.join(args.gif_dir, f"scen{si}_lat{dlat}_yaw{dyaw}.gif")
                ims[0].save(gif_path, save_all=True, append_images=ims[1:], duration=100, loop=0)
                gifs += 1
        print(f"{si + 1} scenarios done, {time.time() - t0:.0f}s", flush=True)

    with open(args.out, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["scenario", "dlat", "dyaw", "agents", "collision", "offroad",
                     "recovered", "mean_log_divergence", "kinematic_infeasibility",
                     "recovered_tangent", "start_collision", "start_offroad",
                     "t_recover", "t_event", "progress_ratio", "path_ok"])
        wr.writerows(rows)
    r = np.array([row[4:7] for row in rows], float)
    print(f"collision {r[:,0].mean():.3f}  offroad {r[:,1].mean():.3f}  "
          f"recovered {r[:,2].mean():.3f}  ({len(rows)} rollouts) -> {args.out}")
    if poses_all:
        os.makedirs(os.path.dirname(args.poses_out) or ".", exist_ok=True)
        np.savez_compressed(args.poses_out, poses=np.stack(poses_all),
                            keys=np.array(keys_all, float), agents=args.agents, t_start=10)
    if args.drift_out and drift:
        d = np.array(drift)
        np.savez(args.drift_out, dlat=d[:, 0], dyaw=d[:, 1], curve=d[:, 2].astype(int))
        print(f"drift samples: {len(d)} -> {args.drift_out}")


if __name__ == "__main__":
    main()
