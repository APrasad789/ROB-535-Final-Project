"""Load WOMD scenarios with Waymax and convert them to plain numpy dicts.

Used by build_dataset (training samples) and closed_loop (evaluation). Arrays are
(objects, 91 timesteps) at 10 Hz; positions in meters, angles in radians.
"""
import dataclasses
import glob
import os

import numpy as np

from avproj import common  # noqa: F401  (sets CPU-only env vars)


def womd_config(path, max_num_objects=64):
    """Dataset config for ONE local or gs:// tfrecord file (no '@' sharding).

    Real WOMD v1.3.1 files store 45 route paths x 800 points. Waymax's small
    sample file stores 30 x 200; set AVPROJ_PATH_SHAPE=30,200 to read it.
    """
    from waymax import config as wconfig
    num_paths, num_points = (int(v) for v in os.environ.get("AVPROJ_PATH_SHAPE", "45,800").split(","))
    return dataclasses.replace(
        wconfig.WOD_1_3_1_TRAINING,   # has SDC route paths (needed for route channel + metrics)
        path=path,
        num_paths=num_paths,
        num_points_per_path=num_points,
        max_num_objects=max_num_objects,
        repeat=1,                     # read each file once
        shuffle_seed=None,
    )


def iterate_states(files, max_num_objects=64):
    """Yield Waymax SimulatorState objects from a list of tfrecord files."""
    from waymax import dataloader
    common.hide_gpu_from_tensorflow()
    if isinstance(files, str):
        files = sorted(glob.glob(files))
    for f in files:
        cfg = womd_config(f, max_num_objects)
        for state in dataloader.simulator_state_generator(cfg):
            yield state


def to_numpy_scene(state):
    """Everything the rasterizer needs, as numpy arrays (log data, all 91 steps)."""
    lt = state.log_trajectory
    s = {
        "x": np.asarray(lt.x), "y": np.asarray(lt.y), "yaw": np.asarray(lt.yaw),
        "vel_x": np.asarray(lt.vel_x), "vel_y": np.asarray(lt.vel_y),
        "length": np.asarray(lt.length), "width": np.asarray(lt.width),
        "valid": np.asarray(lt.valid).astype(bool),
        "is_sdc": np.asarray(state.object_metadata.is_sdc).astype(bool),
        "rg_x": np.asarray(state.roadgraph_points.x),
        "rg_y": np.asarray(state.roadgraph_points.y),
        "rg_type": np.asarray(state.roadgraph_points.types),
        "rg_valid": np.asarray(state.roadgraph_points.valid).astype(bool),
        "tl_x": np.asarray(state.log_traffic_light.x),
        "tl_y": np.asarray(state.log_traffic_light.y),
        "tl_state": np.asarray(state.log_traffic_light.state),
        "tl_valid": np.asarray(state.log_traffic_light.valid).astype(bool),
    }
    s["sdc"] = int(np.argmax(s["is_sdc"]))
    if state.sdc_paths is not None:
        p = state.sdc_paths
        on_route = np.asarray(p.on_route).reshape(-1, 1).astype(bool)
        keep = np.asarray(p.valid).astype(bool) & on_route
        s["route_x"] = np.asarray(p.x)[keep]
        s["route_y"] = np.asarray(p.y)[keep]
    else:
        s["route_x"] = np.zeros(0, np.float32)
        s["route_y"] = np.zeros(0, np.float32)
    return s


def update_scene_from_sim(scene, state):
    """Closed loop: replace agent poses with the SIMULATED trajectory so far."""
    st = state.sim_trajectory
    s = dict(scene)
    for k_np, arr in (("x", st.x), ("y", st.y), ("yaw", st.yaw),
                      ("vel_x", st.vel_x), ("vel_y", st.vel_y)):
        s[k_np] = np.asarray(arr)
    s["valid"] = np.asarray(st.valid).astype(bool)
    return s
