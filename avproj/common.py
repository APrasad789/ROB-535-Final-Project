"""Shared constants (raster geometry, timing, perturbation bins) and environment setup.

Import this module FIRST in every script (before jax, tensorflow, or waymax).
It forces Waymax/JAX and TensorFlow onto the CPU so the GPU is left for PyTorch.
Not run directly.
"""
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
# Keep TensorFlow (file reading) and JAX (simulation) to a few threads. On shared
# cluster nodes they otherwise start one thread per core of the whole machine.
_n = os.environ.get("SLURM_CPUS_PER_TASK", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", _n)
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", _n)
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")


def hide_gpu_from_tensorflow():
    """TensorFlow is only used to read WOMD files. Keep it off the GPU."""
    import tensorflow as tf
    try:
        tf.config.set_visible_devices([], "GPU")
    except Exception:
        pass


# ---- Raster geometry ------------------------------------------------------
RES = 0.5                 # meters per pixel
H = W = 128               # image is 64 m x 64 m
EGO_ROW, EGO_COL = 96, 64 # ego sits low-center: sees 48 m ahead, 16 m behind

# ---- Time -----------------------------------------------------------------
DT = 0.1                  # WOMD / Waymax step (seconds)
HORIZON = 20              # predict 20 future steps = 2.0 s
HIST = 10                 # 1.0 s of history drawn for agents and the ego trail
FIRST_T = 10              # first "current" index with full history (WOMD: 0..10 is history)
KEY_STEPS = (4, 9, 14, 19)  # future steps (0-based) where occupancy masks are stored

# ---- Raster channels (order matters: the model expects this order) --------
CHANNELS = [
    "road_edges", "lane_centers", "road_lines", "crosswalks", "route",
    "red_lights", "ego_box", "ego_past", "agents_now", "agents_past",
]
EGO_PAST_CH = CHANNELS.index("ego_past")

# ---- Perturbation pool ----------------------------------------------------
MAX_DLAT = 1.5            # meters, lateral offset range for candidates
MAX_DYAW = 0.6            # radians (~34 deg), heading error range for candidates
# |dlat| x |dyaw| x straight/curve = 3 x 3 x 2 = 18 bins (perturb.bin_index). The
# +1e-6 keeps a value exactly at the range limit inside the last bin under np.digitize.
DLAT_BINS = (0.0, 0.5, 1.0, 1.5 + 1e-6)
DYAW_BINS = (0.0, 0.2, 0.4, 0.6 + 1e-6)
CURVE_THRESH = 0.17       # rad of heading change over 2 s; above = "curve"


def patch_jax_for_waymax():
    """Waymax's off-road metric calls jnp.cross on 2D vectors. Newer JAX
    versions removed 2D cross products, which crashes with
    'Dimension must be 3 for cross product'. This restores the 2D behavior
    (returns the z-component), matching what older JAX did."""
    import jax.numpy as jnp
    if getattr(jnp.cross, "_avproj_patched", False):
        return
    original = jnp.cross

    def cross(a, b, *args, **kwargs):
        a, b = jnp.asarray(a), jnp.asarray(b)
        if a.shape[-1] == 2 and b.shape[-1] == 2:
            return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
        return original(a, b, *args, **kwargs)

    cross._avproj_patched = True
    jnp.cross = cross
