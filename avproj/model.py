"""Policy network and the differentiable environment losses.

Policy maps a (10, 128, 128) uint8 raster to 20 future waypoints (x fwd m, y left m,
yaw rad) in the ego frame, i.e. 2 s at 10 Hz. Used by train, closed_loop, check_losses.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from avproj.common import CHANNELS, EGO_COL, EGO_ROW, H, HORIZON, KEY_STEPS, RES, W


class Policy(nn.Module):
    """ResNet-18 over the raster stack -> HORIZON x (x, y, yaw) in the ego frame."""

    def __init__(self):
        super().__init__()
        net = torchvision.models.resnet18(weights=None)
        net.conv1 = nn.Conv2d(len(CHANNELS), 64, 7, 2, 3, bias=False)
        net.fc = nn.Linear(512, HORIZON * 3)
        self.net = net

    def forward(self, raster_uint8):
        x = raster_uint8.float() / 255.0
        return self.net(x).view(-1, HORIZON, 3)


def imitation_loss(pred, target, weight):
    """L1 on positions (m) + 0.5 x L1 on yaw (rad), weighted per sample."""
    per = (pred[..., :2] - target[..., :2]).abs().mean((1, 2)) \
        + 0.5 * (pred[..., 2] - target[..., 2]).abs().mean(1)
    return (per * weight).sum() / weight.sum()


def _footprint_grid(length=4.8, width=2.0, n_l=5, n_w=3, device="cpu"):
    # 5 x 3 sample points over a typical car (4.8 m x 2.0 m), same as perturb.footprint_mask_stats
    u = torch.linspace(-length / 2, length / 2, n_l, device=device)
    v = torch.linspace(-width / 2, width / 2, n_w, device=device)
    uu, vv = torch.meshgrid(u, v, indexing="ij")
    return uu.reshape(-1), vv.reshape(-1)


def sample_masks(pred, masks):
    """Read masks under the predicted ego footprint at KEY_STEPS.

    pred:  (B, HORIZON, 3) predicted poses in the ego frame
    masks: (B, K, H, W) float, one mask per key step
    returns (B, K): mean mask value under the footprint (differentiable in pred)
    """
    uu, vv = _footprint_grid(device=pred.device)
    p = pred[:, list(KEY_STEPS)]                                   # (B, K, 3)
    c, s = torch.cos(p[..., 2:3]), torch.sin(p[..., 2:3])
    fx = p[..., 0:1] + c * uu - s * vv                             # (B, K, P)
    ly = p[..., 1:2] + s * uu + c * vv
    rows = EGO_ROW - fx / RES
    cols = EGO_COL - ly / RES
    gx = cols / (W - 1) * 2 - 1                                    # grid_sample wants x=col
    gy = rows / (H - 1) * 2 - 1
    B, K, P = gx.shape
    grid = torch.stack([gx, gy], -1).view(B * K, P, 1, 2)
    m = masks.reshape(B * K, 1, H, W)
    vals = F.grid_sample(m, grid, align_corners=True, padding_mode="zeros")
    return vals.view(B, K, P).mean(-1)


def env_losses(pred, drivable, occ):
    """Off-road: footprint outside the drivable mask. Collision: footprint on other agents.

    Both are mean mask fractions in [0, 1] over KEY_STEPS. Training scales their sum by
    --env_weight (0 turns them off)."""
    K = len(KEY_STEPS)
    d = drivable.float().unsqueeze(1).expand(-1, K, -1, -1)
    offroad = (1.0 - sample_masks(pred, d)).mean()
    collision = sample_masks(pred, occ.float()).mean()
    return offroad, collision
