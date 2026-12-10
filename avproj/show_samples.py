"""Save a picture grid of samples so you can check them by eye.

Reads the first shard only. Example:  python -m avproj.show_samples --samples "data/samples/train/*.npz" --out check.png
Colors: white = road edges, grey = lanes, cyan = road lines, orange = route,
magenta = other cars (dark = past), green = ego (dark = past trail),
red = red lights, yellow dots = the target path the model must learn.
"""
import argparse
import glob

import cv2
import numpy as np

from avproj.common import CHANNELS, EGO_COL, EGO_ROW, RES

COLORS = [("lane_centers", (90, 90, 90)), ("road_edges", (255, 255, 255)),
          ("road_lines", (200, 200, 0)), ("route", (0, 160, 255)),
          ("agents_past", (80, 0, 80)), ("agents_now", (255, 0, 255)),
          ("ego_past", (0, 120, 0)), ("ego_box", (0, 255, 0)), ("red_lights", (0, 0, 255))]


def picture(raster, target, label):
    """One 256 x 256 BGR tile: colored channels, target waypoints, and a text label."""
    img = np.full((raster.shape[1], raster.shape[2], 3), 30, np.uint8)
    for ch, col in COLORS:
        img[raster[CHANNELS.index(ch)] > 0] = col
    for fx, ly, _ in target:
        r, c = int(EGO_ROW - fx / RES), int(EGO_COL - ly / RES)
        if 0 <= r < img.shape[0] and 0 <= c < img.shape[1]:
            img[r, c] = (0, 255, 255)
    img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_NEAREST)
    cv2.putText(img, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", default="check.png")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--lowest_clearance", action="store_true",
                    help="show the perturbed samples with the lowest clearance instead")
    args = ap.parse_args()
    d = np.load(sorted(glob.glob(args.samples))[0])
    idx = np.linspace(0, len(d["kind"]) - 1, args.n).astype(int)
    if args.lowest_clearance:
        pert = np.flatnonzero(d["kind"] == 1)
        idx = pert[np.argsort(d["clearance"][pert])[:args.n]]
    pics = [picture(d["raster"][i], d["target"][i],
                    f"{'clean' if d['kind'][i] == 0 else 'pert'} lat {d['dlat'][i]:+.2f} "
                    f"yaw {d['dyaw'][i]:+.2f} clr {d['clearance'][i]:.1f}") for i in idx]
    rows = [np.concatenate(pics[i:i + 4], 1) for i in range(0, len(pics) - len(pics) % 4, 4)]
    cv2.imwrite(args.out, np.concatenate(rows, 0))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
