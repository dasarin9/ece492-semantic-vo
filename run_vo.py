import argparse
import json
from pathlib import Path

import cv2

from src.io_utils import (
    get_image_paths,
    load_kitti_intrinsics,
    load_kitti_poses,
    save_kitti_poses,
)
from src.segmentation import DynamicObjectMasker, save_mask_overlay
from src.vo_pipeline import run_monocular_vo


def parse_args():
    parser = argparse.ArgumentParser(description="Run Monocular ORB Visual Odometry on KITTI.")
    parser.add_argument("--sequence_dir", type=Path, default=Path("data/sample"))
    parser.add_argument("--gt_poses", type=Path, default=Path("data/sample/poses.txt"))
    parser.add_argument("--output", type=Path, default=Path("results/baseline_sample.txt"))
    parser.add_argument("--stats_out", type=Path, default=Path("results/baseline_sample_stats.json"))
    parser.add_argument("--mode", choices=["baseline", "semantic"], default="baseline")
    parser.add_argument("--seg_backend", choices=["lraspp", "bisenetv2"], default="lraspp")
    parser.add_argument("--weights_path", type=Path, default=None)
    parser.add_argument("--bisenet_repo", type=Path, default=None)
    parser.add_argument("--dilation_px", type=int, default=15)
    parser.add_argument("--use_gt_scale", action="store_true")
    parser.add_argument("--ratio_thresh", type=float, default=None)
    parser.add_argument("--max_frames", type=int, default=None)
    parser.add_argument("--save_demo_overlays", type=Path, default=None, help="Directory to save sample mask overlays")
    return parser.parse_args()


def main():
    args = parse_args()
    image_dir = args.sequence_dir / "image_2"
    calib_path = args.sequence_dir / "calib.txt"

    focal, pp = load_kitti_intrinsics(calib_path)
    image_paths = get_image_paths(image_dir)
    
    if args.max_frames is not None:
        image_paths = image_paths[: args.max_frames]

    gt_poses = load_kitti_poses(args.gt_poses)[: len(image_paths)] if args.gt_poses.exists() else None

    mask_fn = None
    if args.mode == "semantic":
        mask_fn = DynamicObjectMasker(
            backend=args.seg_backend,
            weights_path=args.weights_path,
            bisenet_repo=args.bisenet_repo,
            dilation_px=args.dilation_px,
        )
        print(f"Loaded semantic masker ({args.seg_backend}) on {mask_fn.device}")

        if args.save_demo_overlays is not None:
            for idx in range(0, len(image_paths), max(1, len(image_paths) // 5)):
                bgr = cv2.imread(str(image_paths[idx]))
                mask = mask_fn(bgr)
                save_mask_overlay(bgr, mask, args.save_demo_overlays / f"overlay_{idx:06d}.png")

    poses, stats = run_monocular_vo(
        image_paths=image_paths,
        focal=focal,
        pp=pp,
        mask_fn=mask_fn,
        gt_poses=gt_poses,
        use_gt_scale=args.use_gt_scale,
        ratio_thresh=args.ratio_thresh,
    )

    save_kitti_poses(poses, args.output)
    args.stats_out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.stats_out, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"Saved trajectory ({len(poses)} frames) to {args.output}")


if __name__ == "__main__":
    main()