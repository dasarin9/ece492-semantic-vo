import argparse
import json
from pathlib import Path

from src.io_utils import get_image_paths, load_kitti_poses
from src.metrics import (
    evaluate_trajectory,
    export_failure_cases,
    plot_error_timeline,
    plot_trajectories,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate VO trajectories against KITTI GT.")
    parser.add_argument("--gt_poses", type=Path, default=Path("data/sample/poses.txt"))
    parser.add_argument("--image_dir", type=Path, default=Path("data/sample/image_2"))
    parser.add_argument("--baseline_traj", type=Path, required=True)
    parser.add_argument("--semantic_traj", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=Path("results"))
    parser.add_argument("--top_k_failures", type=int, default=5)
    return parser.parse_args()


def strip_arrays(res: dict) -> dict:
    return {k: v for k, v in res.items() if not hasattr(v, "shape")}


def main():
    args = parse_args()
    gt_poses = load_kitti_poses(args.gt_poses)
    image_paths = get_image_paths(args.image_dir)

    base_poses = load_kitti_poses(args.baseline_traj)
    base_res = evaluate_trajectory(base_poses, gt_poses, correct_scale=True)

    summary = {"baseline": strip_arrays(base_res)}
    traj_curves = {"Baseline ORB": base_res["aligned_xyz"]}
    ate_curves = {"Baseline ORB": base_res["ate_per_frame"]}
    rpe_curves = {"Baseline ORB": base_res["rpe_rot_per_frame"]}

    failure_target = base_res
    if args.semantic_traj is not None and args.semantic_traj.exists():
        sem_poses = load_kitti_poses(args.semantic_traj)
        sem_res = evaluate_trajectory(sem_poses, gt_poses, correct_scale=True)
        summary["semantic"] = strip_arrays(sem_res)
        traj_curves["Hybrid Semantic ORB"] = sem_res["aligned_xyz"]
        ate_curves["Hybrid Semantic ORB"] = sem_res["ate_per_frame"]
        rpe_curves["Hybrid Semantic ORB"] = sem_res["rpe_rot_per_frame"]
        failure_target = sem_res

    fig_dir = args.output_dir / "figures"
    plot_trajectories(base_res["gt_xyz"], traj_curves, fig_dir / "trajectory_comparison.png")
    plot_error_timeline(ate_curves, "ATE (m)", "Absolute Trajectory Error per Frame", fig_dir / "ate_timeline.png")
    plot_error_timeline(rpe_curves, "RPE Rotation (deg)", "Frame-to-Frame Rotation Error", fig_dir / "rpe_rot_timeline.png")

    failures = export_failure_cases(
        image_paths=image_paths,
        rpe_rot_deg=failure_target["rpe_rot_per_frame"],
        rpe_trans_m=failure_target["rpe_trans_per_frame"],
        out_dir=args.output_dir / "failure_cases",
        top_k=args.top_k_failures,
    )

    summary["failure_cases"] = failures

    metrics_path = args.output_dir / "metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(metrics_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()