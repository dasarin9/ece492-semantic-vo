from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np


def umeyama_align(
    est_xyz: np.ndarray,
    gt_xyz: np.ndarray,
    with_scale: bool = True,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """
    Align estimated trajectory (N, 3) to ground truth (N, 3) using Umeyama Sim(3)/SE(3).
    Returns: (aligned_xyz, scale, R, t)
    """
    P = est_xyz.T  # (3, N)
    Q = gt_xyz.T   # (3, N)

    mu_P = P.mean(axis=1, keepdims=True)
    mu_Q = Q.mean(axis=1, keepdims=True)
    X = P - mu_P
    Y = Q - mu_Q

    cov = (Y @ X.T) / P.shape[1]
    U, D, Vt = np.linalg.svd(cov)

    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0

    R = U @ S @ Vt
    var_P = np.sum(X ** 2) / P.shape[1]
    scale = float(np.trace(np.diag(D) @ S) / var_P) if (with_scale and var_P > 1e-12) else 1.0
    t = mu_Q - scale * (R @ mu_P)

    aligned = (scale * (R @ P) + t).T
    return aligned, scale, R, t.ravel()


def to_homogeneous(poses: np.ndarray) -> np.ndarray:
    """Convert (N, 3, 4) poses to (N, 4, 4) homogeneous matrices."""
    N = poses.shape[0]
    H = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], N, axis=0)
    H[:, :3, :4] = poses
    return H


def evaluate_trajectory(
    est_poses: np.ndarray,
    gt_poses: np.ndarray,
    correct_scale: bool = True,
    delta: int = 1,
) -> dict:
    """Compute ATE and RPE metrics between estimated and ground-truth KITTI poses."""
    n = min(len(est_poses), len(gt_poses))
    est = est_poses[:n].copy()
    gt = gt_poses[:n].copy()

    est_xyz = est[:, :, 3]
    gt_xyz = gt[:, :, 3]

    aligned_xyz, scale, _, _ = umeyama_align(est_xyz, gt_xyz, with_scale=correct_scale)
    ate_errors = np.linalg.norm(aligned_xyz - gt_xyz, axis=1)

    # Apply global scale to est translations before RPE if correct_scale=True
    est_scaled = est.copy()
    if correct_scale:
        est_scaled[:, :, 3] *= scale

    H_est = to_homogeneous(est_scaled)
    H_gt = to_homogeneous(gt)

    rpe_trans = []
    rpe_rot_deg = []
    for i in range(n - delta):
        d_gt = np.linalg.inv(H_gt[i]) @ H_gt[i + delta]
        d_est = np.linalg.inv(H_est[i]) @ H_est[i + delta]
        err = np.linalg.inv(d_gt) @ d_est

        rpe_trans.append(float(np.linalg.norm(err[:3, 3])))
        trace = np.clip((np.trace(err[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)
        rpe_rot_deg.append(float(np.degrees(np.arccos(trace))))

    rpe_trans = np.array(rpe_trans)
    rpe_rot_deg = np.array(rpe_rot_deg)

    return {
        "num_frames": int(n),
        "sim3_scale": float(scale),
        "ate_rmse_m": float(np.sqrt(np.mean(ate_errors ** 2))),
        "ate_mean_m": float(np.mean(ate_errors)),
        "ate_max_m": float(np.max(ate_errors)),
        "rpe_trans_rmse_m": float(np.sqrt(np.mean(rpe_trans ** 2))),
        "rpe_rot_rmse_deg": float(np.sqrt(np.mean(rpe_rot_deg ** 2))),
        "aligned_xyz": aligned_xyz,
        "gt_xyz": gt_xyz,
        "ate_per_frame": ate_errors,
        "rpe_trans_per_frame": rpe_trans,
        "rpe_rot_per_frame": rpe_rot_deg,
    }


def plot_trajectories(
    gt_xyz: np.ndarray,
    curves: dict[str, np.ndarray],
    out_path: Path,
    title: str = "KITTI Top-Down Trajectory (X-Z Plane)",
) -> None:
    """Save 2D bird's-eye trajectory comparison plot."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 7))
    plt.plot(gt_xyz[:, 0], gt_xyz[:, 2], "k--", linewidth=2.0, label="Ground Truth")
    for label, xyz in curves.items():
        plt.plot(xyz[:, 0], xyz[:, 2], linewidth=1.6, label=label)
    plt.xlabel("X (meters)")
    plt.ylabel("Z (meters)")
    plt.title(title)
    plt.axis("equal")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_error_timeline(
    error_dict: dict[str, np.ndarray],
    ylabel: str,
    title: str,
    out_path: Path,
) -> None:
    """Save per-frame ATE or RPE error curves."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 4))
    for label, errs in error_dict.items():
        plt.plot(errs, linewidth=1.2, label=label)
    plt.xlabel("Frame Index")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def export_failure_cases(
    image_paths: list[Path],
    rpe_rot_deg: np.ndarray,
    rpe_trans_m: np.ndarray,
    out_dir: Path,
    top_k: int = 5,
    min_gap: int = 25,
) -> list[dict]:
    """Find top-K separated RPE spike frames and save annotated failure-case images."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Rank frames by combined normalized rotational + translational spike
    score = (rpe_rot_deg / (np.std(rpe_rot_deg) + 1e-6)) + (
        rpe_trans_m / (np.std(rpe_trans_m) + 1e-6)
    )
    ranked = np.argsort(score)[::-1]

    selected = []
    for idx in ranked:
        if all(abs(int(idx) - prev) >= min_gap for prev in selected):
            selected.append(int(idx))
        if len(selected) == top_k:
            break

    orb = cv2.ORB_create(nfeatures=1000)
    records = []
    for rank, idx in enumerate(selected, start=1):
        img = cv2.imread(str(image_paths[idx]))
        if img is None:
            continue
        kps = orb.detect(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None)
        vis = cv2.drawKeypoints(img, kps, None, color=(0, 255, 0), flags=0)

        banner = (
            f"Rank #{rank} | Frame {idx:06d} | "
            f"RPE Rot: {rpe_rot_deg[idx]:.2f} deg | RPE Trans: {rpe_trans_m[idx]:.2f} m"
        )
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 36), (0, 0, 0), -1)
        cv2.putText(vis, banner, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

        out_file = out_dir / f"failure_{rank:02d}_frame_{idx:06d}.png"
        cv2.imwrite(str(out_file), vis)
        records.append({
            "rank": rank,
            "frame": idx,
            "rpe_rot_deg": float(rpe_rot_deg[idx]),
            "rpe_trans_m": float(rpe_trans_m[idx]),
            "file": str(out_file),
        })
    return records