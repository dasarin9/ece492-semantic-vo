from pathlib import Path
from typing import Callable, Optional
import cv2
import numpy as np


def compute_gt_scale(gt_poses: np.ndarray, idx: int) -> float:
    """Compute Euclidean translation step size btwn frame idx-1 and idx."""
    t_prev = gt_poses[idx - 1, :, 3]
    t_curr = gt_poses[idx, :, 3]
    return float(np.linalg.norm(t_curr - t_prev))


def match_descriptors(
    des_prev: np.ndarray,
    des_curr: np.ndarray,
    ratio_thresh: Optional[float] = None,
) -> list[cv2.DMatch]:
    """Match binary ORB descriptors using cross-check or  ratio test."""
    if ratio_thresh is None:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        return bf.match(des_prev, des_curr)

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    raw_matches = bf.knnMatch(des_prev, des_curr, k=2)
    good = []
    for pair in raw_matches:
        if len(pair) == 2 and pair[0].distance < ratio_thresh * pair[1].distance:
            good.append(pair[0])
    return good


def run_monocular_vo(
    image_paths: list[Path],
    focal: float,
    pp: tuple[float, float],
    mask_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    gt_poses: Optional[np.ndarray] = None,
    use_gt_scale: bool = False,
    nfeatures: int = 3000,
    ratio_thresh: Optional[float] = None,
    min_inliers: int = 10,
    min_scale: float = 0.1,
) -> tuple[list[np.ndarray], list[dict]]:
    """
    Run monocular ORB visual odometry with opt semantic masking.

    mask_fn: takes a BGR uint8 image and returns a uint8 binary mask
             (255 = static background to keep, 0 = dynamic objects to ignore).
    """
    orb = cv2.ORB_create(nfeatures=nfeatures)
    cur_R = np.eye(3, dtype=np.float64)
    cur_t = np.zeros((3, 1), dtype=np.float64)

    poses = [np.hstack((cur_R, cur_t))]
    frame_stats = [{"frame": 0, "matches": 0, "inliers": 0, "status": "init"}]

    first_bgr = cv2.imread(str(image_paths[0]), cv2.IMREAD_COLOR)
    first_gray = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2GRAY)
    first_mask = mask_fn(first_bgr) if mask_fn is not None else None
    kp_prev, des_prev = orb.detectAndCompute(first_gray, first_mask)

    for i in range(1, len(image_paths)):
        curr_bgr = cv2.imread(str(image_paths[i]), cv2.IMREAD_COLOR)
        curr_gray = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY)
        curr_mask = mask_fn(curr_bgr) if mask_fn is not None else None
        kp_curr, des_curr = orb.detectAndCompute(curr_gray, curr_mask)

        status = "ok"
        num_matches = 0
        num_inliers = 0

        if des_prev is None or des_curr is None:
            status = "no_descriptors"
        else:
            matches = match_descriptors(des_prev, des_curr, ratio_thresh=ratio_thresh)
            num_matches = len(matches)

            if num_matches < 5:
                status = "too_few_matches"
            else:
                pts1 = np.float32([kp_prev[m.queryIdx].pt for m in matches])
                pts2 = np.float32([kp_curr[m.trainIdx].pt for m in matches])

                E, ransac_mask = cv2.findEssentialMat(
                    pts2, pts1, focal=focal, pp=pp,
                    method=cv2.RANSAC, prob=0.999, threshold=1.0
                )

                if E is None or E.shape != (3, 3):
                    status = "bad_essential_matrix"
                else:
                    num_inliers, R, t, _ = cv2.recoverPose(
                        E, pts2, pts1, focal=focal, pp=pp, mask=ransac_mask
                    )
                    scale = (
                        compute_gt_scale(gt_poses, i)
                        if (use_gt_scale and gt_poses is not None)
                        else 1.0
                    )

                    if num_inliers >= min_inliers and (not use_gt_scale or scale > min_scale):
                        cur_t = cur_t + scale * (cur_R @ t)
                        cur_R = cur_R @ R
                    else:
                        status = "low_inliers_or_stationary"

        poses.append(np.hstack((cur_R, cur_t)))
        frame_stats.append({
            "frame": i,
            "matches": num_matches,
            "inliers": int(num_inliers),
            "status": status,
        })

        kp_prev, des_prev = kp_curr, des_curr

        if i % 200 == 0 or i == len(image_paths) - 1:
            print(f"[{i + 1}/{len(image_paths)}] matches={num_matches} inliers={num_inliers} ({status})")

    return poses, frame_stats