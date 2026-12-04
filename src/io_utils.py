from pathlib import Path
import numpy as np


def load_kitti_intrinsics(calib_path: Path) -> tuple[float, tuple[float, float]]:
    """Parse camera 2 (P2) focal length and principal point from KITTI calib.txt."""
    with open(calib_path, "r") as f:
        for line in f:
            if line.startswith("P2:"):
                vals = np.fromstring(line.split(":", 1)[1], sep=" ").reshape(3, 4)
                focal = float(vals[0, 0])
                pp = (float(vals[0, 2]), float(vals[1, 2]))
                return focal, pp
    raise ValueError(f"P2 projection matrix not found in {calib_path}")


def get_image_paths(image_dir: Path) -> list[Path]:
    """Return sorted image file paths from a KITTI image directory."""
    exts = {".png", ".jpg", ".jpeg"}
    paths = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in exts)
    if not paths:
        raise FileNotFoundError(f"No images found in {image_dir}")
    return paths


def load_kitti_poses(pose_path: Path) -> np.ndarray:
    """Load KITTI ground-truth poses as an (N, 3, 4) array."""
    data = np.loadtxt(pose_path, dtype=np.float64)
    if data.ndim == 1:
        data = data[None, :]
    return data.reshape(-1, 3, 4)


def save_kitti_poses(poses: list[np.ndarray], out_path: Path) -> None:
    """Save a list of (3, 4) pose matrices in KITTI 12-float-per-line format."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for pose in poses:
            pose_flat = pose.reshape(12)
            f.write(" ".join(f"{x:.6e}" for x in pose_flat) + "\n")