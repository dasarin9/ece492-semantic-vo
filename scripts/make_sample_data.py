import argparse
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Create a lightweight KITTI sample subset for GitHub.")
    parser.add_argument("--dataset_root", type=Path, default=Path("dataset"))
    parser.add_argument("--sequence", type=str, default="00")
    parser.add_argument("--start_frame", type=int, default=0)
    parser.add_argument("--num_frames", type=int, default=100)
    parser.add_argument("--out_dir", type=Path, default=Path("data/sample"))
    args = parser.parse_args()

    src_seq = args.dataset_root / "sequences" / args.sequence
    src_imgs = sorted((src_seq / "image_2").glob("*.png"))
    src_poses = (args.dataset_root / "poses" / f"{args.sequence}.txt").read_text().splitlines()

    end = args.start_frame + args.num_frames
    selected_imgs = src_imgs[args.start_frame:end]
    selected_poses = src_poses[args.start_frame:end]

    out_imgs = args.out_dir / "image_2"
    out_imgs.mkdir(parents=True, exist_ok=True)

    for img_path in selected_imgs:
        shutil.copy2(img_path, out_imgs / img_path.name)

    shutil.copy2(src_seq / "calib.txt", args.out_dir / "calib.txt")
    (args.out_dir / "poses.txt").write_text("\n".join(selected_poses) + "\n")

    total_mb = sum(p.stat().st_size for p in args.out_dir.rglob("*") if p.is_file()) / (1024 * 1024)
    print(f"Created sample dataset in {args.out_dir}: {len(selected_imgs)} frames ({total_mb:.1f} MB)")


if __name__ == "__main__":
    main()