# ECE 492: Semantic-Masked Monocular Visual Odometry

## Project Summary
Classical monocular Visual Odometry (VO) using ORB features in a static world and has pose drift when keypoints are tracked on moving vehicles or pedestrians. This project extends a classical ORB + Essential Matrix monocular VO pipeline on the KITTI Odometry benchmark with real-time semantic segmentation (`LRASPP-MobileNetV3-Large`) and morphological dilation to mask out dynamic movements before feature extraction.

## Video Presentation
* **Final Video Report:** [Watch Video]([https://drive.google.com/file/d/1hj2sAs8CvVrgMFeNtGOwM2ZwTIu843GO/view?usp=sharing])

## Setup & Installation
```bash
git clone [https://github.com/dasarin9/ece492-semantic-vo.git](https://github.com/dasarin9/ece492-semantic-vo.git)
cd ece492-semantic-vo
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Quick Reproduction (Sample Dataset)
A 100-frame subset of KITTI Sequence 00 (`data/sample/`) is included so you can reproduce inference and evaluation in under two minutes without downloading the full KITTI dataset:

```bash
# 1. Run Baseline ORB VO
python run_vo.py --mode baseline --use_gt_scale --output results/sample_baseline.txt

# 2. Run Semantic-Masked ORB VO
python run_vo.py --mode semantic --seg_backend lraspp --use_gt_scale \
  --output results/sample_semantic.txt \
  --save_demo_overlays results/figures/demo_overlays

# 3. Evaluate & generate trajectory plots + failure cases
python run_eval.py \
  --gt_poses data/sample/poses.txt \
  --image_dir data/sample/image_2 \
  --baseline_traj results/sample_baseline.txt \
  --semantic_traj results/sample_semantic.txt
```

### Full KITTI Dataset (Optional)
Download the [KITTI Odometry Dataset](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) (color images + ground-truth poses), extract into `dataset/sequences/` and `dataset/poses/`, and pass `--sequence_dir dataset/sequences/00 --gt_poses dataset/poses/00.txt` to `run_vo.py`.

## Main Results (KITTI Sequence 00)

| Method | ATE RMSE (m) | ATE Mean (m) | ATE Max (m) | RPE Trans RMSE (m) | RPE Rot RMSE (deg) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline ORB (100-frame sample) | 0.567 | 0.447 | 1.361 | 0.157 | 0.766 |
| Semantic ORB (100-frame sample) | **0.523** | 0.459 | **1.141** | 0.185 | **0.477** |
| Baseline ORB (Full Seq 00, 4541 frames) | 64.230 | 57.927 | 118.161 | 0.130 | **0.472** |
| Semantic ORB (Full Seq 00, 4541 frames) | **36.019** | **32.706** | **74.974** | **0.126** | 0.502 |

Plots and annotated worst-error failure cases are saved in `results/figures/` and `results/failure_cases/`.

## Repository Structure
* `src/io_utils.py` — KITTI image, `calib.txt` intrinsics, and pose I/O
* `src/segmentation.py` — Dynamic-object semantic masker with morphological dilation
* `src/vo_pipeline.py` — Monocular ORB feature matching, Essential Matrix RANSAC, and pose recovery
* `src/metrics.py` — Umeyama Sim(3) alignment, ATE/RPE metrics, plots, and failure-case exporter
* `run_vo.py` / `run_eval.py` — CLI entry points for inference and evaluation
* `docs/` — Stage 1 planning document and Stage 2 written response

## AI Usage Statement
AI assistants were used to help with the initial ORB script, debug OpenCV math and Git/WSL environment issues, and for plotting and documentation. All experimental runs, parameter choices, failure-case analyses, and final evaluations were executed and verified by the team.
