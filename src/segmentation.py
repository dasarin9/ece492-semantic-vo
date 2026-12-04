from pathlib import Path
from typing import Optional
import sys
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.segmentation import (
    LRASPP_MobileNet_V3_Large_Weights,
    lraspp_mobilenet_v3_large,
)

# Cityscapes 19-class trainIds for movable / dynamic road agents
CITYSCAPES_DYNAMIC_IDS = (11, 12, 13, 14, 15, 16, 17, 18)
VOC_DYNAMIC_NAMES = {"person", "bicycle", "car", "motorbike", "bus", "train"}


class DynamicObjectMasker:
    """Generates binary static-scene masks (255=keep, 0=ignore dynamic objects)."""

    def __init__(
        self,
        backend: str = "lraspp",
        weights_path: Optional[Path] = None,
        bisenet_repo: Optional[Path] = None,
        dilation_px: int = 15,
        device: Optional[str] = None,
    ):
        self.backend = backend
        self.dilation_px = dilation_px
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._kernel = (
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation_px, dilation_px))
            if dilation_px > 0
            else None
        )

        if backend == "lraspp":
            weights = LRASPP_MobileNet_V3_Large_Weights.DEFAULT
            self.preprocess = weights.transforms()
            categories = weights.meta["categories"]
            self.dynamic_ids = [
                idx for idx, name in enumerate(categories) if name in VOC_DYNAMIC_NAMES
            ]
            self.model = lraspp_mobilenet_v3_large(weights=weights).to(self.device).eval()

        elif backend == "bisenetv2":
            if weights_path is None or not Path(weights_path).exists():
                raise FileNotFoundError(
                    f"BiSeNetV2 weights not found at {weights_path}. "
                    "Pass --weights_path pointing to your Cityscapes .pth file."
                )
            if bisenet_repo is not None:
                sys.path.insert(0, str(Path(bisenet_repo).resolve()))
            from lib.models.bisenetv2 import BiSeNetV2  # CoinCheung/BiSeNet

            self.model = BiSeNetV2(n_classes=19, aux_mode="eval")
            state = torch.load(weights_path, map_location="cpu")
            self.model.load_state_dict(state, strict=False)
            self.model.to(self.device).eval()
            self.dynamic_ids = list(CITYSCAPES_DYNAMIC_IDS)
            self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
            self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        else:
            raise ValueError(f"Unsupported backend: {backend}")

    @torch.inference_mode()
    def __call__(self, bgr_img: np.ndarray) -> np.ndarray:
        h, w = bgr_img.shape[:2]
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)

        if self.backend == "lraspp":
            tensor = torch.from_numpy(rgb).permute(2, 0, 1)  # uint8 (3, H, W)
            inp = self.preprocess(tensor).unsqueeze(0).to(self.device)
            logits = self.model(inp)["out"]
        else:
            # Resize to dimensions divisible by 32 for BiSeNetV2
            resized = cv2.resize(rgb, (1024, 512), interpolation=cv2.INTER_LINEAR)
            inp = torch.from_numpy(resized).permute(2, 0, 1).float().unsqueeze(0).to(self.device) / 255.0
            inp = (inp - self.mean) / self.std
            out = self.model(inp)
            logits = out[0] if isinstance(out, (tuple, list)) else out

        logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
        pred = logits.argmax(dim=1).squeeze(0).cpu().numpy()

        dynamic = np.isin(pred, self.dynamic_ids).astype(np.uint8) * 255
        if self._kernel is not None:
            dynamic = cv2.dilate(dynamic, self._kernel, iterations=1)

        # OpenCV ORB expects 255 where keypoints are allowed, 0 where suppressed
        return np.where(dynamic > 0, 0, 255).astype(np.uint8)


def save_mask_overlay(bgr_img: np.ndarray, static_mask: np.ndarray, out_path: Path) -> None:
    """Save a visual overlay highlighting masked-out dynamic regions in red and kept ORB points in green."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    overlay = bgr_img.copy()
    dynamic_region = static_mask == 0
    overlay[dynamic_region] = (
        0.55 * overlay[dynamic_region] + 0.45 * np.array([0, 0, 255])
    ).astype(np.uint8)

    orb = cv2.ORB_create(nfeatures=1000)
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    kps = orb.detect(gray, static_mask)
    vis = cv2.drawKeypoints(overlay, kps, None, color=(0, 255, 0), flags=0)
    cv2.imwrite(str(out_path), vis)