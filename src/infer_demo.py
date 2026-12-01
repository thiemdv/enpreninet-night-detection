"""Single-image interactive inference & visualization for EnPreNiNet (YOLOv5l + Faster R-CNN + Fusion).

Supports:
- Real inference on any arbitrary uploaded image using trained weights (raw or tiled_ghe_lab),
  producing both a clean standalone EnPreNiNet output image (at original aspect ratio) and a
  4-panel comparison figure (Input | YOLOv5l | Faster R-CNN | EnPreNiNet Fusion).
- Fast offline CPU smoke testing (`--dummy --device cpu`) without downloading weights.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import torch
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fusion import fuse_image_predictions
from ghe_ensemble import VALID_METHODS as VALID_GHE_METHODS
from ghe_ensemble import ghe_ensemble
from train_infer_frcnn import build_faster_rcnn_model, decode_frcnn_predictions
from train_infer_yolo import (
    _build_yolo_compat_cmd,
    _parse_yolo_txt_to_xyxy,
    empty_prediction,
    standardize_yolo_predictions,
)

VALID_IMAGE_VARIANTS = ("raw",) + VALID_GHE_METHODS

# Distinct high-contrast BGR colors for OpenCV drawing (0: car, 1: person, 2: traffic light)
CLASS_COLORS_BGR: dict[int, tuple[int, int, int]] = {
    0: (255, 165, 30),   # car -> vibrant sky/cyan-blue
    1: (70, 90, 255),    # person -> coral/red-orange
    2: (60, 220, 120),   # traffic light -> bright emerald green
}


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_device(cfg: dict[str, Any], device_arg: str | None) -> torch.device:
    req = (device_arg or str(cfg["project"]["device"])).lower()
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(req)


def resolve_default_weights(
    cfg: dict[str, Any],
    run_id: str,
    image_variant: str,
) -> tuple[Path, Path]:
    weights_dir = Path(cfg["paths"]["weights_dir"]) / run_id
    yolo_variant = str(cfg["models"]["yolov5"]["variant"])
    frcnn_backbone = str(cfg["models"]["faster_rcnn"]["backbone"])
    yolo_w = weights_dir / f"{yolo_variant}_{image_variant}.pt"
    frcnn_w = weights_dir / f"frcnn_{frcnn_backbone}_{image_variant}.pth"
    return yolo_w, frcnn_w


def preprocess_demo_image(
    orig_bgr: np.ndarray,
    cfg: dict[str, Any],
    image_variant: str,
    clip_limit_override: float | None = None,
) -> np.ndarray:
    """Resize to 640x640 and apply configured GHE Ensemble when image_variant != 'raw'."""
    img_size = int(cfg["dataset"]["image_size"])
    resized_bgr = (
        cv2.resize(orig_bgr, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
        if orig_bgr.shape[:2] != (img_size, img_size)
        else orig_bgr.copy()
    )
    if image_variant == "raw":
        return resized_bgr

    ghe_cfg = cfg["preprocessing"]["ghe_ensemble"]
    is_tiled = image_variant in ("tiled_ghe_gray", "tiled_ghe_lab")
    sigma = float(ghe_cfg.get("tiled_sigma", 1.0)) if is_tiled else float(ghe_cfg["gaussian_sigma"])
    win_size = int(ghe_cfg.get("tiled_window_size", 64)) if is_tiled else int(ghe_cfg["window_size"])
    clip_lim = (
        float(clip_limit_override)
        if clip_limit_override is not None
        else (3.0 if is_tiled and float(ghe_cfg.get("clip_limit", 0.0)) <= 0.0 else float(ghe_cfg.get("clip_limit", 0.0)))
    )

    return ghe_ensemble(
        resized_bgr,
        image_size=img_size,
        gaussian_kernel_size=int(ghe_cfg["gaussian_kernel_size"]),
        gaussian_sigma=sigma,
        window_size=win_size,
        method=image_variant,
        border_mode=str(ghe_cfg["border_mode"]),
        zero_division_policy=str(ghe_cfg["zero_division_policy"]),
        uniform_window_policy=str(ghe_cfg["uniform_window_policy"]),
        clip_limit=clip_lim,
        interpolate=bool(ghe_cfg.get("interpolate", True)),
    )


def infer_single_yolo(
    model_input_bgr: np.ndarray,
    weights_path: Path,
    yolo_repo: Path,
    img_size: int,
    num_classes: int,
    score_floor: float,
    intra_nms_iou: float,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Run pinned YOLOv5 detect.py on a single 640x640 image and return unified predictions."""
    detect_py = yolo_repo / "detect.py"
    if not detect_py.is_file():
        raise FileNotFoundError(f"YOLOv5 detect.py not found under --yolo-repo: {yolo_repo}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"YOLOv5 weights not found: {weights_path}")

    yolo_device = "0" if device.type == "cuda" else "cpu"
    yolo_env = {**os.environ, "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"}

    with tempfile.TemporaryDirectory(prefix="enpreninet_demo_yolo_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        input_path = tmp_root / "demo_input.png"
        if not cv2.imwrite(str(input_path), model_input_bgr):
            raise RuntimeError(f"Failed to write temporary demo input: {input_path}")

        detect_cmd = _build_yolo_compat_cmd(
            detect_py,
            [
                "--weights",
                str(weights_path),
                "--source",
                str(input_path),
                "--imgsz",
                str(img_size),
                "--conf-thres",
                str(score_floor),
                "--iou-thres",
                str(intra_nms_iou),
                "--save-txt",
                "--save-conf",
                "--nosave",
                "--project",
                str(tmp_root),
                "--name",
                "pred",
                "--exist-ok",
                "--device",
                yolo_device,
            ],
        )
        subprocess.run(detect_cmd, check=True, env=yolo_env)

        txt_path = tmp_root / "pred" / "labels" / "demo_input.txt"
        raw_dets = _parse_yolo_txt_to_xyxy(txt_path, img_size=img_size)
        return standardize_yolo_predictions(
            raw_dets=raw_dets,
            img_size=img_size,
            score_floor=score_floor,
            num_classes=num_classes,
        )


def infer_single_frcnn(
    model_input_bgr: np.ndarray,
    weights_path: Path | None,
    cfg: dict[str, Any],
    score_floor: float,
    device: torch.device,
    dummy: bool = False,
) -> dict[str, torch.Tensor]:
    """Run Faster R-CNN ResNet-152 on a single 640x640 image and return canonical predictions (0..2)."""
    frcnn_cfg = cfg["models"]["faster_rcnn"]
    img_size = int(frcnn_cfg["img_size"])
    num_classes = int(frcnn_cfg["num_classes"])
    num_target_classes = len(cfg["dataset"]["classes"])
    intra_nms_iou = float(cfg["fusion"]["intra_nms_iou"])

    model = build_faster_rcnn_model(
        backbone_name=str(frcnn_cfg["backbone"]),
        num_classes=num_classes,
        img_size=img_size,
        pretrained=False,
        score_floor=score_floor,
        nms_iou=intra_nms_iou,
    )

    if not dummy:
        if weights_path is None or not weights_path.is_file():
            raise FileNotFoundError(f"Faster R-CNN weights not found: {weights_path}")
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict)

    model = model.to(device).eval()
    img_rgb = cv2.cvtColor(model_input_bgr, cv2.COLOR_BGR2RGB)
    img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float().to(device) / 255.0

    with torch.no_grad():
        raw_out = model([img_tensor])[0]

    return decode_frcnn_predictions(
        raw_output=raw_out,
        img_size=img_size,
        score_floor=score_floor,
        num_target_classes=num_target_classes,
    )


def filter_predictions(pred: dict[str, torch.Tensor], conf_thres: float) -> dict[str, torch.Tensor]:
    if pred["boxes"].numel() == 0:
        return empty_prediction()
    mask = pred["scores"] >= float(conf_thres)
    if not bool(mask.any()):
        return empty_prediction()
    return {
        "boxes": pred["boxes"][mask].detach().cpu().clone(),
        "scores": pred["scores"][mask].detach().cpu().clone(),
        "labels": pred["labels"][mask].detach().cpu().clone(),
    }


def draw_detections(
    base_bgr: np.ndarray,
    pred: dict[str, torch.Tensor],
    class_names: dict[int, str],
    src_img_size: int = 640,
    max_boxes: int = 120,
) -> np.ndarray:
    """Draw scaled xyxy bounding boxes, class labels, and scores on base_bgr."""
    canvas = base_bgr.copy()
    h, w = canvas.shape[:2]
    sx = float(w) / float(src_img_size)
    sy = float(h) / float(src_img_size)

    thickness = max(2, int(round(min(h, w) / 320.0)))
    font_scale = max(0.45, min(0.85, min(h, w) / 900.0))

    n = min(int(pred["boxes"].shape[0]), max_boxes)
    for i in range(n):
        x1, y1, x2, y2 = pred["boxes"][i].tolist()
        score = float(pred["scores"][i].item())
        cid = int(pred["labels"][i].item())

        px1 = int(np.clip(round(x1 * sx), 0, w - 1))
        py1 = int(np.clip(round(y1 * sy), 0, h - 1))
        px2 = int(np.clip(round(x2 * sx), 0, w - 1))
        py2 = int(np.clip(round(y2 * sy), 0, h - 1))
        if px2 <= px1 or py2 <= py1:
            continue

        color = CLASS_COLORS_BGR.get(cid, (255, 255, 255))
        cv2.rectangle(canvas, (px1, py1), (px2, py2), color, thickness, lineType=cv2.LINE_AA)

        label_text = f"{class_names.get(cid, str(cid))} {score:.2f}"
        (tw, th), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1))
        pill_y1 = max(0, py1 - th - baseline - 4)
        pill_y2 = pill_y1 + th + baseline + 4
        pill_x2 = min(w - 1, px1 + tw + 6)
        cv2.rectangle(canvas, (px1, pill_y1), (pill_x2, pill_y2), color, -1)
        cv2.putText(
            canvas,
            label_text,
            (px1 + 3, pill_y2 - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (15, 15, 15),
            max(1, thickness - 1),
            lineType=cv2.LINE_AA,
        )

    return canvas


def summarize_counts(pred: dict[str, torch.Tensor], class_names: dict[int, str]) -> dict[str, int]:
    counts = {name: 0 for name in class_names.values()}
    for cid in pred["labels"].tolist():
        cname = class_names.get(int(cid))
        if cname is not None:
            counts[cname] += 1
    return counts


def save_four_panel_comparison(
    input_bgr: np.ndarray,
    yolo_bgr: np.ndarray,
    frcnn_bgr: np.ndarray,
    fused_bgr: np.ndarray,
    titles: tuple[str, str, str, str],
    out_path: Path,
) -> None:
    """Save a crisp 2x2 comparison figure (Input | YOLOv5l | Faster R-CNN | EnPreNiNet)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=180)
    panels = [
        (input_bgr, titles[0]),
        (yolo_bgr, titles[1]),
        (frcnn_bgr, titles[2]),
        (fused_bgr, titles[3]),
    ]
    for ax, (bgr, title) in zip(axes.flat, panels):
        ax.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=11, fontweight="bold", pad=7)
        ax.axis("off")
    fig.tight_layout(pad=1.0)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_demo(
    cfg: dict[str, Any],
    image_path: Path | None,
    run_id: str,
    image_variant: str,
    yolo_weights: Path | None,
    frcnn_weights: Path | None,
    yolo_repo: Path | None,
    out_dir: Path,
    conf_thres: float,
    frcnn_display_thres: float,
    frcnn_score_scale: float,
    device: torch.device,
    dummy: bool,
    clip_limit: float | None = None,
) -> dict[str, Any]:
    """Run single-image end-to-end EnPreNiNet inference and save visual outputs."""
    img_size = int(cfg["dataset"]["image_size"])
    class_names = {int(k): str(v) for k, v in cfg["dataset"]["classes"].items()}
    num_classes = len(class_names)
    intra_nms_iou = float(cfg["fusion"]["intra_nms_iou"])
    global_nms_iou = float(cfg["fusion"]["global_nms_iou"])

    if image_path is not None:
        if not image_path.is_file():
            raise FileNotFoundError(f"Input image not found: {image_path}")
        orig_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if orig_bgr is None:
            raise RuntimeError(f"Failed to decode input image: {image_path}")
        stem = image_path.stem
    elif dummy:
        # Synthesize a dark synthetic road frame for offline CPU smoke testing
        rng = np.random.default_rng(int(cfg["project"]["seed"]))
        orig_bgr = rng.integers(8, 45, size=(720, 1280, 3), dtype=np.uint8)
        cv2.rectangle(orig_bgr, (260, 360), (540, 560), (95, 110, 140), -1)
        cv2.rectangle(orig_bgr, (880, 340), (960, 560), (80, 120, 100), -1)
        cv2.circle(orig_bgr, (650, 140), 18, (40, 230, 60), -1)
        stem = "dummy_night"
    else:
        raise ValueError("Please provide --image <path_to_image> (or pass --dummy for offline smoke test).")

    model_input_bgr = preprocess_demo_image(
        orig_bgr=orig_bgr,
        cfg=cfg,
        image_variant=image_variant,
        clip_limit_override=clip_limit,
    )

    if dummy:
        yolo_raw_pred = standardize_yolo_predictions(
            raw_dets=torch.tensor(
                [
                    [128.0, 320.0, 272.0, 498.0, 0.84, 0.0],  # car
                    [440.0, 302.0, 482.0, 496.0, 0.71, 1.0],  # person
                    [312.0, 108.0, 340.0, 145.0, 0.66, 2.0],  # traffic light
                ],
                dtype=torch.float32,
            ),
            img_size=img_size,
            score_floor=0.001,
            num_classes=num_classes,
        )
        frcnn_raw_pred = infer_single_frcnn(
            model_input_bgr=model_input_bgr,
            weights_path=None,
            cfg=cfg,
            score_floor=0.001,
            device=device,
            dummy=True,
        )
    else:
        default_yolo_w, default_frcnn_w = resolve_default_weights(cfg, run_id=run_id, image_variant=image_variant)
        resolved_yolo_w = yolo_weights or default_yolo_w
        resolved_frcnn_w = frcnn_weights or default_frcnn_w
        if yolo_repo is None:
            raise ValueError("--yolo-repo is required in real inference mode (e.g., --yolo-repo /content/yolov5)")

        yolo_raw_pred = infer_single_yolo(
            model_input_bgr=model_input_bgr,
            weights_path=resolved_yolo_w,
            yolo_repo=yolo_repo,
            img_size=img_size,
            num_classes=num_classes,
            score_floor=0.001,
            intra_nms_iou=intra_nms_iou,
            device=device,
        )
        frcnn_raw_pred = infer_single_frcnn(
            model_input_bgr=model_input_bgr,
            weights_path=resolved_frcnn_w,
            cfg=cfg,
            score_floor=0.001,
            device=device,
            dummy=False,
        )

    # Full-spectrum calibrated fusion (for AP-faithful ordering), then display threshold filter
    fused_full = fuse_image_predictions(
        yolo_pred=yolo_raw_pred,
        frcnn_pred=frcnn_raw_pred,
        conf_thres=0.001,
        global_nms_iou=global_nms_iou,
        global_nms_enabled=True,
        apply_intra_nms=False,
        intra_nms_iou=intra_nms_iou,
        device=device,
        frcnn_score_scale=frcnn_score_scale,
    )

    yolo_disp = filter_predictions(yolo_raw_pred, conf_thres=conf_thres)
    frcnn_disp = filter_predictions(frcnn_raw_pred, conf_thres=frcnn_display_thres)
    fused_disp = filter_predictions(fused_full, conf_thres=conf_thres)

    # Render standalone output on original aspect-ratio image (cleanest for live demo & report)
    display_base_bgr = (
        orig_bgr
        if image_variant == "raw"
        else cv2.resize(model_input_bgr, (orig_bgr.shape[1], orig_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
    )
    yolo_vis = draw_detections(display_base_bgr, yolo_disp, class_names, src_img_size=img_size)
    frcnn_vis = draw_detections(display_base_bgr, frcnn_disp, class_names, src_img_size=img_size)
    fused_vis = draw_detections(display_base_bgr, fused_disp, class_names, src_img_size=img_size)

    out_dir.mkdir(parents=True, exist_ok=True)
    output_img_path = out_dir / f"{stem}_enpreninet_output.png"
    comparison_img_path = out_dir / f"{stem}_enpreninet_comparison.png"

    if not cv2.imwrite(str(output_img_path), fused_vis):
        raise RuntimeError(f"Failed to save output image: {output_img_path}")

    yolo_counts = summarize_counts(yolo_disp, class_names)
    frcnn_counts = summarize_counts(frcnn_disp, class_names)
    fused_counts = summarize_counts(fused_disp, class_names)

    save_four_panel_comparison(
        input_bgr=display_base_bgr,
        yolo_bgr=yolo_vis,
        frcnn_bgr=frcnn_vis,
        fused_bgr=fused_vis,
        titles=(
            f"Input ({image_variant}, {orig_bgr.shape[1]}x{orig_bgr.shape[0]})",
            f"YOLOv5l (conf>={conf_thres:.2f} | N={int(yolo_disp['boxes'].shape[0])})",
            f"Faster R-CNN ResNet-152 (conf>={frcnn_display_thres:.2f} | N={int(frcnn_disp['boxes'].shape[0])})",
            f"EnPreNiNet Fusion (alpha={frcnn_score_scale:.2f}, conf>={conf_thres:.2f} | N={int(fused_disp['boxes'].shape[0])})",
        ),
        out_path=comparison_img_path,
    )

    summary = {
        "mode": "dummy" if dummy else "real",
        "run_id": run_id,
        "image_variant": image_variant,
        "device": str(device),
        "conf_thres": conf_thres,
        "frcnn_display_thres": frcnn_display_thres,
        "frcnn_score_scale": frcnn_score_scale,
        "input_shape_hw": [int(orig_bgr.shape[0]), int(orig_bgr.shape[1])],
        "counts": {
            "yolo": yolo_counts,
            "frcnn": frcnn_counts,
            "enpreninet": fused_counts,
        },
        "total_detections": {
            "yolo": int(yolo_disp["boxes"].shape[0]),
            "frcnn": int(frcnn_disp["boxes"].shape[0]),
            "enpreninet": int(fused_disp["boxes"].shape[0]),
        },
        "output_image": str(output_img_path),
        "comparison_image": str(comparison_img_path),
    }
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive single-image EnPreNiNet inference & visualization.")
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"), help="Path to config.yaml")
    parser.add_argument("--image", type=Path, default=None, help="Path to any input night-vision image")
    parser.add_argument("--run-id", type=str, default="full", help="Trained weights namespace (default: full)")
    parser.add_argument(
        "--image-variant",
        type=str,
        choices=VALID_IMAGE_VARIANTS,
        default="raw",
        help="Input variant matching trained weights (default: raw for winning E5_raw_cal020)",
    )
    parser.add_argument("--yolo-weights", type=Path, default=None, help="Override YOLOv5l .pt weights path")
    parser.add_argument("--frcnn-weights", type=Path, default=None, help="Override Faster R-CNN .pth weights path")
    parser.add_argument("--yolo-repo", type=Path, default=None, help="Path to local ultralytics/yolov5 repo")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for rendered PNGs")
    parser.add_argument("--conf-thres", type=float, default=0.25, help="Display confidence threshold for YOLO & Fusion")
    parser.add_argument(
        "--frcnn-display-thres",
        type=float,
        default=0.65,
        help="Display confidence threshold for the standalone Faster R-CNN comparison panel",
    )
    parser.add_argument(
        "--frcnn-score-scale",
        type=float,
        default=0.20,
        help="Faster R-CNN score calibration factor before Global NMS (default: 0.20)",
    )
    parser.add_argument("--clip-limit", type=float, default=None, help="Optional GHE clip_limit override")
    parser.add_argument("--device", type=str, default=None, help="Compute device override: auto, cpu, or cuda")
    parser.add_argument("--dummy", action="store_true", help="Run offline CPU smoke test without trained weights")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    device = torch.device("cpu") if args.dummy else resolve_device(cfg, args.device)
    run_id = "dummy" if args.dummy else args.run_id
    out_dir = args.out_dir or (Path(cfg["paths"]["artifacts_dir"]) / run_id / "demo")

    summary = run_demo(
        cfg=cfg,
        image_path=args.image,
        run_id=run_id,
        image_variant=args.image_variant,
        yolo_weights=args.yolo_weights,
        frcnn_weights=args.frcnn_weights,
        yolo_repo=args.yolo_repo,
        out_dir=out_dir,
        conf_thres=float(args.conf_thres),
        frcnn_display_thres=float(args.frcnn_display_thres),
        frcnn_score_scale=float(args.frcnn_score_scale),
        device=device,
        dummy=bool(args.dummy),
        clip_limit=args.clip_limit,
    )
    print("[infer_demo] Completed")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
