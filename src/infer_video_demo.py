"""Video interactive inference & visualization for EnPreNiNet (YOLOv5l + Faster R-CNN + Fusion).

Engineered for both short clips and long 5-7+ minute driving videos on Google Colab GPU:
- Loads both detectors ONCE into memory before the frame loop.
- Uses batched GPU inference + CUDA AMP fp16 + single BGR->RGB conversion per frame.
- Uses `cv2.VideoCapture.grab()` to skip pixel decoding on dropped frames (`--frame-stride`).
- Writes & H.264 re-encodes on fast local SSD (`/tmp`) before copying once to `--out-dir`
  (avoiding slow Google Drive FUSE writes during frame loops).
- Streams live `tqdm` progress and optionally writes `--summary-json` so notebooks never
  have to buffer stdout.
- Supports offline CPU smoke testing (`--dummy --device cpu`) without downloading weights.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageFont
from tqdm import tqdm

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fusion import fuse_image_predictions
from infer_demo import (
    VALID_IMAGE_VARIANTS,
    draw_detections,
    filter_predictions,
    load_config,
    preprocess_demo_image,
    resolve_default_weights,
    resolve_device,
    summarize_counts,
)
from train_infer_frcnn import build_faster_rcnn_model, decode_frcnn_predictions
from train_infer_yolo import standardize_yolo_predictions


def _apply_yolo_compat_shims() -> None:
    """Apply PyTorch 2.6+ / NumPy 2.x / Pillow 10+ compatibility shims for pinned YOLOv5 v7.0."""
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    if not hasattr(np, "trapz") and hasattr(np, "trapezoid"):
        np.trapz = np.trapezoid  # type: ignore[attr-defined]
    if not hasattr(Image, "ANTIALIAS"):
        Image.ANTIALIAS = Image.Resampling.LANCZOS  # type: ignore[attr-defined]
    if not hasattr(ImageFont.FreeTypeFont, "getsize"):
        def _ft_getsize(self: Any, text: str, *args: Any, **kwargs: Any) -> tuple[int, int]:
            bbox = self.getbbox(text)
            return (int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1]))

        ImageFont.FreeTypeFont.getsize = _ft_getsize  # type: ignore[attr-defined]
    warnings.filterwarnings("ignore", category=FutureWarning, message=".*autocast.*")


def _load_yolo_in_memory(
    weights_path: Path,
    yolo_repo: Path,
    score_floor: float,
    intra_nms_iou: float,
    device: torch.device,
) -> Any:
    """Load YOLOv5l model once into memory via local ultralytics/yolov5 torch.hub."""
    if not yolo_repo.is_dir():
        raise FileNotFoundError(f"YOLOv5 repo not found under --yolo-repo: {yolo_repo}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"YOLOv5 weights not found: {weights_path}")

    _apply_yolo_compat_shims()
    model = torch.hub.load(str(yolo_repo), "custom", path=str(weights_path), source="local")
    model.conf = float(score_floor)
    model.iou = float(intra_nms_iou)
    model.to(device)
    model.eval()
    return model


def _load_frcnn_in_memory(
    weights_path: Path | None,
    cfg: dict[str, Any],
    score_floor: float,
    device: torch.device,
    dummy: bool = False,
) -> torch.nn.Module:
    """Load Faster R-CNN ResNet-152 model once into memory."""
    frcnn_cfg = cfg["models"]["faster_rcnn"]
    model = build_faster_rcnn_model(
        backbone_name=str(frcnn_cfg["backbone"]),
        num_classes=int(frcnn_cfg["num_classes"]),
        img_size=int(frcnn_cfg["img_size"]),
        pretrained=False,
        score_floor=score_floor,
        nms_iou=float(cfg["fusion"]["intra_nms_iou"]),
    )
    if not dummy:
        if weights_path is None or not weights_path.is_file():
            raise FileNotFoundError(f"Faster R-CNN weights not found: {weights_path}")
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict)

    return model.to(device).eval()


def _reencode_h264_if_available(raw_mp4: Path) -> bool:
    """Re-encode OpenCV mp4v output to H.264 on local SSD for HTML5/Drive playback."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin or not raw_mp4.is_file():
        return False
    tmp_h264 = raw_mp4.with_name(f"{raw_mp4.stem}_h264.mp4")
    try:
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(raw_mp4),
                "-vcodec",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(tmp_h264),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        shutil.move(str(tmp_h264), str(raw_mp4))
        return True
    except Exception:
        if tmp_h264.is_file():
            tmp_h264.unlink()
        return False


def _synthesize_dummy_video(out_path: Path, seed: int, num_frames: int = 6) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    w, h = 1280, 720
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for dummy video: {out_path}")
    try:
        for i in range(num_frames):
            frame = rng.integers(8, 45, size=(h, w, 3), dtype=np.uint8)
            shift = i * 20
            cv2.rectangle(frame, (240 + shift, 360), (520 + shift, 560), (95, 110, 140), -1)
            cv2.rectangle(frame, (880 - shift // 2, 340), (960 - shift // 2, 560), (80, 120, 100), -1)
            cv2.circle(frame, (650, 140), 18, (40, 230, 60), -1)
            writer.write(frame)
    finally:
        writer.release()
    return out_path


def _process_frame_batch(
    batch_orig_bgr: list[np.ndarray],
    batch_model_bgr: list[np.ndarray],
    yolo_model: Any,
    frcnn_model: torch.nn.Module,
    img_size: int,
    num_classes: int,
    intra_nms_iou: float,
    global_nms_iou: float,
    conf_thres: float,
    frcnn_score_scale: float,
    image_variant: str,
    orig_w: int,
    orig_h: int,
    class_names: dict[int, str],
    device: torch.device,
    use_amp: bool,
    dummy: bool,
) -> tuple[list[np.ndarray], int, dict[str, int]]:
    """Run batched YOLOv5l + Faster R-CNN + Fusion on a mini-batch of frames."""
    # Single BGR -> RGB conversion shared by both detectors
    batch_rgb = [cv2.cvtColor(img, cv2.COLOR_BGR2RGB) for img in batch_model_bgr]

    if dummy:
        yolo_preds = [
            standardize_yolo_predictions(
                raw_dets=torch.tensor(
                    [
                        [128.0, 320.0, 272.0, 498.0, 0.84, 0.0],
                        [440.0, 302.0, 482.0, 496.0, 0.71, 1.0],
                        [312.0, 108.0, 340.0, 145.0, 0.66, 2.0],
                    ],
                    dtype=torch.float32,
                ),
                img_size=img_size,
                score_floor=0.001,
                num_classes=num_classes,
            )
            for _ in batch_rgb
        ]
    else:
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
            y_res = yolo_model(batch_rgb, size=img_size)
        yolo_preds = [
            standardize_yolo_predictions(
                raw_dets=y_res.xyxy[i],
                img_size=img_size,
                score_floor=0.001,
                num_classes=num_classes,
            )
            for i in range(len(batch_rgb))
        ]

    frcnn_tensors = [
        torch.from_numpy(rgb).permute(2, 0, 1).float().to(device, non_blocking=True) / 255.0
        for rgb in batch_rgb
    ]
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
        frcnn_raw_outs = frcnn_model(frcnn_tensors)
    frcnn_preds = [
        decode_frcnn_predictions(
            raw_output=raw_out,
            img_size=img_size,
            score_floor=0.001,
            num_target_classes=num_classes,
        )
        for raw_out in frcnn_raw_outs
    ]

    vis_frames: list[np.ndarray] = []
    batch_dets = 0
    batch_counts = {name: 0 for name in class_names.values()}

    for idx in range(len(batch_rgb)):
        fused_full = fuse_image_predictions(
            yolo_pred=yolo_preds[idx],
            frcnn_pred=frcnn_preds[idx],
            conf_thres=0.001,
            global_nms_iou=global_nms_iou,
            global_nms_enabled=True,
            apply_intra_nms=False,
            intra_nms_iou=intra_nms_iou,
            device=device,
            frcnn_score_scale=frcnn_score_scale,
        )
        fused_disp = filter_predictions(fused_full, conf_thres=conf_thres)
        display_base_bgr = (
            batch_orig_bgr[idx]
            if image_variant == "raw"
            else cv2.resize(batch_model_bgr[idx], (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        )
        vis_frames.append(draw_detections(display_base_bgr, fused_disp, class_names, src_img_size=img_size))

        f_counts = summarize_counts(fused_disp, class_names)
        for k, v in f_counts.items():
            batch_counts[k] += v
        batch_dets += int(fused_disp["boxes"].shape[0])

    return vis_frames, batch_dets, batch_counts


def run_video_demo(
    cfg: dict[str, Any],
    video_path: Path | None,
    run_id: str,
    image_variant: str,
    yolo_weights: Path | None,
    frcnn_weights: Path | None,
    yolo_repo: Path | None,
    out_dir: Path,
    conf_thres: float,
    frcnn_score_scale: float,
    device: torch.device,
    dummy: bool,
    frame_stride: int = 1,
    max_frames: int = 0,
    batch_size: int | None = None,
    amp: bool | None = None,
    clip_limit: float | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Run batched EnPreNiNet inference on a video with local SSD scratch output."""
    if frame_stride < 1:
        raise ValueError(f"frame_stride must be >= 1, got {frame_stride}")
    effective_bs = max(1, int(batch_size) if batch_size is not None else (4 if device.type == "cuda" and not dummy else 1))
    use_amp = (device.type == "cuda") and (not dummy) and (True if amp is None else bool(amp))

    if frcnn_score_scale < conf_thres:
        print(
            f"[infer_video_demo] Note: frcnn_score_scale ({frcnn_score_scale:.2f}) < conf_thres ({conf_thres:.2f}); "
            "all Faster R-CNN boxes will be suppressed at this display threshold. "
            "Use frcnn_score_scale >= 0.35 (or conf_thres <= 0.18) to visualize FRCNN recovery boxes.",
            flush=True,
        )

    img_size = int(cfg["dataset"]["image_size"])
    class_names = {int(k): str(v) for k, v in cfg["dataset"]["classes"].items()}
    num_classes = len(class_names)
    intra_nms_iou = float(cfg["fusion"]["intra_nms_iou"])
    global_nms_iou = float(cfg["fusion"]["global_nms_iou"])

    out_dir.mkdir(parents=True, exist_ok=True)
    if video_path is not None:
        if not video_path.is_file():
            raise FileNotFoundError(f"Input video not found: {video_path}")
        src_video = video_path
        stem = video_path.stem
    elif dummy:
        src_video = _synthesize_dummy_video(out_dir / "dummy_night_input.mp4", seed=int(cfg["project"]["seed"]))
        stem = "dummy_night"
    else:
        raise ValueError("Please provide --video <path_to_video> (or pass --dummy for offline smoke test).")

    cap = cv2.VideoCapture(str(src_video))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open input video: {src_video}")

    in_fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    if in_fps <= 0.0:
        in_fps = 24.0
    out_fps = max(1.0, in_fps / float(frame_stride))
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    expected_out_frames = (total_src_frames + frame_stride - 1) // frame_stride if total_src_frames > 0 else None
    if max_frames > 0:
        expected_out_frames = min(expected_out_frames, max_frames) if expected_out_frames else max_frames

    output_video_path = out_dir / f"{stem}_enpreninet_demo.mp4"

    # Load both models ONCE before looping over frames
    if dummy:
        yolo_model = None
        frcnn_model = _load_frcnn_in_memory(None, cfg, score_floor=0.001, device=device, dummy=True)
    else:
        default_yolo_w, default_frcnn_w = resolve_default_weights(cfg, run_id=run_id, image_variant=image_variant)
        resolved_yolo_w = yolo_weights or default_yolo_w
        resolved_frcnn_w = frcnn_weights or default_frcnn_w
        if yolo_repo is None:
            cap.release()
            raise ValueError("--yolo-repo is required in real inference mode (e.g., --yolo-repo /content/yolov5)")
        yolo_model = _load_yolo_in_memory(
            weights_path=resolved_yolo_w,
            yolo_repo=yolo_repo,
            score_floor=0.001,
            intra_nms_iou=intra_nms_iou,
            device=device,
        )
        frcnn_model = _load_frcnn_in_memory(
            weights_path=resolved_frcnn_w,
            cfg=cfg,
            score_floor=0.001,
            device=device,
            dummy=False,
        )

    processed_frames = 0
    total_dets = 0
    agg_counts = {name: 0 for name in class_names.values()}
    h264_reencoded = False

    # Write & re-encode on fast local SSD temp dir, then copy once to out_dir (Drive-safe)
    with tempfile.TemporaryDirectory(prefix="enpreninet_vid_") as tmp_dir:
        scratch_mp4 = Path(tmp_dir) / output_video_path.name
        writer = cv2.VideoWriter(str(scratch_mp4), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (orig_w, orig_h))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open VideoWriter for scratch output: {scratch_mp4}")

        batch_orig: list[np.ndarray] = []
        batch_model: list[np.ndarray] = []
        frame_idx = 0
        pbar = tqdm(
            total=expected_out_frames,
            desc=f"EnPreNiNet Video ({image_variant}, bs={effective_bs}, amp={use_amp})",
            unit="frame",
            disable=not show_progress,
        )

        def _flush_batch() -> None:
            nonlocal processed_frames, total_dets
            if not batch_orig:
                return
            vis_frames, b_dets, b_counts = _process_frame_batch(
                batch_orig_bgr=batch_orig,
                batch_model_bgr=batch_model,
                yolo_model=yolo_model,
                frcnn_model=frcnn_model,
                img_size=img_size,
                num_classes=num_classes,
                intra_nms_iou=intra_nms_iou,
                global_nms_iou=global_nms_iou,
                conf_thres=conf_thres,
                frcnn_score_scale=frcnn_score_scale,
                image_variant=image_variant,
                orig_w=orig_w,
                orig_h=orig_h,
                class_names=class_names,
                device=device,
                use_amp=use_amp,
                dummy=dummy,
            )
            for vf in vis_frames:
                writer.write(vf)
            for k, v in b_counts.items():
                agg_counts[k] += v
            total_dets += b_dets
            processed_frames += len(vis_frames)
            pbar.update(len(vis_frames))
            batch_orig.clear()
            batch_model.clear()

        try:
            while True:
                if max_frames > 0 and (processed_frames + len(batch_orig)) >= max_frames:
                    break
                # Use fast grab() to skip pixel decoding on dropped frames
                if frame_idx % frame_stride != 0:
                    if not cap.grab():
                        break
                    frame_idx += 1
                    continue

                ok, frame_bgr = cap.read()
                if not ok:
                    break

                model_input_bgr = preprocess_demo_image(
                    orig_bgr=frame_bgr,
                    cfg=cfg,
                    image_variant=image_variant,
                    clip_limit_override=clip_limit,
                )
                batch_orig.append(frame_bgr)
                batch_model.append(model_input_bgr)
                frame_idx += 1

                if len(batch_orig) >= effective_bs:
                    _flush_batch()

            _flush_batch()
        finally:
            pbar.close()
            cap.release()
            writer.release()

        h264_reencoded = _reencode_h264_if_available(scratch_mp4)
        shutil.copy2(scratch_mp4, output_video_path)

    output_size_mb = round(output_video_path.stat().st_size / (1024.0 * 1024.0), 2)
    return {
        "mode": "dummy" if dummy else "real",
        "run_id": run_id,
        "image_variant": image_variant,
        "device": str(device),
        "amp": use_amp,
        "batch_size": effective_bs,
        "conf_thres": conf_thres,
        "frcnn_score_scale": frcnn_score_scale,
        "frame_stride": frame_stride,
        "processed_frames": processed_frames,
        "output_fps": round(out_fps, 2),
        "resolution_wh": [orig_w, orig_h],
        "h264_reencoded": h264_reencoded,
        "output_size_mb": output_size_mb,
        "total_detections": total_dets,
        "aggregated_counts": agg_counts,
        "output_video": str(output_video_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive video EnPreNiNet inference & visualization.")
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"), help="Path to config.yaml")
    parser.add_argument("--video", type=Path, default=None, help="Path to input night-vision video (.mp4/.avi/.mov)")
    parser.add_argument("--run-id", type=str, default="full", help="Trained weights namespace (default: full)")
    parser.add_argument(
        "--image-variant",
        type=str,
        choices=VALID_IMAGE_VARIANTS,
        default="raw",
        help="Input variant matching trained weights (default: raw)",
    )
    parser.add_argument("--yolo-weights", type=Path, default=None, help="Override YOLOv5l .pt weights path")
    parser.add_argument("--frcnn-weights", type=Path, default=None, help="Override Faster R-CNN .pth weights path")
    parser.add_argument("--yolo-repo", type=Path, default=None, help="Path to local ultralytics/yolov5 repo")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for rendered MP4")
    parser.add_argument("--summary-json", type=Path, default=None, help="Optional path to write JSON run summary")
    parser.add_argument("--conf-thres", type=float, default=0.25, help="Display confidence threshold")
    parser.add_argument(
        "--frcnn-score-scale",
        type=float,
        default=0.35,
        help="FRCNN score calibration factor (default 0.35 lets confident FRCNN boxes appear at conf=0.25; use 0.20 for exact AP ranking)",
    )
    parser.add_argument("--frame-stride", type=int, default=1, help="Process every N-th frame (default: 1)")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional cap on processed frames (0 = all)")
    parser.add_argument("--batch-size", type=int, default=None, help="Mini-batch size per GPU step (default: 4 on CUDA, 1 on CPU)")
    amp_group = parser.add_mutually_exclusive_group()
    amp_group.add_argument("--amp", dest="amp", action="store_true", help="Enable CUDA AMP fp16 (default on CUDA)")
    amp_group.add_argument("--no-amp", dest="amp", action="store_false", help="Disable CUDA AMP fp16")
    parser.set_defaults(amp=None)
    parser.add_argument("--clip-limit", type=float, default=None, help="Optional GHE clip_limit override")
    parser.add_argument("--device", type=str, default=None, help="Compute device override: auto, cpu, or cuda")
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bar")
    parser.add_argument("--dummy", action="store_true", help="Run offline CPU smoke test without trained weights")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    device = torch.device("cpu") if args.dummy else resolve_device(cfg, args.device)
    run_id = "dummy" if args.dummy else args.run_id
    out_dir = args.out_dir or (Path(cfg["paths"]["artifacts_dir"]) / run_id / "demo_video")

    summary = run_video_demo(
        cfg=cfg,
        video_path=args.video,
        run_id=run_id,
        image_variant=args.image_variant,
        yolo_weights=args.yolo_weights,
        frcnn_weights=args.frcnn_weights,
        yolo_repo=args.yolo_repo,
        out_dir=out_dir,
        conf_thres=float(args.conf_thres),
        frcnn_score_scale=float(args.frcnn_score_scale),
        device=device,
        dummy=bool(args.dummy),
        frame_stride=int(args.frame_stride),
        max_frames=int(args.max_frames),
        batch_size=args.batch_size,
        amp=args.amp,
        clip_limit=args.clip_limit,
        show_progress=not args.no_progress,
    )
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("[infer_video_demo] Completed")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
