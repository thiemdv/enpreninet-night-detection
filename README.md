<div align="center">

# EnPreNiNet: Night Vision Multi-Object Detection

[![Status](https://img.shields.io/badge/Status-Full_Benchmark_Completed_(27.9k)-brightgreen.svg)]()
[![Paper](https://img.shields.io/badge/Paper-Discover_AI_2026-green.svg)](https://doi.org/10.1007/s44163-026-02028-y)
[![Dataset](https://img.shields.io/badge/Dataset-BDD100K_Night_(27,971)-orange.svg)](https://bdd-data.berkeley.edu/)
[![Platform](https://img.shields.io/badge/Platform-Google_Colab_GPU-F9AB00.svg?logo=googlecolab&logoColor=white)]()
[![Tests](https://img.shields.io/badge/Invariant_Tests-24%2F24_Passed-blue.svg)]()
[![Classes](https://img.shields.io/badge/Classes-Car_%7C_Person_%7C_TrafficLight-purple.svg)]()

**Tái hiện, đánh giá thực chứng và cải tiến kiến trúc học sâu tổ hợp EnPreNiNet kết hợp bộ tiền xử lý tăng cường ảnh GHE Ensemble cho bài toán phát hiện đa đối tượng ban đêm trên xe tự hành.**

[Tổng quan](#overview) • [Kiến trúc](#architecture) • [Cấu trúc Repo](#repository-structure) • [Kết quả Thực nghiệm](#experimental-results) • [Đối chứng Bài báo](#comparison-with-original-paper) • [Hướng dẫn Chạy](#quickstart) • [Trích dẫn](#citation)

</div>

---

## Overview

Trong điều kiện ánh sáng yếu và ban đêm, các mô hình phát hiện vật thể thường suy giảm độ chính xác do nhiễu cảm biến cao, độ tương phản kém, phân bố cường độ điểm ảnh không đồng đều và chói đèn pha.

Repository này tái hiện và đánh giá có kiểm soát phương pháp **EnPreNiNet** (*"Improved multi object detection in night vision environment for autonomous vehicle using EnPreNiNet model"*, Ranjitha & Atham, 2026 — *Discover Artificial Intelligence*) trên toàn bộ **27,971 khung hình ban đêm của tập BDD100K chuẩn** (`19,580 train / 5,594 val / 2,797 test`, 3 lớp giao thông cốt lõi: `car`, `person`, `traffic light`).

**Điểm nổi bật kỹ thuật & đóng góp thực nghiệm:**
- **Pipeline chuẩn hóa & kiểm chứng chặt chẽ:** Tách biệt rõ các module CLI (`src/*.py`), quản lý tập trung tham số qua `configs/config.yaml`, bảo đảm tính nhất quán bằng `dataset_fingerprint` (SHA-256) và `24/24` bài kiểm thử bất biến trong `tests/test_invariants.py`.
- **Phân tích & cải tiến GHE Ensemble (`src/ghe_ensemble.py`):** Hỗ trợ đầy đủ cả 3 chế độ cửa sổ trượt (`fig4_literal`, `fig4_normalized`, `standard_local_he`) lẫn 2 chế độ **Tiled GHE nội suy song tuyến** (`tiled_ghe_gray` và `tiled_ghe_lab` bảo toàn màu CIE LAB cho đèn giao thông, `W=64`, `sigma=1.0`, `clip_limit=3.0`).
- **Phát hiện & khắc phục lệch thang điểm khi Fusion (`src/fusion.py`):** Bổ sung tham số hiệu chỉnh điểm `frcnn_score_scale` (`α=0.20`) kết hợp class-wise Global NMS, giúp nhánh hợp nhất vượt trội cả hai mô hình đơn lẻ (`YOLOv5l` & `Faster R-CNN ResNet-152`) trên **tất cả 3 lớp** (`mAP@50 = 0.6647`, `F1@0.25 = 0.7036`).

---

## Architecture

Quy trình xử lý của **EnPreNiNet** gồm 3 giai đoạn nối tiếp:

```text
[Raw Night Frame (BDD100K)]
       │
       ▼  (Resize 640×640)
┌──────────────────────────────────────────────────────────────┐
│  Stage 1: GHE Ensemble Pre-processing (src/ghe_ensemble.py)  │
│  • Gaussian Denoising (3×3 kernel, σ = 1.0 / 2.0)            │
│  • Local Histogram Equalization (Tiled W=64 Bilinear / LAB   │
│    or Sliding Window W=15) -> 3-Channel (640, 640, 3)        │
└──────────────────────────────┬───────────────────────────────┘
                               │
               ┌───────────────┴───────────────┐
               ▼                               ▼
┌────────────────────────────┐   ┌────────────────────────────┐
│ Stage 2A: Faster R-CNN     │   │ Stage 2B: YOLOv5l (v7.0)   │
│ • Backbone: ResNet-152 FPN │   │ • Backbone: CSPDarknet     │
│ • AMP fp16 + Cosine LR     │   │ • Neck/Head: PANet + YOLO  │
│ • Labels 1..3 -> 0..2      │   │ • Labels 0..2              │
└──────────────┬─────────────┘   └──────────────┬─────────────┘
               │ (Unified xyxy Schema + .meta.json)
               └───────────────┬───────────────┘
                               ▼
┌──────────────────────────────────────────────────────────────┐
│  Stage 3: EnPreNiNet Score-Level Fusion (src/fusion.py)      │
│  • Optional FRCNN Score Calibration (α = 1.0 or 0.20)        │
│  • Concatenation + Class-wise Global NMS (IoU = 0.50)        │
│  • Multi-Threshold Reporting (τ ∈ {0.25, 0.50, 0.75})        │
└──────────────────────────────┬───────────────────────────────┘
                               ▼
              [Final Multi-Object Predictions]
```

---

## Repository Structure

```text
enpreninet-night-detection/
├── configs/
│   └── config.yaml                # Nguồn cấu hình duy nhất (dataset, GHE, models, fusion, eval)
├── notebooks/
│   └── Colab_Runner.ipynb         # Notebook điều phối mỏng chạy E0–E5+ trên Google Colab GPU
├── src/
│   ├── prepare_bdd.py             # Lọc ảnh ban đêm BDD100K, chia 70/20/10, xuất YOLO & COCO JSON
│   ├── ghe_ensemble.py            # Tiền xử lý GHE Ensemble (tiled_ghe_gray/lab & sliding-window)
│   ├── train_infer_yolo.py        # Huấn luyện & suy luận YOLOv5l (SSD scratch + unified .pt)
│   ├── train_infer_frcnn.py       # Huấn luyện & suy luận Faster R-CNN ResNet-152 (AMP + Cosine LR + resume)
│   ├── fusion.py                  # Hợp nhất mức điểm số (Global NMS toggle + score calibration)
│   └── evaluate.py                # Đánh giá Precision, Recall, F1, AP@50/mAP@50, AP@75/mAP@75
├── tests/
│   └── test_invariants.py         # 24 bài kiểm thử bất biến cấu hình, tensor, schema & fingerprint
└── requirements.txt               # Thư viện Python phụ thuộc
```

---

## Dataset & Evaluation Protocol

- **Nguồn dữ liệu:** Ảnh có thuộc tính `timeofday == "night"` từ **BDD100K** (`27,971` khung hình ban đêm hợp lệ; phân chia cố định với `seed=42`: **`19,580` train / `5,594` val / `2,797` test** — tỷ lệ `70 / 20 / 10`).
- **Phạm vi 3 lớp mục tiêu:** `0: car`, `1: person`, `2: traffic light` (riêng Faster R-CNN huấn luyện với `0 = background`, `1..3 = target` rồi ánh xạ ngược về `0..2` trước khi xuất).
- **Quy ước đánh giá (`src/evaluate.py`):** Khớp 1-1 kiểu **Pascal VOC** (greedy best-IoU) kết hợp nội suy đường cong PR toàn điểm (**all-point AP@50 & AP@75**), tách bạch 3 loại ngưỡng:
  1. `confidence_threshold` (`τ ∈ {0.25, 0.50, 0.75}`): ngưỡng báo cáo điểm hoạt động Precision / Recall / F1.
  2. `nms_iou` (`0.50`): ngưỡng IoU cho intra-model NMS và class-wise Global NMS.
  3. `evaluation_iou` (`0.50`, `0.75`): ngưỡng IoU đánh giá khớp ground truth.

---

## Experimental Results

Toàn bộ thực nghiệm được chạy trên Google Colab Pro GPU (`T4 High-RAM` / `L4`), kiểm chứng khớp chính xác cùng một `dataset_fingerprint` và `eval_split = test`.

### 1. Bảng kết quả chính thức — Full BDD100K Night (`27,971` ảnh | Test `2,797` ảnh)

> `YOLOv5l`: 30 epochs, `batch_size=16` (`~7.45h`/nhánh trên T4). `Faster R-CNN ResNet-152`: 10 epochs, `batch_size=4`, AMP fp16 + `CosineAnnealingLR` (`best_val_loss`: `0.7522` Raw / `0.7577` LAB).  
> `Dataset Fingerprint`: `53cffeaebebf55f88521d348a94973c884743c69b38ff33d905b45498ef61053`

| Mô hình | Cấu hình | `mAP@50` | `mAP@75` | `car` (AP50) | `person` (AP50) | `traffic light` (AP50) | `P@0.25` | `R@0.25` | `F1@0.25` | `F1@0.50` | `F1@0.75` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E0_yolo_raw` | YOLOv5l (`raw`) | 0.6598 | 0.2258 | 0.7586 | 0.6065 | 0.6143 | 0.6919 | 0.7120 | 0.7018 | **0.6744** | 0.4131 |
| `E1_yolo_lab` | YOLOv5l (`tiled_ghe_lab`) | 0.6473 | 0.2235 | 0.7480 | 0.5885 | 0.6054 | 0.6857 | 0.7047 | 0.6951 | 0.6699 | 0.4195 |
| `E2_frcnn_raw` | FRCNN ResNet-152 (`raw`) | 0.5897 | 0.1748 | 0.7329 | 0.4584 | 0.5777 | 0.4087 | 0.7716 | 0.5344 | 0.6294 | **0.6796** |
| `E3_frcnn_lab` | FRCNN ResNet-152 (`tiled_ghe_lab`) | 0.5718 | 0.1653 | 0.7244 | 0.4240 | 0.5671 | 0.3867 | 0.7681 | 0.5144 | 0.6182 | 0.6708 |
| `E4_no_nms` | Fusion `E1 + E3` (No Global NMS) | 0.5698 | 0.1878 | 0.6792 | 0.4436 | 0.5865 | 0.2711 | **0.8171** | 0.4071 | 0.5032 | 0.5892 |
| `E5_enpreninet` | Fusion `E1 + E3` (Global NMS, `α=1.0`) | 0.5980 | 0.1710 | 0.7357 | 0.4733 | 0.5850 | 0.3826 | 0.7864 | 0.5148 | 0.6219 | 0.6723 |
| `E5_calibrated` | Fusion `E1 + E3` (Global NMS, `α=0.20`) | 0.6513 | 0.2237 | 0.7572 | 0.5890 | 0.6077 | 0.6900 | 0.7034 | 0.6966 | 0.6698 | 0.4195 |
| **`E5_raw_cal020`** | **Fusion `E0 + E2` (Global NMS, `α=0.20`)** | **0.6647** | **0.2263** | **0.7660** | **0.6119** | **0.6160** | **0.6965** | 0.7108 | **0.7036** | 0.6743 | 0.4131 |
| `E5_raw_cal045` | Fusion `E0 + E2` (Global NMS, `α=0.45`) | 0.6588 | 0.2257 | 0.7641 | 0.5999 | 0.6125 | 0.5794 | 0.7528 | 0.6548 | 0.6743 | 0.4131 |

### 2. Thực nghiệm bóc tách tiền xử lý GHE — Quy mô `3,000` ảnh (`exp3k_v2` | Test `300` ảnh)

Thực nghiệm đối chứng 4 biến thể tiền xử lý trên cùng tập `2,100 train / 600 val / 300 test` (`dataset_fingerprint: f44004d1...`) chỉ ra lý do cần nâng cấp từ cửa sổ trượt `W=15` sang `tiled_ghe_lab (W=64, clip=3.0)`:

| Mô hình (`exp3k_v2`) | Tiền xử lý | `mAP@50` | `car` | `person` | `traffic light` | Ghi chú |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `E1_sliding_he` | `standard_local_he` (`W=15`, gray) | 0.4541 | 0.6596 | 0.3787 | 0.3241 | Cửa sổ nhỏ không cắt đỉnh gây nhiễu vùng tối + mất màu đèn |
| `E1a_yolo_gray` | `tiled_ghe_gray` (`W=64`, `clip=3.0`) | 0.5230 | 0.6915 | 0.5128 | 0.3647 | Tăng `+6.89%` nhờ khử nhiễu & nội suy mượt (khớp Fig. 8) |
| `E1b_yolo_lab` | `tiled_ghe_lab` (`W=64`, `clip=3.0`) | 0.5896 | 0.7036 | **0.5783** | 0.4868 | Tăng `+13.55%` vs `W=15`; khôi phục màu đèn (`+12.21%`) & vượt raw ở `person` (`+1.57%`) |
| `E0_yolo_raw` | `raw` (RGB gốc) | 0.5934 | **0.7225** | 0.5626 | **0.4950** | Baseline mạnh trên `3k` |
| `E2_frcnn_raw` / `E3_frcnn_lab` | `raw` vs `tiled_ghe_lab` (12 ep) | 0.4573 / 0.4582 | 0.6507 / 0.6538 | 0.2699 / 0.2861 | 0.4513 / 0.4347 | `tiled_ghe_lab` vượt `raw` trên Faster R-CNN (`person +1.62%`) |
| `E5` (`α=1.0`) -> `E5+` (`α=0.10`) | Fusion `E1b + E3` | 0.4929 -> **0.5969** | 0.7179 | **0.5786** | 0.4941 | Score calibration tăng `+10.40%`, vượt cả `E0_yolo_raw` lẫn `E1b_yolo_lab` |

---

## Comparison with Original Paper

Đối chiếu kết quả tái hiện trên **BDD100K chuẩn gốc (`27,971` ảnh)** với số liệu công bố trong bài báo Ranjitha & Atham (2026) trên tập **BDD-Darko (6 lớp tự gán nhãn Roboflow)**:

| Mô hình / Giai đoạn | Bài báo gốc (BDD-Darko, 6 lớp) | Thực nghiệm của repo (BDD100K, 3 lớp) |
| :--- | :---: | :---: |
| Baseline YOLOv5 (`raw`) | `33.4%` *(Table 2)* / `62.9%` *(Fig. 19)* | **`65.98%`** *(Test)* / `66.7%` *(Val)* |
| GHE-YOLOv5 | `65.3%` *(Table 2, Fig. 18–19)* | **`64.73%`** *(Test)* / **`65.3%`** *(Val)* |
| Faster R-CNN | `58.2%` *(Fig. 18)* / `54.3%` *(Fig. 19)* | **`58.97%`** *(Raw)* / `57.18%` *(LAB)* |
| **EnPreNiNet (Fusion)** | `76.3%` *(Table 2)* / `78.7%` *(Fig. 18 AP50)* / `73.7%` *(Fig. 19)* | `59.80%` *(gốc `α=1.0`)* -> **`65.13%`** *(LAB `α=0.20`)* -> **`66.47%`** *(Raw `α=0.20`)* |

**4 kết luận thực chứng chính rút ra từ nghiên cứu tái lập:**
1. **Khớp sát ở cấp từng detector đơn lẻ:** `GHE-YOLOv5` (`64.73%` test / `65.3%` val) và `Faster R-CNN` (`58.97%`) tái hiện sát và nhỉnh hơn mốc `65.3%` và `58.2%` của bài báo, dù tập BDD100K chuẩn gốc có mật độ đối tượng dày đặc hơn gấp **3.3×** (`~12.8` vật thể/ảnh so với `~3.9` vật thể/ảnh của BDD-Darko: `105,030` vật thể / `27,000` ảnh, chủ yếu gồm các lớp lớn như `Road`, `Building`, `Truck` và không có `traffic light`).
2. **Global NMS và Score Calibration đều thiết yếu:** Tắt Global NMS (`E4_no_nms`) làm Precision tụt còn `0.2711`; bật Global NMS (`E5_enpreninet`) nâng `mAP@50` thêm `+2.82%` lên `0.5980`. Tuy nhiên, do điểm softmax của Faster R-CNN lấn át điểm `obj × cls` của YOLOv5, bản gốc (`α=1.0`) vẫn thấp hơn nhánh đơn YOLOv5. Hiệu chỉnh `frcnn_score_scale = 0.20` khắc phục hoàn toàn hiện tượng này, đưa cả `E5_calibrated` (`0.6513 > 0.6473`) lẫn `E5_raw_cal020` (`0.6647 > 0.6598`) vượt mọi nhánh thành phần trên **cả 3 lớp**.
3. **Tác động của GHE phụ thuộc quy mô dữ liệu:** Ở quy mô ít dữ liệu (`3k` ảnh), `tiled_ghe_lab` cải thiện rõ lớp `person` (`~+1.6%`) trên cả hai kiến trúc. Khi mở rộng lên đủ `19,580` ảnh train, mạng CNN sâu tự học chuẩn hóa ánh sáng tốt hơn trực tiếp từ ảnh `raw` (`+1.25%` đến `+1.79% mAP@50` so với `tiled_ghe_lab`) mà không bị khuếch đại nhiễu cảm biến ban đêm.
4. **Khác biệt định nghĩa chỉ số & ngân sách huấn luyện:** Bài báo chạy tới `1000` epochs kèm tăng cường dữ liệu (`20K -> 27K`, Fig. 17) và báo cáo các mốc `AP(25)/AP(50)/AP(75)` không đơn điệu (`AP50 > AP25` ở Fig. 18), trong khi repository này đánh giá nghiêm ngặt theo **Pascal VOC all-point AP@50 & AP@75** với `YOLOv5l 30 epochs` và `Faster R-CNN 10 epochs`.

---

## Quickstart

### 1. Kiểm thử nhanh offline trên CPU (Local Windows / Linux)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# Chạy toàn bộ pipeline ở chế độ --dummy --device cpu (không cần tải dữ liệu/weights)
python src/prepare_bdd.py --config configs/config.yaml --dummy
python src/ghe_ensemble.py --config configs/config.yaml --dummy
python src/train_infer_yolo.py --config configs/config.yaml --dummy --epochs 1 --device cpu
python src/train_infer_frcnn.py --config configs/config.yaml --dummy --epochs 1 --device cpu
python src/fusion.py --config configs/config.yaml --dummy --device cpu --frcnn-score-scale 0.20
python src/evaluate.py --config configs/config.yaml --dummy --device cpu

# Chạy bộ 24 bài kiểm thử bất biến
pytest tests/test_invariants.py -v
```

### 2. Chạy đầy đủ trên Google Colab GPU

Mở trực tiếp notebook điều phối [notebooks/Colab_Runner.ipynb](notebooks/Colab_Runner.ipynb) trên Google Colab:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/thiemdv/enpreninet-night-detection/blob/main/notebooks/Colab_Runner.ipynb)

Notebook tự động gắn Google Drive (`/content/drive/MyDrive/EnPreNiNet/`), tải bộ dữ liệu BDD100K qua Kaggle API (hoặc Drive ZIPs), chạy tiền xử lý `tiled_ghe_lab` trên SSD cục bộ, huấn luyện lần lượt `E0–E3` (có `--resume` sau từng epoch cho Faster R-CNN), rồi chạy `E4`, `E5`, `E5_calibrated`, `E5_raw_cal020` và xuất bảng `artifacts/full/ablation_table.md`.

---

## Citation

Nếu bạn tham khảo kiến trúc hoặc thiết lập đối chứng từ nghiên cứu gốc, vui lòng trích dẫn:

```bibtex
@article{ranjitha2026enpreninet,
  title={Improved multi object detection in night vision environment for autonomous vehicle using EnPreNiNet model},
  author={Ranjitha, P. and Atham, Saira Banu},
  journal={Discover Artificial Intelligence},
  volume={6},
  pages={971},
  year={2026},
  publisher={Springer},
  doi={10.1007/s44163-026-02028-y}
}
```
