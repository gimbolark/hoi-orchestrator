# Hand-Object Interaction (HOI) 

This repository contains the training, evaluation, preprocessing pipeline, and annotation ML backend for Hand-Object Interaction (HOI) models. The model identifies hand actions (verbs) and targeted active tools/objects in video sequences.

## 1. Project Overview

- **Core Goal:** Predict bimanual interaction state (which object is each hand interacting with, and using which verb/action) across video frames using a temporal window (default: 15 frames).
- **Model Architecture:** A  Transformer Encoder utilizing mixed geometric signals (keypoints, bounding boxes, spatial vectors) and visual features (hand crops, pinch crops, hand masks, and object context crops).
- **Target Datasets:**
  - **Dataset V1 (Current Focus):** 6 YOLO classes (`hand`, `GPU`, `fan`, `screw`, `screwdriver`, `fan_cable`).
  - **Dataset V2 (Evolution):** 8 object classes (`none`, `GPU`, `Fan`, `Screw`, `Small Screwdriver`, `Big Screwdriver`, `Fan Connector`, `VGA Connector`) and 4 verbs (`stabilize`, `hold`, `use`, `idle`).

## 2. Installation & Setup

### Conda Environment Setup
Create and activate the Conda environment:
```bash
conda create -n hoi-3.12 python=3.12 -y
conda activate hoi-3.12
```

### Dependency Installation
Install the core dependencies:
```bash
pip install torch torchvision torchaudio
pip install opencv-python pandas numpy tqdm mediapipe
pip install label-studio label-studio-ml
pip install git+https://github.com/facebookresearch/segment-anything-2.git
```

If you are developing custom ML backends or need to install the SDK from source:
```bash
git clone https://github.com/HumanSignal/label-studio-ml-backend.git
cd label-studio-ml-backend
pip install -U -e .
```

### Starting Label Studio & Backends
Run the Label Studio instance:
```bash
bash src_ls/start_label_studio.sh
```

Run the ML backend (DINO, YOLO, and HOI Orchestrator under port 59091):
```bash
bash src_ls/start_ml_backends.sh
```

## 3. Directory Structure

- `src/`: Core Python pipeline, training, and preprocessing scripts.
- `src_ls/`: Label Studio ML backend integration, wsgi web interface/orchestrator, and utilities.
- `test/`: Verification and diagnostic visualization scripts.
- `visualisation/`: Output folder for diagnostic images and verification runs.
- `dataset_v2/`: Workspace containing projects, frames, bboxes, masks, crops, configurations, and experiments.

## 4. Pipeline Execution Lifecycle

The pipeline contains 14 sequential processing steps mapped in the Web UI:

| Step | Script File | UI Section & Position | Description / Outputs |
| :--- | :--- | :--- | :--- |
| **01** | `01_extract_frames_from_raw_video.py` | Sec 2, Part 1 | Extracts `.jpg` frames from raw `.mp4` videos. |
| **02** | `02_sample_frames_from_video_directly.py` | Sec 2, Part 2 | Samples balanced frames directly from videos for YOLO training. |
| **03** | `03_get_bounding_boxes_from_videos.py` | Sec 4, Part 1 | Zero-shot DINO or YOLO detections. Outputs boxes & hand keypoints to `4_1_bboxes_keypoints`. |
| **04** | `04_paint_frames_using_trained_yolo.py` | Sec 4, Part 2 | Diagnostic utility painting boxes on frames in `visualisation/`. |
| **05** | `05_generate_hand_crops.py` | Sec 4, Part 1 | Generates padded hand visual crops ($256 \times 256$) to `4_2_hand_crops`. |
| **06** | *Legacy/No-op* | — | *Redundant. Keypoints are now extracted in Step 3.* |
| **07** | `07_generate_hand_masks.py` | Sec 4, Part 1 | Generates binary hand masks via Segment Anything (SAM) to `4_3_hand_masks`. |
| **08** | `08_generate_pinch_crops.py` | Sec 4, Part 1 | Zoomed-in crops centered around the interaction region to `4_4_pinch_crops`. |
| **09** | `09_generate_selected_crops.py` | Sec 4, Part 1 | Crops selected active tools dynamically to `4_5_{class}_crops`. |
| **10** | `10_generate_zip_files.py` | Sec 4, Part 4 | Packages crops, keypoints, masks, and configurations into `.zip` archives. |
| **11** | `11_train_hoi_model.py` | Sec 6, Part 2 | Trains the Dual-Hand Temporal Transformer HOI prediction model. |
| **12** | `12_extract_ls_labels.py` | Sec 5, Parts 1-2 | Parses Label Studio exported JSONs to sequence CSV files. |
| **13** | `13_test_hoi_model.py` | Sec 6, Part 3 | Evaluates accuracy, precision, and recall metrics on test splits. |
| **14** | `14_augment_ground_truth_with_neighbors.py` | Sec 6, Part 0 | Augments ground-truth targets via temporal neighbors propagation (range configurable). |

## 5. Model Architecture

For detailed specification, see `MODEL_ARCH.MD`.

- **Inputs per Hand:** Bounding Boxes (4-dim), MediaPipe Keypoints (63-dim), SAM Hand Masks ($256 \times 256$), Hand Crop ($256 \times 256$), Pinch Crop ($64 \times 64$), and Hand-to-Object Spatial Slots (N × 7-dim).
- **Shared Context:** Global Object Crop (e.g. GPU).
- **Core Processor:** 2-layer Temporal Transformer Encoder with 8 attention heads processing a 15-frame window.
- **Classification Output:** 4 separate MLP heads mapping to Left Verb, Left Object, Right Verb, and Right Object prediction classes.
- **Loss Strategy:** Multi-task Weighted Cross Entropy Loss optimized using Adam with a `StepLR` scheduler.
