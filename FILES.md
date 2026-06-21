# Project Files & Scripts Documentation

This document provides a detailed explanation of the files, directories, and scripts in the Hand-Object Interaction (HOI) codebase. It explains their purposes, key configuration dependencies, and how to run them.

## Codebase Directory Overview

- `src/`: Contains the core Python scripts for preprocessing data, generating crops, extracting keypoints/masks, training, and testing the HOI model.
  - `src/common/`: Contains shared configuration and helper functions.
  - `src/models/`: Holds neural network definitions (e.g., temporal transformer models).
- `src_ls/`: Contains scripts and web backends for integrating with Label Studio and orchestrating pipelines.
  - `src_ls/hoi-orchestrator/`: Web orchestrator UI and ML backend service.

## Configuration & Shared Utilities

### 1. src/common/config.py
- **Description:** Central configuration manager. Loads environment variables from `.env` and parses the project-specific configuration JSON (`dataset_v2/config.json`).
- **Key Settings Defined:** 
  - Filepaths/directory structure (`DIRS`).
  - Sampling rates, FPS, and resolutions.
  - YOLO/HOI classes, label mapping dictionary (`YOLO_LABEL_MAP`), verbs, and class weights.
  - Network and hyperparameter configurations (temporal window size, learning rates, epochs).

### 2. src/models/ls_frame_model.py
- **Description:** Defines the core Dual-Hand Temporal Transformer PyTorch model architecture.
- **Inputs processed:** Hand/object bounding boxes, MediaPipe keypoints, SAM hand masks, visual crops, and spatial coordinates.
- **Architecture:** Employs multi-head self-attention over the temporal dimension of a 15-frame window. Predicts interactions for both hands (left/right active objects and actions).

## The 14-Step Processing Pipeline (src/)

These scripts are typically executed in sequence, either manually or via the orchestrator dashboard.

### Step 01: 01_extract_frames_from_raw_video.py
- **What it does:** Reads raw video files (`.mp4`, `.avi`, `.mov`) from `dataset_v2/1_raw_video`. Extracts individual `.jpg` frames at intervals configured by `FRAME_SAMPLE_INTERVAL` plus/minus `NEIGHBOR_RANGE`, writing them to `dataset_v2/2_1_all_frames`. If `timestamps.csv` exists, it also slices labeled cycles/clips into `dataset_v2/2_2_all_clips`.
- **How to run:**
  ```bash
  python src/01_extract_frames_from_raw_video.py
  ```

### Step 02: Sampling Scripts
#### 02_sample_frames_from_all_frames_to_yolo_train.py
- **What it does:** Samples a specific subset of frames from `2_1_all_frames` to create a balanced dataset for training or fine-tuning YOLO.
- **How to run:**
  ```bash
  python src/02_sample_frames_from_all_frames_to_yolo_train.py
  ```

#### 02_sample_frames_from_video_directly.py
- **What it does:** An alternative sampler that directly queries video streams to extract training images, avoiding writing all intermediate frames.
- **How to run:**
  ```bash
  python src/02_sample_frames_from_video_directly.py
  ```

### Step 03: 03_get_bounding_boxes_from_videos.py
- **What it does:** Performs detection using zero-shot DINO or trained YOLO. In addition, it extracts hand keypoints using MediaPipe. Outputs a JSON metadata payload containing boxes and coordinates for each frame inside `dataset_v2/4_1_bboxes_keypoints`.
- **How to run:**
  ```bash
  python src/03_get_bounding_boxes_from_videos.py --model_type yolo --weights dataset_v2/t1_yolo_models/best.pt
  ```

### Step 04: 04_paint_frames_using_trained_yolo.py
- **What it does:** A diagnostics tool. Reads detections and keypoints and draws/paints bounding boxes and skeletons onto frames. Saves the resulting visualisations to `visualisation/` for validation.
- **How to run:**
  ```bash
  python src/04_paint_frames_using_trained_yolo.py --input_dir dataset_v2/2_1_all_frames --output_dir visualisation
  ```

### Step 05: 05_generate_hand_crops.py
- **What it does:** Uses hand bounding boxes from Step 3 to crop hands from the full resolution frame. Pads and resizes them to standard dimensions ($256 \times 256$) and saves them to `dataset_v2/4_2_hand_crops`.
- **How to run:**
  ```bash
  python src/05_generate_hand_crops.py
  ```

### Step 06: Legacy/No-op
- **Description:** Redundant step (MediaPipe keypoint extraction is now embedded directly into Step 3).

### Step 07: 07_generate_hand_masks.py
- **What it does:** Leverages Segment Anything Model 2 (SAM 2) to segment hand pixels within the hand bounding boxes. Saves binary mask files to `dataset_v2/4_3_hand_masks`.
- **How to run:**
  ```bash
  python src/07_generate_hand_masks.py
  ```

### Step 08: 08_generate_pinch_crops.py
- **What it does:** Generates high-resolution zoomed crops ($64 \times 64$) centered on the interaction region (pinch point between fingers). Saves outputs to `dataset_v2/4_4_pinch_crops`.
- **How to run:**
  ```bash
  python src/08_generate_pinch_crops.py
  ```

### Step 09: Crop Selection Scripts
#### 09_generate_gpu_crops.py
- **What it does:** Extracts context crops of the GPU object when it is active, resizing them and saving them to `dataset_v2/4_5_gpu_crops`.
- **How to run:**
  ```bash
  python src/09_generate_gpu_crops.py
  ```

#### 09_generate_selected_crops.py
- **What it does:** Generalised crop script targeting active tools and objects dynamically.
- **How to run:**
  ```bash
  python src/09_generate_selected_crops.py
  ```

### Step 10: 10_generate_zip_files.py
- **What it does:** Packages crops, keypoints, masks, and JSON configuration files into standard `.zip` archives inside `dataset_v2/z1_zip_folders` for portable storage or remote training.
- **How to run:**
  ```bash
  python src/10_generate_zip_files.py
  ```

### Step 11: 11_train_hoi_model.py
- **What it does:** Core training script for the Dual-Hand Temporal Transformer. Fits parameters on sequences using multi-task weighted cross-entropy losses for actions and targets. Saves best checkpoint paths to `dataset_v2/t2_hoi_models`.
- **How to run:**
  ```bash
  python src/11_train_hoi_model.py --epochs 15 --batch_size 32 --lr 0.0001
  ```

### Step 12: 12_extract_ls_labels.py
- **What it does:** Imports annotations exported from Label Studio. Parses exported JSON labels and outputs frame-level sequence CSV data representing manual ground truths.
- **How to run:**
  ```bash
  python src/12_extract_ls_labels.py --input_json label_studio_export.json
  ```

### Step 13: 13_test_hoi_model.py
- **What it does:** Runs inference on unseen test video splits. Computes classification accuracy, precision, recall, and confusion matrices for both hands' actions and object labels.
- **How to run:**
  ```bash
  python src/13_test_hoi_model.py --checkpoint dataset_v2/t2_hoi_models/best.pth
  ```

### Step 14: 14_augment_ground_truth_with_neighbors.py
- **What it does:** Performs label propagation/augmentation on sparse ground truth files using temporal neighbor relationships.
- **How to run:**
  ```bash
  python src/14_augment_ground_truth_with_neighbors.py --range 2
  ```

## Label Studio & Backend Orchestrator (src_ls/)

### 1. src_ls/start_label_studio.sh
- **What it does:** Shell script that launches the Label Studio instance locally on port `8888`.

### 2. src_ls/start_ml_backends.sh
- **What it does:** Starts the ML backend server ports (`dino_backend.py` and `wsgi.py`) under port `59091` to interface with Label Studio.

### 3. src_ls/copy_ls_annotations.py
- **What it does:** Helper utility to fetch/sync and archive Annotations database tables from Label Studio storage.

### 4. Orchestrator Service (src_ls/hoi-orchestrator/)
- **wsgi.py** - WSGI Entrypoint setting up Flask/Gunicorn services.
- **ml_backend.py** - Interfaces directly with the Label Studio Machine Learning SDK. Uses detections and HOI model inference to provide pre-annotations when labeling.
- **pipeline_runner.py** - Runs subprocesses for each script (01 through 14) and captures logs.
- **project_manager.py** - Manages dataset configuration and active pipeline context.