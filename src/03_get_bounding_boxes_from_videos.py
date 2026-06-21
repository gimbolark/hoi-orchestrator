
import cv2
import json
import glob
import numpy as np
from tqdm import tqdm
import argparse
import os
import sys

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.common.config import DIRS, FPS, HOI_EXTRACTION_FPS, PROJECT_CONFIG, is_hand_class, should_gen_hoi_crop, HAND_BBOX_PADDING

def interpolate_sequence(sequence):
    N = len(sequence)
    if N == 0: return sequence
    sequence = np.array(sequence, dtype=np.float32)
    valid_mask = np.any(np.abs(sequence) > 1e-6, axis=(1, 2))
    if not np.any(valid_mask): return sequence, 0
    indices = np.arange(N)
    valid_indices = indices[valid_mask]
    if len(valid_indices) <= 1:
        if len(valid_indices) == 1:
            single_val = sequence[valid_indices[0]]
            for i in range(N): sequence[i] = single_val
        return sequence, 0
    
    interpolated_count = np.sum(~valid_mask & (indices > valid_indices[0]) & (indices < valid_indices[-1]))
    
    for i in range(21):
        for j in range(3):
            series = sequence[:, i, j]
            sequence[~valid_mask, i, j] = np.interp(indices[~valid_mask], valid_indices, series[valid_indices])
    return sequence, interpolated_count

def get_crop(image, bbox, padding=0.2):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    x1, y1 = max(0, int(x1 - bw * padding)), max(0, int(y1 - bh * padding))
    x2, y2 = min(w, int(x2 + bw * padding)), min(h, int(y2 + bh * padding))
    return image[y1:y2, x1:x2], (x1, y1)

def process_video(video_path, model, mp_model_path, cycles, limit=0, dry_run=False):
    video_id = os.path.basename(video_path).split('.')[0]
    
    base_options = python.BaseOptions(model_asset_path=mp_model_path)
    options_video = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2)
    detector_video = vision.HandLandmarker.create_from_options(options_video)
    
    options_image = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1)
    detector_image = vision.HandLandmarker.create_from_options(options_image)

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    if actual_fps <= 0: actual_fps = 30.0
    
    if HOI_EXTRACTION_FPS > 0 and actual_fps > HOI_EXTRACTION_FPS:
        extraction_stride = max(1, round(actual_fps / HOI_EXTRACTION_FPS))
    else:
        extraction_stride = 1
    
    print(f"Video {video_id}: Total Frames={total_frames}, FPS={actual_fps:.2f}, Extraction FPS={HOI_EXTRACTION_FPS or 'Native'}, Stride={extraction_stride}")

    relevant_cycles = cycles
    if not relevant_cycles:
        print(f"No cycles for {video_id}")
        return
    
    f_idx = 0
    all_yolo_results = []
    raw_kp_left = []
    raw_kp_right = []
    processed_metadata = []
    
    pbar = tqdm(total=total_frames, desc=f"Pass 1: {video_id}")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        if f_idx % extraction_stride == 0:
            active_cycle = next((c for c in relevant_cycles if c['start'] <= f_idx <= c['end']), None)
            if active_cycle:
                processed_metadata.append((f_idx, active_cycle))
                
                results = model(frame, verbose=False)[0]
                detections = []
                for box in results.boxes:
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    b = box.xyxy[0].tolist()
                    cls_name = model.names[cls]
                    
                    det = {
                        "class": cls_name,
                        "conf": conf,
                        "bbox_px": b,
                        "bbox_norm": [b[0]/frame.shape[1], b[1]/frame.shape[0], b[2]/frame.shape[1], b[3]/frame.shape[0]]
                    }
                    if is_hand_class(cls_name):
                        det["side"] = "left" if (b[0] + b[2]) / 2 < frame.shape[1] / 2 else "right"
                    detections.append(det)
                all_yolo_results.append(detections)
                
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                timestamp_ms = int(f_idx * (1000.0 / actual_fps))
                detection_result = detector_video.detect_for_video(mp_image, timestamp_ms)
                
                f_left, f_right = np.zeros((21, 3)), np.zeros((21, 3))
                if detection_result.hand_landmarks:
                    for i, hand_landmarks in enumerate(detection_result.hand_landmarks):
                        handedness = detection_result.handedness[i][0].category_name
                        kp = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks])
                        if handedness == 'Left': f_left = kp
                        else: f_right = kp
                raw_kp_left.append(f_left)
                raw_kp_right.append(f_right)
        
        f_idx += 1
        pbar.update(1)
        if limit > 0 and len(processed_metadata) >= limit: break
    cap.release()
    pbar.close()
    
    detector_video.close()

    interp_left, count_l = interpolate_sequence(raw_kp_left)
    interp_right, count_r = interpolate_sequence(raw_kp_right)
    print(f"Interpolated {count_l} left hands, {count_r} right hands.")

    recovered_count = 0
    final_data = []
    
    cap = cv2.VideoCapture(video_path)
    f_idx = 0
    data_idx = 0
    pbar = tqdm(total=total_frames, desc=f"Pass 3: {video_id}")
    
    while cap.isOpened() and data_idx < len(processed_metadata):
        ret, frame = cap.read()
        if not ret: break
        
        target_f_idx, cycle = processed_metadata[data_idx]
        if f_idx == target_f_idx:
            detections = all_yolo_results[data_idx]
            kp_l = interp_left[data_idx]
            kp_r = interp_right[data_idx]
            
            for det in detections:
                if is_hand_class(det["class"]):
                    side = det["side"]
                    kp = kp_l if side == "left" else kp_r
                    if np.all(np.abs(kp) < 1e-6):
                        crop, offset = get_crop(frame, det["bbox_px"], padding=0.3)
                        if crop.size > 0:
                            mp_crop = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                            res = detector_image.detect(mp_crop)
                            if res.hand_landmarks:
                                hand_landmarks = res.hand_landmarks[0]
                                ch, cw = crop.shape[:2]
                                fh, fw = frame.shape[:2]
                                new_kp = []
                                for lm in hand_landmarks:
                                    abs_x = lm.x * cw + offset[0]
                                    abs_y = lm.y * ch + offset[1]
                                    new_kp.append([abs_x / fw, abs_y / fh, lm.z])
                                
                                if side == "left": kp_l = np.array(new_kp)
                                else: kp_r = np.array(new_kp)
                                recovered_count += 1
                                det["recovered"] = True
            
            final_data.append({
                "frame_info": {
                    "video_id": video_id, 
                    "cycle": cycle['id'], 
                    "scenario": cycle.get('scenario', 'unknown'),
                    "frame_idx": f_idx
                },
                "detections": detections,
                "keypoints": {
                    "left": kp_l.tolist(),
                    "right": kp_r.tolist()
                },
                "meta": {"interpolated": False, "recovered": any(d.get("recovered", False) for d in detections)}
            })
            data_idx += 1
            
        f_idx += 1
        pbar.update(1)
        
    cap.release()
    detector_image.close()
    pbar.close()
    
    print(f"Recovered {recovered_count} hands via crop-based inference.")

    if not dry_run:
        os.makedirs(DIRS["bboxes_keypoints_json"], exist_ok=True)
        for data in final_data:
            f_num = str(data["frame_info"]["frame_idx"]).zfill(6)
            base_name = f"{video_id}_c{data['frame_info']['cycle']}_f{f_num}"
            with open(os.path.join(DIRS["bboxes_keypoints_json"], f"{base_name}.json"), 'w') as f:
                json.dump(data, f, indent=2)

def main():
    parser = argparse.ArgumentParser(description="Master Detection Script")
    parser.add_argument("--limit", type=int, default=0, help="Limit frames per video")
    parser.add_argument("--source", type=str, default="video", help="Source type (ignored in this script)")
    parser.add_argument("--model_path", type=str, default=None, help="Path to YOLO model")
    parser.add_argument("--dry-run", action="store_true", help="Don't save files")
    args = parser.parse_args()

    from ultralytics import YOLO
    model_path = args.model_path
    if not model_path or model_path == "latest":
        model_path = os.path.join(DIRS["yolo_models"], "latest.pt")
        if not os.path.exists(model_path):
            pts = glob.glob(os.path.join(DIRS["yolo_models"], "*.pt"))
            if pts: model_path = pts[0]
            else: print("No YOLO model found"); return
    
    print(f"Loading YOLO model from {model_path}...")
    model = YOLO(model_path)

    mp_model_path = os.path.join(DIRS["used_models"], "hand_landmarker", "hand_landmarker.task")
    if not os.path.exists(mp_model_path):
        print(f"Error: MediaPipe model not found at {mp_model_path}"); return

    video_files = sorted(glob.glob(os.path.join(DIRS["raw_video"], "*.mp4")))
    for video_path in video_files:
        video_id = os.path.basename(video_path).split('.')[0]
        csv_path = os.path.join(DIRS["raw_video"], f"{video_id}_cycles.csv")
        if not os.path.exists(csv_path): continue
        
        tmp_cap = cv2.VideoCapture(video_path)
        vid_fps = tmp_cap.get(cv2.CAP_PROP_FPS)
        if vid_fps <= 0: vid_fps = 30.0
        tmp_cap.release()

        scenario_map = {}
        for s in PROJECT_CONFIG.get("scenarios_list", []):
            code = s.get("code", "").lower().strip()
            name = s.get("name", "").strip()
            if code and name:
                scenario_map[code] = name

        cycles = []
        def parse_time(t_str):
            t_str = t_str.replace('.', ':')
            if ':' in t_str:
                parts = t_str.split(':')
                return float(parts[0]) * 60 + float(parts[1])
            return float(t_str)

        with open(csv_path, 'r') as f:
            lines = f.readlines()
            headers = [h.strip() for h in lines[0].split(',')]
            for i, line in enumerate(lines[1:]):
                parts = [p.strip() for p in line.split(',')]
                if len(parts) < 2: continue
                s_str = parts[headers.index('start')]
                e_str = parts[headers.index('end')]
                
                c_type = parts[headers.index('type')] if 'type' in headers else 'unknown'
                scenario_name = scenario_map.get(c_type.lower().strip(), c_type)
                
                s, e = parse_time(s_str), parse_time(e_str)
                cycles.append({
                    "start": int(s * vid_fps), 
                    "end": int(e * vid_fps), 
                    "id": i + 1,
                    "type": c_type,
                    "scenario": scenario_name
                })
        
        process_video(video_path, model, mp_model_path, cycles, args.limit, args.dry_run)

if __name__ == "__main__":
    main()
