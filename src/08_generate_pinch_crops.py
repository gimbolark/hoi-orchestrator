
import cv2
import json
import glob
import numpy as np
from tqdm import tqdm
import argparse
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.common.config import DIRS, PINCH_CROP_SIZE

def get_pinch_crop(image, keypoints):
    h, w = image.shape[:2]
    kp = np.array(keypoints)
    p4, p8 = kp[4], kp[8]
    if np.all(np.abs(p4) < 1e-6) or np.all(np.abs(p8) < 1e-6): return None
    center_x, center_y = (p4[0] + p8[0]) / 2 * w, (p4[1] + p8[1]) / 2 * h
    cw, ch = PINCH_CROP_SIZE
    x1, y1 = int(center_x - cw / 2), int(center_y - ch / 2)
    x2, y2 = x1 + cw, y1 + ch
    x1_c, y1_c, x2_c, y2_c = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    crop = image[y1_c:y2_c, x1_c:x2_c]
    if crop.size == 0: return None
    if crop.shape[0] != ch or crop.shape[1] != cw: crop = cv2.resize(crop, PINCH_CROP_SIZE)
    return crop

def main():
    parser = argparse.ArgumentParser(description="Generate pinch crops.")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of frames")
    parser.add_argument("--source", type=str, default="video", help="Source type")
    parser.add_argument("--model_path", type=str, default=None, help="Path to YOLO model")
    args = parser.parse_args()

    json_files = sorted(glob.glob(os.path.join(DIRS["bboxes_keypoints_json"], "*.json")))
    if not json_files:
        print("No master JSON files found.")
        return

    video_to_jsons = {}
    for json_path in json_files:
        video_id = os.path.basename(json_path).split('_c')[0]
        if video_id not in video_to_jsons: video_to_jsons[video_id] = []
        video_to_jsons[video_id].append(json_path)
    
    selected_files = []
    for video_id in sorted(video_to_jsons.keys()):
        files = sorted(video_to_jsons[video_id])
        if args.limit > 0:
            files = files[:args.limit]
        selected_files.extend(files)
    
    json_files = selected_files

    os.makedirs(DIRS["pinch_crops"], exist_ok=True)
    video_caps = {}
    
    print(f"Generating pinch crops from {len(json_files)} frames...")
    for json_path in tqdm(json_files):
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        video_id = data["frame_info"]["video_id"]
        frame_idx = data["frame_info"]["frame_idx"]
        base_name = os.path.basename(json_path).replace(".json", "")
        
        has_kp = any(np.any(np.abs(np.array(data["keypoints"][s])) > 1e-6) for s in ["left", "right"])
        if not has_kp: continue

        if video_id not in video_caps:
            v_path = os.path.join(DIRS["raw_video"], f"{video_id}.mp4")
            if not os.path.exists(v_path): continue
            video_caps[video_id] = cv2.VideoCapture(v_path)
        
        cap = video_caps[video_id]
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret: continue
            
        for side in ["left", "right"]:
            kp = data["keypoints"][side]
            pinch_crop = get_pinch_crop(frame, kp)
            if pinch_crop is not None:
                output_path = os.path.join(DIRS["pinch_crops"], f"{base_name}_{side}_pinch.jpg")
                cv2.imwrite(output_path, pinch_crop)

    for cap in video_caps.values(): cap.release()
    print("Done.")

if __name__ == "__main__":
    main()
