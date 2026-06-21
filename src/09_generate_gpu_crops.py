
import cv2
import json
import glob
import numpy as np
from tqdm import tqdm
import argparse
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.common.config import DIRS, GPU_CROP_SIZE, should_gen_hoi_crop

def get_crop(image, bbox):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))
    return image[y1:y2, x1:x2]

def main():
    parser = argparse.ArgumentParser(description="Generate GPU crops.")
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

    os.makedirs(DIRS["gpu_crops"], exist_ok=True)
    video_caps = {}
    
    print(f"Generating GPU crops from {len(json_files)} frames...")
    for json_path in tqdm(json_files):
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        video_id = data["frame_info"]["video_id"]
        frame_idx = data["frame_info"]["frame_idx"]
        base_name = os.path.basename(json_path).replace(".json", "")
        
        objects = [d for d in data["detections"] if should_gen_hoi_crop(d["class"])]
        if not objects: continue

        if video_id not in video_caps:
            v_path = os.path.join(DIRS["raw_video"], f"{video_id}.mp4")
            if not os.path.exists(v_path): continue
            video_caps[video_id] = cv2.VideoCapture(v_path)
        
        cap = video_caps[video_id]
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret: continue
            
        for i, obj in enumerate(objects):
            suffix = f"_{i}" if len(objects) > 1 else ""
            crop = get_crop(frame, obj["bbox_px"])
            if crop.size > 0:
                output_path = os.path.join(DIRS["gpu_crops"], f"{base_name}_gpu{suffix}.jpg")
                cv2.imwrite(output_path, cv2.resize(crop, GPU_CROP_SIZE))

    for cap in video_caps.values(): cap.release()
    print("Done.")

if __name__ == "__main__":
    main()
