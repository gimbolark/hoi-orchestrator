
import cv2
import json
import glob
import numpy as np
from tqdm import tqdm
import argparse
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.common.config import DIRS

def get_crop(image, bbox):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))
    return image[y1:y2, x1:x2]

def main():
    parser = argparse.ArgumentParser(description="Generate selected object crops.")
    parser.add_argument("--class_name", type=str, default="GPU", help="Object class to crop")
    parser.add_argument("--width", type=int, default=128, help="Crop target width")
    parser.add_argument("--height", type=int, default=64, help="Crop target height")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of frames")
    parser.add_argument("--source", type=str, default="video", help="Source type")
    parser.add_argument("--model_path", type=str, default=None, help="Path to YOLO model")
    args = parser.parse_args()

    class_names = [c.strip() for c in args.class_name.split(",") if c.strip()]
    crop_size = (args.width, args.height)

    bboxes_dir = DIRS["bboxes_keypoints_json"]

    json_files = sorted(glob.glob(os.path.join(bboxes_dir, "*.json")))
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
    raw_video_dir = os.path.join(dataset_root, "1_raw_video")

    for class_name in class_names:
        output_dir = os.path.join(dataset_root, f"4_5_{class_name.lower()}_crops")
        os.makedirs(output_dir, exist_ok=True)
        video_caps = {}
        
        print(f"Generating crops for '{class_name}' from {len(json_files)} frames into {output_dir}...")
        for json_path in tqdm(json_files):
            with open(json_path, 'r') as f:
                data = json.load(f)
            
            video_id = data["frame_info"]["video_id"]
            frame_idx = data["frame_info"]["frame_idx"]
            base_name = os.path.basename(json_path).replace(".json", "")
            
            objects = [d for d in data["detections"] if d["class"].lower() == class_name.lower()]
            if not objects: continue

            if video_id not in video_caps:
                v_path = os.path.join(raw_video_dir, f"{video_id}.mp4")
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
                    output_path = os.path.join(output_dir, f"{base_name}_{class_name.lower()}{suffix}.jpg")
                    cv2.imwrite(output_path, cv2.resize(crop, crop_size))

        for cap in video_caps.values(): cap.release()
    print("Done.")

if __name__ == "__main__":
    main()
