
import cv2
import json
import glob
import numpy as np
from tqdm import tqdm
import argparse
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.common.config import DIRS, HAND_CROP_SIZE, HAND_BBOX_PADDING, is_hand_class

def get_padded_crop(image, bbox, padding):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    x1, y1 = max(0, int(x1 - bw * padding)), max(0, int(y1 - bh * padding))
    x2, y2 = min(w, int(x2 + bw * padding)), min(h, int(y2 + bh * padding))
    return image[y1:y2, x1:x2]

def main():
    parser = argparse.ArgumentParser(description="Generate hand crops.")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of frames")
    parser.add_argument("--source", type=str, default="video", help="Source type")
    parser.add_argument("--model_path", type=str, default=None, help="Path to YOLO model")
    parser.add_argument("--size", type=int, default=256, help="Crop size")
    args = parser.parse_args()

    target_size = (args.size, args.size)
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

    os.makedirs(DIRS["hand_crops"], exist_ok=True)
    video_caps = {}
    
    print(f"Generating hand crops from {len(json_files)} frames...")
    for json_path in tqdm(json_files):
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        video_id = data["frame_info"]["video_id"]
        frame_idx = data["frame_info"]["frame_idx"]
        base_name = os.path.basename(json_path).replace(".json", "")
        
        hands = [d for d in data["detections"] if is_hand_class(d["class"])]
        if not hands: continue

        if video_id not in video_caps:
            v_path = os.path.join(DIRS["raw_video"], f"{video_id}.mp4")
            if not os.path.exists(v_path): continue
            video_caps[video_id] = cv2.VideoCapture(v_path)
        
        cap = video_caps[video_id]
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret: continue
            
        for hand in hands:
            side = hand.get("side", "hand")
            crop = get_padded_crop(frame, hand["bbox_px"], HAND_BBOX_PADDING)
            if crop.size > 0:
                output_path = os.path.join(DIRS["hand_crops"], f"{base_name}_{side}_hand.jpg")
                cv2.imwrite(output_path, cv2.resize(crop, target_size))

    for cap in video_caps.values(): cap.release()
    print("Done.")

if __name__ == "__main__":
    main()
