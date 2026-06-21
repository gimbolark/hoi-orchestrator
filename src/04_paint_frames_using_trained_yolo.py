
import cv2
import json
import glob
import numpy as np
from tqdm import tqdm
import argparse
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.common.config import DIRS, RIGHT_HAND_COLOR, LEFT_HAND_COLOR

def draw_skeleton(image, landmarks, color):
    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)
    ]
    h, w = image.shape[:2]
    for lm in landmarks:
        cx, cy = int(lm[0] * w), int(lm[1] * h)
        cv2.circle(image, (cx, cy), 3, color, -1)
    for start_idx, end_idx in connections:
        start_lm, end_lm = landmarks[start_idx], landmarks[end_idx]
        start_pos = (int(start_lm[0] * w), int(start_lm[1] * h))
        end_pos = (int(end_lm[0] * w), int(end_lm[1] * h))
        cv2.line(image, start_pos, end_pos, color, 2)

def main():
    parser = argparse.ArgumentParser(description="Paint detections onto frames.")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of frames")
    parser.add_argument("--stride", type=int, default=1, help="Stride for sampling frames")
    parser.add_argument("--source", type=str, default="video", help="Source type")
    parser.add_argument("--model_path", type=str, default=None, help="Path to YOLO model")
    args = parser.parse_args()

    json_files = sorted(glob.glob(os.path.join(DIRS["bboxes_keypoints_json"], "*.json")))
    if not json_files:
        print("No master JSON files found in 4_1_bboxes_keypoints.")
        return

    video_to_jsons = {}
    for json_path in json_files:
        filename = os.path.basename(json_path)
        video_id = filename.split('_c')[0]
        if video_id not in video_to_jsons: video_to_jsons[video_id] = []
        video_to_jsons[video_id].append(json_path)

    selected_files = []
    for video_id, files in video_to_jsons.items():
        files.sort()
        sampled = files[::args.stride]
        if args.limit > 0:
            sampled = sampled[:args.limit]
        selected_files.extend(sampled)

    os.makedirs(DIRS["model_train_sampled"], exist_ok=True)
    
    video_caps = {}
    
    print(f"Painting {len(selected_files)} frames from {len(video_to_jsons)} videos...")
    for json_path in tqdm(selected_files):
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        video_id = data["frame_info"]["video_id"]
        frame_idx = data["frame_info"]["frame_idx"]
        base_name = os.path.basename(json_path).replace(".json", "")
        
        if video_id not in video_caps:
            v_path = os.path.join(DIRS["raw_video"], f"{video_id}.mp4")
            if not os.path.exists(v_path):
                print(f"Video {v_path} not found.")
                continue
            video_caps[video_id] = cv2.VideoCapture(v_path)
        
        cap = video_caps[video_id]
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            print(f"Failed to read frame {frame_idx} from {video_id}")
            continue
            
        baked_image = frame.copy()
        
        if "left" in data["keypoints"]:
            draw_skeleton(baked_image, data["keypoints"]["left"], LEFT_HAND_COLOR)
        if "right" in data["keypoints"]:
            draw_skeleton(baked_image, data["keypoints"]["right"], RIGHT_HAND_COLOR)
            
        for det in data["detections"]:
            x1, y1, x2, y2 = det["bbox_px"]
            cls_name = det["class"]
            conf = det["conf"]
            color = (0, 255, 0)
            cv2.rectangle(baked_image, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.putText(baked_image, f"{cls_name} {conf:.2f}", (int(x1), int(y1)-5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        output_path = os.path.join(DIRS["model_train_sampled"], f"{base_name}.jpg")
        cv2.imwrite(output_path, baked_image)

    for cap in video_caps.values():
        cap.release()
    print("Done.")

if __name__ == "__main__":
    main()
