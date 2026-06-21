
import cv2
import json
import glob
import numpy as np
from tqdm import tqdm
import argparse
import os
import sys
import torch
import shutil

try:
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    SAM2_AVAILABLE = True
except ImportError:
    SAM2_AVAILABLE = False

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.common.config import DIRS, HAND_MASK_SIZE, HAND_BBOX_PADDING, is_hand_class

def get_padded_crop(image, bbox, padding):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    x1, y1 = max(0, int(x1 - bw * padding)), max(0, int(y1 - bh * padding))
    x2, y2 = min(w, int(x2 + bw * padding)), min(h, int(y2 + bh * padding))
    return image[y1:y2, x1:x2]

def main():
    parser = argparse.ArgumentParser(description="Generate hand masks using SAM 2.")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of frames")
    parser.add_argument("--source", type=str, default="video", help="Source type")
    parser.add_argument("--model_path", type=str, default=None, help="Path to YOLO model")
    args = parser.parse_args()

    if not SAM2_AVAILABLE:
        print("Error: sam2 library not found.")
        return

    checkpoint = os.path.join(DIRS["used_models"], "sam2_hiera_small", "sam2_hiera_small.pt")
    if not os.path.exists(checkpoint):
        print(f"Error: SAM 2 checkpoint not found at {checkpoint}")
        return

    print("Initializing SAM 2 Image Predictor...", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_sam2("sam2_hiera_s", checkpoint, device=device)
    predictor = SAM2ImagePredictor(model)
    print("SAM 2 initialization successful.", flush=True)

    json_dir = DIRS["bboxes_keypoints_json"]
    print(f"Scanning {json_dir}...", flush=True)
    
    video_groups = {}
    count = 0
    with os.scandir(json_dir) as it:
        for entry in it:
            if not entry.is_file() or not entry.name.endswith(".json"):
                continue
            
            video_id = entry.name.split('_c')[0]
            if video_id not in video_groups:
                video_groups[video_id] = []
            video_groups[video_id].append(entry.path)
            count += 1
            if count % 50000 == 0:
                print(f"  Scanned {count} files...", flush=True)

    print(f"Found {len(video_groups)} videos from {count} JSON files.", flush=True)
    os.makedirs(DIRS["hand_masks"], exist_ok=True)

    for video_id in sorted(video_groups.keys()):
        jsons = video_groups[video_id]
        print(f"Processing video {video_id} ({len(jsons)} frames)...", flush=True)
        v_path = os.path.join(DIRS["raw_video"], f"{video_id}.mp4")
        if not os.path.exists(v_path):
            print(f"  Video path missing: {v_path}", flush=True)
            continue
            
        def get_frame_idx(path):
            try:
                return int(os.path.basename(path).split('_f')[-1].split('.')[0])
            except:
                return 0
        jsons.sort(key=get_frame_idx)
        
        cap = cv2.VideoCapture(v_path)
        last_frame_idx = -1
        
        for json_path in tqdm(jsons, desc=f"Video {video_id}"):
            with open(json_path, 'r') as f: data = json.load(f)
            frame_idx = data["frame_info"]["frame_idx"]
            
            if frame_idx != last_frame_idx + 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            
            ret, frame = cap.read()
            if not ret:
                print(f"  Failed to read frame {frame_idx}", flush=True)
                continue
            last_frame_idx = frame_idx
            
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                predictor.set_image(frame)
                
                hands = [d for d in data["detections"] if is_hand_class(d["class"])]
                for hand in hands:
                    bbox = hand["bbox_px"]
                    side = hand.get("side", "hand")
                    
                    box_np = np.array(bbox, dtype=np.float32)
                    
                    masks, scores, logits = predictor.predict(
                        box=box_np,
                        multimask_output=False
                    )
                    
                    mask = masks[0]
                    mask_full = (mask * 255).astype(np.uint8)
                    mask_crop = get_padded_crop(mask_full, bbox, HAND_BBOX_PADDING)
                    
                    if mask_crop.size > 0:
                        base_name = os.path.basename(json_path).replace(".json", "")
                        out_path = os.path.join(DIRS["hand_masks"], f"{base_name}_{side}_mask.png")
                        cv2.imwrite(out_path, cv2.resize(mask_crop, HAND_MASK_SIZE))
        
        cap.release()
        torch.cuda.empty_cache()

    print("Done.")

if __name__ == "__main__":
    main()
