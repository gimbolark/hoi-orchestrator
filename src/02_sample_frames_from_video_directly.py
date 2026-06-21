import cv2
import os
import random
from pathlib import Path
from tqdm import tqdm
import argparse

dataset_root = Path(os.getenv("DATASET_ROOT", "."))
video_dir = dataset_root / "1_raw_video"
output_dir = dataset_root / "3_1_1_sampled_frames_for_yolo_train"
output_dir.mkdir(parents=True, exist_ok=True)

TARGET_TOTAL = int(os.getenv("TARGET_TOTAL", 500))

def main():
    videos = list(video_dir.glob("*.mp4"))
    if not videos:
        print("No videos found")
        return

    frames_per_video = TARGET_TOTAL // len(videos)
    
    for v_path in videos:
        cap = cv2.VideoCapture(str(v_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0: continue
        
        num_samples = min(total_frames, frames_per_video)
        sample_indices = sorted(random.sample(range(total_frames), num_samples))
        
        print(f"Sampling {len(sample_indices)} frames from {v_path.name}...")
        for idx in tqdm(sample_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                out_name = f"{v_path.stem}_{idx:06d}.jpg"
                cv2.imwrite(str(output_dir / out_name), frame)
        cap.release()

if __name__ == "__main__":
    main()
