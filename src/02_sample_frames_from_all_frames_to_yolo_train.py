
import glob
import random
import shutil
from tqdm import tqdm

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.common.config import DIRS, YOLO_TRAIN_FRAMES

def main():
    frame_dir = DIRS["all_frames"]
    output_dir = DIRS["yolo_train_sampled"]
    
    os.makedirs(output_dir, exist_ok=True)
    
    all_frames = sorted(glob.glob(os.path.join(frame_dir, "*.jpg")))
    
    if not all_frames:
        print(f"No frames found in {frame_dir}")
        return
    
    if len(all_frames) <= YOLO_TRAIN_FRAMES:
        print(f"Only {len(all_frames)} frames found. Copying all.")
        subset = all_frames
    else:
        subset = random.sample(all_frames, YOLO_TRAIN_FRAMES)
        
    print(f"Copying {len(subset)} frames to {output_dir}...")
    
    for f in tqdm(subset):
        basename = os.path.basename(f)
        target_path = os.path.join(output_dir, basename)
        if not os.path.exists(target_path):
            shutil.copy2(f, target_path)
            
    print("Done.")

if __name__ == "__main__":
    main()
