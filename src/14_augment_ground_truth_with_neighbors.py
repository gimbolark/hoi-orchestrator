import os
import glob
import json
import sys
import argparse
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.common.config import DIRS, NEIGHBOR_RANGE

def main():
    parser = argparse.ArgumentParser(description="Augment ground truth with neighboring frames.")
    parser.add_argument("--range", type=int, default=NEIGHBOR_RANGE, help="Number of adjacent frames to include around samples")
    args = parser.parse_args()

    neighbor_range = args.range
    gt_dir = DIRS["model_train_gt"]
    label_files = sorted(glob.glob(os.path.join(gt_dir, "*.json")))
    
    original_data = {}
    for f in label_files:
        with open(f, 'r') as jf:
            data = json.load(jf)
        
        fname = os.path.basename(f)
        parts = os.path.splitext(fname)[0].split('_')
        if len(parts) < 3: continue
        
        vid = parts[0]
        cycle = parts[1]
        try:
            frame = int(parts[2][1:])
        except: continue
        
        original_data[(vid, cycle, frame)] = data

    print(f"Found {len(original_data)} seed ground truth files. Augmenting with range = {neighbor_range}")
    
    augmented_count = 0
    for (vid, cycle, frame), data in tqdm(original_data.items(), desc="Augmenting Neighbors"):
        for offset in range(-neighbor_range, neighbor_range + 1):
            if offset == 0: continue
            
            neighbor_frame = frame + offset
            if neighbor_frame < 0: continue
            
            neighbor_f_str = str(neighbor_frame).zfill(6)
            neighbor_fname = f"{vid}_{cycle}_f{neighbor_f_str}.json"
            neighbor_path = os.path.join(gt_dir, neighbor_fname)
            
            if (vid, cycle, neighbor_frame) in original_data:
                continue
                
            neighbor_data = data.copy()
            neighbor_data["frame_number"] = neighbor_frame
            
            with open(neighbor_path, 'w') as jf:
                json.dump(neighbor_data, jf, indent=2)
            augmented_count += 1

    print(f"Successfully created {augmented_count} augmented ground truth files.")

if __name__ == "__main__":
    main()

