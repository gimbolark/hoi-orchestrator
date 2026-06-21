
import zipfile
import os
import sys
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.common.config import DIRS, DATASET_ROOT

def add_dir_to_zip(zipf, dir_path, arc_sub_dir, extension=None):
    if not os.path.exists(dir_path):
        print(f"Warning: Directory {dir_path} does not exist. skipping.")
        return
    files = [f for f in os.listdir(dir_path) if extension is None or f.endswith(extension)]
    for f in tqdm(files, desc=f"Adding {arc_sub_dir}"):
        zipf.write(os.path.join(dir_path, f), os.path.join(arc_sub_dir, f))

def main():
    os.makedirs(DIRS["zip_files"], exist_ok=True)
    
    print(f"Clearing old files in {DIRS['zip_files']}...")
    for fname in os.listdir(DIRS["zip_files"]):
        fpath = os.path.join(DIRS["zip_files"], fname)
        if os.path.isfile(fpath):
            os.remove(fpath)
    
    print("Creating split training zips...")
    
    dataset_dir_name = os.path.basename(DATASET_ROOT)

    with zipfile.ZipFile(os.path.join(DIRS["zip_files"], "hoi_labels.zip"), 'w', zipfile.ZIP_DEFLATED) as z:
        add_dir_to_zip(z, DIRS["model_train_gt"], "3_2_2_ground_truth_for_model_train", ".json")

    with zipfile.ZipFile(os.path.join(DIRS["zip_files"], "hoi_crops.zip"), 'w', zipfile.ZIP_DEFLATED) as z:
        add_dir_to_zip(z, DIRS["hand_crops"], "4_2_hand_crops", ".jpg")
        add_dir_to_zip(z, DIRS["pinch_crops"], "4_4_pinch_crops", ".jpg")
        for dname in os.listdir(DATASET_ROOT):
            dpath = os.path.join(DATASET_ROOT, dname)
            if os.path.isdir(dpath) and dname.startswith("4_5_") and dname.endswith("_crops"):
                add_dir_to_zip(z, dpath, dname, ".jpg")

    with zipfile.ZipFile(os.path.join(DIRS["zip_files"], "hoi_masks.zip"), 'w', zipfile.ZIP_DEFLATED) as z:
        add_dir_to_zip(z, DIRS["hand_masks"], "4_3_hand_masks", ".png")

    with zipfile.ZipFile(os.path.join(DIRS["zip_files"], "hoi_keypoints.zip"), 'w', zipfile.ZIP_DEFLATED) as z:
        add_dir_to_zip(z, DIRS["bboxes_keypoints_json"], "4_1_bboxes_keypoints", ".json")

    import shutil
    cfg_file = f"{DATASET_ROOT}/config.json"
    if os.path.exists(cfg_file):
        shutil.copy(cfg_file, os.path.join(DIRS["zip_files"], "config.json"))
    if os.path.exists("src/common/config.py"):
        shutil.copy("src/common/config.py", os.path.join(DIRS["zip_files"], "config.py"))

    print(f"Zips and configs created in {DIRS['zip_files']}")

if __name__ == "__main__":
    main()
