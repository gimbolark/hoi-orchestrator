import os
import sys
import json
import argparse
import requests
from pathlib import Path
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.common.config import YOLO_LABEL_MAP, VERB_LABEL_MAP

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_id", required=True)
    parser.add_argument("--type", choices=["hands", "scenario"], required=True)
    args = parser.parse_args()

    api_key = os.getenv("LABEL_STUDIO_API_KEY")
    url = os.getenv("LABEL_STUDIO_URL", "http://localhost:8888").rstrip('/')
    headers = {"Authorization": f"Token {api_key}"}

    dataset_root = Path(os.getenv("DATASET_ROOT", "dataset_v2"))
    output_dir = dataset_root / "3_2_2_ground_truth_for_model_train"
    bbox_dir = dataset_root / "4_1_bboxes_keypoints"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Cleaning up legacy ground truth files...")
    legacy_files = list(output_dir.glob("v2_*.json"))
    if legacy_files:
        for f in legacy_files:
            f.unlink()
        print(f"Removed {len(legacy_files)} legacy files.")
    else:
        print("No legacy files found.")

    print(f"Fetching labels from LS Project {args.project_id}...")
    export_url = f"{url}/api/projects/{args.project_id}/export?export_type=JSON&download_all_tasks=true"
    res = requests.get(export_url, headers=headers)
    if res.status_code != 200:
        print(f"Error fetching tasks: {res.text}")
        return
    
    tasks = res.json()
    print(f"Found {len(tasks)} tasks.")

    exported_count = 0
    for t in tqdm(tasks):
        annotations = [ann for ann in t.get('annotations', []) if not ann.get('was_cancelled')]
        if not annotations:
            continue
        
        ann = annotations[-1]
        results = ann.get('result', [])
        
        image_url = t['data'].get('image', '')
        if not image_url:
            image_url = next(iter(t['data'].values()), '')
            
        if not image_url:
            continue
            
        fname = os.path.basename(image_url.split('?d=')[-1])
        base_name = os.path.splitext(fname)[0]
        output_path = output_dir / f"{base_name}.json"

        if output_path.exists():
            with open(output_path, 'r') as f:
                try:
                    data = json.load(f)
                except json.JSONDecodeError:
                    data = {}
        else:
            data = {}

        if not data:
            bbox_path = bbox_dir / f"{base_name}.json"
            if bbox_path.exists():
                with open(bbox_path, 'r') as f:
                    try:
                        b_data = json.load(f)
                        data = {
                            "video_id": b_data.get("video_id"),
                            "cycle_id": b_data.get("cycle_id"),
                            "frame_number": b_data.get("frame_number"),
                            "left_hand": {
                                "verb": "idle", 
                                "object": "none", 
                                "bbox": b_data.get("left_hand", {}).get("bbox", [])
                            },
                            "right_hand": {
                                "verb": "idle", 
                                "object": "none", 
                                "bbox": b_data.get("right_hand", {}).get("bbox", [])
                            }
                        }
                    except:
                        pass
            
            if not data:
                parts = base_name.split('_')
                video_id = parts[0]
                cycle_id = parts[1] if len(parts) > 1 else "c0"
                frame_num = 0
                if len(parts) > 2:
                    f_part = parts[2]
                    if f_part.startswith('f'):
                        try:
                            frame_num = int(f_part[1:])
                        except:
                            pass
                
                data = {
                    "video_id": video_id,
                    "cycle_id": cycle_id,
                    "frame_number": frame_num,
                    "left_hand": {"verb": "idle", "object": "none", "bbox": []},
                    "right_hand": {"verb": "idle", "object": "none", "bbox": []}
                }

        if args.type == "hands":
            for r in results:
                fromName = r.get('from_name', '')
                val_data = r.get('value', {})
                choices = val_data.get('choices', [])
                if not choices:
                    continue
                val = choices[0]
                
                if fromName == "lh_verb":
                    data["left_hand"]["verb"] = VERB_LABEL_MAP.get(val, val)
                elif fromName == "rh_verb":
                    data["right_hand"]["verb"] = VERB_LABEL_MAP.get(val, val)
                elif fromName == "lh_obj":
                    data["left_hand"]["object"] = YOLO_LABEL_MAP.get(val, val)
                elif fromName == "rh_obj":
                    data["right_hand"]["object"] = YOLO_LABEL_MAP.get(val, val)
        else:
            for r in results:
                fromName = r.get('from_name', '')
                val_data = r.get('value', {})
                choices = val_data.get('choices', [])
                if not choices:
                    continue
                val = choices[0]
                
                if fromName == "scenario":
                    data["scenario"] = val
                elif fromName == "procedure":
                    data["procedure"] = val

        if "yolo_detections" in data:
            del data["yolo_detections"]

        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)
        exported_count += 1

    print(f"Successfully processed {exported_count} labels for type '{args.type}'.")

if __name__ == "__main__":
    main()
