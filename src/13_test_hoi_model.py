
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import glob
import json
import os
import argparse
from tqdm import tqdm

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.common.config import (
    DIRS, HOI_VERBS, YOLO_CLASSES, TEST_VIDEOS,
    HOI_FEATURES, HOI_BBOX_DIM, HOI_IMG_SIZE,
    HOI_BATCH_SIZE
)

import importlib.util

spec = importlib.util.spec_from_file_location("train_hoi", os.path.join(os.path.dirname(__file__), "11_train_hoi_model.py"))
train_hoi = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_hoi)

HOIExperimentDataset = train_hoi.HOIExperimentDataset
HOIExperimentModel = train_hoi.HOIExperimentModel
calculate_metrics = train_hoi.calculate_metrics
OBJ_CLASSES = train_hoi.OBJ_CLASSES

def safe_get(lst, idx, default="unknown"):
    if 0 <= idx < len(lst):
        return lst[idx]
    return default

def test_model(model_path, config_list=HOI_FEATURES, bbox_dim=HOI_BBOX_DIM, img_size=HOI_IMG_SIZE, export_viewer=False):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n>>> Starting HOI Model Testing: {os.path.basename(model_path)}")
    
    config_path = model_path.replace(".pt", ".config")
    if os.path.exists(config_path):
        print(f"Loading custom architecture from {os.path.basename(config_path)}...")
        try:
            with open(config_path, 'r') as f:
                arch_config = json.load(f)
            config_list = arch_config.get("config_list", config_list)
            bbox_dim = arch_config.get("bbox_dim", bbox_dim)
            img_size = arch_config.get("img_size", img_size)
        except Exception as e:
            print(f"Warning: Failed to load .config file: {e}. Using provided/default parameters.")
    
    print(f"Arch: {config_list}, BBox: {bbox_dim}, Img: {img_size}")
    
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        return

    label_files = sorted(glob.glob(os.path.join(DIRS["model_train_gt"], "*.json")))
    test_files = []
    for f in label_files:
        try:
            vid_id = int(os.path.basename(f).split('_')[0])
            if vid_id in TEST_VIDEOS:
                test_files.append(f)
        except:
            pass
    
    if not test_files:
        print("No test files found for TEST_VIDEOS:", TEST_VIDEOS)
        print("Warning: No explicit test files found. Using ALL available ground truth for testing.")
        test_files = label_files

    if not test_files:
        print("Error: No ground truth files found in", DIRS["model_train_gt"])
        return

    print(f"Found {len(test_files)} ground truth frames for testing.")

    test_ds = HOIExperimentDataset(test_files, img_size=img_size)
    batch_size = HOI_BATCH_SIZE if HOI_BATCH_SIZE > 0 else 32
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=4)
    
    model = HOIExperimentModel(config_list, bbox_dim=bbox_dim, img_size=img_size).to(device)
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        print("Model weights loaded successfully.")
    except Exception as e:
        print(f"Error loading model weights: {e}")
        return

    model.eval()
    
    all_pred_v, all_pred_o, all_true_v, all_true_o = [], [], [], []
    viewer_data = []
    
    with torch.no_grad():
        file_idx = 0
        for seq, targets in tqdm(test_loader, desc="Testing"):
            for k in seq: seq[k] = seq[k].to(device)
            p_lv, p_lo, p_rv, p_ro = model(seq)
            
            all_pred_v.append(p_lv.cpu().numpy())
            all_pred_v.append(p_rv.cpu().numpy())
            all_pred_o.append(p_lo.cpu().numpy())
            all_pred_o.append(p_ro.cpu().numpy())
            all_true_v.append(targets["l_verb"].numpy())
            all_true_v.append(targets["r_verb"].numpy())
            all_true_o.append(targets["l_obj"].numpy())
            all_true_o.append(targets["r_obj"].numpy())

            if export_viewer:
                idx_lv = torch.argmax(p_lv, dim=1).cpu().numpy()
                idx_lo = torch.argmax(p_lo, dim=1).cpu().numpy()
                idx_rv = torch.argmax(p_rv, dim=1).cpu().numpy()
                idx_ro = torch.argmax(p_ro, dim=1).cpu().numpy()
                
                gt_lv = targets["l_verb"].numpy()
                gt_lo = targets["l_obj"].numpy()
                gt_rv = targets["r_verb"].numpy()
                gt_ro = targets["r_obj"].numpy()

                l_kp = seq["l_kp"][:, -1, :].cpu().numpy()
                r_kp = seq["r_kp"][:, -1, :].cpu().numpy()
                l_bbox = seq["l_bbox"][:, -1, :].cpu().numpy()
                r_bbox = seq["r_bbox"][:, -1, :].cpu().numpy()

                for b in range(p_lv.shape[0]):
                    if file_idx >= len(test_files):
                        print(f"Warning: file_idx {file_idx} exceeds test_files length {len(test_files)}. Skipping further viewer export.")
                        break

                    f_path = test_files[file_idx]
                    f_name = os.path.basename(f_path).replace(".json", ".jpg")
                    
                    img_path = os.path.join(DIRS["model_train_sampled"], f_name)
                    if not os.path.exists(img_path):
                        file_idx += 1
                        continue

                    entry = {
                        "filename": f_name,
                        "gt": {
                            "l_verb": safe_get(HOI_VERBS, gt_lv[b]),
                            "l_obj": safe_get(OBJ_CLASSES, gt_lo[b]),
                            "r_verb": safe_get(HOI_VERBS, gt_rv[b]),
                            "r_obj": safe_get(OBJ_CLASSES, gt_ro[b])
                        },
                        "pred": {
                            "l_verb": safe_get(HOI_VERBS, idx_lv[b]),
                            "l_obj": safe_get(OBJ_CLASSES, idx_lo[b]),
                            "r_verb": safe_get(HOI_VERBS, idx_rv[b]),
                            "r_obj": safe_get(OBJ_CLASSES, idx_ro[b])
                        },
                        "keypoints": {

                            "l": l_kp[b].reshape(21, 3).tolist(),
                            "r": r_kp[b].reshape(21, 3).tolist()
                        },
                        "bboxes": {
                            "l": l_bbox[b].tolist(),
                            "r": r_bbox[b].tolist()
                        }
                    }
                    viewer_data.append(entry)
                    file_idx += 1
    
    all_pred_v = np.vstack(all_pred_v)
    all_pred_o = np.vstack(all_pred_o)
    all_true_v = np.concatenate(all_true_v)
    all_true_o = np.concatenate(all_true_o)
    
    v_f1, v_map = calculate_metrics(all_true_v, all_pred_v, len(HOI_VERBS))
    o_f1, o_map = calculate_metrics(all_true_o, all_pred_o, len(OBJ_CLASSES))
    v_acc = (np.argmax(all_pred_v, axis=1) == all_true_v).mean()
    o_acc = (np.argmax(all_pred_o, axis=1) == all_true_o).mean()
    
    print("\n" + "="*50)
    print(f"TEST RESULTS: {os.path.basename(model_path)}")
    print("="*50)
    print(f"Verb Accuracy: {v_acc:.4f}")
    print(f"Verb F1 Score: {v_f1:.4f}")
    print(f"Verb mAP:      {v_map:.4f}")
    print("-" * 30)
    print(f"Object Accuracy: {o_acc:.4f}")
    print(f"Object F1 Score: {o_f1:.4f}")
    print(f"Object mAP:      {o_map:.4f}")
    print("-" * 30)
    print(f"Combined mAP:    {(v_map + o_map) / 2:.4f}")
    print("="*50 + "\n")

    if export_viewer:
        model_name = os.path.basename(model_path).replace(".pt", "")
        base_name = model_name[4:] if model_name.startswith("hoi_") else model_name
        out_path = os.path.join(os.path.dirname(model_path), f"hoi_{base_name}_viewer.json")
        
        viewer_payload = {
            "model_info": {
                "name": base_name,
                "metrics": {
                    "verb": {"acc": float(v_acc), "f1": float(v_f1), "map": float(v_map)},
                    "obj": {"acc": float(o_acc), "f1": float(o_f1), "map": float(o_map)},
                    "combined_map": float((v_map + o_map) / 2)
                }
            },
            "frames": viewer_data
        }
        
        try:
            with open(out_path, 'w') as f:
                json.dump(viewer_payload, f)
            print(f"Exported viewer data to: {out_path}")
        except Exception as e:
            print(f"Error: Failed to export viewer data to {out_path}: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, help="Path to the trained .pt model")
    parser.add_argument("--export_viewer", action="store_true", help="Export viewer JSON for visualization")
    args = parser.parse_args()
    
    if args.model_path:
        m_path = args.model_path
    else:
        m_path = os.path.join(DIRS["hoi_models"], "hoi_UI_Config_Model.pt")
        
    test_model(m_path, export_viewer=args.export_viewer)
