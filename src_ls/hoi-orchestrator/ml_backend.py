import os
import logging
import shutil
import requests
import json
import time
from datetime import datetime
from typing import List, Dict, Optional
from PIL import Image
from urllib.parse import parse_qs, urlparse
from pathlib import Path
from ultralytics import YOLO

from label_studio_ml.model import LabelStudioMLBase
from label_studio_ml.response import ModelResponse

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

DATASET_ROOT = Path(os.getenv("DATASET_ROOT", "/home/gimbo/code/repos/hand-object-final/dataset_v2"))
YOLO_BASE_MODEL_PATH = DATASET_ROOT / "t1_yolo_models/yolo26n.pt"
YOLO_LATEST_MODEL_PATH = DATASET_ROOT / "t1_yolo_models/latest.pt"
HOI_MODELS_DIR = DATASET_ROOT / "t2_hoi_models"
LOCAL_FILES_ROOT = Path(os.getenv("LOCAL_FILES_ROOT", "/home/gimbo/code/repos/hand-object-final"))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.25"))

LABEL_STUDIO_URL = os.getenv("LABEL_STUDIO_URL", "http://localhost:8080").rstrip('/')
try:
    from urllib.parse import urlparse
    parsed_ls_url = urlparse(LABEL_STUDIO_URL)
    LABEL_STUDIO_URL = f"http://127.0.0.1:{parsed_ls_url.port or 8888}"
except Exception:
    pass
LABEL_STUDIO_API_KEY = os.getenv("LABEL_STUDIO_API_KEY")

TRAIN_DATA_DIR = DATASET_ROOT / "t1_yolo_models/backend_data/train_data_all"
STATS_FILE = TRAIN_DATA_DIR / "stats.json"
PROJECT_CONFIGS_FILE = Path(__file__).parent / "project_configs.json"
USER_SETTINGS_FILE = Path(__file__).parent / "user_settings.json"
os.makedirs(TRAIN_DATA_DIR / "images", exist_ok=True)
os.makedirs(TRAIN_DATA_DIR / "labels", exist_ok=True)

def get_project_configs():
    configs = {}
    if PROJECT_CONFIGS_FILE.exists():
        try:
            with open(PROJECT_CONFIGS_FILE, 'r') as f:
                configs.update(json.load(f))
        except:
            pass
    try:
        for d in LOCAL_FILES_ROOT.glob("dataset_*"):
            if d.is_dir():
                cfg_path = d / "config.json"
                if cfg_path.exists():
                    try:
                        with open(cfg_path, 'r') as f:
                            local_cfg = json.load(f)
                            p_name = d.name.replace("dataset_", "")
                            configs[p_name] = local_cfg
                    except:
                        pass
    except:
        pass
    return configs

CONFIG_SECTIONS = [
    "project_info", "classes_and_mapping", 
    "pipeline_settings", "label_studio_settings", 
    "hoi_hyperparameters", "status"
]

def flatten_config(config):
    flat = config.copy()
    for section in CONFIG_SECTIONS:
        if section in config and isinstance(config[section], dict):
            sec_data = config[section].copy()
            
            if section == "project_info" and isinstance(sec_data.get("ls_project_id"), dict):
                ids = sec_data["ls_project_id"]
                flat["ls_project_id_dict"] = ids
                flat["ls_project_id"] = ids.get("yolo")
                flat["ls_hoi_hands_id"] = ids.get("hoi")
                flat["ls_hoi_scenario_id"] = ids.get("procedure")
                del sec_data["ls_project_id"]
            
            if section == "classes_and_mapping":
                if "objects" in sec_data:
                    objs = sec_data["objects"]
                    rows = []
                    yolo_classes = []
                    ls_label_map = {}
                    active_mappings = []
                    max_counts = []
                    dino_prompt_set = set()
                    obj_weights = ["none:0.8"]
                    
                    if isinstance(objs, list):
                        for obj in objs:
                            obj_data = obj.copy()
                            if 'hand' in obj_data: obj_data['is_hand'] = obj_data['hand']
                            if 'hoi_crop' in obj_data: obj_data['has_hoi_crop'] = obj_data['hoi_crop']
                            rows.append(obj_data)
                            
                            label = obj.get('yolo_label')
                            if label:
                                yolo_classes.append(label)
                                if obj.get('ls_name'): ls_label_map[obj['ls_name']] = label
                                if obj.get('active_name'): active_mappings.append(f"{label}->{obj['active_name']}")
                                if obj.get('max_count'): max_counts.append(f"{label}->{obj['max_count']}")
                                for w in obj.get('dino_words', '').split(','):
                                    if w.strip(): dino_prompt_set.add(w.strip())
                                if obj.get('hand'): flat['hand_class_name'] = label
                                
                                weight = obj.get('weight')
                                if weight is not None:
                                    obj_weights.append(f"{label}:{weight}")

                    flat["config_rows"] = rows
                    flat["yolo_classes"] = ", ".join(yolo_classes)
                    flat["target_classes"] = yolo_classes
                    flat["ls_label_map"] = ls_label_map
                    flat["ls_reverse_map"] = {v: k for k, v in ls_label_map.items()}
                    flat["active_object_mappings"] = ", ".join(active_mappings)
                    flat["max_counts"] = ", ".join(max_counts)
                    flat["dino_prompt"] = ", ".join(sorted(list(dino_prompt_set)))
                    flat["hoi_obj_weights"] = ", ".join(obj_weights)
                
                if "verbs" in sec_data:
                    verbs = sec_data["verbs"]
                    if isinstance(verbs, list):
                        if len(verbs) > 0 and isinstance(verbs[0], dict):
                            v_list = [v.get("name") for v in verbs if v.get("name")]
                            v_weights = [str(v.get("weight", 1.0)) for v in verbs]
                            flat["verbs_list"] = v_list
                            flat["verbs_string"] = ", ".join(v_list)
                            flat["verbs_legacy_string"] = ", ".join(v_list)
                            flat["hoi_verb_weights"] = ", ".join(v_weights)
                        else:
                            flat["verbs_list"] = []
                            flat["verbs_string"] = ""
                            flat["verbs_legacy_string"] = ""
                            flat["hoi_verb_weights"] = ""

                if "scenarios" in sec_data:
                    flat["scenarios_list"] = sec_data["scenarios"]

            flat.update(sec_data)
            
            if section == "status" and "sections" in sec_data:
                sects = sec_data["sections"]
                sec_stats = {}
                for s_id, s_info in sects.items():
                    sec_stats[f"section_{s_id}"] = s_info.get("status")
                    if "parts" in s_info:
                        sec_stats[f"section_{s_id}_parts"] = {
                            f"part_{p_id}": p_info.get("status") 
                            for p_id, p_info in s_info["parts"].items()
                        }
                flat["section_statuses"] = sec_stats
                
                for s_id, s_info in sects.items():
                    flat[f"section_{s_id}"] = s_info.get("status")
                    if "parts" in s_info:
                        for p_id, p_info in s_info["parts"].items():
                            flat[f"section_{s_id}_part_{p_id}"] = p_info.get("status")
    return flat

def unflatten_config(config):
    key_to_section = {
        "project_name": "project_info", "latest_model_name": "project_info", 
        "ls_project_id": "project_info", "last_active_step": "project_info",
        "yolo_classes": "classes_and_mapping", "target_classes": "classes_and_mapping",
        "ls_label_map": "classes_and_mapping", "ls_reverse_map": "classes_and_mapping",
        "label_map": "classes_and_mapping", "reverse_map": "classes_and_mapping",
        "active_objects": "classes_and_mapping", "active_object_mappings": "classes_and_mapping",
        "hand_class_name": "classes_and_mapping", "config_rows": "classes_and_mapping",
        "max_counts": "classes_and_mapping", "objects": "classes_and_mapping",
        "dino_prompt": "classes_and_mapping", "verbs": "classes_and_mapping", 
        "verbs_list": "classes_and_mapping", "scenarios": "classes_and_mapping",
        "model_mode": "pipeline_settings", "selected_model": "pipeline_settings",
        "base_model_size": "pipeline_settings", "hoi_extraction_source": "pipeline_settings",
        "hoi_painter_max_frames": "pipeline_settings", "hoi_painter_stride": "pipeline_settings",
        "hoi_extraction_limit": "pipeline_settings", "selected_yolo_model": "pipeline_settings",
        "selected_hoi_model": "pipeline_settings", "selected_hoi_config": "pipeline_settings",
        "hoi_extraction_fps": "pipeline_settings", "hoi_train_fps": "pipeline_settings",
        "neighbor_range": "pipeline_settings",
        "ls_hoi_hands_id": "label_studio_settings", "ls_hoi_scenario_id": "label_studio_settings",
        "hoi_features": "hoi_hyperparameters", "hoi_bbox_dim": "hoi_hyperparameters",
        "hoi_img_size": "hoi_hyperparameters", "hoi_temporal_window": "hoi_hyperparameters",
        "hoi_epochs": "hoi_hyperparameters", "hoi_batch_size": "hoi_hyperparameters",
        "hoi_lr": "hoi_hyperparameters", "hoi_verb_weights": "hoi_hyperparameters",
        "hoi_obj_weights": "hoi_hyperparameters", "hoi_model_suffix": "hoi_hyperparameters",
        "hoi_split_mode": "hoi_hyperparameters", "hoi_split_1": "hoi_hyperparameters",
        "hoi_split_2": "hoi_hyperparameters", "hoi_split_3": "hoi_hyperparameters",
        "step_statuses": "status", "section_statuses": "status", "sections": "status"
    }
    
    EXCLUDE = [
        "yolo_classes", "target_classes", "ls_label_map", "ls_reverse_map",
        "label_map", "reverse_map",
        "active_objects", "active_object_mappings", "max_counts", "hand_class_name", "config_rows",
        "verbs_list", "verbs_string", "verbs_legacy_string", "step_statuses", "section_statuses",
        "dino_prompt", "hoi_verb_weights", "hoi_obj_weights", "ls_project_id_dict", "scenarios_list",
        "sections"
    ]
    
    unflat = {s: {} for s in CONFIG_SECTIONS}
    
    for s in CONFIG_SECTIONS:
        if s in config and isinstance(config[s], dict):
            unflat[s] = config[s].copy()
            
    yolo_id = config.get("ls_project_id")
    if isinstance(yolo_id, dict):
        yolo_id = yolo_id.get("yolo")
        
    ls_ids = {
        "yolo": yolo_id,
        "hoi": config.get("ls_hoi_hands_id"),
        "procedure": config.get("ls_hoi_scenario_id")
    }
    
    if "section_statuses" in config and isinstance(config["section_statuses"], dict):
        sec_stats = config["section_statuses"]
        if "sections" not in unflat["status"]: unflat["status"]["sections"] = {}
        sects = unflat["status"]["sections"]
        
        for k, v in sec_stats.items():
            if k.startswith("section_") and k.endswith("_parts"):
                s_id = k.split("_")[1]
                if s_id not in sects: sects[s_id] = {}
                if "parts" not in sects[s_id]: sects[s_id]["parts"] = {}
                for p_id, p_status in v.items():
                    p_num = p_id.split("_")[1] if "_" in p_id else p_id
                    if p_num not in sects[s_id]["parts"]: sects[s_id]["parts"][p_num] = {}
                    sects[s_id]["parts"][p_num]["status"] = p_status
            elif k.startswith("section_") and k.split("_")[1].isdigit():
                s_id = k.split("_")[1]
                if s_id not in sects: sects[s_id] = {}
                sects[s_id]["status"] = v
    
    for k, v in config.items():
        if k in EXCLUDE or k in ["ls_hoi_hands_id", "ls_hoi_scenario_id"]:
            continue
            
        if k == "ls_project_id":
            unflat["project_info"]["ls_project_id"] = ls_ids
            continue
            
        if k.startswith("section_") and "_" in k:
            if "section_statuses" in config:
                continue
            parts = k.split("_")
            if len(parts) == 2 and parts[1].isdigit():
                s_id = parts[1]
                if "sections" not in unflat["status"]: unflat["status"]["sections"] = {}
                if s_id not in unflat["status"]["sections"]: unflat["status"]["sections"][s_id] = {}
                unflat["status"]["sections"][s_id]["status"] = v
                continue
            elif len(parts) == 4 and parts[1].isdigit() and parts[2] == "part" and parts[3].isdigit():
                s_id, p_id = parts[1], parts[3]
                if "sections" not in unflat["status"]: unflat["status"]["sections"] = {}
                if s_id not in unflat["status"]["sections"]: unflat["status"]["sections"][s_id] = {}
                if "parts" not in unflat["status"]["sections"][s_id]: unflat["status"]["sections"][s_id]["parts"] = {}
                if p_id not in unflat["status"]["sections"][s_id]["parts"]: unflat["status"]["sections"][s_id]["parts"][p_id] = {}
                unflat["status"]["sections"][s_id]["parts"][p_id]["status"] = v
                continue

        if k in key_to_section:
            unflat[key_to_section[k]][k] = v
        elif k not in CONFIG_SECTIONS:
            unflat[k] = v
            
    return {k: v for k, v in unflat.items() if v or k not in CONFIG_SECTIONS}

def get_project_name_by_ls_id(ls_id):
    if not ls_id: return None
    ls_id = str(ls_id)
    configs = get_project_configs()
    for name, cfg in configs.items():
        flat_cfg = flatten_config(cfg)
        if str(flat_cfg.get('ls_project_id')) == ls_id or \
           str(flat_cfg.get('ls_hoi_hands_id')) == ls_id or \
           str(flat_cfg.get('ls_hoi_scenario_id')) == ls_id:
            return name
    return None

def parse_mapping(mapping_str):
    if not mapping_str: return {}
    mapping = {}
    for part in mapping_str.split(','):
        if '->' in part:
            k, v = part.split('->', 1)
            mapping[k.strip()] = v.strip()
    return mapping

def parse_procedure_old(file_path):
    if not os.path.exists(file_path): return []
    scenarios = []
    current_scenario = None
    try:
        with open(file_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line.startswith('## '):
                    if current_scenario: scenarios.append(current_scenario)
                    current_scenario = {"name": line[3:].strip(), "procedures": ""}
                elif current_scenario and line:
                    if current_scenario["procedures"]: current_scenario["procedures"] += "\n"
                    current_scenario["procedures"] += line
            if current_scenario: scenarios.append(current_scenario)
    except Exception as e:
        logger.error(f"Error parsing {file_path}: {e}")
    return scenarios

def load_project_config(project_id):
    all_configs = get_project_configs()
    raw_config = all_configs.get(str(project_id), {})
    
    if not raw_config:
        dataset_root_path = Path(LOCAL_FILES_ROOT) / f"dataset_{project_id}"
        project_config_path = dataset_root_path / "config.json"
        if project_config_path.exists():
            try:
                with open(project_config_path, 'r') as f:
                    raw_config = json.load(f)
            except: pass

    config = flatten_config(raw_config)
    
    classes = [c.strip() for c in config.get('yolo_classes', '').split(',') if c.strip()]
    if not classes:
        if 'classes_and_mapping' not in config and 'objects' not in config:
            classes = ["Hand", "GPU", "Fan", "Screw", "Small Screwdriver", "Big Screwdriver", "Fan Connector", "VGA Connector"]
    
    label_map = config.get('ls_label_map')
    if not label_map:
        label_map = {"El": "Hand", "Ekran Kartı": "GPU", "Fan": "Fan", "Vida": "Screw", "Küçük Tornavida": "Small Screwdriver", "Büyük Tornavida": "Big Screwdriver", "Fan Konnektörü": "Fan Connector", "VGA Konnektörü": "VGA Connector"}
    
    reverse_map = config.get('ls_reverse_map')
    if not reverse_map:
        reverse_map = {v: k for k, v in label_map.items()}
    
    if 'target_classes' not in config: config['target_classes'] = classes
    if 'label_map' not in config: config['label_map'] = label_map
    if 'reverse_map' not in config: config['reverse_map'] = reverse_map
    if 'yolo_classes' not in config: config['yolo_classes'] = ", ".join(classes)

    extra = {"hand": "El", "gpu": "Ekran Kartı", "fan": "Fan", "screw": "Vida", "screwdriver": "Küçük Tornavida"}
    for k, v in extra.items():
        if k not in config['reverse_map']: config['reverse_map'][k] = v

    return config

def save_project_config(project_id, config):
    if 'config_rows' in config:
        objs = []
        hand_class = config.get('hand_class_name', '')
        for row in config['config_rows']:
            label = row.get('yolo_label', '')
            is_hand = (label == hand_class and hand_class != '') or row.get('is_hand', False) or row.get('hand', False)
            weight = 1.0
            if 'objects' in config and isinstance(config['objects'], list):
                for old_obj in config['objects']:
                    if old_obj.get('yolo_label') == label:
                        weight = old_obj.get('weight', 1.0)
                        break
            objs.append({
                "yolo_id": int(row['yolo_id']) if row.get('yolo_id') is not None and str(row['yolo_id']).isdigit() else None,
                "dino_words": row.get('dino_words', ''),
                "yolo_label": label,
                "ls_name": row.get('ls_name', ''),
                "active_name": row.get('active_name', ''),
                "max_count": str(row.get('max_count', '')),
                "hand": is_hand,
                "hoi_crop": row.get('has_hoi_crop', False) or row.get('hoi_crop', False),
                "weight": weight
            })
        config['objects'] = objs

    if 'objects' in config:
        objs = config['objects']
        yolo_classes, ls_label_map, active_mappings, max_counts = [], {}, [], []
        dino_prompt_set = set()
        
        o_weights = {}
        if config.get('hoi_obj_weights'):
            o_weights = parse_mapping(config['hoi_obj_weights'].replace(':', '->'))

        for obj in objs:
            label = obj.get('yolo_label')
            if label:
                yolo_classes.append(label)
                if obj.get('ls_name'): ls_label_map[obj['ls_name']] = label
                if obj.get('active_name'): active_mappings.append(f"{label}->{obj['active_name']}")
                if obj.get('max_count'): max_counts.append(f"{label}->{obj['max_count']}")
                for w in obj.get('dino_words', '').split(','):
                    if w.strip(): dino_prompt_set.add(w.strip())
                if obj.get('hand'): config['hand_class_name'] = label
                
                if label in o_weights:
                    try: obj['weight'] = float(o_weights[label])
                    except: pass

        config.update({
            'yolo_classes': ", ".join(yolo_classes),
            'target_classes': yolo_classes,
            'ls_label_map': ls_label_map,
            'ls_reverse_map': {v: k for k, v in ls_label_map.items()},
            'active_object_mappings': ", ".join(active_mappings),
            'max_counts': ", ".join(max_counts),
            'dino_prompt': ", ".join(sorted(list(dino_prompt_set)))
        })
        
    if 'verbs' in config and isinstance(config['verbs'], list):
        if len(config['verbs']) > 0 and isinstance(config['verbs'][0], dict):
            if config.get('hoi_verb_weights'):
                v_weights = [v.strip() for v in str(config['hoi_verb_weights']).split(',') if v.strip()]
                for idx, v in enumerate(config['verbs']):
                    if idx < len(v_weights):
                        try: v['weight'] = float(v_weights[idx])
                        except: pass
            
            v_list = [v.get("name") for v in config['verbs'] if v.get("name")]
            config['verbs_list'] = v_list
            config['verbs_string'] = ", ".join(v_list)
            config['verbs_legacy_string'] = ", ".join(v_list)
        else:
            config['verbs_list'] = []
            config['verbs_string'] = ""
            config['verbs_legacy_string'] = ""
            config['hoi_verb_weights'] = ""
    elif 'verbs_list' in config:
        config['verbs_string'] = ", ".join(config['verbs_list'])

    unflat = unflatten_config(config)
    all_configs = get_project_configs()
    all_configs[str(project_id)] = unflat
    with open(PROJECT_CONFIGS_FILE, 'w') as f:
        json.dump(all_configs, f)
        
    dataset_root_path = Path(LOCAL_FILES_ROOT) / f"dataset_{project_id}"
    if dataset_root_path.exists():
        project_config_path = dataset_root_path / "config.json"
        with open(project_config_path, 'w') as f:
            json.dump(unflat, f, indent=2)

def get_user_settings():
    default_settings = {"gimbolark": {"temporal_mode": "on"}, "gimbo": {"temporal_mode": "on"}}
    if not USER_SETTINGS_FILE.exists(): return default_settings
    try:
        with open(USER_SETTINGS_FILE, 'r') as f:
            settings = json.load(f)
            for u in default_settings:
                if u not in settings: settings[u] = default_settings[u]
            return settings
    except:
        return default_settings

def save_user_setting(username, setting, value):
    all_settings = get_user_settings()
    if username not in all_settings: all_settings[username] = {}
    all_settings[username][setting] = value
    with open(USER_SETTINGS_FILE, 'w') as f: json.dump(all_settings, f)

def get_ann_count():
    label_dir = TRAIN_DATA_DIR / "labels"
    return len(list(label_dir.glob("*.txt"))) if label_dir.exists() else 0

def clear_buffer():
    for folder in ["images", "labels"]:
        path = TRAIN_DATA_DIR / folder
        if path.exists():
            for f in path.glob("*"):
                if f.is_file(): f.unlink()

LAST_KNOWN_STATE = {}

def update_persistent_stats(update_dict):
    stats = {}
    if STATS_FILE.exists():
        try:
            with open(STATS_FILE, "r") as f: stats = json.load(f)
        except: pass
    stats.update(update_dict)
    with open(STATS_FILE, "w") as f: json.dump(stats, f)

def get_persistent_stats():
    if STATS_FILE.exists():
        try:
            with open(STATS_FILE, "r") as f: return json.load(f)
        except: pass
    return {}

def call_dino_proxy(tasks, prompt):
    try:
        from dino_backend import GroundingDINOBackend
        label_config = f'<View><Image name="image" value="$image"/><RectangleLabels name="label" toName="image"><Label value="{prompt}"/></RectangleLabels></View>'
        backend = GroundingDINOBackend(project_id='default', label_config=label_config)
        res = backend.predict(tasks)
        if hasattr(res, 'model_dump'):
            predictions = res.model_dump().get("predictions", [])
        else:
            predictions = res.dict().get("predictions", [])
        return {"results": predictions}
    except Exception as e:
        logger.error(f"Error calling local DINO backend: {e}")
        return {"results": []}

def get_dashboard_stats(project_id='default'):
    config = load_project_config(project_id)
    target_classes = config['target_classes']
    count = get_ann_count()
    class_counts = {name: 0 for name in target_classes}
    label_dir = TRAIN_DATA_DIR / "labels"
    if label_dir.exists():
        for label_file in label_dir.glob("*.txt"):
            try:
                with open(label_file, "r") as f:
                    for line in f:
                        parts = line.split()
                        if parts:
                            idx = int(parts[0])
                            if 0 <= idx < len(target_classes): class_counts[target_classes[idx]] += 1
            except:
                continue
    p_stats = get_persistent_stats()
    return {
        "version": p_stats.get("version", "yolo-v2-all-data"),
        "image_count": count,
        "class_distribution": class_counts,
        "last_sync": p_stats.get("last_sync", "Never"),
        "last_train": p_stats.get("last_train", "Never"),
        "model_path": str(YOLO_LATEST_MODEL_PATH if YOLO_LATEST_MODEL_PATH.exists() else YOLO_BASE_MODEL_PATH),
        "current_project_id": p_stats.get("current_project_id"),
        "current_project_title": p_stats.get("current_project_title")
    }

def get_yolo_models():
    model_dir = Path(YOLO_BASE_MODEL_PATH).parent
    models = []
    if model_dir.exists():
        for f in model_dir.glob("*.pt"):
            stats = f.stat()
            models.append({"name": f.name, "path": str(f), "size": f"{stats.st_size / (1024*1024):.1f} MB", "modified": datetime.fromtimestamp(stats.st_mtime).strftime("%Y-%m-%d %H:%M:%S")})
    return sorted(models, key=lambda x: x['modified'], reverse=True)

def get_hoi_models():
    models = []
    if HOI_MODELS_DIR.exists():
        for f in HOI_MODELS_DIR.rglob("*.pt"):
            stats = f.stat()
            models.append({"name": f.name, "path": str(f), "size": f"{stats.st_size / (1024*1024):.1f} MB", "modified": datetime.fromtimestamp(stats.st_mtime).strftime("%Y-%m-%d %H:%M:%S")})
    return sorted(models, key=lambda x: x['modified'], reverse=True)

def update_project_context(project_name):
    global DATASET_ROOT, YOLO_BASE_MODEL_PATH, YOLO_LATEST_MODEL_PATH, HOI_MODELS_DIR, TRAIN_DATA_DIR, STATS_FILE
    dataset_root_path = Path(LOCAL_FILES_ROOT) / f"dataset_{project_name}"
    os.environ["DATASET_ROOT"] = str(dataset_root_path)
    DATASET_ROOT, YOLO_BASE_MODEL_PATH, YOLO_LATEST_MODEL_PATH, HOI_MODELS_DIR, TRAIN_DATA_DIR, STATS_FILE = \
        dataset_root_path, dataset_root_path / "t1_yolo_models/yolo26n.pt", dataset_root_path / "t1_yolo_models/latest.pt", \
        dataset_root_path / "t2_hoi_models", dataset_root_path / "t1_yolo_models/backend_data/train_data_all", \
        dataset_root_path / "t1_yolo_models/backend_data/train_data_all/stats.json"
    os.makedirs(TRAIN_DATA_DIR / "images", exist_ok=True)
    os.makedirs(TRAIN_DATA_DIR / "labels", exist_ok=True)

def train_standalone(project_name=None, epochs=10):
    p_name = project_name or "default"
    if project_name: update_project_context(project_name)
    config = load_project_config(p_name)
    target_classes, base_size = config['target_classes'], config.get('base_model_size', 'n')
    base_model_name, count = f"yolo26{base_size}", get_ann_count()
    if count == 0: return False, "empty_buffer"
    model_path = YOLO_LATEST_MODEL_PATH if YOLO_LATEST_MODEL_PATH.exists() else (DATASET_ROOT / "t1_yolo_models" / f"{base_model_name}.pt")
    if not model_path.exists(): model_path = YOLO_BASE_MODEL_PATH
    model = YOLO(str(model_path))
    target_names_dict = {i: name for i, name in enumerate(target_classes)}
    yaml_path = TRAIN_DATA_DIR / "dataset.yaml"
    with open(yaml_path, "w") as f:
        f.write(f"path: {TRAIN_DATA_DIR.absolute()}\ntrain: images\nval: images\nnames:\n  {target_names_dict}")
    try:
        model.train(data=str(yaml_path), epochs=int(epochs), imgsz=640, batch=16, workers=0, cache=False, overlap_mask=False, amp=True, lr0=0.001, lrf=0.01, warmup_epochs=1, verbose=True)
        p_stats = get_persistent_stats()
        v_num = p_stats.get("v_num", 1)
        new_model_name = f"{p_name}_{base_model_name}_i{v_num}_c{count}.pt"
        new_model_path = Path(YOLO_BASE_MODEL_PATH).parent / new_model_name
        model.save(str(new_model_path))
        shutil.copy2(str(new_model_path), str(YOLO_LATEST_MODEL_PATH))
        config['latest_model_name'] = new_model_name
        save_project_config(p_name, config)
        update_persistent_stats({"last_train": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "version": new_model_name.replace(".pt", ""), "v_num": v_num + 1})
        return True, new_model_name.replace(".pt", "")
    except Exception as e:
        return False, str(e)

def resolve_path(image_value: str, task_id=None) -> str:
    if os.path.exists(image_value): return image_value
    parsed = urlparse(image_value)
    if parsed.path == "/data/local-files/":
        rel = parse_qs(parsed.query).get("d", [None])[0]
        if rel and (LOCAL_FILES_ROOT / rel).exists(): return str(LOCAL_FILES_ROOT / rel)
    return image_value

def process_task_standalone(task, project_id='default', config=None):
    if config is None: config = load_project_config(project_id)
    target_classes, label_map, annotations = config['target_classes'], config['label_map'], task.get('annotations') or ([task['annotation']] if task.get('annotation') else None)
    if not annotations: return False
    image_path = resolve_path(task["data"].get("image") or next(iter(task["data"].values())), task.get('id'))
    if not os.path.exists(image_path): return False
    try:
        img = Image.open(image_path)
        shutil.copy2(image_path, TRAIN_DATA_DIR / "images" / f"{task['id']}.jpg")
        target_name_to_idx, yolo_labels = {name: i for i, name in enumerate(target_classes)}, []
        for result in annotations[0].get('result', []):
            if result.get('type') != 'rectanglelabels': continue
            val = result.get('value')
            ls_labels = val.get('rectanglelabels')
            if not ls_labels: continue
            yolo_label = label_map.get(ls_labels[0], ls_labels[0])
            if yolo_label in target_name_to_idx:
                idx, x, y, w, h = target_name_to_idx[yolo_label], val['x']/100.0, val['y']/100.0, val['width']/100.0, val['height']/100.0
                yolo_labels.append(f"{idx} {x+w/2.0} {y+h/2.0} {w} {h}")
        if not yolo_labels: return False
        with open(TRAIN_DATA_DIR / "labels" / f"{task['id']}.txt", "w") as f: f.write("\n".join(yolo_labels))
        return True
    except:
        return False

def sync_data_standalone(project_name):
    update_project_context(project_name)
    if not LABEL_STUDIO_API_KEY: return False
    cfg = load_project_config(project_name)
    ls_project_id = cfg.get('ls_project_id')
    headers = {"Authorization": f"Token {LABEL_STUDIO_API_KEY}"}
    if not ls_project_id:
        try:
            res = requests.get(f"{LABEL_STUDIO_URL}/api/projects", headers=headers)
            for p in res.json().get('results', []):
                if p['title'] == f"{project_name}_FOR_YOLO":
                    ls_project_id = p['id']
                    break
        except: pass
    if not ls_project_id:
        if project_name.isdigit(): ls_project_id = project_name
        else: return False
    project_title = f"LS Project #{ls_project_id}"
    try:
        p_res = requests.get(f"{LABEL_STUDIO_URL}/api/projects/{ls_project_id}", headers=headers)
        if p_res.status_code == 200: project_title = p_res.json().get("title", project_title)
    except: pass
    clear_buffer()
    url = f"{LABEL_STUDIO_URL}/api/projects/{ls_project_id}/export?export_type=JSON"
    try:
        response = requests.get(url, headers=headers)
        if response.status_code != 200: return False
        tasks, count = response.json(), 0
        for task in tasks:
            if process_task_standalone(task, project_id=project_name, config=cfg): count += 1
        update_persistent_stats({"last_sync": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "current_project_id": ls_project_id, "current_project_title": project_title})
        return True
    except:
        return False

def get_available_projects():
    if not LABEL_STUDIO_API_KEY: return []
    try:
        response = requests.get(f"{LABEL_STUDIO_URL}/api/projects", headers={"Authorization": f"Token {LABEL_STUDIO_API_KEY}"})
        return response.json().get("results", []) if response.status_code == 200 else []
    except:
        return []

_model, _model_path = None, None

def get_model(model_path=None):
    global _model, _model_path
    if model_path is None: model_path = YOLO_LATEST_MODEL_PATH if YOLO_LATEST_MODEL_PATH.exists() else YOLO_BASE_MODEL_PATH
    if _model is None or str(model_path) != _model_path:
        try: _model, _model_path = YOLO(str(model_path)), str(model_path)
        except:
            if model_path != YOLO_BASE_MODEL_PATH: _model, _model_path = YOLO(str(YOLO_BASE_MODEL_PATH)), str(YOLO_BASE_MODEL_PATH)
            else: raise
    return _model

def calculate_iou(box1, box2):
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    b1_x1, b1_y1, b1_x2, b1_y2 = x1, y1, x1 + w1, y1 + h1
    b2_x1, b2_y1, b2_x2, b2_y2 = x2, y2, x2 + w2, y2 + h2
    inter_area = max(0, min(b1_x2, b2_x2) - max(b1_x1, b2_x1)) * max(0, min(b1_y2, b2_y2) - max(b1_y1, b2_y1))
    union_area = w1 * h1 + w2 * h2 - inter_area
    return inter_area / union_area if union_area != 0 else 0

class YOLOBackendAll(LabelStudioMLBase):
    def setup(self):
        if not self.has("model_version"): self.set("model_version", "yolo-v2-all-data")
        self._model_version = self.get("model_version")
        update_persistent_stats({"version": self._model_version})
        
    def _resolve_path(self, image_value: str, task_id=None) -> str:
        if os.path.exists(image_value): return image_value
        parsed = urlparse(image_value)
        if parsed.path == "/data/local-files/":
            rel = parse_qs(parsed.query).get("d", [None])[0]
            if rel and (LOCAL_FILES_ROOT / rel).exists(): return str(LOCAL_FILES_ROOT / rel)
        return self.get_local_path(image_value, task_id=task_id)
        
    def predict(self, tasks: List[Dict], context: Optional[Dict] = None, **kwargs) -> ModelResponse:
        ls_project_id = str(kwargs.get('project_id') or (context.get('project') if context else ''))
        if not ls_project_id and tasks: ls_project_id = str(tasks[0].get('project', ''))
        project_id, current_username = get_project_name_by_ls_id(ls_project_id) or ls_project_id or 'default', context.get('user_email', 'default').split('@')[0] if context else 'default'
        configs = load_project_config(project_id)
        
        model_mode = configs.get('model_mode', 'off')
        if model_mode == 'off':
            return ModelResponse(predictions=[])
            
        if model_mode == 'dino':
            dino_res = call_dino_proxy(tasks, configs.get('dino_prompt', 'hand'))
            predictions = []
            for pred in dino_res.get("results", []):
                predictions.append({
                    "result": pred.get("result", []),
                    "score": pred.get("score", 1.0),
                    "model_version": "grounding-dino-base"
                })
            return ModelResponse(predictions=predictions)

        reverse_map = configs.get('reverse_map', {})
        user_settings = get_user_settings().get(current_username, {"temporal_mode": "on"})
        temporal_mode, model, raw_predictions = user_settings.get('temporal_mode', 'on'), get_model(), []
        
        for task in tasks:
            image_path = self._resolve_path(task['data'].get('image') or next(iter(task['data'].values())), task.get('id'))
            results, regions = model.predict(image_path, conf=CONFIDENCE_THRESHOLD)[0], []
            img_w, img_h = results.orig_shape[1], results.orig_shape[0]
            for box in results.boxes:
                cls_name = model.names[int(box.cls[0])]
                ls_label = reverse_map.get(cls_name, cls_name)
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                regions.append({"from_name": "label", "to_name": "image", "type": "rectanglelabels", "value": {"rectanglelabels": [ls_label], "x": x1 / img_w * 100, "y": y1 / img_h * 100, "width": (x2 - x1) / img_w * 100, "height": (y2 - y1) / img_h * 100}, "score": float(box.conf[0])})
            raw_predictions.append(regions)
            
        predictions, current_batch_state = [], None
        for i, task in enumerate(tasks):
            regions, current_task_id = raw_predictions[i], int(task.get('id'))
            if temporal_mode != 'off':
                user_lks = None
                if i == 0:
                    project_lks = LAST_KNOWN_STATE.get(project_id, {}).get(ls_project_id, {})
                    best_prev_id = -1
                    for uid, potential_lks in project_lks.items():
                        tid = int(potential_lks['task_id'])
                        if tid < current_task_id and tid > best_prev_id: best_prev_id, user_lks = tid, potential_lks
                    if user_lks and (current_task_id - int(user_lks['task_id'])) > 1: user_lks = None
                elif current_batch_state and int(current_batch_state['task_id']) == current_task_id - 1:
                    user_lks = current_batch_state
                    
                if user_lks:
                    temp_labels, matched_temp_indices = user_lks.get('labels', []), set()
                    for ai_region in regions:
                        if ai_region.get('type') != 'rectanglelabels': continue
                        ai_val = ai_region['value']
                        ai_label = ai_val['rectanglelabels'][0]
                        ai_box = [ai_val['x'], ai_val['y'], ai_val['width'], ai_val['height']]
                        best_iou, best_temp_idx = 0, -1
                        for idx, temp in enumerate(temp_labels):
                            if idx not in matched_temp_indices and temp['label'] == ai_label:
                                iou = calculate_iou(ai_box, [temp['x'], temp['y'], temp['width'], temp['height']])
                                if iou > best_iou: best_iou, best_temp_idx = iou, idx
                        if best_iou >= 0.5:
                            matched_temp_indices.add(best_temp_idx)
                            if temp_labels[best_temp_idx].get('id'): ai_region['id'] = temp_labels[best_temp_idx]['id']
                            if best_iou >= 0.8: ai_val['x'], ai_val['y'], ai_val['width'], ai_val['height'] = temp_labels[best_temp_idx]['x'], temp_labels[best_temp_idx]['y'], temp_labels[best_temp_idx]['width'], temp_labels[best_temp_idx]['height']
                    for idx, temp in enumerate(temp_labels):
                        if idx not in matched_temp_indices:
                            regions.append({"id": temp.get('id'), "from_name": "label", "to_name": "image", "type": "rectanglelabels", "value": {"rectanglelabels": [temp['label']], "x": temp['x'], "y": temp['y'], "width": temp['width'], "height": temp['height']}, "score": 0.1})
                    for from_name, choice_vals in user_lks.get('choices', {}).items():
                        regions = [r for r in regions if r.get('from_name') != from_name]
                        regions.append({"from_name": from_name, "to_name": "image", "type": "choices", "value": {"choices": choice_vals}, "score": 1.0})
                current_batch_state = {"task_id": current_task_id, "labels": [{"label": r['value']['rectanglelabels'][0], "x": r['value']['x'], "y": r['value']['y'], "width": r['value']['width'], "height": r['value']['height'], "id": r.get('id')} for r in regions if r.get('type') == 'rectanglelabels'], "choices": {r['from_name']: r['value']['choices'] for r in regions if r.get('type') == 'choices'}}
            avg_score = sum([r.get("score", 0) for r in regions]) / max(len(regions), 1)
            predictions.append({"result": regions, "score": avg_score, "model_version": str(self._model_version)})
        return ModelResponse(predictions=predictions, model_version=str(self._model_version))
        
    def process_task(self, task, project_id='default'):
        config = load_project_config(get_project_name_by_ls_id(project_id) or project_id)
        target_classes, label_map = config['target_classes'], config['label_map']
        if not task.get('annotations'): return False
        image_path = self._resolve_path(task["data"].get("image") or next(iter(task["data"].values())), task.get('id'))
        if not os.path.exists(image_path): return False
        try:
            img = Image.open(image_path)
            shutil.copy2(image_path, TRAIN_DATA_DIR / "images" / f"{task['id']}.jpg")
            target_name_to_idx, yolo_labels = {name: i for i, name in enumerate(target_classes)}, []
            for result in task['annotations'][0].get('result', []):
                if result.get('type') != 'rectanglelabels': continue
                val = result.get('value')
                ls_labels = val.get('rectanglelabels')
                if not ls_labels: continue
                yolo_label = label_map.get(ls_labels[0], ls_labels[0])
                if yolo_label in target_name_to_idx:
                    idx, x, y, w, h = target_name_to_idx[yolo_label], val['x']/100.0, val['y']/100.0, val['width']/100.0, val['height']/100.0
                    yolo_labels.append(f"{idx} {x+w/2.0} {y+h/2.0} {w} {h}")
            if not yolo_labels: return False
            with open(TRAIN_DATA_DIR / "labels" / f"{task['id']}.txt", "w") as f: f.write("\n".join(yolo_labels))
            return True
        except:
            return False
            
    def sync_data(self, project_id):
        if not LABEL_STUDIO_API_KEY: return False
        headers = {"Authorization": f"Token {LABEL_STUDIO_API_KEY}"}
        project_title = f"Project {project_id}"
        try:
            p_res = requests.get(f"{LABEL_STUDIO_URL}/api/projects/{project_id}", headers=headers)
            if p_res.status_code == 200: project_title = p_res.json().get("title", project_title)
        except: pass
        clear_buffer()
        try:
            response = requests.get(f"{LABEL_STUDIO_URL}/api/projects/{project_id}/export?export_type=JSON", headers=headers)
            if response.status_code != 200: return False
            tasks, count = response.json(), 0
            for task in tasks:
                if self.process_task(task, project_id=project_id): count += 1
            update_persistent_stats({"last_sync": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "current_project_id": project_id, "current_project_title": project_title})
            return True
        except:
            return False
            
    def fit(self, event, data, **kwargs):
        project_id = data.get('project', {}).get('id') or kwargs.get('project_id')
        if event == 'START_TRAINING':
            if project_id: self.sync_data(project_id)
            return self.train(data.get('annotations', []), **kwargs)
        if 'annotation' not in data: return
        annotation, task = data.get('annotation'), data.get('task')
        if not annotation or not task: return
        ls_project_id = str(data.get('project', {}).get('id') or task.get('project') or '')
        project_id = get_project_name_by_ls_id(ls_project_id) or ls_project_id
        user_id = str(annotation.get('completed_by') or data.get('created_by') or 'default')
        if event in ['ANNOTATION_DELETED', 'annotations_deleted']:
            if project_id in LAST_KNOWN_STATE and ls_project_id in LAST_KNOWN_STATE[project_id] and user_id in LAST_KNOWN_STATE[project_id][ls_project_id]:
                if str(LAST_KNOWN_STATE[project_id][ls_project_id][user_id].get('task_id')) == str(task['id']): del LAST_KNOWN_STATE[project_id][ls_project_id][user_id]
            return {"status": "ok"}
        ls_task = task.copy()
        ls_task['annotations'] = [annotation]
        self.process_task(ls_task, project_id=project_id)
        current_labels, current_choices = [], {}
        for result in annotation.get('result', []):
            if result.get('type') == 'rectanglelabels':
                val = result.get('value')
                ls_labels = val.get('rectanglelabels')
                if ls_labels: current_labels.append({"id": result.get('id'), "label": ls_labels[0], "x": val['x'], "y": val['y'], "width": val['width'], "height": val['height']})
            elif result.get('type') == 'choices':
                val = result.get('value')
                choices = val.get('choices')
                if choices: current_choices[result['from_name']] = choices
        if not project_id: project_id = list(LAST_KNOWN_STATE.keys())[0] if len(LAST_KNOWN_STATE) == 1 else 'default'
        if project_id not in LAST_KNOWN_STATE: LAST_KNOWN_STATE[project_id] = {}
        if ls_project_id not in LAST_KNOWN_STATE[project_id]: LAST_KNOWN_STATE[project_id][ls_project_id] = {}
        LAST_KNOWN_STATE[project_id][ls_project_id][user_id] = {"task_id": task['id'], "labels": current_labels, "choices": current_choices}
        return {"status": "ok", "count": get_ann_count()}
        
    def train(self, annotations, **kwargs):
        project_id = str(kwargs.get('project_id', 'default'))
        p_name = get_project_name_by_ls_id(project_id) or project_id
        config = load_project_config(p_name)
        target_classes, base_size = config['target_classes'], config.get('base_model_size', 'n')
        base_model_name, count = f"yolo26{base_size}", get_ann_count()
        if count == 0: return {"status": "ignored", "reason": "empty_buffer"}
        model, target_names_dict, yaml_path = get_model(), {i: name for i, name in enumerate(target_classes)}, TRAIN_DATA_DIR / "dataset.yaml"
        with open(yaml_path, "w") as f: f.write(f"path: {TRAIN_DATA_DIR.absolute()}\ntrain: images\nval: images\nnames:\n  {target_names_dict}")
        model.train(data=str(yaml_path), epochs=10, imgsz=640, batch=16, workers=0, cache=False, overlap_mask=False, amp=True, lr0=0.001, lrf=0.01, warmup_epochs=1, verbose=True)
        p_stats = get_persistent_stats()
        v_num = p_stats.get("v_num", 1)
        new_model_name = f"{p_name}_{base_model_name}_i{v_num}_c{count}.pt"
        new_model_path = Path(YOLO_BASE_MODEL_PATH).parent / new_model_name
        model.save(str(new_model_path))
        shutil.copy2(str(new_model_path), str(YOLO_LATEST_MODEL_PATH))
        config['latest_model_name'] = new_model_name
        save_project_config(p_name, config)
        update_persistent_stats({"last_train": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "version": new_model_name.replace(".pt", ""), "v_num": v_num + 1})
        self.set("model_version", new_model_name.replace(".pt", ""))
        global _model
        _model = YOLO(str(YOLO_LATEST_MODEL_PATH))
        return {"status": "ok", "version": str(self.get("model_version"))}
