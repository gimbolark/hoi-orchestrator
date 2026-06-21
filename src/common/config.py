
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    root_env = Path(__file__).parent.parent.parent / ".env"
    if root_env.exists():
        load_dotenv(root_env)
except ImportError:
    pass

FRAME_SAMPLE_INTERVAL = 30
NEIGHBOR_RANGE = 2
FPS = 60
RESOLUTION = (1920, 1080)

YOLO_TRAIN_FRAMES = 5000
YOLO_INPUT_SIZE = 640
YOLO_MODEL = "yolo26n"

YOLO_CLASSES_V1 = [
    "hand",
    "GPU",
    "fan",
    "screw",
    "screwdriver",
    "fan_cable",
]

YOLO_CLASSES_V2 = [
    "Hand",
    "GPU",
    "Fan",
    "Screw",
    "Small Screwdriver",
    "Big Screwdriver",
    "Fan Connector",
    "VGA Connector",
]

YOLO_LABEL_MAP = {
    "El": "Hand",
    "Ekran Kartı": "GPU",
    "Fan": "Fan",
    "Vida": "Screw",
    "Küçük Tornavida": "Small Screwdriver",
    "Büyük Tornavida": "Big Screwdriver",
    "Fan Konnektörü": "Fan Connector",
    "VGA Konnektörü": "VGA Connector",
}

HOI_VERBS = [
    "stabilize",
    "hold",
    "use",
    "idle",
]

HOI_CLIP_VERBS = [
    "unscrew",
    "screw",
    "remove",
    "insert",
    "plug",
    "unplug",
    "align",
    "lift",
    "press",
    "idle",
]

HAND_CROP_SIZE = (256, 256)
PINCH_CROP_SIZE = (64, 64)
GPU_CROP_SIZE = (128, 64)
HAND_MASK_SIZE = (256, 256)
HAND_BBOX_PADDING = 0.20

DATASET_ROOT = os.getenv("DATASET_ROOT", "dataset_v2")
SRC_LS_ROOT = "src_ls"

import json
PROJECT_CONFIG = {}
config_path = os.path.join(DATASET_ROOT, "config.json")
if os.path.exists(config_path):
    try:
        with open(config_path, 'r') as f:
            PROJECT_CONFIG = json.load(f)
        
        objs = None
        if "objects" in PROJECT_CONFIG.get("classes_and_mapping", {}):
            objs = PROJECT_CONFIG["classes_and_mapping"]["objects"]
        elif "objects" in PROJECT_CONFIG:
            objs = PROJECT_CONFIG["objects"]
            
        if isinstance(objs, list):
            yolo_classes = []
            ls_label_map = {}
            active_mappings = []
            max_counts = []
            dino_prompt_set = set()
            hand_class = "Hand"
            obj_weights = ["none:0.8"]
            
            for obj in objs:
                label = obj.get("yolo_label")
                if label:
                    yolo_classes.append(label)
                    ls_name = obj.get("ls_name")
                    if ls_name: ls_label_map[ls_name] = label
                    active_name = obj.get("active_name")
                    if active_name: active_mappings.append(f"{label}->{active_name}")
                    max_count = obj.get("max_count")
                    if max_count: max_counts.append(f"{label}->{max_count}")
                    for w in obj.get("dino_words", "").split(","):
                        if w.strip(): dino_prompt_set.add(w.strip())
                    if obj.get("hand"): hand_class = label
                    
                    weight = obj.get("weight")
                    if weight is not None:
                        obj_weights.append(f"{label}:{weight}")
            
            verb_weights = []
            ls_verb_map = {}
            verbs = PROJECT_CONFIG.get("classes_and_mapping", {}).get("verbs", [])
            if isinstance(verbs, list):
                for v in verbs:
                    if "weight" in v:
                        verb_weights.append(str(v["weight"]))
                    if "name" in v and "ls_name" in v:
                        ls_verb_map[v["ls_name"]] = v["name"]
            
            scenarios = PROJECT_CONFIG.get("classes_and_mapping", {}).get("scenarios", [])

            derived = {
                "yolo_classes": ", ".join(yolo_classes),
                "target_classes": yolo_classes,
                "ls_label_map": ls_label_map,
                "ls_reverse_map": {v: k for k, v in ls_label_map.items()},
                "ls_verb_map": ls_verb_map,
                "active_object_mappings": ", ".join(active_mappings),
                "max_counts": ", ".join(max_counts),
                "dino_prompt": ", ".join(sorted(list(dino_prompt_set))),
                "hand_class_name": hand_class,
                "hoi_obj_weights": ", ".join(obj_weights) if len(obj_weights) > 1 else None,
                "hoi_verb_weights": ", ".join(verb_weights) if verb_weights else None,
                "scenarios_list": scenarios
            }
            for k, v in derived.items():
                if v is not None and k not in PROJECT_CONFIG: PROJECT_CONFIG[k] = v
    except:
        pass

def cfg_get(key, default=None):
    if key in PROJECT_CONFIG:
        return PROJECT_CONFIG[key]
    sections = [
        "project_info", "classes_and_mapping", 
        "pipeline_settings", "label_studio_settings", 
        "hoi_hyperparameters", "status"
    ]
    for section in sections:
        if isinstance(PROJECT_CONFIG.get(section), dict) and key in PROJECT_CONFIG[section]:
            return PROJECT_CONFIG[section][key]
    return default

TEMPORAL_WINDOW = int(cfg_get("hoi_temporal_window", 15))
NEIGHBOR_RANGE = int(cfg_get("neighbor_range", NEIGHBOR_RANGE))

HOI_EXTRACTION_FPS = int(cfg_get("hoi_extraction_fps", 0))
HOI_TRAIN_FPS = int(cfg_get("hoi_train_fps", 15))

HOI_FEATURES = [f.strip() for f in cfg_get("hoi_features", "kp, bbox").split(",") if f.strip()]
HOI_BBOX_DIM = int(cfg_get("hoi_bbox_dim", 32))
HOI_IMG_SIZE = int(cfg_get("hoi_img_size", 64))
HOI_EPOCHS = int(cfg_get("hoi_epochs", 10))
HOI_BATCH_SIZE = int(cfg_get("hoi_batch_size", 32))
HOI_LR = float(cfg_get("hoi_lr", 0.0001))

_verb_weights_raw = cfg_get("hoi_verb_weights", "1.0, 1.2, 1.0, 1.0")
HOI_VERB_WEIGHTS = [float(w.strip()) for w in _verb_weights_raw.split(",") if w.strip()]

_obj_weights_raw = cfg_get("hoi_obj_weights", "none:0.8, Small Screwdriver:0.8, Big Screwdriver:0.8, Fan:1.5, GPU:2.5, Fan Connector:4.0, VGA Connector:4.0")
HOI_OBJ_WEIGHTS = {}
for item in _obj_weights_raw.split(","):
    if ":" in item:
        k, v = item.split(":")
        HOI_OBJ_WEIGHTS[k.strip()] = float(v.strip())

HOI_SPLIT_MODE = cfg_get("hoi_split_mode", "cycle_count")
HOI_SPLIT_1 = float(cfg_get("hoi_split_1", 0))
HOI_SPLIT_2 = float(cfg_get("hoi_split_2", 0))
HOI_SPLIT_3 = float(cfg_get("hoi_split_3", 0))

MEDIAPIPE_NUM_KEYPOINTS = 21

RIGHT_HAND_COLOR = (0, 0, 255)
LEFT_HAND_COLOR = (255, 0, 0)

TRAIN_VIDEOS = [0, 1, 2, 3]
VAL_VIDEOS = [4]
TEST_VIDEOS = [5]

LABEL_STUDIO_URL = os.getenv("LABEL_STUDIO_URL", "http://localhost:8888")
DINO_BACKEND_PORT = int(os.getenv("DINO_BACKEND_PORT", "9090"))
YOLO_BACKEND_PORT = int(os.getenv("HOI_BACKEND_PORT", "9091"))
FRAME_MODEL_PORT = int(os.getenv("FRAME_MODEL_PORT", "9092"))
CLIP_MODEL_PORT = int(os.getenv("CLIP_MODEL_PORT", "9093"))

DIRS = {
    "raw_video":        f"{DATASET_ROOT}/1_raw_video",
    "all_frames":       f"{DATASET_ROOT}/2_1_all_frames",
    "all_clips":        f"{DATASET_ROOT}/2_2_all_clips",
    "yolo_train_sampled": f"{DATASET_ROOT}/3_1_1_sampled_frames_for_yolo_train",
    "yolo_train_gt":      f"{DATASET_ROOT}/3_1_2_ground_truth_for_yolo_train",
    "model_train_sampled":f"{DATASET_ROOT}/3_2_1_sampled_and_painted_frames_for_model_train",
    "model_train_gt":     f"{DATASET_ROOT}/3_2_2_ground_truth_for_model_train",
    "bboxes_keypoints_json": f"{DATASET_ROOT}/4_1_bboxes_keypoints",
    "hand_crops":       f"{DATASET_ROOT}/4_2_hand_crops",
    "hand_masks":       f"{DATASET_ROOT}/4_3_hand_masks",
    "pinch_crops":      f"{DATASET_ROOT}/4_4_pinch_crops",
    "gpu_crops":        f"{DATASET_ROOT}/4_5_gpu_crops",
    "yolo_models":      f"{DATASET_ROOT}/t1_yolo_models",
    "hoi_models":       f"{DATASET_ROOT}/t2_hoi_models",
    "used_models":      "used_models",
    "zip_files":        f"{DATASET_ROOT}/z1_zip_folders",
    "ls_scripts":       f"{SRC_LS_ROOT}/scripts",
    "ls_models_dino":   f"{DATASET_ROOT}/t3_dino_models",
    "ls_models_yolo":   f"{DATASET_ROOT}/t1_yolo_models",
    "ls_models_frame":  f"{DATASET_ROOT}/t2_hoi_models",
    "ls_models_clip":   f"{DATASET_ROOT}/t4_clip_models",
}

if cfg_get("target_classes"):
    YOLO_CLASSES = cfg_get("target_classes")
elif cfg_get("yolo_classes"):
    YOLO_CLASSES = [c.strip() for c in cfg_get("yolo_classes").split(",")]
else:
    YOLO_CLASSES = YOLO_CLASSES_V1

if cfg_get("ls_label_map"):
    YOLO_LABEL_MAP = cfg_get("ls_label_map")

VERB_LABEL_MAP = cfg_get("ls_verb_map", {})

verbs_cfg = cfg_get("verbs")
if isinstance(verbs_cfg, list) and len(verbs_cfg) > 0 and isinstance(verbs_cfg[0], dict):
    HOI_VERBS = [v.get("name") for v in verbs_cfg if v.get("name")]
elif isinstance(verbs_cfg, dict):
    HOI_VERBS = list(verbs_cfg.keys())
elif isinstance(verbs_cfg, list):
    HOI_VERBS = verbs_cfg
elif isinstance(verbs_cfg, str):
    HOI_VERBS = [v.strip() for v in verbs_cfg.split(",")]
else:
    HOI_VERBS = [
        "stabilize",
        "hold",
        "use",
        "idle",
        "out_of_frame",
    ]

def get_max_counts():
    counts = {}
    objs = cfg_get("objects")
    if isinstance(objs, list):
        for obj in objs:
            label = obj.get("yolo_label")
            if label:
                counts[label] = int(obj.get("max_count", 1))

    if not counts:
        for row in cfg_get("config_rows", []):
            label = row.get("yolo_label")
            if label:
                counts[label] = int(row.get("max_count", 1))
    
    if not counts and cfg_get("max_counts"):
        max_counts_str = cfg_get("max_counts")
        for item in max_counts_str.split(","):
            if "->" in item:
                k, v = item.split("->")
                counts[k.strip()] = int(v.strip())
                
    for c in YOLO_CLASSES:
        if c not in counts:
            counts[c] = 2 if c.lower() == "hand" else 1
            
    return counts

def is_hand_class(class_name):
    objs = cfg_get("objects")
    if isinstance(objs, list):
        for obj in objs:
            if obj.get("yolo_label").lower() == class_name.lower():
                return obj.get("hand", False)

    hand_class = cfg_get("hand_class_name", "Hand")
    return class_name.lower() == hand_class.lower()

def should_gen_hoi_crop(class_name):
    objs = cfg_get("objects")
    if isinstance(objs, list):
        for obj in objs:
            if obj.get("yolo_label").lower() == class_name.lower():
                return obj.get("hoi_crop", False)

    for row in cfg_get("config_rows", []):
        if row.get("yolo_label").lower() == class_name.lower():
            return row.get("has_hoi_crop", False)
    
    if class_name.lower() == "gpu": return True
    if class_name.lower() == "hand": return True
    return False
