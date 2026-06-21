
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import glob
import json
from tqdm import tqdm
from PIL import Image
import torchvision.transforms as transforms
from sklearn.metrics import f1_score, average_precision_score, classification_report

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.common.config import (
    DIRS, HOI_VERBS, YOLO_CLASSES, TEMPORAL_WINDOW, 
    MEDIAPIPE_NUM_KEYPOINTS, RESOLUTION, HAND_MASK_SIZE, 
    HOI_EXTRACTION_FPS, HOI_TRAIN_FPS,
    HOI_FEATURES, HOI_BBOX_DIM, HOI_IMG_SIZE,
    HOI_EPOCHS, HOI_BATCH_SIZE, HOI_LR,
    HOI_VERB_WEIGHTS, HOI_OBJ_WEIGHTS,
    HOI_SPLIT_MODE, HOI_SPLIT_1, HOI_SPLIT_2, HOI_SPLIT_3,
    TRAIN_VIDEOS, VAL_VIDEOS, TEST_VIDEOS,
    get_max_counts
)

VERB_TO_IDX = {v: i for i, v in enumerate(HOI_VERBS)}
OBJ_CLASSES = ["none"] + [c for c in YOLO_CLASSES if c.lower() != "hand"]
OBJ_TO_IDX = {o: i for i, o in enumerate(OBJ_CLASSES)}

_counts = get_max_counts()
SPATIAL_SLOTS = []
for obj_cls in [c for c in YOLO_CLASSES if c.lower() != "hand"]:
    mc = _counts.get(obj_cls, 1)
    for i in range(mc):
        SPATIAL_SLOTS.append((obj_cls, i))

SPATIAL_OBJ_COUNT = len(SPATIAL_SLOTS)
SPATIAL_FEAT_DIM = 7
SPATIAL_INPUT_DIM = SPATIAL_OBJ_COUNT * SPATIAL_FEAT_DIM

def get_class_weights(classes, weight_dict, default_weight=1.0):
    weights = torch.ones(len(classes), dtype=torch.float32)
    lower_to_orig = {c.lower(): c for c in classes}
    
    for key, weight in weight_dict.items():
        k_low = key.lower()
        if k_low in lower_to_orig:
            orig_key = lower_to_orig[k_low]
            weights[OBJ_TO_IDX[orig_key]] = weight
            
    return weights

class MaskEncoder(nn.Module):
    def __init__(self, out_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, out_dim),
            nn.ReLU()
        )
    def forward(self, x):
        return self.net(x)

import time

class HOIExperimentDataset(Dataset):
    def __init__(self, label_files, config=None, temporal_window=TEMPORAL_WINDOW, img_size=64, use_cache=True):
        self.label_files = label_files
        self.config = config if config is not None else ["kp", "bbox", "spatial", "hc", "mask", "pinch", "gpu"]
        self.temporal_window = temporal_window
        self.img_size = img_size 
        self.use_cache = use_cache
        self.feature_cache = {}
        
        self.getitem_times = []
        self.load_light_times = []
        self.load_heavy_times = []

        self.video_frames = {}
        for f in label_files:
            with open(f, 'r') as jf: data = json.load(jf)
            vid = data['video_id']
            if vid not in self.video_frames: self.video_frames[vid] = []
            self.video_frames[vid].append((data['frame_number'], f))
        
        for vid in self.video_frames:
            self.video_frames[vid].sort()
            
        self.crop_transform = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.mask_transform = transforms.Compose([
            transforms.Resize(HAND_MASK_SIZE),
            transforms.ToTensor()
        ])

        if self.use_cache:
            print(f"Pre-caching features for {len(label_files)} files...")
            for f in tqdm(label_files, desc="Caching"):
                with open(f, 'r') as jf: l_data = json.load(jf)
                vid = l_data['video_id']
                fn = l_data['frame_number']
                stem = os.path.splitext(os.path.basename(f))[0]
                self.feature_cache[(vid, fn, "left_hand")] = self.load_light_features(vid, fn, "left_hand", l_data, stem)
                self.feature_cache[(vid, fn, "right_hand")] = self.load_light_features(vid, fn, "right_hand", l_data, stem)

    def __len__(self):
        return len(self.label_files)

    def load_light_features(self, vid, frame_num, side, label_data, fname_stem):
        start_time = time.time()
        f_num_str = str(frame_num).zfill(6)
        side_short = side.split('_')[0]; side_key = side
        base_pattern = fname_stem if fname_stem else f"{vid}_{f_num_str}"
        bbox = torch.zeros(4)
        hand_data = label_data.get(side, {})
        raw_bbox = hand_data.get("bbox", [])
        hand_center = None
        if raw_bbox and len(raw_bbox) == 4:
            bbox = torch.tensor([
                raw_bbox[0]/RESOLUTION[0], raw_bbox[1]/RESOLUTION[1],
                raw_bbox[2]/RESOLUTION[0], raw_bbox[3]/RESOLUTION[1]
            ], dtype=torch.float32)
            hand_center = np.array([(raw_bbox[0]+raw_bbox[2])/2, (raw_bbox[1]+raw_bbox[3])/2])
        
        spatial = torch.zeros(SPATIAL_OBJ_COUNT, SPATIAL_FEAT_DIM)
        if "spatial" in self.config and hand_center is not None:
            detections_by_class = {}
            for det in label_data.get("yolo_detections", []):
                cls = det["class"]
                if cls.lower() == "hand": continue
                if cls not in detections_by_class: detections_by_class[cls] = []
                b = det["bbox"]
                obj_center = np.array([(b[0]+b[2])/2, (b[1]+b[3])/2])
                diff = (obj_center - hand_center) / np.array(RESOLUTION)
                dist = np.linalg.norm(diff)
                cls_idx = OBJ_TO_IDX.get(cls, 0)
                w = (b[2] - b[0]) / RESOLUTION[0]
                h = (b[3] - b[1]) / RESOLUTION[1]
                detections_by_class[cls].append({"feat": [diff[0], diff[1], dist, cls_idx, w, h, 1.0], "dist": dist})
            for cls in detections_by_class:
                detections_by_class[cls].sort(key=lambda x: x["dist"])
                class_slots = [i for i, (s_cls, _) in enumerate(SPATIAL_SLOTS) if s_cls == cls]
                for i, slot_idx in enumerate(class_slots):
                    if i < len(detections_by_class[cls]):
                        spatial[slot_idx] = torch.tensor(detections_by_class[cls][i]["feat"], dtype=torch.float32)
        
        kp = torch.zeros(MEDIAPIPE_NUM_KEYPOINTS * 3)
        if "kp" in self.config:
            kp_path = os.path.join(DIRS["bboxes_keypoints_json"], f"{base_pattern}.json")
            if os.path.exists(kp_path):
                with open(kp_path, 'r') as f: kp_data = json.load(f)
                kp_dict = kp_data.get("keypoints", {})
                kp_vals = kp_dict.get(side_short, [])
                if kp_vals: kp = torch.tensor(np.array(kp_vals).flatten(), dtype=torch.float32)
        self.load_light_times.append(time.time() - start_time)
        return {"bbox": bbox, "kp": kp, "spatial": spatial, "hand_center": hand_center}

    def load_heavy_features(self, vid, frame_num, side, fname_stem):
        start_time = time.time()
        f_num_str = str(frame_num).zfill(6)
        side_short = side.split('_')[0]; side_key = side
        base_pattern = fname_stem if fname_stem else f"{vid}_{f_num_str}"
        
        hc = torch.zeros(3, self.img_size, self.img_size)
        pinch = torch.zeros(3, self.img_size, self.img_size)
        mask = torch.zeros(1, *HAND_MASK_SIZE)
        gpu = torch.zeros(3, self.img_size, self.img_size)

        if "hc" in self.config:
            hc_path = os.path.join(DIRS["hand_crops"], f"{base_pattern}_{side_short}_hand.jpg")
            if os.path.exists(hc_path):
                with Image.open(hc_path) as img:
                    hc = self.crop_transform(img.convert('RGB'))

        if "pinch" in self.config:
            pinch_path = os.path.join(DIRS["pinch_crops"], f"{base_pattern}_{side_short}_pinch.jpg")
            if os.path.exists(pinch_path):
                with Image.open(pinch_path) as img:
                    pinch = self.crop_transform(img.convert('RGB'))

        if "mask" in self.config:
            mask_path = os.path.join(DIRS["hand_masks"], f"{base_pattern}_{side_short}_mask.png")
            if os.path.exists(mask_path):
                with Image.open(mask_path) as img:
                    mask = self.mask_transform(img.convert('L'))

        if "gpu" in self.config:
            gpu_path = os.path.join(DIRS["gpu_crops"], f"{base_pattern}_gpu.jpg")
            if os.path.exists(gpu_path):
                with Image.open(gpu_path) as img:
                    gpu = self.crop_transform(img.convert('RGB'))

        self.load_heavy_times.append(time.time() - start_time)
        return {"hc": hc, "mask": mask, "gpu": gpu, "pinch": pinch}

    def __getitem__(self, idx):
        start_time = time.time()
        label_file = self.label_files[idx]
        with open(label_file, 'r') as f: label_data = json.load(f)
        vid = label_data['video_id']
        target_f_num = label_data['frame_number']
        frames = self.video_frames[vid]
        f_idx = next(i for i, (fn, _) in enumerate(frames) if fn == target_f_num)
        effective_ext_fps = HOI_EXTRACTION_FPS if HOI_EXTRACTION_FPS > 0 else 30
        train_stride = max(1, round(effective_ext_fps / HOI_TRAIN_FPS)) if effective_ext_fps > HOI_TRAIN_FPS else 1
        seq = {k: [] for k in ["l_bbox", "l_kp", "l_hc", "l_mask", "l_pinch", "l_spatial", "r_bbox", "r_kp", "r_hc", "r_mask", "r_pinch", "r_spatial", "gpu"]}
        indices = [f_idx - i * train_stride for i in range(self.temporal_window)][::-1]
        for i in indices:
            if i >= 0:
                fn, fn_path = frames[i]
                curr_stem = os.path.splitext(os.path.basename(fn_path))[0]
                if self.use_cache and (vid, fn, "left_hand") in self.feature_cache:
                    feat_l = self.feature_cache[(vid, fn, "left_hand")].copy()
                    feat_r = self.feature_cache[(vid, fn, "right_hand")].copy()
                else:
                    with open(fn_path, 'r') as f: l_data = json.load(f)
                    feat_l = self.load_light_features(vid, fn, "left_hand", l_data, curr_stem)
                    feat_r = self.load_light_features(vid, fn, "right_hand", l_data, curr_stem)
                heavy_l = self.load_heavy_features(vid, fn, "left_hand", curr_stem)
                heavy_r = self.load_heavy_features(vid, fn, "right_hand", curr_stem)
                feat_l.update(heavy_l)
                feat_r.update(heavy_r)
                for k in ["bbox", "kp", "spatial", "hc", "mask", "pinch"]:
                    seq[f"l_{k}"].append(feat_l[k])
                    seq[f"r_{k}"].append(feat_r[k])
                seq["gpu"].append(feat_l["gpu"])
            else:
                for k in seq:
                    if any(x in k for x in ["hc", "gpu", "pinch"]): pad = torch.zeros(3, self.img_size, self.img_size)
                    elif "mask" in k: pad = torch.zeros(1, *HAND_MASK_SIZE)
                    elif "kp" in k: pad = torch.zeros(MEDIAPIPE_NUM_KEYPOINTS * 3)
                    elif "spatial" in k: pad = torch.zeros(SPATIAL_OBJ_COUNT, SPATIAL_FEAT_DIM)
                    else: pad = torch.zeros(4)
                    seq[k].append(pad)
        for k in seq: seq[k] = torch.stack(seq[k])
        targets = {
            "l_verb": torch.tensor(VERB_TO_IDX.get(label_data.get("left_hand", {}).get("verb", "idle").replace("out_of_frame", "idle"), VERB_TO_IDX["idle"])),
            "l_obj": torch.tensor(OBJ_TO_IDX.get(label_data.get("left_hand", {}).get("object", "none"), OBJ_TO_IDX["none"])),
            "r_verb": torch.tensor(VERB_TO_IDX.get(label_data.get("right_hand", {}).get("verb", "idle").replace("out_of_frame", "idle"), VERB_TO_IDX["idle"])),
            "r_obj": torch.tensor(OBJ_TO_IDX.get(label_data.get("right_hand", {}).get("object", "none"), OBJ_TO_IDX["none"]))
        }
        self.getitem_times.append(time.time() - start_time)
        return seq, targets

class HOIExperimentModel(nn.Module):
    def __init__(self, config, num_verbs=len(HOI_VERBS), num_objs=len(OBJ_CLASSES), bbox_dim=32, img_size=64):
        super().__init__()
        self.config = config
        self.img_size = img_size
        
        from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
        self.vis_backbone = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
        self.vis_backbone.classifier = nn.Identity()
        
        self.kp_enc = nn.Linear(MEDIAPIPE_NUM_KEYPOINTS * 3, 128)
        
        if bbox_dim > 32:
            self.bbox_enc = nn.Sequential(
                nn.Linear(4, bbox_dim),
                nn.ReLU(),
                nn.Linear(bbox_dim, bbox_dim),
                nn.ReLU()
            )
        else:
            self.bbox_enc = nn.Linear(4, bbox_dim)
            
        self.mask_enc = MaskEncoder(out_dim=512)
        
        self.spatial_enc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(SPATIAL_INPUT_DIM, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU()
        )
        
        d_model = 0
        if "kp" in config: d_model += 128 * 2
        if "bbox" in config: d_model += bbox_dim * 2
        if "hc" in config: d_model += 576 * 2
        if "pinch" in config: d_model += 576 * 2
        if "mask" in config: d_model += 512 * 2
        if "spatial" in config: d_model += 256 * 2
        if "gpu" in config: d_model += 576
        
        self.d_model = d_model
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=8, batch_first=True, dim_feedforward=512)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        self.l_verb_head = nn.Sequential(nn.Linear(d_model, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, num_verbs))
        self.l_obj_head  = nn.Sequential(nn.Linear(d_model, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, num_objs))
        self.r_verb_head = nn.Sequential(nn.Linear(d_model, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, num_verbs))
        self.r_obj_head  = nn.Sequential(nn.Linear(d_model, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, num_objs))

    def forward(self, seq_dict):
        any_key = next(k for k in seq_dict)
        batch_size, seq_len = seq_dict[any_key].shape[0], seq_dict[any_key].shape[1]
        
        feats = []
        
        def encode_vis(key):
            img_seq = seq_dict[key]
            img_flat = img_seq.view(batch_size * seq_len, 3, self.img_size, self.img_size)
            v_feat = self.vis_backbone(img_flat).view(batch_size, seq_len, -1)
            return v_feat

        for p in ["l", "r"]:
            if "kp" in self.config: feats.append(self.kp_enc(seq_dict[f"{p}_kp"]))
            if "bbox" in self.config: feats.append(self.bbox_enc(seq_dict[f"{p}_bbox"]))
            if "spatial" in self.config:
                s_flat = seq_dict[f"{p}_spatial"].view(batch_size * seq_len, SPATIAL_INPUT_DIM)
                feats.append(self.spatial_enc(s_flat).view(batch_size, seq_len, -1))
            if "mask" in self.config:
                m_flat = seq_dict[f"{p}_mask"].view(batch_size * seq_len, 1, 256, 256)
                feats.append(self.mask_enc(m_flat).view(batch_size, seq_len, -1))
            if "hc" in self.config: feats.append(encode_vis(f"{p}_hc"))
            if "pinch" in self.config: feats.append(encode_vis(f"{p}_pinch"))

        if "gpu" in self.config: feats.append(encode_vis("gpu"))
                
        combined = torch.cat(feats, dim=-1)
        out = self.transformer(combined)[:, -1, :]
        
        return (self.l_verb_head(out), self.l_obj_head(out), 
                self.r_verb_head(out), self.r_obj_head(out))

def print_split_visual(train_n, val_n, test_n):
    total = train_n + val_n + test_n
    if total == 0: return
    
    p_train = (train_n / total) * 100
    p_val = (val_n / total) * 100
    p_test = (test_n / total) * 100
    
    width = 50
    b_train = int(width * train_n / total)
    b_val = int(width * val_n / total)
    b_test = int(width * test_n / total)
    
    remainder = width - (b_train + b_val + b_test)
    b_train += remainder
        
    print("\n" + "="*60)
    print("DATASET SPLIT VISUALIZATION")
    print("="*60)
    print(f"TRAIN: [{ '█' * b_train }{ ' ' * (width - b_train) }] {p_train:5.1f}% ({train_n})")
    print(f"VAL:   [{ '█' * b_val   }{ ' ' * (width - b_val)   }] {p_val:5.1f}% ({val_n})")
    print(f"TEST:  [{ '█' * b_test  }{ ' ' * (width - b_test)  }] {p_test:5.1f}% ({test_n})")
    print("="*60 + "\n")

def calculate_metrics(y_true, y_score, num_classes):
    y_pred = np.argmax(y_score, axis=1)
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    
    y_true_oh = np.eye(num_classes)[y_true]
    y_prob = torch.softmax(torch.tensor(y_score), dim=1).numpy()
    
    valid_cols = np.where(y_true_oh.sum(axis=0) > 0)[0]
    if len(valid_cols) > 0:
        mAP = average_precision_score(y_true_oh[:, valid_cols], y_prob[:, valid_cols], average='macro')
    else:
        mAP = 0.0
        
    return f1, mAP

def run_experiment(name, config_list, bbox_dim=HOI_BBOX_DIM, img_size=HOI_IMG_SIZE, epochs=10, batch_size=None, temporal_window=TEMPORAL_WINDOW, lr=HOI_LR, effective_batch_size=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if batch_size is None or batch_size == 0:
        batch_size = HOI_BATCH_SIZE
        if batch_size == 0:
            batch_size = 16 if img_size >= 256 else 32

    accum_steps = 1
    if effective_batch_size and effective_batch_size > batch_size:
        accum_steps = max(1, effective_batch_size // batch_size)
            
    print(f"\n>>> Starting HOI Training: {name}")
    print(f"    Config: {config_list} | BBox: {bbox_dim} | Img: {img_size}")
    print(f"    Batch: {batch_size} | Effective Batch: {batch_size * accum_steps} (Accum: {accum_steps})")
    print(f"    Window: {temporal_window} | LR: {lr}")
    
    label_files = sorted(glob.glob(os.path.join(DIRS["model_train_gt"], "*.json")))
    train_files, val_files, test_files = [], [], []
    
    if (HOI_SPLIT_MODE == "video_count"):
        vids = sorted(list(set(int(os.path.basename(f).split('_')[0]) for f in label_files)))
        n_train = int(HOI_SPLIT_1)
        n_val = int(HOI_SPLIT_2)
        
        train_vids = set(vids[:n_train])
        val_vids = set(vids[n_train:n_train+n_val])
        test_vids = set(vids[n_train+n_val:])
        
        for f in label_files:
            vid_id = int(os.path.basename(f).split('_')[0])
            if vid_id in val_vids: val_files.append(f)
            elif vid_id in test_vids: test_files.append(f)
            else: train_files.append(f)
            
    elif HOI_SPLIT_MODE == "cycle_percentage":
        cycles = sorted(list(set((os.path.basename(f).split('_')[0], os.path.basename(f).split('_')[1]) for f in label_files)))
        num_cycles = len(cycles)
        n_train = int(num_cycles * HOI_SPLIT_1 / 100)
        n_val = int(num_cycles * HOI_SPLIT_2 / 100)
        
        train_cycles = set(cycles[:n_train])
        val_cycles = set(cycles[n_train:n_train+n_val])
        test_cycles = set(cycles[n_train+n_val:])
        
        for f in label_files:
            parts = os.path.basename(f).split('_')
            key = (parts[0], parts[1])
            if key in val_cycles: val_files.append(f)
            elif key in test_cycles: test_files.append(f)
            else: train_files.append(f)
            
    elif HOI_SPLIT_MODE == "cycle_count":
        cycles = sorted(list(set((os.path.basename(f).split('_')[0], os.path.basename(f).split('_')[1]) for f in label_files)))
        n_train = int(HOI_SPLIT_1)
        n_val = int(HOI_SPLIT_2)
        
        train_cycles = set(cycles[:n_train])
        val_cycles = set(cycles[n_train:n_train+n_val])
        test_cycles = set(cycles[n_train+n_val:])
        
        for f in label_files:
            parts = os.path.basename(f).split('_')
            key = (parts[0], parts[1])
            if key in val_cycles: val_files.append(f)
            elif key in test_cycles: test_files.append(f)
            else: train_files.append(f)
    else:
        for f in label_files:
            try:
                vid_id = int(os.path.basename(f).split('_')[0])
                if vid_id in VAL_VIDEOS:
                    val_files.append(f)
                elif vid_id in TEST_VIDEOS:
                    test_files.append(f)
                else:
                    train_files.append(f)
            except:
                train_files.append(f)
    
    print_split_visual(len(train_files), len(val_files), len(test_files))
    
    train_ds = HOIExperimentDataset(train_files, config=config_list, img_size=img_size, temporal_window=temporal_window)
    val_ds = HOIExperimentDataset(val_files, config=config_list, img_size=img_size, temporal_window=temporal_window)
    
    if batch_size is None or batch_size == 0:
        batch_size = HOI_BATCH_SIZE
        if batch_size == 0:
            batch_size = 16 if img_size >= 256 else 32
        
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, 
        num_workers=2, pin_memory=True, persistent_workers=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, 
        num_workers=2, pin_memory=True, persistent_workers=True
    )
    
    model = HOIExperimentModel(config_list, bbox_dim=bbox_dim, img_size=img_size).to(device)
    
    v_weights = torch.tensor(HOI_VERB_WEIGHTS, dtype=torch.float32).to(device)
    o_weights = get_class_weights(OBJ_CLASSES, HOI_OBJ_WEIGHTS).to(device)
    
    print(f"  [DEBUG] Applied Verb Weights: {v_weights.cpu().tolist()}")
    print(f"  [DEBUG] Applied Obj Weights:  {dict(zip(OBJ_CLASSES, o_weights.cpu().tolist()))}")
    
    criterion_v = nn.CrossEntropyLoss(weight=v_weights)
    criterion_o = nn.CrossEntropyLoss(weight=o_weights)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)
    
    best_v_f1 = 0.0
    model_dir = os.path.join(DIRS["hoi_models"], name)
    os.makedirs(model_dir, exist_ok=True)
    save_path = os.path.join(model_dir, f"{name}.pt")

    epoch_metrics = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        pbar = tqdm(train_loader, desc=f"Ep {epoch+1}", leave=False)
        optimizer.zero_grad()
        
        batch_times = []
        forward_times = []
        backward_times = []
        
        epoch_start = time.time()
        for i, (seq, targets) in enumerate(pbar):
            batch_start = time.time()
            for k in seq: seq[k] = seq[k].to(device)
            for k in targets: targets[k] = targets[k].to(device)
            
            fwd_start = time.time()
            p_lv, p_lo, p_rv, p_ro = model(seq)
            forward_times.append(time.time() - fwd_start)
            
            loss = (criterion_v(p_lv, targets["l_verb"]) + criterion_o(p_lo, targets["l_obj"]) +
                    criterion_v(p_rv, targets["r_verb"]) + criterion_o(p_ro, targets["r_obj"])) / (4 * accum_steps)
            
            bwd_start = time.time()
            loss.backward()
            backward_times.append(time.time() - bwd_start)
            
            if epoch == 0 and i == 0:
                total_grad_norm = sum(p.grad.data.norm(2).item() for p in model.parameters() if p.grad is not None)
                print(f"  [DEBUG] Initial Grad Norm (per step): {total_grad_norm:.6f}")
            
            if (i + 1) % accum_steps == 0 or (i + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
            
            total_loss += loss.item() * accum_steps
            batch_times.append(time.time() - batch_start)
            pbar.set_postfix(loss=f"{loss.item() * accum_steps:.4f}")
        
        epoch_time = time.time() - epoch_start
        avg_loss = total_loss / len(train_loader)
        scheduler.step()
        
        samples_per_sec = (len(train_loader) * batch_size) / epoch_time
        gpu_mem = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0
        
        print(f">>> Epoch {epoch+1} Complete. Avg Loss: {avg_loss:.4f}, Samples/sec: {samples_per_sec:.2f}, GPU Mem: {gpu_mem:.2f} GB")
        
        epoch_metrics.append({
            "epoch": epoch + 1,
            "epoch_time": epoch_time,
            "samples_per_sec": samples_per_sec,
            "avg_batch_time": np.mean(batch_times),
            "avg_forward_time": np.mean(forward_times),
            "avg_backward_time": np.mean(backward_times),
            "gpu_mem_gb": gpu_mem,
            "getitem_avg": np.mean(train_ds.getitem_times) if train_ds.getitem_times else 0,
            "load_light_avg": np.mean(train_ds.load_light_times) if train_ds.load_light_times else 0,
            "load_heavy_avg": np.mean(train_ds.load_heavy_times) if train_ds.load_heavy_times else 0
        })
        
        if epoch == 0:
            benchmark = {
                "epoch_time_sec": epoch_time,
                "samples_per_sec": samples_per_sec,
                "gpu_memory_gb": gpu_mem,
                "avg_batch_time": np.mean(batch_times),
                "avg_forward_time": np.mean(forward_times),
                "avg_backward_time": np.mean(backward_times),
                "getitem_avg": np.mean(train_ds.getitem_times) if train_ds.getitem_times else 0,
                "load_light_avg": np.mean(train_ds.load_light_times) if train_ds.load_light_times else 0,
                "load_heavy_avg": np.mean(train_ds.load_heavy_times) if train_ds.load_heavy_times else 0
            }
            with open("benchmark_before.json", 'w') as f:
                json.dump(benchmark, f, indent=4)
            print(">>> Saved benchmark_before.json")

        model.eval()

        all_pred_v, all_pred_o, all_true_v, all_true_o = [], [], [], []
        with torch.no_grad():
            for seq, targets in val_loader:
                for k in seq: seq[k] = seq[k].to(device)
                p_lv, p_lo, p_rv, p_ro = model(seq)
                
                all_pred_v.extend([p_lv.cpu().numpy(), p_rv.cpu().numpy()])
                all_pred_o.extend([p_lo.cpu().numpy(), p_ro.cpu().numpy()])
                all_true_v.extend([targets["l_verb"].numpy(), targets["r_verb"].numpy()])
                all_true_o.extend([targets["l_obj"].numpy(), targets["r_obj"].numpy()])
        
        all_pred_v = np.vstack(all_pred_v); all_pred_o = np.vstack(all_pred_o)
        all_true_v = np.concatenate(all_true_v); all_true_o = np.concatenate(all_true_o)
        
        first_5_v = np.argmax(all_pred_v[:5], axis=1)
        print(f"  [DEBUG] Ep {epoch+1} First 5 Val Preds (L, R mixed): {first_5_v}")
        if epoch == 0:
            unique_v, counts_v = np.unique(all_true_v, return_counts=True)
            unique_o, counts_o = np.unique(all_true_o, return_counts=True)
            print(f"  [DEBUG] Val Labels - Verbs: {dict(zip(unique_v, counts_v))}")
            print(f"  [DEBUG] Val Labels - Objs:  {dict(zip(unique_o, counts_o))}")

        v_f1, v_map = calculate_metrics(all_true_v, all_pred_v, len(HOI_VERBS))
        o_f1, o_map = calculate_metrics(all_true_o, all_pred_o, len(OBJ_CLASSES))
        v_acc = (np.argmax(all_pred_v, axis=1) == all_true_v).mean()
        o_acc = (np.argmax(all_pred_o, axis=1) == all_true_o).mean()
        print(f"Epoch {epoch+1}: Val Verb Acc: {v_acc:.4f}, Obj Acc: {o_acc:.4f} | Verb F1: {v_f1:.4f}, Obj F1: {o_f1:.4f} | Mean mAP: {(v_map+o_map)/2:.4f}")
        
        if v_f1 > best_v_f1:
            best_v_f1 = v_f1
            torch.save(model.state_dict(), save_path)
            
            print(f"\n  [BEST MODEL] Detailed Validation Report (Epoch {epoch+1}):")
            print("  " + "-"*30)
            y_pv = np.argmax(all_pred_v, axis=1)
            y_po = np.argmax(all_pred_o, axis=1)
            print("  VERBS:\n", classification_report(all_true_v, y_pv, target_names=HOI_VERBS, labels=range(len(HOI_VERBS)), zero_division=0))
            print("  OBJECTS:\n", classification_report(all_true_o, y_po, target_names=OBJ_CLASSES, labels=range(len(OBJ_CLASSES)), zero_division=0))
            
            arch_config = {
                "config_list": config_list, 
                "bbox_dim": bbox_dim, 
                "img_size": img_size, 
                "num_verbs": len(HOI_VERBS), 
                "num_objs": len(OBJ_CLASSES),
                "split_mode": HOI_SPLIT_MODE,
                "split_ratios": [HOI_SPLIT_1, HOI_SPLIT_2, HOI_SPLIT_3]
            }
            with open(save_path.replace(".pt", ".config"), 'w') as f: json.dump(arch_config, f, indent=4)
            
            results_data = {
                "val_verb_f1": float(v_f1),
                "val_obj_f1": float(o_f1),
                "val_verb_map": float(v_map),
                "val_obj_map": float(o_map),
                "val_verb_acc": float(v_acc),
                "val_obj_acc": float(o_acc),
                "epoch": epoch + 1,
                "val_report_verbs": classification_report(all_true_v, y_pv, target_names=HOI_VERBS, labels=range(len(HOI_VERBS)), output_dict=True, zero_division=0),
                "val_report_objs": classification_report(all_true_o, y_po, target_names=OBJ_CLASSES, labels=range(len(OBJ_CLASSES)), output_dict=True, zero_division=0)
            }
            with open(save_path.replace(".pt", ".results"), 'w') as f: json.dump(results_data, f, indent=4)
            print(f"  --> Saved new best model and results to {save_path}")
    
    if test_files:
        print("\n>>> Final Evaluation on TEST SET...")
        model.load_state_dict(torch.load(save_path))
        test_loader = DataLoader(HOIExperimentDataset(test_files, config=config_list, img_size=img_size), batch_size=batch_size, shuffle=False, num_workers=0)
        all_pred_v, all_pred_o, all_true_v, all_true_o = [], [], [], []
        with torch.no_grad():
            for seq, targets in tqdm(test_loader, desc="Testing"):
                for k in seq: seq[k] = seq[k].to(device)
                p_lv, p_lo, p_rv, p_ro = model(seq)
                all_pred_v.extend([p_lv.cpu().numpy(), p_rv.cpu().numpy()])
                all_pred_o.extend([p_lo.cpu().numpy(), p_ro.cpu().numpy()])
                all_true_v.extend([targets["l_verb"].numpy(), targets["r_verb"].numpy()])
                all_true_o.extend([targets["l_obj"].numpy(), targets["r_obj"].numpy()])
        
        all_pred_v = np.vstack(all_pred_v); all_pred_o = np.vstack(all_pred_o)
        all_true_v = np.concatenate(all_true_v); all_true_o = np.concatenate(all_true_o)
        
        y_pred_v = np.argmax(all_pred_v, axis=1)
        y_pred_o = np.argmax(all_pred_o, axis=1)

        tv_f1, tv_map = calculate_metrics(all_true_v, all_pred_v, len(HOI_VERBS))
        to_f1, to_map = calculate_metrics(all_true_o, all_pred_o, len(OBJ_CLASSES))
        
        if os.path.exists(save_path.replace(".pt", ".results")):
            with open(save_path.replace(".pt", ".results"), 'r') as f:
                res = json.load(f)
            res.update({
                "test_verb_f1": float(tv_f1),
                "test_obj_f1": float(to_f1),
                "test_verb_map": float(tv_map),
                "test_obj_map": float(to_map),
                "test_verb_acc": float((all_true_v == y_pred_v).mean()),
                "test_obj_acc": float((all_true_o == y_pred_o).mean()),
                "test_report_verbs": classification_report(all_true_v, y_pred_v, target_names=HOI_VERBS, labels=range(len(HOI_VERBS)), output_dict=True, zero_division=0),
                "test_report_objs": classification_report(all_true_o, y_pred_o, target_names=OBJ_CLASSES, labels=range(len(OBJ_CLASSES)), output_dict=True, zero_division=0)
            })
            with open(save_path.replace(".pt", ".results"), 'w') as f: json.dump(res, f, indent=4)

        print("\n" + "="*60)
        print("TEST SET: VERB CLASSIFICATION REPORT")
        print("="*60)
        print(classification_report(all_true_v, y_pred_v, target_names=HOI_VERBS, labels=range(len(HOI_VERBS)), zero_division=0))

        print("\n" + "="*60)
        print("TEST SET: OBJECT CLASSIFICATION REPORT")
        print("="*60)
        print(classification_report(all_true_o, y_pred_o, target_names=OBJ_CLASSES, labels=range(len(OBJ_CLASSES)), zero_division=0))

        tv_f1, tv_map = calculate_metrics(all_true_v, all_pred_v, len(HOI_VERBS))
        to_f1, to_map = calculate_metrics(all_true_o, all_pred_o, len(OBJ_CLASSES))
        print(f"\nTEST RESULTS Summary: Verb F1: {tv_f1:.4f}, Obj F1: {to_f1:.4f} | mAP: {(tv_map+to_map)/2:.4f}")
        return (all_true_v == y_pred_v).mean(), (all_true_o == y_pred_o).mean(), tv_f1, to_f1, (tv_map + to_map) / 2
        
    return v_acc, o_acc, v_f1, o_f1, (v_map + o_map) / 2

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--suffix", type=str, default="user")
    parser.add_argument("--v", type=int, default=None)
    parser.add_argument("--config", type=str, default=None, help="Path to a custom .config JSON file")
    parser.add_argument("--epochs", type=int, default=HOI_EPOCHS)
    args = parser.parse_args()
    
    exp_features = HOI_FEATURES
    exp_bbox_dim = HOI_BBOX_DIM
    exp_img_size = HOI_IMG_SIZE
    exp_batch_size = HOI_BATCH_SIZE
    exp_temporal_window = TEMPORAL_WINDOW
    exp_lr = HOI_LR

    if args.config:
        if os.path.exists(args.config):
            print(f">>> Loading custom configuration from: {args.config}")
            with open(args.config, 'r') as f:
                cdata = json.load(f)
                exp_features = cdata.get("config_list", exp_features)
                exp_bbox_dim = cdata.get("bbox_dim", exp_bbox_dim)
                exp_img_size = cdata.get("img_size", exp_img_size)
                exp_batch_size = cdata.get("batch_size", exp_batch_size)
                exp_temporal_window = cdata.get("temporal_window", exp_temporal_window)
                exp_lr = cdata.get("lr", exp_lr)
        else:
            print(f"!!! Warning: Config file not found at {args.config}. Using defaults.")

    v_num = args.v
    
    if v_num is None:
        existing_versions = []
        if os.path.exists(DIRS["hoi_models"]):
            subdirs = [d for d in os.listdir(DIRS["hoi_models"]) if os.path.isdir(os.path.join(DIRS["hoi_models"], d))]
            for d in subdirs:
                if d.startswith("hoi_v"):
                    try:
                        parts = d.split("_")
                        if len(parts) >= 2 and parts[1].startswith("v"):
                            v_n = int(parts[1][1:])
                            existing_versions.append(v_n)
                    except: pass
        
        existing_models = glob.glob(os.path.join(DIRS["hoi_models"], "v*_c*_*.pt"))
        for m in existing_models:
            base = os.path.basename(m)
            try:
                parts = base.split("_")
                v_n = int(parts[0][1:])
                existing_versions.append(v_n)
            except: pass
        
        v_num = (max(existing_versions) if existing_versions else 0) + 1
    
    final_name = f"hoi_v{v_num}_{args.suffix}"
    
    v_acc, o_acc, v_f1, o_f1, mAP = run_experiment(final_name, exp_features, bbox_dim=exp_bbox_dim, img_size=exp_img_size, epochs=args.epochs, batch_size=exp_batch_size, temporal_window=exp_temporal_window, lr=exp_lr)
    
    print("\n\n" + "="*50)
    print(f"Final Results: {final_name}")
    print(f"Verb F1: {v_f1:.4f} | Obj F1: {o_f1:.4f} | mAP: {mAP:.4f}")

if __name__ == "__main__":
    main()
