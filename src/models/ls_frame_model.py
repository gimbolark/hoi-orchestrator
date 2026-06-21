import os
import json
import torch
import torch.nn as nn
import numpy as np
import glob
from PIL import Image
import torchvision.transforms as transforms
from label_studio_ml.model import LabelStudioMLBase

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.common.config import DIRS, YOLO_CLASSES, HOI_VERBS, TEMPORAL_WINDOW, MEDIAPIPE_NUM_KEYPOINTS, RESOLUTION, HAND_MASK_SIZE

VERB_TO_IDX = {v: i for i, v in enumerate(HOI_VERBS)}
OBJ_CLASSES = ["none"] + [c for c in YOLO_CLASSES if c != "hand"]
OBJ_TO_IDX = {o: i for i, o in enumerate(OBJ_CLASSES)}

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

class ResNet18CIFAR(nn.Module):
    def __init__(self, out_dim=576):
        super().__init__()
        from torchvision.models import resnet18, ResNet18_Weights
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
        backbone.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        backbone.maxpool = nn.Identity()
        self.features = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
            backbone.avgpool,
            nn.Flatten()
        )
        self.proj = nn.Linear(512, out_dim)
        
    def forward(self, x):
        return self.proj(self.features(x))

class HOIExperimentModel(nn.Module):
    def __init__(self, config, num_verbs=len(HOI_VERBS), num_objs=len(OBJ_CLASSES), bbox_dim=32, img_size=64):
        super().__init__()
        self.config = config
        self.img_size = img_size
        
        if img_size == 64:
            self.vis_backbone = ResNet18CIFAR(out_dim=576)
        else:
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
        
        d_model = 0
        if "kp" in config: d_model += 128
        if "bbox" in config: d_model += bbox_dim
        if "hc" in config: d_model += 576
        if "mask" in config: d_model += 512
        if "gpu" in config: d_model += 576
        
        self.d_model = d_model
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=8, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        self.verb_head = nn.Linear(d_model, num_verbs)
        self.obj_head = nn.Linear(d_model, num_objs)

    def forward(self, seq_dict):
        batch_size, seq_len = seq_dict["kp"].shape[0], seq_dict["kp"].shape[1]
        feats = []
        
        if "kp" in self.config: feats.append(self.kp_enc(seq_dict["kp"]))
        if "bbox" in self.config: feats.append(self.bbox_enc(seq_dict["bbox"]))
        
        if "mask" in self.config:
            m_seq = seq_dict["mask"]
            m_flat = m_seq.view(batch_size * seq_len, 1, 256, 256)
            m_feat = self.mask_enc(m_flat).view(batch_size, seq_len, -1)
            feats.append(m_feat)

        for k in ["hc", "gpu"]:
            if k in self.config:
                img_seq = seq_dict[k]
                img_flat = img_seq.view(batch_size * seq_len, 3, self.img_size, self.img_size)
                v_feat = self.vis_backbone(img_flat).view(batch_size, seq_len, -1)
                feats.append(v_feat)
                
        combined = torch.cat(feats, dim=-1)
        out = self.transformer(combined)[:, -1, :]
        return self.verb_head(out), self.obj_head(out)

class HOIFrameModel(LabelStudioMLBase):
    def __init__(self, **kwargs):
        super(HOIFrameModel, self).__init__(**kwargs)
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.config_list = ["kp", "bbox", "mask", "hc"]
        self.bbox_dim = 64
        self.img_size = 256
        self.model_path = os.path.join(DIRS["ls_models_frame"], "hoiv1", "hoiv1.pt")
        
        config_path = self.model_path.replace(".pt", ".config")
        if os.path.exists(config_path):
            try:
                with open(config_path, 'r') as f:
                    arch_config = json.load(f)
                self.config_list = arch_config.get("features", self.config_list)
                if isinstance(self.config_list, str):
                    self.config_list = [s.strip() for s in self.config_list.split(",") if s.strip()]
                self.bbox_dim = arch_config.get("bbox_dim", self.bbox_dim)
                self.img_size = arch_config.get("img_size", self.img_size)
                print(f"Loaded custom architecture from .config: features={self.config_list}, bbox_dim={self.bbox_dim}, img_size={self.img_size}")
            except Exception as e:
                print(f"Warning: Failed to load .config file: {e}")
        
        self.model = HOIExperimentModel(self.config_list, bbox_dim=self.bbox_dim, img_size=self.img_size).to(self.device)
        
        if os.path.exists(self.model_path):
            print(f"Loading HOI model from {self.model_path}...")
            self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
            self.model.eval()
            self.model_loaded = True
        else:
            print(f"Warning: HOI model not found at {self.model_path}. Running in dummy mode.")
            self.model_loaded = False
            
        self.crop_transform = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self.mask_transform = transforms.Compose([
            transforms.Resize(HAND_MASK_SIZE),
            transforms.ToTensor()
        ])

    def load_features(self, vid, frame_num, side, label_data):
        f_num_str = str(frame_num).zfill(6)
        side_short = side.split('_')[0]
        
        bbox = torch.zeros(4)
        hand_data = label_data.get(side, {})
        raw_bbox = hand_data.get("bbox", [])
        if raw_bbox and len(raw_bbox) == 4:
            bbox = torch.tensor([
                raw_bbox[0]/RESOLUTION[0], raw_bbox[1]/RESOLUTION[1],
                raw_bbox[2]/RESOLUTION[0], raw_bbox[3]/RESOLUTION[1]
            ], dtype=torch.float32)

        kp = torch.zeros(MEDIAPIPE_NUM_KEYPOINTS * 3)
        kp_path = os.path.join(DIRS["bboxes_keypoints_json"], f"{vid}_{f_num_str}.json")
        if os.path.exists(kp_path):
            with open(kp_path, 'r') as f: kp_data = json.load(f)
            kp_dict = kp_data.get("keypoints", {})
            kp_vals = kp_dict.get(side_short, [])
            if kp_vals: kp = torch.tensor(np.array(kp_vals).flatten(), dtype=torch.float32)
            
        hc_path = os.path.join(DIRS["hand_crops"], f"{vid}_{f_num_str}_{side_short}_hand.jpg")
        hc = self.crop_transform(Image.open(hc_path).convert('RGB')) if os.path.exists(hc_path) else torch.zeros(3, self.img_size, self.img_size)
        
        mask_path = os.path.join(DIRS["hand_masks"], f"{vid}_{f_num_str}_{side_short}_mask.png")
        mask = self.mask_transform(Image.open(mask_path).convert('L')) if os.path.exists(mask_path) else torch.zeros(1, *HAND_MASK_SIZE)
        
        gpu_path = os.path.join(DIRS["gpu_crops"], f"{vid}_{f_num_str}_gpu.jpg")
        gpu = self.crop_transform(Image.open(gpu_path).convert('RGB')) if os.path.exists(gpu_path) else torch.zeros(3, self.img_size, self.img_size)
            
        return {"bbox": bbox, "kp": kp, "hc": hc, "mask": mask, "gpu": gpu}

    def predict(self, tasks, **kwargs):
        if not self.model_loaded:
            return []

        results = []
        for task in tasks:
            image_url = task['data']['image']
            basename = os.path.basename(image_url)
            if '-' in basename:
                basename = "-".join(basename.split('-')[1:])
            stem = os.path.splitext(basename)[0]
            
            try:
                parts = stem.rsplit('_', 1)
                vid = parts[0]
                frame_num = int(parts[1])
            except:
                continue

            label_files = sorted(glob.glob(os.path.join(DIRS["model_train_gt"], f"{vid}*.json")))
            available_frames = []
            for lf in label_files:
                with open(lf, 'r') as f:
                    data = json.load(f)
                    available_frames.append((data['frame_number'], lf))
            available_frames.sort()
            
            f_idx = next((i for i, (fn, _) in enumerate(available_frames) if fn == frame_num), -1)
            if f_idx == -1: continue

            task_results = []
            for side in ["left_hand", "right_hand"]:
                seq = {k: [] for k in ["bbox", "kp", "hc", "mask", "gpu"]}
                for i in range(max(0, f_idx - TEMPORAL_WINDOW + 1), f_idx + 1):
                    fn, fn_path = available_frames[i]
                    with open(fn_path, 'r') as f: l_data = json.load(f)
                    feat = self.load_features(vid, fn, side, l_data)
                    for k in seq: seq[k].append(feat[k])
                
                while len(seq["bbox"]) < TEMPORAL_WINDOW:
                    for k in seq:
                        if k in ["hc", "gpu"]: pad = torch.zeros(3, self.img_size, self.img_size)
                        elif k == "mask": pad = torch.zeros(1, *HAND_MASK_SIZE)
                        elif k == "kp": pad = torch.zeros(MEDIAPIPE_NUM_KEYPOINTS * 3)
                        else: pad = torch.zeros(4)
                        seq[k].insert(0, pad)
                
                for k in seq: seq[k] = torch.stack(seq[k]).unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    pred_v, pred_o = self.model(seq)
                    verb_idx = torch.argmax(pred_v, dim=1).item()
                    obj_idx = torch.argmax(pred_o, dim=1).item()
                
                verb = HOI_VERBS[verb_idx]
                obj = OBJ_CLASSES[obj_idx]
                
                prefix = "lh" if side == "left_hand" else "rh"
                task_results.append({
                    "from_name": f"{prefix}_obj",
                    "to_name": "image",
                    "type": "choices",
                    "value": {"choices": [obj]}
                })
                task_results.append({
                    "from_name": f"{prefix}_verb",
                    "to_name": "image",
                    "type": "choices",
                    "value": {"choices": [verb]}
                })

            results.append({"result": task_results})

        return results

    def fit(self, annotations, **kwargs):
        return {"status": "not implemented"}
