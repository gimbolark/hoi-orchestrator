import argparse
import logging
import os
import sys
import time
import json
import requests
import shutil
import html
from pathlib import Path
from flask import render_template, request, redirect, url_for, jsonify, session, send_from_directory

sys.path.insert(0, str(Path(__file__).parent))

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

from label_studio_ml.api import init_app
from ml_backend import (
    YOLOBackendAll, 
    get_dashboard_stats, 
    get_available_projects, 
    sync_data_standalone,
    get_yolo_models,
    get_hoi_models,
    train_standalone,
    LAST_KNOWN_STATE,
    LOCAL_FILES_ROOT
)
from project_manager import ProjectManager
from pipeline_runner import PipelineRunner
from label_studio_sdk import Client

import collections
import random
from datetime import datetime

LOG_BUFFER = collections.deque(maxlen=100)
class MemoryHandler(logging.Handler):
    def emit(self, record):
        msg = self.format(record)
        if "[PERSISTENCE]" in msg or "[GHOST]" in msg:
            LOG_BUFFER.append(msg)

mem_handler = MemoryHandler()
mem_handler.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", "%H:%M:%S"))
logging.getLogger("ml_backend").addHandler(mem_handler)

class PollingLogFilter(logging.Filter):
    def filter(self, record):
        msg = record.getMessage()
        noisy_endpoints = [
            "/api/lks",
            "/api/logs/persistence",
            "/api/ls/webhook"
        ]
        return not any(endpoint in msg for endpoint in noisy_endpoints)

logging.getLogger("werkzeug").addFilter(PollingLogFilter())

LABEL_STUDIO_URL_PUBLIC = os.getenv("LABEL_STUDIO_URL", "http://localhost:8888").rstrip('/')
try:
    import urllib.parse
    parsed_ls = urllib.parse.urlparse(LABEL_STUDIO_URL_PUBLIC)
    LABEL_STUDIO_URL_INTERNAL = f"http://127.0.0.1:{parsed_ls.port or 8888}"
except Exception:
    LABEL_STUDIO_URL_INTERNAL = LABEL_STUDIO_URL_PUBLIC

os.environ["LABEL_STUDIO_URL"] = LABEL_STUDIO_URL_INTERNAL

app = init_app(model_class=YOLOBackendAll)
if None in app.after_request_funcs:
    app.after_request_funcs[None] = [f for f in app.after_request_funcs[None] if f.__name__ != 'log_response_info']

app.template_folder = os.path.join(os.path.dirname(__file__), 'templates')
app.static_folder = os.path.join(os.path.dirname(__file__), 'static')
app.secret_key = os.getenv("FLASK_SECRET_KEY", "super-secret-yolo-key")

STATE_FILE = os.path.join(os.path.dirname(__file__), ".web_login_state")

def get_lockout_state():
    if not os.path.exists(STATE_FILE):
        return {"failures": 0, "lockout_until": 0}
    try:
        with open(STATE_FILE, 'r') as f:
            return json.load(f)
    except:
        return {"failures": 0, "lockout_until": 0}

def save_lockout_state(state):
    with open(STATE_FILE, 'w') as f:
        json.dump(state, f)

@app.before_request
def check_auth():
    protected_prefixes = ['/dashboard', '/sync', '/train', '/api/lks']
    is_protected = any(request.path.startswith(p) for p in protected_prefixes) or request.path == '/'
    
    if is_protected and not session.get('logged_in'):
        return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    state = get_lockout_state()
    current_time = time.time()
    
    if state['lockout_until'] > current_time:
        wait_time = int(state['lockout_until'] - current_time)
        return f"Locked out. Try again in {wait_time} seconds.", 403

    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        admin_user = os.getenv("ORCHESTRATOR_ADMIN_USER", "gimbolark")
        admin_pass = os.getenv("ORCHESTRATOR_ADMIN_PASS", "6800")
        regular_user = os.getenv("ORCHESTRATOR_USER", "gimbo")
        regular_pass = os.getenv("ORCHESTRATOR_PASS", "9165")

        if username == admin_user and password == admin_pass:
            session['logged_in'] = True
            session['username'] = admin_user
            session['role'] = 'admin'
            state['failures'] = 0
            state['lockout_until'] = 0
            save_lockout_state(state)
            return redirect(url_for('dashboard'))
        elif username == regular_user and password == regular_pass:
            session['logged_in'] = True
            session['username'] = regular_user
            session['role'] = 'user'
            state['failures'] = 0
            state['lockout_until'] = 0
            save_lockout_state(state)
            return redirect(url_for('dashboard'))
        else:
            state['failures'] += 1
            if state['failures'] >= 3:
                state['lockout_until'] = current_time + 60
                state['failures'] = 0
            save_lockout_state(state)
            
            error = "Invalid credentials."
            if state['lockout_until'] > 0:
                error = "Too many failures. Locked out for 1 minute."
            
            return render_login_page(error=error)
            
    return render_login_page()

def render_login_page(error=None):
    return render_template("login.html", error=error)

@app.route('/logout')
def logout():
    session.pop('logged_in', None)
    return redirect(url_for('login'))

@app.route('/')
def index():
    return redirect(url_for('dashboard'))

@app.route('/dashboard')
def dashboard():
    from ml_backend import get_project_configs, get_user_settings, get_persistent_stats
    p_stats = get_persistent_stats()
    current_proj = p_stats.get("current_project_id", "default")
    
    stats = get_dashboard_stats(current_proj)
    projects = get_available_projects()
    models = get_yolo_models()
    hoi_models = get_hoi_models()
    lks = LAST_KNOWN_STATE
    configs = get_project_configs()
    user_settings = get_user_settings()
    current_user = session.get('username')
    role = session.get('role')
    ls_url = LABEL_STUDIO_URL_PUBLIC
    
    return render_template("dashboard.html", stats=stats, projects=projects, models=models, hoi_models=hoi_models, lks=lks, configs=configs, user_settings=user_settings, current_user=current_user, role=role, ls_url=ls_url)

@app.route('/api/lks')
def get_lks():
    return jsonify(LAST_KNOWN_STATE)

@app.route('/api/logs/persistence')
def get_persistence_logs():
    return jsonify(list(LOG_BUFFER))

@app.route('/api/update_config', methods=['POST'])
def update_config():
    if session.get('role') != 'admin':
        return jsonify({"status": "error", "message": "Unauthorized"}), 403
    
    data = request.json
    project_id = data.get('project_id')
    if not project_id:
        return jsonify({"status": "error", "message": "Missing project_id"}), 400
    
    from ml_backend import save_project_config, get_project_configs
    configs = get_project_configs()
    proj_cfg = configs.get(str(project_id), {})
    
    if 'model_mode' in data: proj_cfg['model_mode'] = data['model_mode']
    if 'dino_prompt' in data: proj_cfg['dino_prompt'] = data['dino_prompt']
    if 'selected_model' in data: proj_cfg['selected_model'] = data['selected_model']
    
    save_project_config(project_id, proj_cfg)
    return jsonify({"status": "ok"})

@app.route('/api/update_user_setting', methods=['POST'])
def update_user_setting():
    data = request.json
    target_user = data.get('username')
    
    if session.get('role') != 'admin' and session.get('username') != target_user:
        return jsonify({"status": "error", "message": "Unauthorized"}), 403
    
    from ml_backend import save_user_setting
    save_user_setting(target_user, data.get('setting'), data.get('value'))
    return jsonify({"status": "ok"})

@app.route('/sync')
def sync_project():
    project_id = request.args.get('project_id')
    if not project_id: return jsonify({"status": "error"}), 400
    
    from ml_backend import load_project_config
    cfg = load_project_config(project_id)
    ls_id = cfg.get('ls_project_id')
    if ls_id:
        ensure_ml_backend(ls_id)

    success = sync_data_standalone(project_id)
    return jsonify({"status": "ok" if success else "error"})

@app.route('/train')
def train_model():
    project_id = request.args.get('project_id')
    epochs = request.args.get('epochs', 10)
    success, result = train_standalone(project_id, epochs=epochs)
    return jsonify({"status": "ok", "version": result}) if success else jsonify({"status": "error", "reason": result})

@app.route('/api/create_project', methods=['POST'])
def create_project():
    if session.get('role') != 'admin':
        return jsonify({"status": "error", "message": "Unauthorized"}), 403
    data = request.json
    name = data.get('name')
    if not name: return jsonify({"status": "error", "message": "Name required"}), 400
    
    path = ProjectManager.create_project_folders(name)
    
    from ml_backend import save_project_config, get_project_configs
    configs = get_project_configs()
    
    if name not in configs:
        save_project_config(name, {
            "project_name": name,
            "objects": [
                {
                    "yolo_id": 0,
                    "dino_words": "hand",
                    "yolo_label": "Hand",
                    "ls_name": "El",
                    "active_name": "Hand",
                    "max_count": "2",
                    "hand": True,
                    "hoi_crop": True,
                    "weight": 1.0
                }
            ],
            "verbs": [],
            "scenarios": [],
            "max_counts": ""
        })
    
    return jsonify({"status": "ok", "path": path, "name": name})

@app.route('/api/project/select', methods=['POST'])
def api_project_select():
    data = request.json
    name = data.get('name')
    if not name: return jsonify({"status": "error"}), 400
    from ml_backend import update_project_context
    update_project_context(name)
    return jsonify({"status": "ok"})

@app.route('/api/get_projects', methods=['GET'])
def api_get_projects():
    from ml_backend import load_project_config
    folders = ProjectManager.list_projects()
    configs = {f: load_project_config(f) for f in folders}
    return jsonify({"folders": folders, "configs": configs})

@app.route('/api/save_wizard', methods=['POST'])
def save_wizard():
    if session.get('role') != 'admin':
        return jsonify({"status": "error", "message": "Unauthorized"}), 403
    data = request.json
    project_name = data.get('project_name')
    if not project_name: return jsonify({"status": "error"}), 400
    
    from ml_backend import save_project_config, load_project_config
    proj_cfg = load_project_config(project_name)
    
    proj_cfg.update(data)
    
    save_project_config(project_name, proj_cfg)
    return jsonify({"status": "ok"})

@app.route('/api/run_pipeline_step', methods=['POST'])
def run_pipeline_step():
    if session.get('role') != 'admin':
        return jsonify({"status": "error", "message": "Unauthorized"}), 403
    data = request.json
    project_name = data.get('project_name')
    step_key = data.get('step_key')
    
    if not project_name or not step_key:
        return jsonify({"status": "error", "message": "Missing project_name or step_key"}), 400
    
    STEP_TO_SCRIPT = {
        "extract_frames": "01_extract_frames_from_raw_video.py",
        "sample_yolo": "02_sample_frames_from_video_directly.py",
        "get_bboxes": "03_get_bounding_boxes_from_videos.py",
        "paint_frames": "04_paint_frames_using_trained_yolo.py",
        "generate_hand_crops": "05_generate_hand_crops.py",
        "generate_hand_keypoints": "06_generate_hand_keypoints.py",
        "generate_hand_masks": "07_generate_hand_masks.py",
        "generate_pinch_crops": "08_generate_pinch_crops.py",
        "generate_gpu_crops": "09_generate_selected_crops.py",
        "generate_zips": "10_generate_zip_files.py",
        "train_hoi": "11_train_hoi_model.py",
        "test_hoi": "13_test_hoi_model.py",
        "extract_hoi_hands": "12_extract_ls_labels.py",
        "extract_hoi_scenario": "12_extract_ls_labels.py",
        "augment_gt": "14_augment_ground_truth_with_neighbors.py"
    }

    script = STEP_TO_SCRIPT.get(step_key)
    if not script:
        return jsonify({"status": "error", "message": f"Invalid step_key: {step_key}"}), 400

    extra_env = {}
    extra_args = []
    
    from ml_backend import load_project_config
    cfg = load_project_config(project_name)
    
    painter_max = data.get("hoi_painter_max_frames") or cfg.get("hoi_painter_max_frames", 100)
    stride = data.get("hoi_painter_stride") or cfg.get("hoi_painter_stride", 30)
    extraction_limit = data.get("limit") or data.get("hoi_extraction_limit") or cfg.get("hoi_extraction_limit", 3000)

    if step_key == "sample_yolo":
        script = "02_sample_frames_from_video_directly.py"
        extra_env["TARGET_TOTAL"] = data.get("target_total", 500)
        
    if step_key == "augment_gt":
        nr = data.get("neighbor_range") or cfg.get("neighbor_range", 2)
        extra_args.extend(["--range", str(nr)])

    if step_key == "generate_gpu_crops":
        active_crop_classes = []
        objs = cfg.get("objects") or cfg.get("config_rows", [])
        if isinstance(objs, list):
            for obj in objs:
                is_hand = obj.get("hand") or obj.get("is_hand", False)
                has_crop = obj.get("hoi_crop") or obj.get("has_hoi_crop", False)
                label = obj.get("yolo_label")
                if label and not is_hand and has_crop:
                    active_crop_classes.append(label)
        if not active_crop_classes:
            active_crop_classes = ["GPU"]
        extra_args.extend(["--class_name", ",".join(active_crop_classes)])
        
    extraction_scripts = [
        "get_bboxes", "paint_frames",
        "generate_hand_crops", "generate_hand_keypoints", 
        "generate_hand_masks", "generate_pinch_crops", "generate_gpu_crops",
        "extract_hoi_hands", "extract_hoi_scenario", "test_hoi"
    ]
    if step_key in extraction_scripts:
        if step_key in ["extract_hoi_hands", "extract_hoi_scenario"]:
            target_type = "hands" if step_key == "extract_hoi_hands" else "scenario"
            ls_id = cfg.get(f"ls_hoi_{target_type}_id")
            if ls_id:
                extra_args.extend(["--project_id", str(ls_id), "--type", target_type])
        
        if data.get("source"): extra_args.extend(["--source", data.get("source")])
        if step_key == "paint_frames":
            extra_args.extend(["--limit", str(painter_max)])
            extra_args.extend(["--stride", str(stride)])
        else:
            extra_args.extend(["--limit", str(extraction_limit)])
            
        if data.get("model_path"): extra_args.extend(["--model_path", data.get("model_path")])
        if step_key == "train_hoi":
            suffix = cfg.get("hoi_model_suffix", "user")
            extra_args.extend(["--suffix", suffix])
            if data.get("v"): extra_args.extend(["--v", str(data.get("v"))])
            if data.get("c"): extra_args.extend(["--c", str(data.get("c"))])
            
            batch_size = cfg.get("hoi_batch_size")
            effective_batch_size = cfg.get("hoi_effective_batch_size")
            workers = cfg.get("hoi_workers")
            if batch_size: extra_args.extend(["--batch_size", str(batch_size)])
            if effective_batch_size: extra_args.extend(["--effective_batch_size", str(effective_batch_size)])
            if workers: extra_args.extend(["--workers", str(workers)])

    from pipeline_runner import PipelineRunner
    task_id, error = PipelineRunner.start_script_async(script, project_name, extra_args=extra_args, extra_env=extra_env)
    
    if error:
        return jsonify({"status": "error", "message": error}), 500
        
    return jsonify({
        "status": "ok",
        "task_id": task_id
    })

@app.route('/api/pipeline/status', methods=['GET'])
def get_pipeline_status():
    task_id = request.args.get('task_id')
    if not task_id:
        return jsonify({"status": "error"}), 400
        
    from pipeline_runner import PipelineRunner
    status_data = PipelineRunner.get_task_status(task_id)
    
    if not status_data:
        return jsonify({"status": "error", "message": "Task not found"}), 404
        
    return jsonify(status_data)

@app.route('/api/pipeline/stop', methods=['POST'])
def stop_pipeline_task():
    if session.get('role') != 'admin':
        return jsonify({"status": "error", "message": "Unauthorized"}), 403
    data = request.json
    task_id = data.get('task_id')
    
    if not task_id:
        return jsonify({"status": "error", "message": "Missing task_id"}), 400
        
    from pipeline_runner import PipelineRunner
    success, message = PipelineRunner.stop_task(task_id)
    
    if not success:
        return jsonify({"status": "error", "message": message}), 400
        
    return jsonify({"status": "ok", "message": message})

@app.route('/api/hoi/stats', methods=['GET'])
def api_hoi_stats():
    project_name = request.args.get('project_name')
    if not project_name: return jsonify({"status": "error"}), 400

    dataset_root = Path(LOCAL_FILES_ROOT) / f"dataset_{project_name}"
    
    def get_dir_stats(subdir, pattern="*"):
        path = dataset_root / subdir
        if not path.exists(): return {"count": 0, "size_bytes": 0}
        
        count = 0
        total_size = 0
        for f in path.glob(pattern):
            if f.is_file():
                count += 1
                total_size += f.stat().st_size
        return {"count": count, "size_bytes": total_size}

    gpu_count = 0
    gpu_size = 0
    for p in dataset_root.glob("4_5_*_crops"):
        if p.is_dir():
            for f in p.glob("*.jpg"):
                if f.is_file():
                    gpu_count += 1
                    gpu_size += f.stat().st_size

    stats = {
        "painted_frames": get_dir_stats("3_2_1_sampled_and_painted_frames_for_model_train", "*.jpg"),
        "bboxes_keypoints": get_dir_stats("4_1_bboxes_keypoints", "*.json"),
        "hand_crops": get_dir_stats("4_2_hand_crops", "*.jpg"),
        "hand_masks": get_dir_stats("4_3_hand_masks", "*.png"),
        "pinch_crops": get_dir_stats("4_4_pinch_crops", "*.jpg"),
        "gpu_crops": {"count": gpu_count, "size_bytes": gpu_size},
        "zips": get_dir_stats("z1_zip_folders", "*.zip")
    }
    
    return jsonify(stats)

@app.route('/api/hoi/delete', methods=['POST'])
def api_hoi_delete():
    if session.get('role') != 'admin': return jsonify({"status": "error"}), 403
    data = request.json
    project_name = data.get('project_name')
    target_subdir = data.get('target_subdir')
    
    if not project_name or not target_subdir: return jsonify({"status": "error"}), 400
    
    allowed_dirs = [
        "3_2_1_sampled_and_painted_frames_for_model_train",
        "4_1_bboxes_keypoints",
        "4_2_hand_crops",
        "4_3_hand_masks",
        "4_4_pinch_crops",
        "4_5_gpu_crops"
    ]
    
    if target_subdir not in allowed_dirs:
        return jsonify({"status": "error", "message": "Invalid directory"}), 400
        
    dataset_dir = Path(LOCAL_FILES_ROOT) / f"dataset_{project_name}"
    
    if target_subdir == "4_5_gpu_crops":
        for dir_path in dataset_dir.glob("4_5_*_crops"):
            if dir_path.exists():
                for f in dir_path.glob("*"):
                    if f.is_file(): f.unlink()
                    elif f.is_dir(): shutil.rmtree(f)
    else:
        dir_path = dataset_dir / target_subdir
        if dir_path.exists():
            for f in dir_path.glob("*"):
                if f.is_file(): f.unlink()
                elif f.is_dir(): shutil.rmtree(f)
            
    return jsonify({"status": "ok"})

@app.route('/api/hoi/random_sample', methods=['GET'])
@app.route('/api/hoi/sample', methods=['GET'])
def api_hoi_sample():
    project_name = request.args.get('project_name')
    target_index = request.args.get('index', type=int)
    
    if not project_name: return jsonify({"status": "error"}), 400

    dataset_root = Path(LOCAL_FILES_ROOT) / f"dataset_{project_name}"
    hand_crop_dir = dataset_root / "4_2_hand_crops"
    
    if not hand_crop_dir.exists():
        return jsonify({"status": "error", "message": "No features found. Run Extraction (03-09) first."}), 404
    
    all_hand_crops = sorted(list(hand_crop_dir.glob("*.jpg")))
    total_samples = len(all_hand_crops)
    
    if total_samples == 0:
        return jsonify({"status": "error", "message": "No features found. Run Extraction (03-09) first."}), 404
    
    if target_index is not None:
        if target_index < 0 or target_index >= total_samples:
            return jsonify({"status": "error", "message": "Index out of range"}), 400
        chosen_index = target_index
    else:
        chosen_index = random.randint(0, total_samples - 1)
        
    chosen_crop = all_hand_crops[chosen_index].name
    parts = chosen_crop.split('_')
    
    if len(parts) < 4: return jsonify({"status": "error", "message": f"Invalid filename pattern: {chosen_crop}"}), 500
    
    video_id = parts[0]
    
    if parts[1] == 'frame':
        frame_num = parts[2]
        base_id = f"{video_id}_frame_{frame_num}"
        search_pattern = f"{video_id}_frame_{frame_num}"
        mask_search = f"{video_id}_{frame_num}"
        kp_search = f"{video_id}_{frame_num}"
        original_base = f"{video_id}_{frame_num}"
    else:
        cycle_id = parts[1]
        frame_num = parts[2][1:] if parts[2].startswith('f') else parts[2]
        base_id = f"{video_id}_{cycle_id}_f{frame_num}"
        search_pattern = f"{video_id}_{cycle_id}_f{frame_num}"
        mask_search = f"{video_id}_{cycle_id}_f{frame_num}"
        kp_search = f"{video_id}_{cycle_id}_f{frame_num}"
        original_base = f"{video_id}_{cycle_id}_f{frame_num}"

    features = {
        "original": None,
        "hand_crops": [],
        "pinch_crops": [],
        "gpu_crops": [],
        "masks": [],
        "keypoints": False
    }
    
    possible_originals = [
        (dataset_root / "3_2_1_sampled_and_painted_frames_for_model_train" / f"{original_base}.jpg"),
        (dataset_root / "3_1_1_sampled_frames_for_yolo_train" / f"{original_base}.jpg"),
        (dataset_root / "3_1_1_sampled_frames_for_yolo_train" / f"v2_{original_base}.jpg"),
        (dataset_root / "2_1_all_frames" / f"{original_base}.jpg"),
        (dataset_root / "2_1_all_frames" / f"v2_{original_base}.jpg")
    ]
    
    for p in possible_originals:
        if p.exists():
            features["original"] = p.parent.name
            features["original_filename"] = p.name
            break

    features["hand_crops"] = [f.name for f in hand_crop_dir.glob(f"{search_pattern}_*_hand.jpg")]
    
    pinch_dir = dataset_root / "4_4_pinch_crops"
    if pinch_dir.exists():
        features["pinch_crops"] = [f.name for f in pinch_dir.glob(f"{search_pattern}_*_pinch.jpg")]
        
    gpu_dir = dataset_root / "4_5_gpu_crops"
    if gpu_dir.exists():
        features["gpu_crops"] = [f.name for f in gpu_dir.glob(f"{search_pattern}_gpu*.jpg")]
        
    mask_dir = dataset_root / "4_3_hand_masks"
    if mask_dir.exists():
        features["masks"] = [f.name for f in mask_dir.glob(f"{mask_search}_*_mask.png")]
        
    kp_path = dataset_root / "4_1_bboxes_keypoints" / f"{kp_search}.json"
    features["keypoints"] = kp_path.exists()

    return jsonify({
        "status": "ok",
        "project_name": project_name,
        "frame_id": base_id,
        "features": features,
        "current_index": chosen_index,
        "total_samples": total_samples
    })

@app.route('/api/hoi/image/<project_name>/<subdir>/<filename>')
def serve_hoi_image(project_name, subdir, filename):
    allowed_dirs = [
        "3_2_1_sampled_and_painted_frames_for_model_train",
        "4_1_bboxes_keypoints",
        "4_2_hand_crops",
        "4_3_hand_masks",
        "4_4_pinch_crops",
        "4_5_gpu_crops",
        "2_1_all_frames",
        "3_1_1_sampled_frames_for_yolo_train"
    ]
    if subdir not in allowed_dirs:
        return "Not found", 404
        
    directory = Path(LOCAL_FILES_ROOT) / f"dataset_{project_name}" / subdir
    return send_from_directory(str(directory), filename)

@app.route('/api/hoi/random_mask', methods=['GET'])
def api_hoi_random_mask():
    project_name = request.args.get('project_name')
    if not project_name: return jsonify({"status": "error"}), 400

    mask_dir = Path(LOCAL_FILES_ROOT) / f"dataset_{project_name}" / "4_3_hand_masks"
    if not mask_dir.exists(): return jsonify({"status": "error", "message": "No masks found"}), 404
    
    masks = list(mask_dir.glob("*.png"))
    if not masks: return jsonify({"status": "error", "message": "No masks found"}), 404
    
    random_mask = random.choice(masks)
    filename = random_mask.name
    
    parts = filename.split('_')
    
    if len(parts) >= 5:
        video_id = parts[0]
        cycle_id = parts[1]
        frame_num = parts[2]
        search_pattern = f"{video_id}_{cycle_id}_{frame_num}"
        frame_id = f"{video_id}_{cycle_id}_{frame_num}"
    elif len(parts) >= 3:
        video_id = parts[0]
        frame_num = parts[1]
        search_pattern = f"{video_id}_{frame_num}"
        frame_id = f"{video_id}_{frame_num}"
    else:
        return jsonify({"status": "error", "message": "Invalid mask filename pattern"}), 500
        
    partner_masks = list(mask_dir.glob(f"{search_pattern}_*_mask.png"))
    filenames = sorted([m.name for m in partner_masks])
    
    return jsonify({
        "status": "ok",
        "frame": frame_id,
        "masks": filenames,
        "project_name": project_name
    })

@app.route('/api/videos/cycles', methods=['GET', 'POST'])
def api_video_cycles():
    project_name = request.args.get('project_name')
    video_name = request.args.get('video_name')
    if not project_name or not video_name: return jsonify({"status": "error"}), 400
    
    video_stem = Path(video_name).stem
    csv_path = Path(LOCAL_FILES_ROOT) / f"dataset_{project_name}" / "1_raw_video" / f"{video_stem}_cycles.csv"
    
    if request.method == 'GET':
        if not csv_path.exists():
            return jsonify({"content": "start,end,type\n"})
        with open(csv_path, 'r') as f:
            return jsonify({"content": f.read()})
    else:
        if session.get('role') != 'admin': return jsonify({"status": "error"}), 403
        data = request.json
        content = data.get('content', '')
        with open(csv_path, 'w') as f:
            f.write(content)
        return jsonify({"status": "ok"})

def get_ls_client():
    url = os.getenv("LABEL_STUDIO_URL", "http://localhost:8080")
    api_key = os.getenv("LABEL_STUDIO_API_KEY")
    return Client(url=url, api_key=api_key)

def ensure_ml_backend(ls_project_id):
    ls_url = os.getenv("LABEL_STUDIO_URL", "http://localhost:8888").rstrip('/')
    api_key = os.getenv("LABEL_STUDIO_API_KEY")
    
    port = os.getenv('HOI_BACKEND_PORT', '9091')
    mode = os.getenv('NETWORK_MODE', 'local')
    
    if mode == 'local':
        backend_url = f"http://localhost:{port}"
    else:
        public_ip = os.getenv('PUBLIC_IP')
        if public_ip:
            backend_url = f"http://{public_ip}:{port}"
        else:
            import urllib.parse
            parsed = urllib.parse.urlparse(ls_url)
            backend_url = f"http://{parsed.hostname}:{port}"

    headers = {"Authorization": f"Token {api_key}"}

    try:
        res = requests.get(f"{ls_url}/api/ml?project={ls_project_id}", headers=headers)
        if res.status_code == 200:
            backends = res.json()
            if any(b['url'].rstrip('/') == backend_url.rstrip('/') for b in backends):
                logger.info(f"ML Backend already registered for project {ls_project_id}")
                return True, "Already connected"

        res = requests.post(f"{ls_url}/api/ml/", headers=headers, json={
            "url": backend_url,
            "project": int(ls_project_id),
            "title": "HOI Orchestrator Backend",
            "auto_update": True
        })
        
        if res.status_code in [200, 201]:
            logger.info(f"Successfully registered ML backend for project {ls_project_id}")
            return True, "Successfully connected"
        else:
            logger.error(f"Failed to register ML backend: {res.text}")
            return False, f"LS Error: {res.status_code}"
    except Exception as e:
        logger.error(f"Error ensuring ML backend: {e}")
        return False, str(e)

@app.route('/api/ls/projects', methods=['GET'])
def api_ls_projects():
    projects = get_available_projects()
    return jsonify(projects)

@app.route('/api/project/link_ls', methods=['POST'])
def api_project_link_ls():
    if session.get('role') != 'admin': return jsonify({"status": "error", "message": "Unauthorized"}), 403
    data = request.json
    project_name = data.get('project_name')
    ls_project_id = data.get('ls_project_id')
    ls_key = data.get('key', 'ls_project_id')
    
    if not project_name: return jsonify({"status": "error"}), 400
    
    from ml_backend import load_project_config, save_project_config
    cfg = load_project_config(project_name)
    cfg[ls_key] = ls_project_id
    save_project_config(project_name, cfg)
    
    if ls_project_id:
        ensure_ml_backend(ls_project_id)
        ensure_webhook(ls_project_id)

    return jsonify({"status": "ok"})

@app.route('/api/project/setup_ls_hoi', methods=['POST'])
def api_project_setup_ls_hoi():
    if session.get('role') != 'admin': return jsonify({"status": "error", "message": "Unauthorized"}), 403
    data = request.json
    project_name = data.get('project_name')
    hoi_type = data.get('type')
    
    if not project_name or not hoi_type: return jsonify({"status": "error"}), 400
    
    from ml_backend import load_project_config, save_project_config
    cfg = load_project_config(project_name)
    
    ls_url = os.getenv("LABEL_STUDIO_URL", "http://localhost:8080").rstrip('/')
    api_key = os.getenv("LABEL_STUDIO_API_KEY")
    headers = {"Authorization": f"Token {api_key}"}
    ls = Client(url=ls_url, api_key=api_key)
    
    if hoi_type == 'hands':
        title = f"{project_name}_HOI_HANDS"
        ls_key = 'ls_hoi_hands_id'
        classes = [c.strip() for c in cfg.get('yolo_classes', '').split(',') if c.strip()]
        verbs = cfg.get('verbs_list', ["stabilize", "hold", "use", "idle", "out_of_frame"])
        reverse_map = cfg.get('ls_reverse_map', {})
        
        v_labels = "\n      ".join([f'<Choice value="{html.escape(v)}" />' for v in verbs])
        o_labels = "\n      ".join([f'<Choice value="{html.escape(reverse_map.get(cls, cls))}" />' for cls in classes if cls.lower() != 'hand'])
        o_labels = f'<Choice value="none" />\n      {o_labels}'
        config_xml = f"""<View style="display: flex; gap: 20px; align-items: flex-start;">
  <!-- Left Hand Column -->
  <View style="flex: 0 0 200px; padding: 10px; border: 2px solid #007bff; border-radius: 8px;">
    <Header value="LEFT HAND" style="color: #007bff; text-align: center; margin-bottom: 10px;"/>
    <View style="display: flex; flex-direction: column; gap: 10px;">
      <Header value="Verb" size="6" style="color: #007bff;"/>
      <Choices name="lh_verb" toName="image" showInExtra="true">{v_labels}</Choices>
      <Header value="Object" size="6" style="color: #007bff; margin-top: 10px;"/>
      <Choices name="lh_obj" toName="image" showInExtra="true">{o_labels}</Choices>
    </View>
  </View>

  <!-- Center Image Column -->
  <View style="flex: 1;">
    <Image name="image" value="$image"/>
  </View>

  <!-- Right Hand Column -->
  <View style="flex: 0 0 200px; padding: 10px; border: 2px solid #dc3545; border-radius: 8px;">
    <Header value="RIGHT HAND" style="color: #dc3545; text-align: center; margin-bottom: 10px;"/>
    <View style="display: flex; flex-direction: column; gap: 10px;">
      <Header value="Verb" size="6" style="color: #dc3545;"/>
      <Choices name="rh_verb" toName="image" showInExtra="true">{v_labels}</Choices>
      <Header value="Object" size="6" style="color: #dc3545; margin-top: 10px;"/>
      <Choices name="rh_obj" toName="image" showInExtra="true">{o_labels}</Choices>
    </View>
  </View>
</View>"""
    else:
        title = f"{project_name}_HOI_SCENARIO"
        ls_key = 'ls_hoi_scenario_id'
        scenarios = cfg.get('scenarios_list', [])
        s_labels = "\n      ".join([f'<Choice value="{html.escape(s.get("name"))}" />' for s in scenarios if s.get("name")])
        p_choices = []
        for s in scenarios:
            s_name = s.get("name")
            procs = s.get("procedures", "").split('\n')
            for p in procs:
                if p.strip(): p_choices.append(f"{s_name}: {p.strip()}")
        p_labels = "\n      ".join([f'<Choice value="{html.escape(p)}" />' for p in p_choices])
        config_xml = f"""<View>
  <Image name="image" value="$image"/>
  <View style="display: flex; flex-direction: column; gap: 20px;">
    <View>
      <Header value="Scenario Selection"/><Choices name="scenario" toName="image" showInExtra="true">{s_labels}</Choices>
    </View>
    <View>
      <Header value="Procedure Selection"/><Choices name="procedure" toName="image" showInExtra="true">{p_labels}</Choices>
    </View>
  </View>
</View>"""

    projects = ls.get_projects()
    existing = next((p for p in projects if p.params['title'] == title), None)
    if existing:
        existing.set_params(label_config=config_xml)
        project_id = existing.id
        msg = f"Project '{title}' updated."
    else:
        new_p = ls.start_project(title=title, label_config=config_xml)
        project_id = new_p.id
        msg = f"Project '{title}' created."

    try:
        requests.patch(f"{ls_url}/api/projects/{project_id}", headers=headers, json={
            "evaluate_predictions_automatically": True,
            "show_collab_predictions": True
        })
    except: pass

    cfg[ls_key] = project_id
    save_project_config(project_name, cfg)

    storage_path = str(Path(LOCAL_FILES_ROOT) / f"dataset_{project_name}" / "3_2_1_sampled_and_painted_frames_for_model_train")
    try:
        s_res = requests.get(f"{ls_url}/api/storages/localfiles?project={project_id}", headers=headers)
        storages = s_res.json()
        if not any(s['path'] == storage_path for s in storages):
            requests.post(f"{ls_url}/api/storages/localfiles", headers=headers, json={
                "path": storage_path,
                "title": f"Painted Frames - {project_name}",
                "project": project_id,
                "use_blob_urls": True
            })
        requests.post(f"{ls_url}/api/storages/localfiles/sync_all", headers=headers)
    except Exception as e:
        logger.error(f"Failed to setup local storage: {e}")

    ensure_ml_backend(project_id)
    ensure_webhook(project_id)

    return jsonify({"status": "ok", "message": msg, "project_id": project_id})

@app.route('/api/get_models', methods=['GET'])
def api_get_models():
    models = get_yolo_models()
    return jsonify(models)

@app.route('/api/get_hoi_models', methods=['GET'])
def api_get_hoi_models():
    models = get_hoi_models()
    return jsonify(models)

@app.route('/api/get_model_results', methods=['GET'])
def api_get_model_results():
    path = request.args.get('path')
    if not path or not os.path.exists(path):
        return jsonify({"status": "error", "message": "File not found"}), 404
    
    results_path = path.replace('.pt', '.results')
    if not os.path.exists(results_path):
        return jsonify({"status": "error", "message": "Results not found"}), 404
    
    try:
        with open(results_path, 'r') as f:
            data = json.load(f)
        return jsonify({"status": "ok", "data": data})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/api/get_hoi_configs', methods=['GET'])
def api_get_hoi_configs():
    project_name = request.args.get('project_name')
    if not project_name: return jsonify([])
    
    from ml_backend import HOI_MODELS_DIR
    dataset_root = Path(LOCAL_FILES_ROOT) / f"dataset_{project_name}"
    hoi_dir = dataset_root / "t2_hoi_models"
    
    configs = []
    if hoi_dir.exists():
        for f in hoi_dir.rglob("*.config"):
            stats = f.stat()
            configs.append({
                "name": f.name,
                "path": str(f),
                "modified": datetime.fromtimestamp(stats.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
            })
    return jsonify(sorted(configs, key=lambda x: x['modified'], reverse=True))

@app.route('/api/results/list', methods=['GET'])
def api_results_list():
    project_name = request.args.get('project_name')
    if not project_name: return jsonify({"status": "error", "message": "Missing project_name"}), 400
    
    dataset_root = ProjectManager.get_project_root(project_name)
    hoi_dir = dataset_root / "t2_hoi_models"
    
    results = []
    if hoi_dir.exists():
        for f in hoi_dir.rglob("*_viewer.json"):
            stats = f.stat()
            results.append({
                "name": f.name,
                "rel_path": str(f.relative_to(hoi_dir)),
                "modified": datetime.fromtimestamp(stats.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                "size_bytes": stats.st_size
            })
    return jsonify(sorted(results, key=lambda x: x['modified'], reverse=True))

@app.route('/api/stats/list', methods=['GET'])
def api_stats_list():
    project_name = request.args.get('project_name')
    if not project_name: return jsonify({"status": "error", "message": "Missing project_name"}), 400
    
    dataset_root = ProjectManager.get_project_root(project_name)
    hoi_dir = dataset_root / "t2_hoi_models"
    
    stats_files = []
    if hoi_dir.exists():
        for f in hoi_dir.rglob("*.results"):
            stats = f.stat()
            stats_files.append({
                "name": f.name,
                "rel_path": str(f.relative_to(hoi_dir)),
                "modified": datetime.fromtimestamp(stats.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                "size_bytes": stats.st_size
            })
    return jsonify(sorted(stats_files, key=lambda x: x['modified'], reverse=True))

@app.route('/api/results/data/<path:filename>', methods=['GET'])
def api_results_data(filename):
    project_name = request.args.get('project_name')
    if not project_name: return jsonify({"status": "error", "message": "Missing project_name"}), 400
    
    dataset_root = ProjectManager.get_project_root(project_name)
    hoi_dir = dataset_root / "t2_hoi_models"
    
    target_path = (hoi_dir / filename).resolve()
    if not str(target_path).startswith(str(hoi_dir.resolve())):
        return "Unauthorized", 403
        
    if not target_path.exists():
        basename = os.path.basename(filename)
        found = list(hoi_dir.rglob(basename))
        if found:
            target_path = found[0].resolve()
        else:
            return "Not found", 404
        
    return send_from_directory(str(target_path.parent), target_path.name)

@app.route('/api/results/generate', methods=['POST'])
def api_results_generate():
    if session.get('role') != 'admin':
        return jsonify({"status": "error", "message": "Unauthorized"}), 403
        
    data = request.json
    project_name = data.get('project_name')
    model_path = data.get('model_path')
    
    if not project_name or not model_path:
        return jsonify({"status": "error", "message": "Missing project_name or model_path"}), 400
        
    dataset_root = ProjectManager.get_project_root(project_name)
    hoi_dir = dataset_root / "t2_hoi_models"
    
    safe_model_name = os.path.basename(model_path)
    full_model_path = str(hoi_dir / safe_model_name)
        
    if not os.path.exists(full_model_path):
        found = list(hoi_dir.rglob(safe_model_name))
        if found:
            full_model_path = str(found[0].resolve())
        else:
            return jsonify({"status": "error", "message": f"Model not found at {full_model_path}"}), 404

    extra_args = ["--model_path", full_model_path, "--export_viewer"]
    
    from pipeline_runner import PipelineRunner
    task_id, error = PipelineRunner.start_script_async("13_test_hoi_model.py", project_name, extra_args=extra_args)
    
    if error:
        return jsonify({"status": "error", "message": error}), 500
        
    return jsonify({
        "status": "ok",
        "task_id": task_id
    })

@app.route('/api/hoi/next_version', methods=['GET'])
def api_get_hoi_next_version():
    project_name = request.args.get('project_name')
    if not project_name: return jsonify({"v": 1})
    
    dataset_root = Path(LOCAL_FILES_ROOT) / f"dataset_{project_name}"
    hoi_dir = dataset_root / "t2_hoi_models"
    
    max_v = 0
    
    if hoi_dir.exists():
        for f in hoi_dir.rglob("*.pt"):
            try:
                match = re.search(r'v(\d+)', f.name)
                if match:
                    v_num = int(match.group(1))
                    if v_num > max_v:
                        max_v = v_num
            except: pass
            
    return jsonify({"v": max_v + 1})

@app.route('/api/save_hoi_config_file', methods=['POST'])
def api_save_hoi_config_file():
    if session.get('role') != 'admin': return jsonify({"status": "error", "message": "Unauthorized"}), 403
    data = request.json
    project_name = data.get('project_name')
    config_name = data.get('config_name')
    if not project_name or not config_name: return jsonify({"status": "error", "message": "Missing params"}), 400
    
    from ml_backend import load_project_config
    cfg = load_project_config(project_name)
    
    hoi_cfg = {k: v for k, v in cfg.items() if k.startswith("hoi_")}
    
    dataset_root = Path(LOCAL_FILES_ROOT) / f"dataset_{project_name}"
    hoi_dir = dataset_root / "t2_hoi_models"
    os.makedirs(hoi_dir, exist_ok=True)
    
    if not config_name.endswith(".config"): config_name += ".config"
    file_path = hoi_dir / config_name
    
    with open(file_path, 'w') as f:
        json.dump(hoi_cfg, f, indent=4)
        
    return jsonify({"status": "ok", "message": f"Saved to {config_name}"})

@app.route('/api/load_hoi_config_file', methods=['POST'])
def api_load_hoi_config_file():
    if session.get('role') != 'admin': return jsonify({"status": "error", "message": "Unauthorized"}), 403
    data = request.json
    project_name = data.get('project_name')
    config_path = data.get('config_path')
    if not project_name or not config_path: return jsonify({"status": "error", "message": "Missing params"}), 400
    
    full_config_path = Path(config_path)
    if not full_config_path.is_absolute():
        dataset_root = ProjectManager.get_project_root(project_name)
        hoi_dir = dataset_root / "t2_hoi_models"
        full_config_path = hoi_dir / os.path.basename(config_path)

    if not full_config_path.exists():
        dataset_root = ProjectManager.get_project_root(project_name)
        hoi_dir = dataset_root / "t2_hoi_models"
        found = list(hoi_dir.rglob(os.path.basename(config_path)))
        if found:
            full_config_path = found[0]
        else:
            return jsonify({"status": "error", "message": f"Config file not found at {full_config_path}"}), 404
        
    with open(full_config_path, 'r') as f:
        hoi_cfg = json.load(f)
        
    from ml_backend import load_project_config, save_project_config
    cfg = load_project_config(project_name)
    cfg.update(hoi_cfg)
    save_project_config(project_name, cfg)
    
    return jsonify({"status": "ok", "config": hoi_cfg})

@app.route('/api/ls/create_project', methods=['POST'])
def ls_create_project():
    if session.get('role') != 'admin': return jsonify({"status": "error", "message": "Unauthorized"}), 403
    data = request.json
    name = data.get('name')
    project_type = data.get('type')
    classes = data.get('classes', [])
    
    ls = get_ls_client()
    
    if project_type == 'yolo':
        labels = "\n    ".join([f'<Label value="{html.escape(cls)}" />' for cls in classes])
        config = f'<View><Image name="image" value="$image"/><RectangleLabels name="label" toName="image">{labels}</RectangleLabels></View>'
    elif project_type == 'hoi_hands' or project_type == 'hoi':
        verbs = data.get('verbs', ["stabilize", "hold", "use", "idle", "out_of_frame"])
        
        v_labels = "\n      ".join([f'<Choice value="{html.escape(v)}" />' for v in verbs])
        o_labels = "\n      ".join([f'<Choice value="{html.escape(cls)}" />' for cls in classes if cls.lower() != 'hand'])
        o_labels = f'<Choice value="none" />\n      {o_labels}'

        config = f"""<View style="display: flex; gap: 20px; align-items: flex-start;">
  <!-- Left Hand Column -->
  <View style="flex: 0 0 200px; padding: 10px; border: 2px solid #007bff; border-radius: 8px;">
    <Header value="LEFT HAND" style="color: #007bff; text-align: center; margin-bottom: 10px;"/>
    <View style="display: flex; flex-direction: column; gap: 10px;">
      <Header value="Verb" size="6" style="color: #007bff;"/>
      <Choices name="lh_verb" toName="image" showInExtra="true">
        {v_labels}
      </Choices>
      <Header value="Object" size="6" style="color: #007bff; margin-top: 10px;"/>
      <Choices name="lh_obj" toName="image" showInExtra="true">
        {o_labels}
      </Choices>
    </View>
  </View>

  <!-- Center Image Column -->
  <View style="flex: 1;">
    <Image name="image" value="$image"/>
  </View>

  <!-- Right Hand Column -->
  <View style="flex: 0 0 200px; padding: 10px; border: 2px solid #dc3545; border-radius: 8px;">
    <Header value="RIGHT HAND" style="color: #dc3545; text-align: center; margin-bottom: 10px;"/>
    <View style="display: flex; flex-direction: column; gap: 10px;">
      <Header value="Verb" size="6" style="color: #dc3545;"/>
      <Choices name="rh_verb" toName="image" showInExtra="true">
        {v_labels}
      </Choices>
      <Header value="Object" size="6" style="color: #dc3545; margin-top: 10px;"/>
      <Choices name="rh_obj" toName="image" showInExtra="true">
        {o_labels}
      </Choices>
    </View>
  </View>
</View>"""
    elif project_type == 'hoi_scenario':
        scenarios = data.get('scenarios', [])
        s_labels = "\n      ".join([f'<Choice value="{html.escape(s.get("name"))}" />' for s in scenarios if s.get("name")])
        
        p_choices = []
        for s in scenarios:
            s_name = s.get("name")
            procs = s.get("procedures", "").split('\n')
            for p in procs:
                if p.strip():
                    p_choices.append(f"{s_name}: {p.strip()}")
        
        p_labels = "\n      ".join([f'<Choice value="{html.escape(p)}" />' for p in p_choices])

        config = f"""<View>
  <Image name="image" value="$image"/>
  
  <View style="display: flex; flex-direction: column; gap: 20px;">
    <View>
      <Header value="Scenario Selection"/>
      <Choices name="scenario" toName="image" showInExtra="true">
        {s_labels}
      </Choices>
    </View>
    <View>
      <Header value="Procedure Selection"/>
      <Choices name="procedure" toName="image" showInExtra="true">
        {p_labels}
      </Choices>
    </View>
  </View>
</View>"""
    else:
        return jsonify({"status": "error", "message": "Unsupported type"}), 400

    try:
        project = ls.start_project(title=name, label_config=config)
        return jsonify({"status": "ok", "project_id": project.id})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/api/videos/list', methods=['GET'])
def api_videos_list():
    project_name = request.args.get('project_name')
    if not project_name: return jsonify({"status": "error"}), 400
    
    import cv2
    video_dir = Path(LOCAL_FILES_ROOT) / f"dataset_{project_name}" / "1_raw_video"
    videos = []
    if video_dir.exists():
        for f in video_dir.glob("*"):
            if f.suffix.lower() in ['.mp4', '.avi', '.mov', '.mkv']:
                cap = cv2.VideoCapture(str(f))
                fps = cap.get(cv2.CAP_PROP_FPS)
                frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()
                
                video_stem = f.stem
                csv_path = video_dir / f"{video_stem}_cycles.csv"
                cycle_count = 0
                raw_lines = 0
                if csv_path.exists():
                    with open(csv_path, 'r') as csv_f:
                        lines = csv_f.readlines()
                        raw_lines = len(lines)
                        for line in lines[1:]:
                            if len(line.strip().split(',')) >= 3:
                                cycle_count += 1
                
                videos.append({
                    "name": f.name, 
                    "fps": round(fps, 2), 
                    "frames": frames,
                    "cycle_count": cycle_count,
                    "raw_lines": raw_lines
                })
    return jsonify({"videos": videos})

@app.route('/api/sampling/status', methods=['GET'])
def api_sampling_status():
    project_name = request.args.get('project_name')
    if not project_name: return jsonify({"status": "error"}), 400
    
    sample_dir = Path(LOCAL_FILES_ROOT) / f"dataset_{project_name}" / "3_1_1_sampled_frames_for_yolo_train"
    file_count = 0
    if sample_dir.exists():
        file_count = len(list(sample_dir.glob("*.jpg")))
        
    return jsonify({"file_count": file_count})

@app.route('/api/sampling/delete', methods=['POST'])
def api_delete_sampling():
    if session.get('role') != 'admin': return jsonify({"status": "error"}), 403
    data = request.json
    project_name = data.get('project_name')
    if not project_name: return jsonify({"status": "error"}), 400
    
    sample_dir = Path(LOCAL_FILES_ROOT) / f"dataset_{project_name}" / "3_1_1_sampled_frames_for_yolo_train"
    if sample_dir.exists():
        import shutil
        for f in sample_dir.glob("*"):
            if f.is_file(): f.unlink()
            elif f.is_dir(): shutil.rmtree(f)
            
    return jsonify({"status": "ok"})

@app.route('/api/project/set_section_status', methods=['POST'])
def set_section_status():
    if session.get('role') != 'admin': return jsonify({"status": "error"}), 403
    data = request.json
    project_name = data.get('project_name')
    section_key = data.get('section_key')
    part_key = data.get('part_key')
    status = data.get('status')

    from ml_backend import load_project_config, save_project_config
    cfg = load_project_config(project_name)
    
    if 'section_statuses' not in cfg:
        cfg['section_statuses'] = {}
        
    if part_key:
        parts_key = f"{section_key}_parts"
        if parts_key not in cfg['section_statuses']:
            cfg['section_statuses'][parts_key] = {}
        cfg['section_statuses'][parts_key][part_key] = status
    else:
        cfg['section_statuses'][section_key] = status
        
    save_project_config(project_name, cfg)
    return jsonify({"status": "ok"})

@app.route('/api/project/status', methods=['GET'])
def api_project_status():
    project_name = request.args.get('project_name')
    if not project_name: return jsonify({"status": "error"}), 400

    from ml_backend import load_project_config
    cfg = load_project_config(project_name)
    return jsonify(cfg.get('section_statuses', {}))

@app.route('/api/labeling/stats', methods=['GET'])
def api_labeling_stats():
    project_name = request.args.get('project_name')
    ls_project_id_arg = request.args.get('ls_project_id')
    if not project_name: return jsonify({"total": 0, "labeled": 0}), 400
    
    from ml_backend import load_project_config
    cfg = load_project_config(project_name)
    ls_project_id = ls_project_id_arg or cfg.get('ls_project_id')
    
    ls_url = os.getenv("LABEL_STUDIO_URL", "http://localhost:8080")
    api_key = os.getenv("LABEL_STUDIO_API_KEY")
    headers = {"Authorization": f"Token {api_key}"}

    if not ls_project_id:
        if not ls_project_id_arg:
            target_title = f"{project_name}_FOR_YOLO"
            try:
                res = requests.get(f"{ls_url}/api/projects", headers=headers)
                projects = res.json().get('results', [])
                ls_project = next((p for p in projects if p['title'] == target_title), None)
                if ls_project: ls_project_id = ls_project['id']
            except: pass

    if not ls_project_id:
        return jsonify({"total": 0, "labeled": 0})
    
    try:
        res = requests.get(f"{ls_url}/api/projects/{ls_project_id}", headers=headers)
        if res.status_code != 200:
            return jsonify({"total": 0, "labeled": 0})
            
        project_data = res.json()
        return jsonify({
            "total": project_data.get('task_number', 0),
            "labeled": project_data.get('finished_task_number', 0)
        })
    except:
        return jsonify({"total": 0, "labeled": 0})

def ensure_webhook(ls_project_id):
    ls_url = os.getenv("LABEL_STUDIO_URL", "http://localhost:8888").rstrip('/')
    api_key = os.getenv("LABEL_STUDIO_API_KEY")
    
    port = os.getenv('HOI_BACKEND_PORT', '9091')
    mode = os.getenv('NETWORK_MODE', 'local')
    
    if mode == 'local':
        backend_url = f"http://localhost:{port}/api/ls/webhook"
    else:
        public_ip = os.getenv('PUBLIC_IP')
        if public_ip:
            backend_url = f"http://{public_ip}:{port}/api/ls/webhook"
        else:
            import urllib.parse
            parsed = urllib.parse.urlparse(ls_url)
            backend_url = f"http://{parsed.hostname}:{port}/api/ls/webhook"

    headers = {"Authorization": f"Token {api_key}"}

    try:
        res = requests.get(f"{ls_url}/api/webhooks", headers=headers)
        if res.status_code == 200:
            webhooks = res.json()
            if any(w['url'] == backend_url and w['project'] == int(ls_project_id) for w in webhooks):
                logger.info(f"Webhook already registered for project {ls_project_id}")
                return True

        res = requests.post(f"{ls_url}/api/webhooks", headers=headers, json={
            "url": backend_url,
            "project": int(ls_project_id),
            "send_payload": True,
            "actions": [
                "ANNOTATION_CREATED",
                "ANNOTATION_UPDATED",
                "ANNOTATIONS_DELETED"
            ]
        })
        return res.status_code in [200, 201]
    except Exception as e:
        logger.error(f"Error ensuring webhook: {e}")
        return False

@app.route('/api/ls/webhook', methods=['POST'])
def ls_webhook():
    data = request.json
    action = data.get('action')
    project_id = data.get('project', {}).get('id')
    
    logger.info(f"Received LS Webhook: {action} for project {project_id}")
    
    if project_id:
        from ml_backend import get_project_configs, sync_data_standalone
        configs = get_project_configs()
        for name, cfg in configs.items():
            is_match = False
            if str(cfg.get('ls_project_id')) == str(project_id): is_match = True
            if str(cfg.get('ls_hoi_hands_id')) == str(project_id): is_match = True
            if str(cfg.get('ls_hoi_scenario_id')) == str(project_id): is_match = True
            
            if is_match:
                logger.info(f"Auto-syncing orchestrator project '{name}' due to webhook for LS project {project_id}...")
                
                ls_url = os.getenv("LABEL_STUDIO_URL", "http://localhost:8080").rstrip('/')
                api_key = os.getenv("LABEL_STUDIO_API_KEY")
                headers = {"Authorization": f"Token {api_key}"}
                try:
                    requests.post(f"{ls_url}/api/storages/localfiles/sync_all", headers=headers)
                except: pass
                
                if str(cfg.get('ls_project_id')) == str(project_id):
                    sync_data_standalone(name)
                    
    return jsonify({"status": "ok"})

@app.route('/api/project/setup_ls', methods=['POST'])
def api_project_setup_ls():
    if session.get('role') != 'admin': return jsonify({"status": "error", "message": "Unauthorized"}), 403
    data = request.json
    project_name = data.get('project_name')
    if not project_name: return jsonify({"status": "error"}), 400
    
    from ml_backend import load_project_config, save_project_config
    cfg = load_project_config(project_name)
    classes = [c.strip() for c in cfg.get('yolo_classes', '').split(',') if c.strip()]
    
    if not classes:
        return jsonify({"status": "error", "message": "Please configure YOLO classes first"}), 400
        
    ls_url = os.getenv("LABEL_STUDIO_URL", "http://localhost:8080").rstrip('/')
    api_key = os.getenv("LABEL_STUDIO_API_KEY")
    headers = {"Authorization": f"Token {api_key}"}
    ls = Client(url=ls_url, api_key=api_key)
    
    title = f"{project_name}_FOR_YOLO"
    
    projects = ls.get_projects()
    existing = next((p for p in projects if p.params['title'] == title), None)
    
    reverse_map = cfg.get('ls_reverse_map', {})
    ls_labels_to_show = []
    for cls in classes:
        ls_labels_to_show.append(reverse_map.get(cls, cls))

    labels_xml = "\n    ".join([f'<Label value="{html.escape(lbl)}" />' for lbl in ls_labels_to_show])
    config_xml = f'<View><Image name="image" value="$image"/><RectangleLabels name="label" toName="image">{labels_xml}</RectangleLabels></View>'
    
    if existing:
        existing.set_params(label_config=config_xml)
        project_id = existing.id
        msg = f"Project '{title}' updated."
    else:
        new_p = ls.start_project(title=title, label_config=config_xml)
        project_id = new_p.id
        msg = f"Project '{title}' created."
        
    try:
        requests.patch(f"{ls_url}/api/projects/{project_id}", headers=headers, json={
            "evaluate_predictions_automatically": True,
            "show_collab_predictions": True
        })
    except Exception as e:
        logger.error(f"Failed to enable predictions: {e}")

    cfg['ls_project_id'] = project_id
    save_project_config(project_name, cfg)

    storage_path = str(Path(LOCAL_FILES_ROOT) / f"dataset_{project_name}" / "3_1_1_sampled_frames_for_yolo_train")
    try:
        s_res = requests.get(f"{ls_url}/api/storages/localfiles?project={project_id}", headers=headers)
        storages = s_res.json()
        if not any(s['path'] == storage_path for s in storages):
            requests.post(f"{ls_url}/api/storages/localfiles", headers=headers, json={
                "path": storage_path,
                "title": f"Local Storage - {project_name}",
                "project": project_id,
                "use_blob_urls": True
            })
        
        requests.post(f"{ls_url}/api/storages/localfiles/sync_all", headers=headers)
    except Exception as e:
        logger.error(f"Failed to setup local storage: {e}")

    success, ml_msg = ensure_ml_backend(project_id)
    if not success:
        msg += f" Warning: ML backend failed: {ml_msg}"
    
    ensure_webhook(project_id)

    return jsonify({"status": "ok", "message": msg, "project_id": project_id})

dino_instance = None
def get_dino_instance(project_id='default', label_config=None):
    global dino_instance
    if dino_instance is None:
        from dino_backend import GroundingDINOBackend
        dino_instance = GroundingDINOBackend(project_id=project_id, label_config=label_config)
    elif label_config:
        dino_instance.use_label_config(label_config)
    return dino_instance

@app.route('/dino/predict', methods=['POST'])
def dino_predict():
    data = request.json
    tasks = data.get('tasks', [])
    label_config = data.get('label_config')
    project = str(data.get('project'))
    project_id = project.split('.', 1)[0] if project else None
    params = data.get('params', {})
    context = params.pop('context', {})
    
    backend = get_dino_instance(project_id=project_id, label_config=label_config)
    res = backend.predict(tasks, context=context, **params)
    
    if hasattr(res, 'model_dump'):
        res_dict = res.model_dump()
    elif hasattr(res, 'dict'):
        res_dict = res.dict()
    else:
        res_dict = res
        
    predictions = res_dict.get("predictions", res_dict) if isinstance(res_dict, dict) else res_dict
    return jsonify({'results': predictions})

@app.route('/dino/setup', methods=['POST'])
def dino_setup():
    data = request.json
    project_id = data.get('project').split('.', 1)[0]
    label_config = data.get('schema')
    extra_params = data.get('extra_params')
    
    backend = get_dino_instance(project_id=project_id, label_config=label_config)
    if extra_params:
        backend.set_extra_params(extra_params)
        
    model_version = backend.get('model_version')
    return jsonify({'model_version': model_version})

@app.route('/dino/health', methods=['GET'])
@app.route('/dino/', methods=['GET'])
def dino_health():
    return jsonify({
        'status': 'UP',
        'model_class': 'GroundingDINOBackend'
    })

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=int(os.getenv("HOI_BACKEND_PORT", 9091)))
    parser.add_argument("--host", type=str, default=os.getenv("HOI_BACKEND_HOST", "0.0.0.0"))
    args = parser.parse_args()
    app.run(host=args.host, port=args.port)
