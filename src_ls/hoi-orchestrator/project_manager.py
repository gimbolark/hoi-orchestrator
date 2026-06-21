import os
from pathlib import Path

class ProjectManager:
    BASE_DIR = Path("/home/gimbo/code/repos/hand-object-final")
    
    @staticmethod
    def get_project_root(project_name):
        clean_name = os.path.basename(project_name)
        return ProjectManager.BASE_DIR / f"dataset_{clean_name}"
    
    @staticmethod
    def create_project_folders(project_name):
        root = ProjectManager.get_project_root(project_name)
        folders = [
            "1_raw_video",
            "2_1_all_frames",
            "2_2_all_clips",
            "3_1_1_sampled_frames_for_yolo_train",
            "3_1_2_ground_truth_for_yolo_train",
            "3_2_1_sampled_and_painted_frames_for_model_train",
            "3_2_2_ground_truth_for_model_train",
            "4_1_bboxes_keypoints",
            "4_2_hand_crops",
            "4_3_hand_masks",
            "4_4_pinch_crops",
            "4_5_gpu_crops",
            "t1_yolo_models/backend_data/train_data",
            "t1_yolo_models/backend_data/train_data_all",
            "t2_hoi_models",
            "t3_hoi_model_configs",
            "z1_zip_folders"
        ]
        for folder in folders:
            os.makedirs(root / folder, exist_ok=True)
        return str(root)

    @staticmethod
    def list_projects():
        projects = []
        for d in ProjectManager.BASE_DIR.glob("dataset_*"):
            if d.is_dir():
                projects.append(d.name.replace("dataset_", ""))
        return projects
