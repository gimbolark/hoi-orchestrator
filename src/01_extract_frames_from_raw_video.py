
import cv2
import pandas as pd
import numpy as np
from tqdm import tqdm

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.common.config import DIRS, FRAME_SAMPLE_INTERVAL, NEIGHBOR_RANGE

def extract_frames(video_path, video_id, output_dir):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    for i in tqdm(range(0, total_frames, FRAME_SAMPLE_INTERVAL), desc=f"Frames {video_id}"):
        for offset in range(-NEIGHBOR_RANGE, NEIGHBOR_RANGE + 1):
            frame_idx = i + offset
            if frame_idx < 0 or frame_idx >= total_frames:
                continue
            
            output_name = f"v2_{video_id}_{str(frame_idx).zfill(6)}.jpg"
            output_path = os.path.join(output_dir, output_name)
            
            if os.path.exists(output_path):
                continue

            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if ret:
                cv2.imwrite(output_path, frame)
    
    cap.release()

def extract_clips(video_path, video_id, timestamps_df, output_dir):
    video_df = timestamps_df[timestamps_df['video_id'] == video_id]
    if video_df.empty:
        print(f"No timestamps found for {video_id}")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    for _, row in tqdm(video_df.iterrows(), total=len(video_df), desc=f"Clips {video_id}"):
        start_frame = int(row['start_frame'])
        end_frame = int(row['end_frame'])
        cycle_id = row['cycle_id']
        
        output_name = f"{video_id}_{cycle_id}.mp4"
        output_path = os.path.join(output_dir, output_name)
        
        if os.path.exists(output_path):
            continue

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        for f in range(start_frame, end_frame + 1):
            ret, frame = cap.read()
            if ret:
                out.write(frame)
            else:
                break
        out.release()
    
    cap.release()

def main():
    os.makedirs(DIRS["all_frames"], exist_ok=True)
    os.makedirs(DIRS["all_clips"], exist_ok=True)
    
    csv_path = os.path.join(DIRS["raw_video"], "timestamps.csv")
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found. Expected columns: video_id, video_filename, start_frame, end_frame, cycle_id")
        video_files = [f for f in os.listdir(DIRS["raw_video"]) if f.endswith(('.mp4', '.avi', '.mov'))]
        for v_file in video_files:
            video_id = os.path.splitext(v_file)[0]
            video_path = os.path.join(DIRS["raw_video"], v_file)
            extract_frames(video_path, video_id, DIRS["all_frames"])
        return

    df = pd.read_csv(csv_path)
    
    unique_videos = df[['video_id', 'video_filename']].drop_duplicates()
    
    for _, row in unique_videos.iterrows():
        video_id = row['video_id']
        video_filename = row['video_filename']
        video_path = os.path.join(DIRS["raw_video"], video_filename)
        
        if not os.path.exists(video_path):
            print(f"Warning: Video file {video_path} not found.")
            continue
            
        print(f"\nProcessing {video_id}...")
        extract_frames(video_path, video_id, DIRS["all_frames"])
        extract_clips(video_path, video_id, df, DIRS["all_clips"])

if __name__ == "__main__":
    main()
