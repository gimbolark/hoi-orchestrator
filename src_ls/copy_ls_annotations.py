import os
import requests
import json

# Try to load environment variables from root .env
try:
    from dotenv import load_dotenv
    from pathlib import Path
    root_env = Path(__file__).parent.parent / ".env"
    if root_env.exists():
        load_dotenv(root_env)
except ImportError:
    pass

URL = os.getenv("LABEL_STUDIO_URL", "http://localhost:8888").rstrip('/')
API_KEY = os.getenv("LABEL_STUDIO_API_KEY", "cc1d4d868564a3c26957a8c925a90fe82290dc79")
HEADERS = {
    "Authorization": f"Token {API_KEY}",
    "User-Agent": "curl/7.68.0"
}

SRC_PROJECT_ID = 9
DST_PROJECT_ID = 10

def get_filename(data_dict):
    val = data_dict.get('image', '')
    if not val:
        val = next(iter(data_dict.values()), '')
    
    if '?d=' in val:
        val = val.split('?d=')[-1]
    return os.path.basename(val)

def main():
    print(f"Fetching tasks from destination project {DST_PROJECT_ID}...")
    res = requests.get(f"{URL}/api/projects/{DST_PROJECT_ID}/export?export_type=JSON&download_all_tasks=true", headers=HEADERS)
    print(f"Dest Export Status: {res.status_code}")
    if res.status_code != 200:
        print(f"Error: {res.text[:500]}")
        return
    dst_tasks = res.json()
    
    dst_map = {}
    for t in dst_tasks:
        fname = get_filename(t['data'])
        dst_map[fname] = t['id']
    
    print(f"Found {len(dst_map)} tasks in destination project.")

    print(f"Fetching tasks from source project {SRC_PROJECT_ID}...")
    res = requests.get(f"{URL}/api/projects/{SRC_PROJECT_ID}/export?export_type=JSON&download_all_tasks=true", headers=HEADERS)
    print(f"Src Export Status: {res.status_code}")
    if res.status_code != 200:
        print(f"Error: {res.text[:500]}")
        return
    src_tasks = res.json()
    
    copied_count = 0
    for t in src_tasks:
        if not t.get('annotations'):
            continue
            
        fname = get_filename(t['data'])
        if fname in dst_map:
            dst_task_id = dst_map[fname]
            
            for ann in t['annotations']:
                new_ann = {
                    "result": ann['result'],
                    "was_cancelled": ann.get('was_cancelled', False),
                    "ground_truth": ann.get('ground_truth', False),
                    "task": dst_task_id
                }
                
                post_res = requests.post(
                    f"{URL}/api/annotations",
                    headers=HEADERS,
                    json=new_ann
                )
                if post_res.status_code == 201:
                    copied_count += 1
                else:
                    print(f"Failed to copy annotation for {fname}: {post_res.text}")
        
    print(f"Finished. Copied {copied_count} annotations.")

if __name__ == "__main__":
    main()
