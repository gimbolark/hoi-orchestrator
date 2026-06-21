import subprocess
import os
import sys
import threading
import uuid
import re
from pathlib import Path

class PipelineRunner:
    SRC_DIR = Path("/home/gimbo/code/repos/hand-object-final/src")
    PROJECT_ROOT = Path("/home/gimbo/code/repos/hand-object-final")
    
    active_tasks = {}
    _lock = threading.Lock()

    @staticmethod
    def parse_tqdm_line(line, task_id):
        match = re.search(r'(\d+)%\|.*\|.*\[.*<(.*?),', line)
        if match:
            with PipelineRunner._lock:
                task = PipelineRunner.active_tasks.get(task_id)
                if task:
                    task['progress'] = int(match.group(1))
                    task['eta'] = match.group(2).strip()
            return True
        return False

    @staticmethod
    def _monitor_process(process, task_id):
        for line in iter(process.stdout.readline, ''):
            if not line:
                break
            
            is_tqdm = PipelineRunner.parse_tqdm_line(line, task_id)
            
            with PipelineRunner._lock:
                task = PipelineRunner.active_tasks.get(task_id)
                if task:
                    if is_tqdm:
                        task['logs'].append("\r" + line)
                    else:
                        task['logs'].append(line)
            
        process.wait()
        with PipelineRunner._lock:
            task = PipelineRunner.active_tasks.get(task_id)
            if task:
                task['status'] = 'done' if process.returncode == 0 else 'error'
                if process.returncode != 0:
                    task['logs'].append(f"\nProcess exited with code {process.returncode}\n")

    @staticmethod
    def start_script_async(script_name, project_name, extra_args=None, extra_env=None):
        script_path = PipelineRunner.SRC_DIR / script_name
        if not script_path.exists():
            return None, f"Script {script_name} not found"

        dataset_root = PipelineRunner.PROJECT_ROOT / f"dataset_{project_name}"
        
        env = os.environ.copy()
        env["DATASET_ROOT"] = str(dataset_root)
        env["PYTHONPATH"] = str(PipelineRunner.PROJECT_ROOT)
        
        if extra_env:
            for k, v in extra_env.items():
                env[k] = str(v)

        cmd = [sys.executable, "-u", str(script_path)]
        if extra_args:
            cmd.extend(extra_args)

        task_id = str(uuid.uuid4())
        
        try:
            process = subprocess.Popen(
                cmd, 
                env=env, 
                stdout=subprocess.PIPE, 
                stderr=subprocess.STDOUT, 
                text=True,
                bufsize=1,
                universal_newlines=True
            )
            
            with PipelineRunner._lock:
                PipelineRunner.active_tasks[task_id] = {
                    'process': process,
                    'status': 'running',
                    'progress': 0,
                    'eta': '',
                    'logs': []
                }
            
            thread = threading.Thread(target=PipelineRunner._monitor_process, args=(process, task_id))
            thread.daemon = True
            thread.start()
            
            return task_id, None
        except Exception as e:
            return None, str(e)

    @staticmethod
    def get_task_status(task_id):
        with PipelineRunner._lock:
            task = PipelineRunner.active_tasks.get(task_id)
            if not task:
                return None
            
            logs = "".join(task['logs'])
            task['logs'] = []
            
            return {
                'status': task['status'],
                'progress': task['progress'],
                'eta': task['eta'],
                'logs': logs
            }

    @staticmethod
    def stop_task(task_id):
        with PipelineRunner._lock:
            task = PipelineRunner.active_tasks.get(task_id)
            if not task:
                return False, "Task not found"
            
            if task['status'] == 'running':
                process = task['process']
                try:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                    
                    task['status'] = 'stopped'
                    task['logs'].append("\nTask stopped by user.\n")
                    return True, "Task stopped"
                except Exception as e:
                    return False, str(e)
            else:
                return False, f"Task is not running (status: {task['status']})"

    @staticmethod
    def run_script(script_name, project_name, extra_args=None, extra_env=None):
        task_id, error = PipelineRunner.start_script_async(script_name, project_name, extra_args, extra_env)
        if error:
            return False, error
            
        task = PipelineRunner.active_tasks[task_id]
        task['process'].wait()
        
        status_data = PipelineRunner.get_task_status(task_id)
        return status_data['status'] == 'done', status_data['logs']
