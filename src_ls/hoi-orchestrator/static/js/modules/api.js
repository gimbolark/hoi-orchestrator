import { state } from './state.js';

export function pollPipelineStatus(taskId, logElement, stepKey, onComplete) {
    const statusEl = document.getElementById('status-' + stepKey);
    const stopBtn = document.getElementById('btn-stop-' + stepKey);
    
    const interval = setInterval(() => {
        fetch('/api/pipeline/status?task_id=' + taskId)
            .then(r => r.json())
            .then(data => {
                if (data.status === 'error' && data.message === 'Task not found') {
                    clearInterval(interval);
                    delete state.activeTasks[stepKey];
                    if (stopBtn) stopBtn.style.display = 'none';
                    return;
                }
                
                if (data.logs) {
                    const lines = data.logs.split('\n');
                    lines.forEach(line => {
                        if (line.startsWith('\r')) {
                            const cleanLine = line.substring(1);
                            const currentText = logElement.innerText;
                            const lastNewline = currentText.lastIndexOf('\n');
                            if (lastNewline !== -1) {
                                logElement.innerText = currentText.substring(0, lastNewline + 1) + cleanLine;
                            } else {
                                logElement.innerText = cleanLine;
                            }
                        } else if (line) {
                            logElement.innerText += line + '\n';
                        }
                    });
                    logElement.scrollTop = logElement.scrollHeight;
                }
                
                if (statusEl) {
                    let text = `Running...`;
                    if (data.progress > 0) text += ` ${data.progress}%`;
                    if (data.eta) text += ` (ETA: ${data.eta})`;
                    statusEl.innerText = text;
                }
                
                if (data.status === 'done' || data.status === 'error' || data.status === 'stopped') {
                    clearInterval(interval);
                    delete state.activeTasks[stepKey];
                    if (stopBtn) stopBtn.style.display = 'none';

                    if (statusEl) {
                        statusEl.innerText = data.status === 'done' ? 'Completed' : (data.status === 'stopped' ? 'Stopped' : 'Failed');
                        statusEl.style.color = data.status === 'done' ? 'var(--accent-green)' : (data.status === 'stopped' ? 'var(--accent-orange)' : 'red');
                        setTimeout(() => { 
                            statusEl.style.display = 'none'; 
                            statusEl.style.color = 'var(--accent-orange)'; 
                        }, 5000);
                    }
                    if (onComplete) onComplete(data);
                }
            });
    }, 1000);
}

export function formatBytes(bytes, decimals = 2) {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const dm = decimals < 0 ? 0 : decimals;
    const sizes = ['Bytes', 'KB', 'MB', 'GB', 'TB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(dm)) + ' ' + sizes[i];
}
