import { state } from './state.js';
import { pollPipelineStatus, formatBytes } from './api.js';

export function fetchHOIStats() {
    if (!state.currentProject) return;
    fetch('/api/hoi/stats?project_name=' + state.currentProject).then(r => r.json()).then(data => {
        let totalSize = 0;
        let totalFeatures = 0;
        
        const keys = ['bboxes_keypoints', 'hand_crops', 'hand_masks', 'pinch_crops', 'gpu_crops', 'painted_frames', 'zips'];
        keys.forEach(key => {
            const stat = data[key] || { count: 0, size_bytes: 0 };
            const countEl = document.getElementById(`stat-${key}-count`);
            const sizeEl = document.getElementById(`stat-${key}-size`);
            
            if (countEl) countEl.innerText = stat.count;
            if (sizeEl) sizeEl.innerText = formatBytes(stat.size_bytes);
            
            totalSize += stat.size_bytes;
            if (['hand_crops', 'hand_masks', 'pinch_crops', 'gpu_crops'].includes(key)) {
                totalFeatures += stat.count;
            }
        });
        
        const globalSizeEl = document.getElementById('global-hoi-size');
        if (globalSizeEl) globalSizeEl.innerText = `Data Size: ${formatBytes(totalSize)}`;
        
        const totalFeaturesEl = document.getElementById('stat-total-features');
        if (totalFeaturesEl) totalFeaturesEl.innerText = totalFeatures;
        
        // Legacy support if some old IDs still exist
        if (document.getElementById('stat-painted')) document.getElementById('stat-painted').innerText = data.painted_frames?.count || 0;
        if (document.getElementById('stat-zips')) document.getElementById('stat-zips').innerText = data.zips?.count || 0;
    });
}

export function runPipeline(stepKey) {
    let logStep = '2';
    const section4Steps = [
        'get_bboxes', 'paint_frames', 'generate_hand_crops',
        'generate_hand_masks', 'generate_pinch_crops', 'generate_gpu_crops',
        'generate_zips'
    ];    
    if (section4Steps.includes(stepKey)) logStep = '4';
    else if (stepKey === 'train_hoi' || stepKey === 'test_hoi' || stepKey === 'augment_gt') logStep = '6';
    
    const log = document.getElementById('log-step-' + logStep);
    log.innerText = 'Running ' + stepKey + '...\n';
    
    const statusEl = document.getElementById('status-' + stepKey);
    const stopBtn = document.getElementById('btn-stop-' + stepKey);
 
    if (statusEl) {
        statusEl.style.display = 'block';
        statusEl.innerText = 'Starting...';
    }
    if (stopBtn) stopBtn.style.display = 'inline-block';
    
    const targetTotal = document.getElementById('cfg-sample-max') ? document.getElementById('cfg-sample-max').value : 500;
    
    const extractionSource = document.getElementById('hoi-extraction-source')?.value || 'sampled';
    const extractionLimit = parseInt(document.getElementById('hoi-extraction-limit')?.value) || 0;
    const selectedModel = document.getElementById('hoi-extraction-model')?.value || 'latest';
    const selectedHoiTestModel = document.getElementById('sel-hoi-test-model')?.value;
 
    const body = { 
        project_name: state.currentProject, 
        step_key: stepKey,
        target_total: targetTotal,
        source: extractionSource
    };
    
    if (extractionLimit > 0) body.limit = extractionLimit;
    if (extractionSource === 'video') body.model_path = selectedModel;
    if (stepKey === 'test_hoi' && selectedHoiTestModel) body.model_path = selectedHoiTestModel;
    
    if (stepKey === 'train_hoi' && state.nextHoiVersion) {
        body.v = state.nextHoiVersion.v;
    }
    
    if (stepKey === 'augment_gt') {
        body.neighbor_range = parseInt(document.getElementById('cfg-neighbor-range')?.value) || 2;
    }
 
    fetch('/api/run_pipeline_step', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body)
    }).then(r => r.json()).then(res => {
        if (res.status === 'ok' && res.task_id) {
            state.activeTasks[stepKey] = res.task_id;
            pollPipelineStatus(res.task_id, log, stepKey, (data) => {
                window.updateStatusDots?.();
                if (stepKey === 'sample_yolo') window.fetchSamplingStatus?.();
                
                const section4StepsComplete = [
                    'get_bboxes', 'paint_frames', 'generate_hand_crops',
                    'generate_hand_masks', 'generate_pinch_crops', 'generate_gpu_crops',
                    'generate_zips'
                ];
                if (section4StepsComplete.includes(stepKey)) fetchHOIStats();
            });
        } else {
            log.innerText += 'Error starting pipeline: ' + (res.message || 'Unknown error');
            if (statusEl) statusEl.style.display = 'none';
            if (stopBtn) stopBtn.style.display = 'none';
        }
    });
}

export function stopPipeline(stepKey) {
    if (stepKey === 'batch') {
        state.batchStopped = true;
        // Also stop current active task in batch
        for (const [key, taskId] of Object.entries(state.activeTasks)) {
            stopPipeline(key);
        }
        return;
    }

    const taskId = state.activeTasks[stepKey];
    if (!taskId) return;

    fetch('/api/pipeline/stop', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ task_id: taskId })
    }).then(r => r.json()).then(res => {
        console.log(`[Stop] ${stepKey}: ${res.status} - ${res.message}`);
    });
}

export async function runHOIBatch() {
    const log = document.getElementById('log-step-4');
    const stopBatchBtn = document.getElementById('btn-stop-batch');
    const steps = [
        'get_bboxes', 'generate_hand_crops', 
        'generate_hand_masks', 'generate_pinch_crops', 'generate_gpu_crops'
    ];
    
    state.batchStopped = false;
    if (stopBatchBtn) stopBatchBtn.style.display = 'inline-block';

    const extractionSource = document.getElementById('hoi_extraction_source')?.value || 'sampled';
    const extractionLimit = parseInt(document.getElementById('hoi-extraction-limit')?.value) || 0;
    const selectedModel = document.getElementById('hoi-extraction-model')?.value || 'latest';

    log.innerText = 'Starting HOI Feature Extraction Batch...\n';
    for (const step of steps) {
        if (state.batchStopped) {
            log.innerText += '--- Batch Stopped by User ---\n';
            break;
        }

        log.innerText += '--- Running ' + step + ' ---\n';
        
        const body = { 
            project_name: state.currentProject, 
            step_key: step,
            source: extractionSource
        };
        if (extractionLimit > 0) body.limit = extractionLimit;
        if (extractionSource === 'video') body.model_path = selectedModel;

        const res = await fetch('/api/run_pipeline_step', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body)
        }).then(r => r.json());
        
        if (res.status !== 'ok') {
            log.innerText += 'Error starting ' + step + ': ' + (res.message || 'Unknown error') + '\n';
            break;
        }

        state.activeTasks[step] = res.task_id;
        const statusEl = document.getElementById('status-' + step);
        const stopBtn = document.getElementById('btn-stop-' + step);
        if (statusEl) {
            statusEl.style.display = 'block';
            statusEl.innerText = 'Starting...';
        }
        if (stopBtn) stopBtn.style.display = 'inline-block';

        // Wait for this step to complete
        await new Promise((resolve) => {
            const interval = setInterval(() => {
                fetch('/api/pipeline/status?task_id=' + res.task_id)
                    .then(r => r.json())
                    .then(data => {
                        if (data.logs) {
                            log.innerText += data.logs;
                            log.scrollTop = log.scrollHeight;
                        }
                        if (statusEl) {
                            statusEl.innerText = `Running... ${data.progress}%`;
                        }
                        if (data.status === 'done' || data.status === 'error' || data.status === 'stopped') {
                            clearInterval(interval);
                            delete state.activeTasks[step];
                            if (stopBtn) stopBtn.style.display = 'none';
                            if (statusEl) {
                                statusEl.innerText = data.status === 'done' ? 'Completed' : (data.status === 'stopped' ? 'Stopped' : 'Failed');
                                statusEl.style.color = data.status === 'done' ? 'var(--accent-green)' : (data.status === 'stopped' ? 'var(--accent-orange)' : 'red');
                            }
                            if (data.status !== 'done') state.batchStopped = true;
                            resolve();
                        }
                    });
            }, 1500);
        });
        
        fetchHOIStats();
    }
    if (stopBatchBtn) stopBatchBtn.style.display = 'none';
    window.updateStatusDots?.();
}

export function deleteHOIFolder(targetSubdir) {
    if (!confirm(`Are you sure you want to delete the folder ${targetSubdir}? This cannot be undone.`)) return;
    
    fetch('/api/hoi/delete', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            project_name: state.currentProject,
            target_subdir: targetSubdir
        })
    }).then(r => r.json()).then(res => {
        if (res.status === 'ok') {
            alert('Folder deleted.');
            fetchHOIStats();
        } else {
            alert('Error: ' + res.message);
        }
    });
}
