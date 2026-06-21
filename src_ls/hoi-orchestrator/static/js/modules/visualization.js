import { state } from './state.js';
import { pollPipelineStatus } from './api.js';

export function refreshResultReports() {
    if (!state.currentProject) return;
    const sel = document.getElementById('sel-hoi-viewer-report');
    if (!sel) return;
    sel.innerHTML = '<option value="">-- Fetching... --</option>';
    
    fetch(`/api/results/list?project_name=${state.currentProject}`)
        .then(r => r.json())
        .then(data => {
            sel.innerHTML = '<option value="">-- Select Analysis Report --</option>';
            if (!data || data.length === 0) {
                sel.innerHTML = '<option value="">-- No reports found --</option>';
                return;
            }
            data.forEach(r => {
                const opt = document.createElement('option');
                opt.value = r.rel_path || r.name;
                opt.innerText = `${r.name} (${r.modified})`;
                sel.appendChild(opt);
            });
        });
}

export function refreshStatsList() {
    if (!state.currentProject) return;
    const sel = document.getElementById('sel-hoi-stats-file');
    if (!sel) return;
    sel.innerHTML = '<option value="">-- Fetching... --</option>';
    
    fetch(`/api/stats/list?project_name=${state.currentProject}`)
        .then(r => r.json())
        .then(data => {
            sel.innerHTML = '<option value="">-- Select Statistics File --</option>';
            if (!data || data.length === 0) {
                sel.innerHTML = '<option value="">-- No stats found --</option>';
                return;
            }
            data.forEach(r => {
                const opt = document.createElement('option');
                opt.value = r.rel_path || r.name;
                opt.innerText = `${r.name} (${r.modified})`;
                sel.appendChild(opt);
            });
        });
}

export function loadStatsOnly() {
    const filename = document.getElementById('sel-hoi-stats-file').value;
    if (!filename) return;

    fetch(`/api/results/data/${filename}?project_name=${state.currentProject}`)
        .then(r => r.json())
        .then(data => {
            const modelInfo = {
                name: filename.replace('.results', ''),
                metrics: {
                    verb: { acc: data.test_verb_acc, f1: data.test_verb_f1, map: data.test_verb_map },
                    obj: { acc: data.test_obj_acc, f1: data.test_obj_f1, map: data.test_obj_map },
                    combined_map: (data.test_verb_map + data.test_obj_map) / 2
                }
            };
            renderResultStats(modelInfo);
            renderDetailedStats(data);
            document.getElementById('result-stats-container').scrollIntoView({ behavior: 'smooth' });
        });
}

export function generateResultReport() {
    if (!state.currentProject) return;
    const modelPath = document.getElementById('sel-hoi-viewer-model').value;
    if (!modelPath) {
        alert("Please select a model first.");
        return;
    }
    
    const statusDiv = document.getElementById('status-generate-results');
    statusDiv.style.display = 'block';
    statusDiv.innerText = "Generating analysis report...";
    
    const logElement = document.getElementById('log-step-7');
    if (logElement) {
        logElement.innerText = "Starting report generation...\n";
    }
    
    const stopBtn = document.getElementById('btn-stop-generate-results');
    if (stopBtn) {
        stopBtn.style.display = 'inline-block';
    }
    
    fetch('/api/results/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            project_name: state.currentProject,
            model_path: modelPath
        })
    }).then(r => r.json()).then(res => {
        if (res.status === 'ok') {
            state.activeTasks['generate-results'] = res.task_id;
            pollPipelineStatus(res.task_id, logElement, 'generate-results', (data) => {
                refreshResultReports();
            });
        } else {
            statusDiv.innerText = "Error: " + res.message;
            if (logElement) {
                logElement.innerText += "Error starting: " + res.message + "\n";
            }
        }
    });
}

window.resultViewerData = null;
window.currentResultIdx = 0;

export function loadResultViewer() {
    const reportName = document.getElementById('sel-hoi-viewer-report').value;
    if (!reportName) return;

    fetch(`/api/results/data/${reportName}?project_name=${state.currentProject}`)
        .then(r => r.json())
        .then(data => {
            if (data.frames) {
                window.resultViewerData = data.frames;
                renderResultStats(data.model_info);

                const resultsName = reportName.replace('_viewer.json', '.results');
                fetch(`/api/results/data/${resultsName}?project_name=${state.currentProject}`)
                    .then(r => r.ok ? r.json() : null)
                    .then(resultsData => {
                        if (resultsData) {
                            renderDetailedStats(resultsData);
                        } else {
                            const detailedContainer = document.getElementById('result-detailed-stats');
                            if (detailedContainer) detailedContainer.innerHTML = '';
                        }
                    });
            } else {
                window.resultViewerData = data;
                document.getElementById('result-stats-container').style.display = 'none';
            }

            window.currentResultIdx = 0;
            document.getElementById('result-viewer-container').style.display = 'block';
            renderResultFrame();
        });
}

export function renderDetailedStats(data) {
    const detailedContainer = document.getElementById('result-detailed-stats');
    if (!detailedContainer) return;

    let html = `<h4 style="color: var(--accent-blue); margin-top: 0; border-bottom: 1px solid var(--border-color); padding-bottom: 5px; text-transform: uppercase;">CLASS BREAKDOWN</h4>`;
    html += `<div style="display: grid; grid-template-columns: 1fr 1fr; gap: 30px; margin-top: 15px;">`;

    const renderTable = (report, title) => {
        if (!report) return '';
        let tableHtml = `<div><h5 style="color: var(--text-muted); margin-top: 0;">${title}</h5><table style="width: 100%; font-size: 0.85rem; border-collapse: collapse;">
            <thead>
                <tr style="border-bottom: 1px solid var(--border-color); text-align: left;">
                    <th style="padding: 4px;">Class</th>
                    <th style="padding: 4px;">Prec</th>
                    <th style="padding: 4px;">Rec</th>
                    <th style="padding: 4px;">F1</th>
                    <th style="padding: 4px;">Supp</th>
                </tr>
            </thead>
            <tbody>`;

        for (const key in report) {
            if (key === 'accuracy' || key === 'macro avg' || key === 'weighted avg') continue;
            const row = report[key];
            tableHtml += `<tr style="border-bottom: 1px solid #333;">
                <td style="padding: 4px; color: var(--accent-blue);">${key}</td>
                <td style="padding: 4px;">${row.precision.toFixed(2)}</td>
                <td style="padding: 4px;">${row.recall.toFixed(2)}</td>
                <td style="padding: 4px;">${row['f1-score'].toFixed(2)}</td>
                <td style="padding: 4px;">${row.support}</td>
            </tr>`;
        }
        tableHtml += `</tbody></table></div>`;
        return tableHtml;
    };

    html += renderTable(data.test_report_verbs, 'Verbs');
    html += renderTable(data.test_report_objs, 'Objects');
    html += `</div>`;
    detailedContainer.innerHTML = html;
}

export function renderResultStats(info) {
    if (!info || !info.metrics) {
        document.getElementById('result-stats-container').style.display = 'none';
        return;
    }

    const container = document.getElementById('result-stats-container');
    const content = document.getElementById('result-stats-content');
    const combined = document.getElementById('result-stats-combined');

    container.style.display = 'block';

    const formatMetric = (val) => `<b style="color: var(--accent-orange); font-family: monospace;">${(val * 100).toFixed(2)}%</b>`;

    content.innerHTML = `
        <div>
            <h4 style="color: var(--accent-blue); margin-top: 0; border-bottom: 1px solid var(--border-color); padding-bottom: 5px;">VERB METRICS</h4>
            <div style="display: flex; flex-direction: column; gap: 8px; margin-top: 10px;">
                <div style="display: flex; justify-content: space-between;"><span>Accuracy:</span> ${formatMetric(info.metrics.verb.acc)}</div>
                <div style="display: flex; justify-content: space-between;"><span>F1 Score:</span> ${formatMetric(info.metrics.verb.f1)}</div>
                <div style="display: flex; justify-content: space-between;"><span>mAP:</span> ${formatMetric(info.metrics.verb.map)}</div>
            </div>
        </div>
        <div>
            <h4 style="color: var(--accent-blue); margin-top: 0; border-bottom: 1px solid var(--border-color); padding-bottom: 5px;">OBJECT METRICS</h4>
            <div style="display: flex; flex-direction: column; gap: 8px; margin-top: 10px;">
                <div style="display: flex; justify-content: space-between;"><span>Accuracy:</span> ${formatMetric(info.metrics.obj.acc)}</div>
                <div style="display: flex; justify-content: space-between;"><span>F1 Score:</span> ${formatMetric(info.metrics.obj.f1)}</div>
                <div style="display: flex; justify-content: space-between;"><span>mAP:</span> ${formatMetric(info.metrics.obj.map)}</div>
            </div>
        </div>
    `;

    combined.innerHTML = `
        <div style="font-size: 1.1rem; font-weight: bold;">
            COMBINED mAP: <span style="color: var(--accent-orange); font-size: 1.3rem; margin-left: 10px;">${(info.metrics.combined_map * 100).toFixed(2)}%</span>
        </div>
        <div style="font-size: 0.8rem; color: var(--text-muted); margin-top: 5px; text-transform: uppercase;">Model: ${info.name}</div>
    `;
}

export function navResultViewer(dir) {
    if (!window.resultViewerData) return;
    const len = window.resultViewerData.length;
    if (dir === 'next') window.currentResultIdx = (window.currentResultIdx + 1) % len;
    else if (dir === 'prev') window.currentResultIdx = (window.currentResultIdx - 1 + len) % len;
    else if (dir === 'random') window.currentResultIdx = Math.floor(Math.random() * len);
    else if (dir === 'jump') {
        let val = parseInt(document.getElementById('res-viewer-index-input').value);
        if (isNaN(val)) val = 0;
        window.currentResultIdx = Math.max(0, Math.min(len - 1, val));
    }
    renderResultFrame();
}

export function renderResultFrame() {
    if (!window.resultViewerData) return;
    const frame = window.resultViewerData[window.currentResultIdx];
    const canvas = document.getElementById('resViewerCanvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const img = new Image();
    
    document.getElementById('res-viewer-frame-id').innerText = frame.filename;
    document.getElementById('res-viewer-index-info').innerText = `(${window.currentResultIdx + 1} / ${window.resultViewerData.length})`;
    document.getElementById('res-viewer-index-input').value = window.currentResultIdx;

    const imgUrl = `/api/hoi/image/${state.currentProject}/3_2_1_sampled_and_painted_frames_for_model_train/${frame.filename}`;
    
    img.onload = () => {
        canvas.width = img.width;
        canvas.height = img.height;
        ctx.drawImage(img, 0, 0);
        
        const drawKP = (kp, color) => {
            if (!kp) return;
            kp.forEach(pt => {
                const [x, y, z] = pt;
                if (x > 0 || y > 0) {
                    ctx.fillStyle = color;
                    ctx.beginPath();
                    ctx.arc(x * canvas.width, y * canvas.height, 4, 0, Math.PI * 2);
                    ctx.fill();
                }
            });
        };
        drawKP(frame.keypoints.l, '#4363d8');
        drawKP(frame.keypoints.r, '#e6194b');

        const drawBBox = (bbox, color) => {
            if (!bbox) return;
            const [x1, y1, x2, y2] = bbox;
            ctx.strokeStyle = color;
            ctx.lineWidth = 3;
            ctx.strokeRect(x1 * canvas.width, y1 * canvas.height, (x2 - x1) * canvas.width, (y2 - y1) * canvas.height);
        };
        drawBBox(frame.bboxes.l, '#4363d8');
        drawBBox(frame.bboxes.r, '#e6194b');
        
        const details = document.getElementById('res-viewer-details');
        const formatLabel = (gt, pr) => {
            const color = (gt === pr) ? '#44ff44' : '#ffcc00';
            return `<div style="margin-bottom: 5px;">GT: <b style="color: #44ff44;">${gt}</b></div>
                    <div style="margin-bottom: 15px;">PR: <b style="color: ${color};">${pr}</b></div>`;
        };
        
        details.innerHTML = `
            <div style="margin-bottom: 25px;">
                <h5 style="color: #4363d8; margin-bottom: 10px; border-bottom: 1px solid #444;">LEFT HAND</h5>
                <div style="font-size: 0.9rem;">
                    <div style="color: var(--text-muted); font-size: 0.8rem;">VERB</div>
                    ${formatLabel(frame.gt.l_verb, frame.pred.l_verb)}
                    <div style="color: var(--text-muted); font-size: 0.8rem;">OBJECT</div>
                    ${formatLabel(frame.gt.l_obj, frame.pred.l_obj)}
                </div>
            </div>
            <div style="margin-bottom: 25px;">
                <h5 style="color: #e6194b; margin-bottom: 10px; border-bottom: 1px solid #444;">RIGHT HAND</h5>
                <div style="font-size: 0.9rem;">
                    <div style="color: var(--text-muted); font-size: 0.8rem;">VERB</div>
                    ${formatLabel(frame.gt.r_verb, frame.pred.r_verb)}
                    <div style="color: var(--text-muted); font-size: 0.8rem;">OBJECT</div>
                    ${formatLabel(frame.gt.r_obj, frame.pred.r_obj)}
                </div>
            </div>
        `;
    };
    img.src = imgUrl;
}

window.currentSampleIndex = -1;
window.totalSamplesCount = 0;

export function fetchSample(mode = 'random') {
    if (!state.currentProject) return;
    const display = document.getElementById('sample-viewer-display');
    const frameIdLabel = document.getElementById('sample-viewer-frame-id');
    const indexInfo = document.getElementById('sample-viewer-index-info');
    
    let url = `/api/hoi/sample?project_name=${state.currentProject}`;
    if (mode === 'next' && window.currentSampleIndex >= 0) {
        url += `&index=${window.currentSampleIndex + 1}`;
    } else if (mode === 'prev' && window.currentSampleIndex >= 1) {
        url += `&index=${window.currentSampleIndex - 1}`;
    }
    
    display.innerHTML = '<p style="color: var(--text-muted); text-align: center; padding: 40px;">Fetching frame and features...</p>';
    
    fetch(url).then(r => r.json()).then(data => {
        if (data.status !== 'ok') {
            display.innerHTML = `<p style="color: var(--accent-orange); text-align: center; padding: 40px;">${data.message || 'Error fetching sample'}</p>`;
            return;
        }
        
        window.currentSampleIndex = data.current_index;
        window.totalSamplesCount = data.total_samples;
        
        frameIdLabel.innerText = data.frame_id;
        if (indexInfo) indexInfo.innerText = `(${window.currentSampleIndex + 1} of ${window.totalSamplesCount})`;
        
        document.getElementById('btn-sample-prev').disabled = window.currentSampleIndex <= 0;
        document.getElementById('btn-sample-next').disabled = window.currentSampleIndex >= window.totalSamplesCount - 1;
        
        display.innerHTML = '';
        const features = data.features;
        const projectName = data.project_name;
        
        if (features.original) {
            const section = document.createElement('div');
            section.innerHTML = `<h5 class="feature-label" style="margin-bottom: 10px;">Original Frame (${features.original})</h5>`;
            const img = document.createElement('img');
            img.src = `/api/hoi/image/${projectName}/${features.original}/${features.original_filename}`;
            img.style.width = '100%';
            img.style.maxHeight = '500px';
            img.style.objectFit = 'contain';
            img.style.borderRadius = '6px';
            img.style.border = '1px solid var(--border-color)';
            section.appendChild(img);
            display.appendChild(section);
        }

        const sides = ['left', 'right'];
        sides.forEach(side => {
            const handCrop = features.hand_crops.find(f => f.includes(`_${side}_hand.jpg`));
            if (handCrop) {
                const row = document.createElement('div');
                row.className = 'feature-row';
                
                const label = document.createElement('div');
                label.className = 'feature-label';
                label.innerText = `Hand (${side})`;
                row.appendChild(label);
                
                const imgCrop = document.createElement('img');
                imgCrop.src = `/api/hoi/image/${projectName}/4_2_hand_crops/${handCrop}`;
                imgCrop.title = handCrop;
                row.appendChild(imgCrop);
                
                const maskName = features.masks.find(m => m.includes(`_${side}_mask.png`));
                if (maskName) {
                    const imgMask = document.createElement('img');
                    imgMask.src = `/api/hoi/image/${projectName}/4_3_hand_masks/${maskName}`;
                    imgMask.style.background = '#000';
                    imgMask.title = maskName;
                    row.appendChild(imgMask);
                }
                
                const kpBadge = document.createElement('span');
                kpBadge.innerText = features.keypoints ? 'Keypoints ✓' : 'Keypoints ✗';
                kpBadge.className = features.keypoints ? 'badge badge-success' : 'badge badge-danger';
                row.appendChild(kpBadge);
                display.appendChild(row);
            }
        });

        if (features.gpu_crops.length > 0) {
            const row = document.createElement('div');
            row.className = 'feature-row';
            row.innerHTML = `<div class="feature-label">GPU Objects</div>`;
            features.gpu_crops.forEach(g => {
                const img = document.createElement('img');
                img.src = `/api/hoi/image/${projectName}/4_5_gpu_crops/${g}`;
                img.title = g;
                row.appendChild(img);
            });
            display.appendChild(row);
        }

        if (features.pinch_crops.length > 0) {
            const row = document.createElement('div');
            row.className = 'feature-row';
            row.innerHTML = `<div class="feature-label">Pinch Crops</div>`;
            features.pinch_crops.forEach(p => {
                const img = document.createElement('img');
                img.src = `/api/hoi/image/${projectName}/4_4_pinch_crops/${p}`;
                img.title = p;
                row.appendChild(img);
            });
            display.appendChild(row);
        }
    });
}
