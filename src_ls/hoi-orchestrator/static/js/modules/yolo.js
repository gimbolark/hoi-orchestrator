import { state } from './state.js';

export function fetchModels() {
    // YOLO Models
    fetch('/api/get_models').then(r => r.json()).then(models => {
        const sel = document.getElementById('sel-yolo-model');
        const hoiSel = document.getElementById('hoi-extraction-model');
        const cfg = (state.currentProject && state.projectConfigs[state.currentProject]) ? state.projectConfigs[state.currentProject] : {};
        
        const optionsHtml = '<option value="latest">Latest Trained (latest.pt)</option>' + 
            models.filter(m => m.name !== 'latest.pt').map(m => `<option value="${m.path}">${m.name} (${m.size})</option>`).join('');
            
        if (sel) {
            const currentVal = sel.value || cfg.selected_model;
            sel.innerHTML = optionsHtml;
            sel.value = currentVal || 'latest';
        }
        if (hoiSel) {
            const currentVal = hoiSel.value || cfg.selected_yolo_model;
            hoiSel.innerHTML = optionsHtml;
            hoiSel.value = currentVal || 'latest';
        }
        updateBackendStatus();
    });

    // HOI Models (Transformer)
    fetch('/api/get_hoi_models').then(r => r.json()).then(models => {
        const testSel = document.getElementById('sel-hoi-test-model');
        const viewerSel = document.getElementById('sel-hoi-viewer-model');
        
        const cfg = (state.currentProject && state.projectConfigs[state.currentProject]) ? state.projectConfigs[state.currentProject] : {};
        const optionsHtml = models.map(m => `<option value="${m.path}">${m.name} (${m.size})</option>`).join('');

        if (testSel) {
            const currentVal = testSel.value || cfg.selected_hoi_model;
            testSel.innerHTML = optionsHtml;
            if (currentVal && models.some(m => m.path === currentVal)) {
                testSel.value = currentVal;
                window.fetchModelResults?.();
            }
        }

        if (viewerSel) {
            viewerSel.innerHTML = '<option value="">-- Select Model to Analyze --</option>' + optionsHtml;
        }
    });

    window.fetchHOIConfigs?.();
}

export function updateActiveModel() {
    if (!state.currentProject) return;
    const model = document.getElementById('sel-yolo-model').value;
    const cfg = state.projectConfigs[state.currentProject] || {};
    const mode = cfg.model_mode || 'off';

    fetch('/api/update_config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            project_id: state.currentProject,
            model_mode: mode,
            selected_model: model
        })
    }).then(r => r.json()).then(res => {
        if (res.status === 'ok') {
            if (state.projectConfigs[state.currentProject]) {
                state.projectConfigs[state.currentProject].selected_model = model;
            }
            updateBackendStatus();
        }
    });
}

export function fetchLabelingStats(refreshMetadata = false) {
    if (!state.currentProject) return;
    
    if (refreshMetadata) {
        fetchModels();
        window.fetchLSProjects?.();
    }

    fetch('/api/labeling/stats?project_name=' + state.currentProject).then(r => r.json()).then(data => {
        document.getElementById('stat-total').innerText = data.total;
        document.getElementById('stat-labeled').innerText = data.labeled;
        const pct = data.total > 0 ? Math.round((data.labeled / data.total) * 100) : 0;
        document.getElementById('stat-percent').innerText = pct + '%';
        updateBackendStatus();
    });
}

export function updateBackendStatus() {
    if (!state.currentProject) return;
    const cfg = state.projectConfigs[state.currentProject] || {};
    const mode = cfg.model_mode || 'off';
    const lsId = cfg.ls_project_id;
    const latest = cfg.latest_model_name || 'None';

    // Sync dropdown with config if possible
    const sel = document.getElementById('sel-yolo-model');
    if (sel && cfg.selected_model) {
        // Only set if the option exists (might not be loaded yet)
        for (let i = 0; i < sel.options.length; i++) {
            if (sel.options[i].value === cfg.selected_model) {
                sel.value = cfg.selected_model;
                break;
            }
        }
    }

    const selectedDropdown = document.getElementById('sel-yolo-model') ? document.getElementById('sel-yolo-model').value : 'latest';
    const selected = (selectedDropdown === 'latest') ? 'latest.pt' : selectedDropdown.split('/').pop();
    
    const modeEl = document.getElementById('active-backend-mode');
    const modelEl = document.getElementById('active-model-name');
    const selectedEl = document.getElementById('active-model-selected');
    const latestEl = document.getElementById('active-model-latest');
    const badge = document.getElementById('backend-status-badge');
    const box = document.getElementById('ml-backend-box');
    const header = document.getElementById('ml-backend-header');

    if (modeEl) modeEl.innerText = mode.toUpperCase();
    if (modelEl) modelEl.innerText = `Selected: ${selected} | Latest: ${latest}`;
    if (selectedEl) selectedEl.innerText = selected;
    if (latestEl) latestEl.innerText = latest;
    
    // Add visual feedback for Section 3
    const section3Card = document.querySelector('#step-3-content .card');
    if (section3Card) {
        if (mode.toLowerCase() === 'yolo' || mode.toLowerCase() === 'dino') {
            section3Card.classList.add('active-model-bg');
        } else {
            section3Card.classList.remove('active-model-bg');
        }
    }

    // Update prediction mode toggle
    const predictionSegments = document.querySelectorAll('#prediction-mode-toggle .segment');
    predictionSegments.forEach(s => {
        if (s.getAttribute('data-mode') === mode.toLowerCase()) {
            s.classList.add('active');
        } else {
            s.classList.remove('active');
        }
    });

    // HOI specific Prediction Assistance toggle (ON if mode is OFF and temporal is ON)
    const hoiPredictionSegments = document.querySelectorAll('#prediction-mode-toggle-hoi .segment');
    const temporalMode = window.getActiveTemporalMode?.(); 
    hoiPredictionSegments.forEach(s => {
        const sMode = s.getAttribute('data-mode');
        if (sMode === 'on') {
            if (mode.toLowerCase() === 'off' && (temporalMode === 'on' || temporalMode === 'debug')) s.classList.add('active');
            else s.classList.remove('active');
        } else if (sMode === 'off') {
            if (mode.toLowerCase() !== 'off' || temporalMode === 'off') s.classList.add('active');
            else s.classList.remove('active');
        }
    });

    if (lsId && mode.toLowerCase() !== 'off') {
        if (badge) {
            badge.innerText = 'Connected';
            badge.className = 'badge badge-success';
        }
        if (box) box.style.borderColor = 'var(--accent-green)';
        if (header) {
            header.style.background = 'var(--accent-green)';
            header.style.color = '#000';
        }
    } else {
        if (badge) {
            badge.innerText = (lsId && mode.toLowerCase() === 'off') ? 'OFF' : 'Disconnected';
            badge.className = 'badge badge-secondary';
        }
        if (box) box.style.borderColor = 'var(--border-color)';
        if (header) {
            header.style.background = 'var(--bg-hover)';
            header.style.color = 'var(--text-primary)';
        }
    }
}

export function setBackendMode(mode) {
    const model = document.getElementById('sel-yolo-model') ? document.getElementById('sel-yolo-model').value : 'latest';
    
    fetch('/api/update_config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ 
            project_id: state.currentProject, 
            model_mode: mode,
            selected_model: model
        })
    }).then(r => r.json()).then(res => {
        if (res.status === 'ok') {
            if (state.projectConfigs[state.currentProject]) {
                state.projectConfigs[state.currentProject].model_mode = mode;
                state.projectConfigs[state.currentProject].selected_model = model;
            }
            updateBackendStatus();
            alert('Backend mode set to ' + mode);
        }
    });
}

export function runSync() {
    fetch('/sync?project_id=' + state.currentProject).then(r => r.json()).then(res => {
        alert('Sync: ' + res.status);
        fetchLabelingStats(false);
    });
}

export function runTrain() {
    const log = document.getElementById('log-step-3');
    const epochs = document.getElementById('cfg-train-epochs') ? document.getElementById('cfg-train-epochs').value : 10;
    log.innerText = `Starting YOLO Training (Epochs: ${epochs})...\n`;
    fetch(`/train?project_id=${state.currentProject}&epochs=${epochs}`).then(r => r.json()).then(res => {
        log.innerText += 'Status: ' + res.status + '\nVersion: ' + res.version;
        window.updateStatusDots?.();
        fetchModels(); // Refresh models list
    });
}
