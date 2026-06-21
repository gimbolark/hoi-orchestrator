import { state } from './state.js';

export function fetchHOIConfigs() {
    if (!state.currentProject) return;
    fetch('/api/get_hoi_configs?project_name=' + state.currentProject).then(r => r.json()).then(configs => {
        const sel = document.getElementById('sel-hoi-config-file');
        if (!sel) return;
        
        let html = '<option value="">-- Select Architecture to Load --</option>';
        if (configs.length > 0) {
            html += configs.map(c => `<option value="${c.path}">${c.name} (${c.modified})</option>`).join('');
        } else {
            html = '<option value="">-- No Configs Found --</option>';
        }
        sel.innerHTML = html;
        
        const cfg = (state.currentProject && state.projectConfigs[state.currentProject]) ? state.projectConfigs[state.currentProject] : {};
        const currentVal = sel.value || cfg.selected_hoi_config;
        
        // Restore last selected config if it exists
        if (currentVal && configs.some(c => c.path === currentVal)) {
            sel.value = currentVal;
        } else if (window.lastLoadedConfigPath) {
            sel.value = window.lastLoadedConfigPath;
        }
        
        updateHoiModelNamePreview();
    });
}

export function saveHOIConfigFile() {
    const name = document.getElementById('cfg-hoi-save-name').value.trim();
    if (!name) { alert('Please enter a config name.'); return; }
    
    fetch('/api/save_hoi_config_file', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ project_name: state.currentProject, config_name: name })
    }).then(r => r.json()).then(res => {
        alert(res.message || res.status);
        fetchHOIConfigs();
    });
}

export function loadHOIConfigFile() {
    const sel = document.getElementById('sel-hoi-config-file');
    const path = sel.value;
    if (!path) { alert('Please select a config to load.'); return; }
    
    if (!confirm('This will overwrite all current HOI settings in the UI. Continue?')) return;
    
    // Save path for restoration after re-selectProject
    window.lastLoadedConfigPath = path;
    
    fetch('/api/load_hoi_config_file', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ project_name: state.currentProject, config_path: path })
    }).then(r => r.json()).then(res => {
        if (res.status === 'ok') {
            // Visual feedback: Green button
            const btn = document.querySelector('button[onclick="window.loadHOIConfigFile()"]');
            if (btn) {
                btn.style.background = 'var(--accent-green)';
                btn.innerText = 'Applied ✓';
                setTimeout(() => {
                    btn.style.background = '';
                    btn.innerText = 'Load';
                }, 3000);
            }

            // Sync model name prefix immediately
            updateHoiModelNamePreview();

            // Re-select project to refresh all UI fields from the updated project_configs.json
            window.selectProject?.(state.currentProject);
        } else {
            alert('Error: ' + res.message);
        }
    });
}

export function fetchModelResults() {
    const path = document.getElementById('sel-hoi-test-model').value;
    const display = document.getElementById('model-results-display');
    if (!path) {
        display.style.display = 'none';
        return;
    }

    fetch(`/api/get_model_results?path=${encodeURIComponent(path)}`)
        .then(r => r.json())
        .then(res => {
            if (res.status === 'ok') {
                const d = res.data;
                display.style.display = 'block';
                document.getElementById('results-epoch-tag').innerText = `Epoch ${d.epoch || '?'}`;
                
                const valGrid = document.getElementById('val-metrics-grid');
                valGrid.innerHTML = `
                    <div style="background:white; padding:10px; border-radius:4px; border:1px solid #eee;">
                        <small style="color:#888; display:block;">Verb F1</small>
                        <b style="font-size:1.1rem;">${(d.val_verb_f1 * 100).toFixed(1)}%</b>
                    </div>
                    <div style="background:white; padding:10px; border-radius:4px; border:1px solid #eee;">
                        <small style="color:#888; display:block;">Obj F1</small>
                        <b style="font-size:1.1rem;">${(d.val_obj_f1 * 100).toFixed(1)}%</b>
                    </div>
                    <div style="background:white; padding:10px; border-radius:4px; border:1px solid #eee;">
                        <small style="color:#888; display:block;">Verb Acc</small>
                        <b>${(d.val_verb_acc * 100).toFixed(1)}%</b>
                    </div>
                    <div style="background:white; padding:10px; border-radius:4px; border:1px solid #eee;">
                        <small style="color:#888; display:block;">Obj Acc</small>
                        <b>${(d.val_obj_acc * 100).toFixed(1)}%</b>
                    </div>
                `;

                const testGrid = document.getElementById('test-metrics-grid');
                if (d.test_verb_f1 !== undefined) {
                    testGrid.innerHTML = `
                        <div style="background:white; padding:10px; border-radius:4px; border:1px solid #eee; border-left: 3px solid var(--accent-orange);">
                            <small style="color:#888; display:block;">Verb F1</small>
                            <b style="font-size:1.1rem;">${(d.test_verb_f1 * 100).toFixed(1)}%</b>
                        </div>
                        <div style="background:white; padding:10px; border-radius:4px; border:1px solid #eee; border-left: 3px solid var(--accent-orange);">
                            <small style="color:#888; display:block;">Obj F1</small>
                            <b style="font-size:1.1rem;">${(d.test_obj_f1 * 100).toFixed(1)}%</b>
                        </div>
                        <div style="background:white; padding:10px; border-radius:4px; border:1px solid #eee;">
                            <small style="color:#888; display:block;">Verb Acc</small>
                            <b>${(d.test_verb_acc * 100).toFixed(1)}%</b>
                        </div>
                        <div style="background:white; padding:10px; border-radius:4px; border:1px solid #eee;">
                            <small style="color:#888; display:block;">Obj Acc</small>
                            <b>${(d.test_obj_acc * 100).toFixed(1)}%</b>
                        </div>
                    `;
                } else {
                    testGrid.innerHTML = '<div style="grid-column: span 2; color: #888; font-style: italic; padding: 20px; text-align: center; border: 1px dashed #ccc; border-radius: 4px;">Run testing to see results</div>';
                }

                // Prepare detailed report string
                let report = "=== DETAILED CLASSIFICATION REPORTS ===\n\n";
                if (d.test_report_verbs) {
                    report += "TEST VERBS:\n" + formatClassificationReport(d.test_report_verbs) + "\n";
                    report += "TEST OBJECTS:\n" + formatClassificationReport(d.test_report_objs) + "\n";
                } else {
                    report += "VAL VERBS (Best Epoch):\n" + formatClassificationReport(d.val_report_verbs) + "\n";
                    report += "VAL OBJECTS (Best Epoch):\n" + formatClassificationReport(d.val_report_objs) + "\n";
                }
                document.getElementById('detailed-reports-area').innerText = report;
            } else {
                display.style.display = 'none';
            }
        });
}

function formatClassificationReport(dict) {
    let out = "              precision    recall  f1-score   support\n\n";
    for (const [label, scores] of Object.entries(dict)) {
        if (typeof scores === 'object') {
            const name = label.padEnd(12);
            const p = (scores.precision || 0).toFixed(2).padStart(9);
            const r = (scores.recall || 0).toFixed(2).padStart(10);
            const f = (scores['f1-score'] || 0).toFixed(2).padStart(10);
            const s = (scores.support || 0).toString().padStart(10);
            out += `${name}${p}${r}${f}${s}\n`;
        } else if (label === 'accuracy') {
            out += `\n    accuracy                           ${scores.toFixed(2).padStart(10)}${dict['macro avg'].support.toString().padStart(10)}\n`;
        }
    }
    return out;
}

export function toggleDetailedReports() {
    const area = document.getElementById('detailed-reports-area');
    const btn = event.target;
    if (area.style.display === 'none') {
        area.style.display = 'block';
        btn.innerText = 'Hide Detailed Reports';
    } else {
        area.style.display = 'none';
        btn.innerText = 'Show Detailed Reports';
    }
}

export function updateHoiModelNamePreview() {
    if (!state.currentProject) return;

    // 1. Get next run version (v) from API
    fetch('/api/hoi/next_version?project_name=' + state.currentProject)
        .then(r => r.json())
        .then(data => {
            const prefixEl = document.getElementById('hoi-model-prefix');
            if (!prefixEl) return;

            prefixEl.innerText = `hoi_v${data.v}_`;

            // Store for runPipeline
            state.nextHoiVersion = { v: data.v };
        });
}

export function updateSplitUI() {
    const mode = document.getElementById('cfg-hoi-split-mode').value;
    const l1 = document.getElementById('split-label-1');
    const l2 = document.getElementById('split-label-2');
    const l3 = document.getElementById('split-label-3');
    
    if (mode === 'cycle_count') {
        l1.innerText = 'Train (Cycles)';
        l2.innerText = 'Val (Cycles)';
        l3.innerText = 'Test (Cycles)';
    } else if (mode === 'cycle_percentage') {
        l1.innerText = 'Train (%)';
        l2.innerText = 'Val (%)';
        l3.innerText = 'Test (%)';
    } else if (mode === 'video_count') {
        l1.innerText = 'Train (Videos)';
        l2.innerText = 'Val (Videos)';
        l3.innerText = 'Test (Videos)';
    }
    validateSplit();
}

export function validateSplit() {
    const mode = document.getElementById('cfg-hoi-split-mode').value;
    const v1 = parseFloat(document.getElementById('cfg-hoi-split-1').value) || 0;
    const v2 = parseFloat(document.getElementById('cfg-hoi-split-2').value) || 0;
    const v3 = parseFloat(document.getElementById('cfg-hoi-split-3').value) || 0;
    const info = document.getElementById('split-info');
    
    const vizContainer = document.getElementById('split-viz-container');
    const vizTrain = document.getElementById('viz-train');
    const vizVal = document.getElementById('viz-val');
    const vizTest = document.getElementById('viz-test');
    
    let trainCycles = 0, valCycles = 0, testCycles = 0;
    let isValid = false;

    if (mode === 'cycle_count') {
        const sum = v1 + v2 + v3;
        if (sum !== state.globalTotalCycles && state.globalTotalCycles > 0) {
            info.innerHTML = `<span style="color:red">Sum (${sum}) must equal total cycles (${state.globalTotalCycles})</span>`;
        } else if (state.globalTotalCycles > 0) {
            info.innerHTML = `<span style="color:green">Valid split: ${v1} / ${v2} / ${v3} cycles</span>`;
            trainCycles = v1; valCycles = v2; testCycles = v3;
            isValid = true;
        }
    } else if (mode === 'cycle_percentage') {
        const sum = v1 + v2 + v3;
        if (Math.abs(sum - 100) > 0.01) {
            info.innerHTML = `<span style="color:red">Sum (${sum}%) must equal 100%</span>`;
        } else if (state.globalTotalCycles > 0) {
            trainCycles = Math.floor(state.globalTotalCycles * v1 / 100);
            valCycles = Math.floor(state.globalTotalCycles * v2 / 100);
            testCycles = state.globalTotalCycles - trainCycles - valCycles;
            info.innerHTML = `<span style="color:green">Result: ${trainCycles} Train, ${valCycles} Val, ${testCycles} Test cycles</span>`;
            isValid = true;
        }
    } else if (mode === 'video_count') {
        const sum = v1 + v2 + v3;
        if (sum !== state.globalTotalVideos && state.globalTotalVideos > 0) {
            info.innerHTML = `<span style="color:red">Sum (${sum}) must equal total videos (${state.globalTotalVideos})</span>`;
        } else if (state.globalTotalVideos > 0) {
            const avg = state.globalTotalCycles / state.globalTotalVideos;
            trainCycles = Math.round(v1 * avg);
            valCycles = Math.round(v2 * avg);
            testCycles = state.globalTotalCycles - trainCycles - valCycles;
            info.innerHTML = `<span style="color:green">Result: ~${trainCycles} Train, ~${valCycles} Val, ~${testCycles} Test cycles (Est.)</span>`;
            isValid = true;
        }
    }

    if (isValid && state.globalTotalCycles > 0) {
        vizContainer.style.display = 'flex';
        const p1 = (trainCycles / state.globalTotalCycles) * 100;
        const p2 = (valCycles / state.globalTotalCycles) * 100;
        const p3 = 100 - p1 - p2;
        
        vizTrain.style.width = p1 + '%';
        vizTrain.innerText = p1 > 10 ? `Train ${Math.round(p1)}%` : '';
        vizVal.style.width = p2 + '%';
        vizVal.innerText = p2 > 10 ? `Val ${Math.round(p2)}%` : '';
        vizTest.style.width = p3 + '%';
        vizTest.innerText = p3 > 10 ? `Test ${Math.round(p3)}%` : '';
    } else {
        vizContainer.style.display = 'none';
    }
}

let hoiSaveTimeout = null;
export function saveHOIConfig() {
    if (!state.currentProject) return;
    
    if (hoiSaveTimeout) clearTimeout(hoiSaveTimeout);
    hoiSaveTimeout = setTimeout(() => {
        const selectedFeatures = Array.from(document.querySelectorAll('.hoi-feature-check:checked')).map(cb => cb.value).join(', ');
        
        const data = {
            project_name: state.currentProject,
            hoi_features: selectedFeatures,
            hoi_bbox_dim: parseInt(document.getElementById('cfg-hoi-bbox-dim').value),
            hoi_img_size: parseInt(document.getElementById('cfg-hoi-img-size').value),
            hoi_temporal_window: parseInt(document.getElementById('cfg-hoi-temporal-window').value),
            hoi_epochs: parseInt(document.getElementById('cfg-hoi-epochs').value),
            hoi_batch_size: parseInt(document.getElementById('cfg-hoi-batch-size').value),
            hoi_effective_batch_size: parseInt(document.getElementById('cfg-hoi-effective-batch-size').value) || null,
            hoi_workers: parseInt(document.getElementById('cfg-hoi-workers').value) || 2,
            hoi_lr: parseFloat(document.getElementById('cfg-hoi-lr').value),
            hoi_split_mode: document.getElementById('cfg-hoi-split-mode').value,
            hoi_split_1: parseFloat(document.getElementById('cfg-hoi-split-1').value),
            hoi_split_2: parseFloat(document.getElementById('cfg-hoi-split-2').value),
            hoi_split_3: parseFloat(document.getElementById('cfg-hoi-split-3').value),
            hoi_verb_weights: document.getElementById('cfg-hoi-verb-weights').value,
            hoi_obj_weights: document.getElementById('cfg-hoi-obj-weights').value,
            hoi_model_suffix: document.getElementById('cfg-hoi-model-suffix').value,
            selected_hoi_model: document.getElementById('sel-hoi-test-model').value,
            selected_hoi_config: document.getElementById('sel-hoi-config-file').value,
            neighbor_range: parseInt(document.getElementById('cfg-neighbor-range').value) || 2
        };

        fetch('/api/save_wizard', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(data)
        }).then(r => r.json()).then(res => {
            if (res.status === 'ok') {
                if (state.projectConfigs[state.currentProject]) {
                    Object.assign(state.projectConfigs[state.currentProject], data);
                }
            }
        });
    }, 500); // Debounce saves
}

export function syncWeightsFromTables() {
    const verbWeights = Array.from(document.querySelectorAll('.verb-weight-input')).map(input => input.value).join(', ');
    const vEl = document.getElementById('cfg-hoi-verb-weights');
    if (vEl) vEl.value = verbWeights;
    
    const objWeights = Array.from(document.querySelectorAll('.obj-weight-input')).map(input => `${input.dataset.obj}:${input.value}`).join(', ');
    const oEl = document.getElementById('cfg-hoi-obj-weights');
    if (oEl) oEl.value = objWeights;
    
    saveHOIConfig();
}
