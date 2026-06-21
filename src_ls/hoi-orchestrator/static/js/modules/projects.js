import { state } from './state.js';
import { updateStatusDots, showStep } from './navigation.js';

export function loadProjects() {
    fetch('/api/get_projects').then(r => r.json()).then(data => {
        state.projectConfigs = data.configs;
        const list = document.getElementById('project-list');
        list.innerHTML = '';
        data.folders.forEach(p => {
            const btn = document.createElement('button');
            btn.className = 'btn';
            btn.style.width = '100%';
            btn.style.textAlign = 'left';
            btn.style.background = (p === state.currentProject) ? 'var(--accent-blue)' : 'var(--bg-hover)';
            btn.style.color = (p === state.currentProject) ? 'white' : 'var(--text-primary)';
            btn.innerText = '📁 ' + p;
            btn.onclick = () => selectProject(p);
            list.appendChild(btn);
        });

        if (!state.currentProject && data.folders.length === 1) {
            selectProject(data.folders[0]);
        }
    });
}

export function selectProject(name) {
    fetch('/api/project/select', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: name })
    }).then(() => {
        state.currentProject = name;
        document.getElementById('active-project-name').innerText = name;
        
        window.fetchVideos?.();
        
        const cfg = state.projectConfigs[name] || {};
        
        if (document.getElementById('cfg-hoi-model-suffix')) {
            document.getElementById('cfg-hoi-model-suffix').value = cfg.hoi_model_suffix || '';
            
            // Restore HOI model and config selections
            const testModelSel = document.getElementById('sel-hoi-test-model');
            if (testModelSel) {
                testModelSel.value = cfg.selected_hoi_model || '';
                window.fetchModelResults?.();
            }
            
            const configFileSel = document.getElementById('sel-hoi-config-file');
            if (configFileSel) configFileSel.value = cfg.selected_hoi_config || '';
            
            window.updateHoiModelNamePreview?.();
        }

        const handClass = cfg.hand_class_name || '';
        
        // Populate Unified Config Table
        const tableBody = document.getElementById('config-table-body');
        tableBody.innerHTML = '';
        const rows = cfg.config_rows || [];
        rows.forEach(r => {
            const isHand = (r.yolo_label === handClass && handClass !== '');
            addConfigRow({ ...r, is_hand: isHand });
        });
        if (rows.length === 0) addConfigRow();

        // Populate Verbs
        const verbTableBody = document.getElementById('verbs-table-body');
        if (verbTableBody) {
            verbTableBody.innerHTML = '';
            const verbs = cfg.verbs || [];
            verbs.forEach(v => addVerbRow(v));
        }

        // Populate Scenarios
        const scenarioContainer = document.getElementById('scenarios-container');
        if (scenarioContainer) {
            scenarioContainer.innerHTML = '';
            const scenarios = cfg.scenarios || [];
            scenarios.forEach((s, idx) => addScenario(s.name, s.code || '', s.procedures));
        }

        // Base Model Size
        const baseSize = cfg.base_model_size || 'n';
        const sizeSel1 = document.getElementById('cfg-base-model-size');
        const sizeSel3 = document.getElementById('cfg-base-model-size-step3');
        if (sizeSel1) sizeSel1.value = baseSize;
        if (sizeSel3) sizeSel3.value = baseSize;

        updateStatusDots();
        loadProjects();
        window.updateBackendStatus?.();
        
        // Restore Section 4 settings
        if (cfg.hoi_extraction_source) document.getElementById('hoi-extraction-source').value = cfg.hoi_extraction_source;
        if (cfg.hoi_painter_max_frames) document.getElementById('hoi-painter-max-frames').value = cfg.hoi_painter_max_frames;
        if (cfg.hoi_painter_stride) document.getElementById('hoi-painter-stride').value = cfg.hoi_painter_stride;
        if (cfg.hoi_extraction_limit) document.getElementById('hoi-extraction-limit').value = cfg.hoi_extraction_limit;
        if (cfg.hoi_extraction_fps) document.getElementById('hoi-extraction-fps').value = cfg.hoi_extraction_fps;
        if (cfg.hoi_train_fps) document.getElementById('hoi-train-fps').value = cfg.hoi_train_fps;

        // Restore HOI Advanced settings
        const features = (cfg.hoi_features || "kp, bbox").split(",").map(s => s.trim());
        document.querySelectorAll('.hoi-feature-check').forEach(cb => {
            cb.checked = features.includes(cb.value);
        });
        
        document.getElementById('cfg-hoi-bbox-dim').value = cfg.hoi_bbox_dim || 32;
        document.getElementById('cfg-hoi-img-size').value = cfg.hoi_img_size || 64;
        document.getElementById('cfg-hoi-temporal-window').value = cfg.hoi_temporal_window || 15;
        document.getElementById('cfg-hoi-epochs').value = cfg.hoi_epochs || 10;
        document.getElementById('cfg-hoi-batch-size').value = cfg.hoi_batch_size || 32;
        document.getElementById('cfg-hoi-effective-batch-size').value = cfg.hoi_effective_batch_size || '';
        document.getElementById('cfg-hoi-workers').value = cfg.hoi_workers || 2;
        document.getElementById('cfg-hoi-lr').value = cfg.hoi_lr || 0.0001;
        
        document.getElementById('cfg-neighbor-range').value = cfg.neighbor_range || 2;
        document.getElementById('cfg-hoi-split-mode').value = cfg.hoi_split_mode || 'cycle_count';
        document.getElementById('cfg-hoi-split-1').value = cfg.hoi_split_1 || 0;
        document.getElementById('cfg-hoi-split-2').value = cfg.hoi_split_2 || 0;
        document.getElementById('cfg-hoi-split-3').value = cfg.hoi_split_3 || 0;
        window.updateSplitUI?.();
        
        // Restore weights with fallback to defaults only if missing in cfg
        const verbWeights = (cfg.hoi_verb_weights !== undefined) ? cfg.hoi_verb_weights : "1.0, 1.2, 1.0, 1.5, 1.0";
        const vEl = document.getElementById('cfg-hoi-verb-weights');
        if (vEl) vEl.value = verbWeights;
        populateVerbWeightsTable(verbWeights, cfg.verbs_list);
        
        const objWeights = (cfg.hoi_obj_weights !== undefined) ? cfg.hoi_obj_weights : "none:0.8, Hand:1.0, GPU:2.5, Fan:2.0, Screw:1.5, Small Screwdriver:0.8, Big Screwdriver:1.2, Fan Connector:4.0, VGA Connector:4.0";
        const oEl = document.getElementById('cfg-hoi-obj-weights');
        if (oEl) oEl.value = objWeights;
        populateObjWeightsTable(objWeights, cfg.config_rows);

        const lastStep = cfg.last_active_step !== undefined ? cfg.last_active_step : 1;
        showStep(lastStep, true); 
    });
}

export function populateVerbWeightsTable(weightsStr, verbsList) {
    const container = document.getElementById('verb-weights-table-body');
    if (!container) return;
    container.innerHTML = '';
    
    // Only display verbs that are actively configured (if verbsList is empty, show nothing)
    const verbNames = (verbsList && verbsList.length > 0) ? verbsList : [];
    const weights = weightsStr.split(',').map(s => s.trim());
    
    verbNames.forEach((name, i) => {
        const weight = weights[i] || '1.0';
        const row = document.createElement('tr');
        row.style.borderBottom = '1px solid var(--border-color)';
        row.innerHTML = `
            <td style="padding: 10px 12px; font-weight: 500; color: var(--text-primary);">${name}</td>
            <td style="padding: 6px 12px;">
                <input type="number" step="0.1" class="verb-weight-input" data-verb="${name}" value="${weight}" 
                       oninput="window.syncWeightsFromTables()" style="width: 100%; border: 1px solid var(--border-color); background: var(--bg-main); color: var(--accent-blue); text-align: right; padding: 6px 10px; border-radius: 4px; outline: none; font-weight: 600; font-family: monospace; transition: all 0.2s;">
            </td>
        `;
        container.appendChild(row);
    });
}

export function populateObjWeightsTable(objWeightsStr, configRows) {
    const container = document.getElementById('obj-weights-table-body');
    if (!container) return;
    container.innerHTML = '';
    
    // Parse the weights string into a map for quick lookup
    const weightMap = {};
    if (objWeightsStr) {
        objWeightsStr.split(',').forEach(pair => {
            const parts = pair.split(':');
            const name = parts[0].trim();
            const w = parts[1] ? parts[1].trim() : '1.0';
            if (name) weightMap[name] = w;
        });
    }
    
    // Determine active classes (always include none)
    const activeClasses = ['none'];
    if (configRows && configRows.length > 0) {
        configRows.forEach(row => {
            if (row.yolo_label && !activeClasses.includes(row.yolo_label)) {
                activeClasses.push(row.yolo_label);
            }
        });
    }
    
    activeClasses.forEach(name => {
        const weight = weightMap[name] !== undefined ? weightMap[name] : '1.0';
        const row = document.createElement('tr');
        row.style.borderBottom = '1px solid var(--border-color)';
        row.innerHTML = `
            <td style="padding: 10px 12px; font-weight: 500; color: var(--text-primary);">${name}</td>
            <td style="padding: 6px 12px;">
                <input type="number" step="0.1" class="obj-weight-input" data-obj="${name}" value="${weight}" 
                       oninput="window.syncWeightsFromTables()" style="width: 100%; border: 1px solid var(--border-color); background: var(--bg-main); color: var(--accent-green); text-align: right; padding: 6px 10px; border-radius: 4px; outline: none; font-weight: 600; font-family: monospace; transition: all 0.2s;">
            </td>
        `;
        container.appendChild(row);
    });
}

export function addConfigRow(data = {}) {
    const tbody = document.getElementById('config-table-body');
    const tr = document.createElement('tr');
    tr.className = 'config-row';
    
    // Checkbox for HOI Crop
    const hoiChecked = data.has_hoi_crop ? 'checked' : '';
    // Radio for Hand
    const handChecked = data.is_hand ? 'checked' : '';

    tr.innerHTML = `
        <td><input type="text" class="cfg-dino" value="${data.dino_words || ''}" placeholder="e.g. hand, gpu"></td>
        <td><input type="number" class="cfg-yolo-id" value="${data.yolo_id !== undefined ? data.yolo_id : ''}" placeholder="0"></td>
        <td><input type="text" class="cfg-yolo" value="${data.yolo_label || ''}" placeholder="e.g. hand"></td>
        <td><input type="text" class="cfg-ls" value="${data.ls_name || ''}" placeholder="e.g. El"></td>
        <td><input type="text" class="cfg-active" value="${data.active_name || ''}" placeholder="e.g. hand"></td>
        <td><input type="number" class="cfg-max" value="${data.max_count || ''}" placeholder="2"></td>
        <td style="text-align:center;"><input type="radio" name="hand_selector" class="cfg-is-hand" ${handChecked}></td>
        <td style="text-align:center;"><input type="checkbox" class="cfg-hoi-crop" ${hoiChecked}></td>
        <td><button class="btn btn-danger btn-sm" onclick="this.parentElement.parentElement.remove()">✕</button></td>
    `;
    tbody.appendChild(tr);
}

export function addVerbRow(data = {}) {
    const tbody = document.getElementById('verbs-table-body');
    const tr = document.createElement('tr');
    tr.className = 'verb-row';
    tr.innerHTML = `
        <td><input type="text" class="verb-name" value="${data.name || ''}" placeholder="e.g. hold"></td>
        <td><input type="text" class="verb-ls" value="${data.ls_name || ''}" placeholder="e.g. Hold"></td>
        <td><button class="btn btn-danger btn-sm" onclick="this.parentElement.parentElement.remove()">✕</button></td>
    `;
    tbody.appendChild(tr);
}

export function addScenario(name = '', code = '', procedures = '') {
    const container = document.getElementById('scenarios-container');
    const div = document.createElement('div');
    div.className = 'scenario-item';

    // Normalize procedures: handle literal \n and real newlines
    let procStr = '';
    if (typeof procedures === 'string') {
        procStr = procedures.replace(/\\n/g, '\n');
    } else if (Array.isArray(procedures)) {
        procStr = procedures.join('\n');
    }

    // Store in internal property for better newline preservation than dataset
    div._procedures = procStr;

    const lines = procStr.split('\n').filter(l => l.trim()).length;

    div.innerHTML = `
        <input type="text" class="scenario-code" value="${code}" placeholder="Code" style="width: 80px;">
        <input type="text" class="scenario-name" value="${name}" placeholder="Scenario Name">
        <div style="display:flex; gap:10px; align-items:center;">
            <button class="btn btn-warning btn-sm btn-proc" onclick="window.openProcedureModal(this)">Edit Procedures (Len: ${lines})</button>
            <button class="btn btn-danger btn-sm" onclick="this.parentElement.parentElement.remove()">✕</button>
        </div>
    `;
    container.appendChild(div);
}

export function openProcedureModal(btn) {
    const scenarioEl = btn.closest('.scenario-item');
    state.currentEditingScenarioEl = scenarioEl;
    const name = scenarioEl.querySelector('.scenario-name').value || 'New Scenario';
    document.getElementById('procedure-modal-title').innerText = 'Procedures for ' + name;
    document.getElementById('procedure-content').value = scenarioEl._procedures || '';
    document.getElementById('procedure-modal').style.display = 'block';
}

export function closeProcedureModal() {
    document.getElementById('procedure-modal').style.display = 'none';
    state.currentEditingScenarioEl = null;
}

export function confirmProcedures() {
    if (!state.currentEditingScenarioEl) return;
    const content = document.getElementById('procedure-content').value;
    state.currentEditingScenarioEl._procedures = content;

    const lines = content.split('\n').filter(l => l.trim()).length;
    state.currentEditingScenarioEl.querySelector('.btn-proc').innerText = `Edit Procedures (Len: ${lines})`;

    closeProcedureModal();
}

export function saveWizard() {
    console.log('[DEBUG] saveWizard called');
    // Collect Config Rows
    const configRows = [];
    let handClassName = '';

    document.querySelectorAll('.config-row').forEach(tr => {
        const yoloId = tr.querySelector('.cfg-yolo-id').value.trim();
        const yoloLabel = tr.querySelector('.cfg-yolo').value.trim();
        const isHand = tr.querySelector('.cfg-is-hand').checked;
        const hasHoiCrop = tr.querySelector('.cfg-hoi-crop').checked;

        if (isHand) handClassName = yoloLabel;

        configRows.push({
            yolo_id: yoloId !== '' ? parseInt(yoloId) : null,
            dino_words: tr.querySelector('.cfg-dino').value.trim(),
            yolo_label: yoloLabel,
            ls_name: tr.querySelector('.cfg-ls').value.trim(),
            active_name: tr.querySelector('.cfg-active').value.trim(),
            max_count: tr.querySelector('.cfg-max').value.trim(),
            has_hoi_crop: hasHoiCrop
        });
    });
    console.log('[DEBUG] configRows collected:', configRows);

    // Collect Verbs
    const verbsList = [];
    document.querySelectorAll('.verb-row').forEach(tr => {
        const name = tr.querySelector('.verb-name').value.trim();
        const lsName = tr.querySelector('.verb-ls').value.trim();
        if (name) {
            verbsList.push({
                name: name,
                ls_name: lsName || name.charAt(0).toUpperCase() + name.slice(1)
            });
        }
    });
    console.log('[DEBUG] verbsList collected:', verbsList);

    // Collect Scenarios
    const scenariosList = [];
    document.querySelectorAll('.scenario-item').forEach(div => {
        scenariosList.push({
            code: div.querySelector('.scenario-code').value.trim(),
            name: div.querySelector('.scenario-name').value.trim(),
            procedures: div._procedures || ''
        });
    });
    console.log('[DEBUG] scenariosList collected:', scenariosList);

    const data = {
        project_name: state.currentProject,
        config_rows: configRows,
        verbs: verbsList,
        scenarios: scenariosList,
        hand_class_name: handClassName
    };
    console.log('[DEBUG] POST payload prepared:', data);

    fetch('/api/save_wizard', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(data)
    }).then(r => {
        console.log('[DEBUG] fetch response status:', r.status);
        return r.json();
    }).then(res => {
        console.log('[DEBUG] fetch response body:', res);
        if (res.status === 'ok') {
            alert('Configuration saved!');
            // Update local cache
            if (!state.projectConfigs[state.currentProject]) state.projectConfigs[state.currentProject] = {};
            Object.assign(state.projectConfigs[state.currentProject], data);
            updateStatusDots();
            
            // Re-populate weights table with new configuration
            const verbWeights = document.getElementById('cfg-hoi-verb-weights')?.value || "1.0, 1.2, 1.0, 1.5, 1.0";
            const objWeights = document.getElementById('cfg-hoi-obj-weights')?.value || "none:0.8, Hand:1.0, GPU:2.5, Fan:2.0, Screw:1.5, Small Screwdriver:0.8, Big Screwdriver:1.2, Fan Connector:4.0, VGA Connector:4.0";
            
            const listVerbs = data.verbs.map(v => v.name);
            populateVerbWeightsTable(verbWeights, listVerbs);
            populateObjWeightsTable(objWeights, data.config_rows);
        } else {
            alert('Error saving configuration: ' + (res.message || 'Unknown error'));
        }
    }).catch(err => {
        console.error('[DEBUG] fetch error:', err);
        alert('Network error while saving configuration.');
    });
}

export function createProject() {
    const input = document.getElementById('new-project-name');
    let name = input.value.trim();
    
    // Sanitize: replace invalid characters with underscores
    name = name.replace(/[^a-zA-Z0-9_-]/g, '_');
    
    if (!name) {
        alert('Please enter a valid project name.');
        return;
    }
    
    fetch('/api/create_project', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: name })
    }).then(r => r.json()).then(res => {
        if (res.status === 'ok') {
            input.value = '';
            loadProjects();
            selectProject(name);
        } else {
            alert('Error creating project: ' + (res.message || 'Unknown error'));
        }
    });
}
