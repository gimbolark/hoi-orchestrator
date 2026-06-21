import { state } from './state.js';

export function fetchLKS() {
    if (!state.currentProject) return;
    
    fetch('/api/lks').then(r => r.json()).then(data => {
        const body = document.getElementById('lks-debug-body');
        if (!body) return;
        
        const projectState = data[state.currentProject] || {};
        let allEntries = [];
        Object.entries(projectState).forEach(([lsId, userMap]) => {
            if (typeof userMap === 'object') {
                Object.entries(userMap).forEach(([user, state]) => {
                    allEntries.push({ user: `${user} (LS:${lsId})`, state });
                });
            }
        });
        
        if (allEntries.length === 0) {
            body.innerHTML = '<tr><td colspan="5" style="text-align: center; padding: 20px;">No active sessions for this project.</td></tr>';
            return;
        }
        
        body.innerHTML = '';
        allEntries.sort((a,b) => b.state.task_id - a.state.task_id).forEach(({user, state}) => {
            const row = document.createElement('tr');
            const labelsHtml = (state.labels || []).map(l => `<span class="badge" style="margin-right:2px; font-size:10px;">${l.label}</span>`).join('') || '<small>None</small>';
            const choicesHtml = Object.entries(state.choices || {}).map(([key, val]) => `<div style="font-size:10px;"><b>${key}:</b> ${val.join(', ')}</div>`).join('') || '<small>None</small>';
            const lastActivity = state.timestamp ? new Date(state.timestamp).toLocaleTimeString() : 'Unknown';
            
            row.innerHTML = `
                <td style="font-weight: bold; color: var(--accent-blue);">${user}</td>
                <td><span class="badge" style="background: var(--bg-hover); color: var(--text-primary);">#${state.task_id}</span></td>
                <td>${labelsHtml}</td>
                <td>${choicesHtml}</td>
                <td style="color: var(--text-muted);">${lastActivity}</td>
            `;
            body.appendChild(row);
        });
    });
}

export function startLKSPolling() {
    setInterval(() => {
        const step5 = document.getElementById('step-5-content');
        if (step5 && step5.classList.contains('active')) {
            fetchLKS();
        }
    }, 3000);
}

export function fetchTemporalMemory() {
    if (!state.currentProject) return;
    fetch('/api/lks').then(r => r.json()).then(data => {
        const containerYolo = document.getElementById('memory-content');
        const containerHoi = document.getElementById('memory-content-hoi');
        if (!containerYolo && !containerHoi) return;
        
        const projectMemory = data[state.currentProject] || {};
        let userMemories = [];
        Object.values(projectMemory).forEach(lsMap => {
            if (typeof lsMap === 'object') {
                Object.values(lsMap).forEach(mem => userMemories.push(mem));
            }
        });
        
        let html = '';
        if (userMemories.length > 0) {
            userMemories.sort((a, b) => b.task_id - a.task_id);
            const userMemory = userMemories[0];
            html = `<strong>Task #${userMemory.task_id}:</strong><br>`;
            if (userMemory.labels && userMemory.labels.length > 0) {
                userMemory.labels.forEach(l => {
                    html += `<span class="memory-pill">${l.label}</span>`;
                });
            }
            if (userMemory.choices && Object.keys(userMemory.choices).length > 0) {
                Object.entries(userMemory.choices).forEach(([key, vals]) => {
                    html += `<div style="font-size: 0.75rem; color: var(--text-muted); margin-top:2px;">
                        <b>${key}:</b> ${vals.join(', ')}
                    </div>`;
                });
            }
            if (!userMemory.labels?.length && !Object.keys(userMemory.choices || {}).length) {
                html = '<small>No data in memory for latest task.</small>';
            }
        } else {
            html = '<small>No data in memory for this project.</small>';
        }

        if (containerYolo) containerYolo.innerHTML = html;
        if (containerHoi) containerHoi.innerHTML = html;
    });
}

export function fetchLSProjects() {
    const sel = document.getElementById('sel-ls-project');
    const selHands = document.getElementById('sel-ls-project-hoi-hands');
    const selScenario = document.getElementById('sel-ls-project-hoi-scenario');
    
    const cfg = state.projectConfigs[state.currentProject] || {};
    const currentLinked = cfg.ls_project_id;
    const currentHands = cfg.ls_hoi_hands_id;
    const currentScenario = cfg.ls_hoi_scenario_id;
    
    fetch('/api/ls/projects')
        .then(r => {
            if (!r.ok) throw new Error('HTTP status ' + r.status);
            return r.json();
        })
        .then(projects => {
            if (!Array.isArray(projects)) {
                throw new Error('Response is not a valid list of projects');
            }
            const populate = (el, linked) => {
                if (!el) return;
                el.innerHTML = '<option value="">-- Select Existing LS Project --</option>';
                projects.forEach(p => {
                    const opt = document.createElement('option');
                    opt.value = p.id;
                    opt.innerText = `#${p.id}: ${p.title}`;
                    if (String(p.id) === String(linked)) opt.selected = true;
                    el.appendChild(opt);
                });
            };

            populate(sel, currentLinked);
            populate(selHands, currentHands);
            populate(selScenario, currentScenario);
            
            window.updateBackendStatus?.();
            updateHOILinks();
        })
        .catch(err => {
            console.error("Failed to fetch LS projects:", err);
            const setError = (el) => {
                if (el) el.innerHTML = '<option value="">-- Error loading LS Projects --</option>';
            };
            setError(sel);
            setError(selHands);
            setError(selScenario);
        });
}

export function updateHOILinks() {
    const cfg = state.projectConfigs[state.currentProject] || {};
    const lsUrl = window.lsUrl || 'http://localhost:8080';
    
    if (cfg.ls_hoi_hands_id) {
        const lnk = document.getElementById('lnk-ls-hoi-hands');
        if (lnk) {
            lnk.href = `${lsUrl}/projects/${cfg.ls_hoi_hands_id}`;
            lnk.style.display = 'block';
        }
    }
    if (cfg.ls_hoi_scenario_id) {
        const lnk = document.getElementById('lnk-ls-hoi-scenario');
        if (lnk) {
            lnk.href = `${lsUrl}/projects/${cfg.ls_hoi_scenario_id}`;
            lnk.style.display = 'block';
        }
    }
}

export function linkLSProjectHOI(type) {
    const selId = type === 'hands' ? 'sel-ls-project-hoi-hands' : 'sel-ls-project-hoi-scenario';
    const lsId = document.getElementById(selId).value;
    const lsKey = type === 'hands' ? 'ls_hoi_hands_id' : 'ls_hoi_scenario_id';

    if (!lsId) { alert('Please select a project first.'); return; }
    
    fetch('/api/project/link_ls', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ project_name: state.currentProject, ls_project_id: lsId, key: lsKey })
    }).then(r => r.json()).then(res => {
        if (res.status === 'ok') {
            alert('Project linked successfully!');
            if (!state.projectConfigs[state.currentProject]) state.projectConfigs[state.currentProject] = {};
            state.projectConfigs[state.currentProject][lsKey] = lsId;
            window.fetchLabelingStatsHOI?.(true);
        }
    });
}

export function setupLSProjectHOI(type) {
    fetch('/api/project/setup_ls_hoi', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ project_name: state.currentProject, type: type })
    }).then(r => r.json()).then(res => {
        alert(res.message);
        const lsKey = type === 'hands' ? 'ls_hoi_hands_id' : 'ls_hoi_scenario_id';
        if (state.projectConfigs[state.currentProject]) state.projectConfigs[state.currentProject][lsKey] = res.project_id;
        window.fetchLabelingStatsHOI?.(true);
    });
}

export function linkLSProject() {
    const lsId = document.getElementById('sel-ls-project').value;
    if (!lsId) {
        alert('Please select a project first.');
        return;
    }
    fetch('/api/project/link_ls', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ project_name: state.currentProject, ls_project_id: lsId })
    }).then(r => r.json()).then(res => {
        if (res.status === 'ok') {
            alert('Project linked successfully!');
            if (!state.projectConfigs[state.currentProject]) state.projectConfigs[state.currentProject] = {};
            state.projectConfigs[state.currentProject].ls_project_id = lsId;
            window.fetchLabelingStats?.(true);
            window.updateBackendStatus?.();
        }
    });
}

export function setupLSProject() {
    fetch('/api/project/setup_ls', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ project_name: state.currentProject })
    }).then(r => r.json()).then(res => {
        alert(res.message);
        if (state.projectConfigs[state.currentProject]) state.projectConfigs[state.currentProject].ls_project_id = res.project_id;
        window.fetchLabelingStats?.(true);
        window.updateBackendStatus?.();
    });
}

export function fetchLabelingStatsHOI(refreshMetadata = false) {
    if (!state.currentProject) return;
    if (refreshMetadata) fetchLSProjects();

    const cfg = state.projectConfigs[state.currentProject] || {};
    
    if (cfg.ls_hoi_hands_id) {
        fetch(`/api/labeling/stats?project_name=${state.currentProject}&ls_project_id=${cfg.ls_hoi_hands_id}`)
            .then(r => r.json()).then(data => {
                const totalEl = document.getElementById('stat-hoi-hands-total');
                const labeledEl = document.getElementById('stat-hoi-hands-labeled');
                if (totalEl) totalEl.innerText = data.total;
                if (labeledEl) labeledEl.innerText = data.labeled;
            });
    }
    if (cfg.ls_hoi_scenario_id) {
        fetch(`/api/labeling/stats?project_name=${state.currentProject}&ls_project_id=${cfg.ls_hoi_scenario_id}`)
            .then(r => r.json()).then(data => {
                const totalEl = document.getElementById('stat-hoi-scenario-total');
                const labeledEl = document.getElementById('stat-hoi-scenario-labeled');
                if (totalEl) totalEl.innerText = data.total;
                if (labeledEl) labeledEl.innerText = data.labeled;
            });
    }
}

export function getActiveTemporalMode() {
    const activeSegment = document.querySelector('#temporal-mode-toggle .segment.active, #temporal-mode-toggle-hoi .segment.active');
    return activeSegment ? activeSegment.getAttribute('data-mode') : 'off';
}

export function updateTemporalMode(mode) {
    if (!window.currentUser) return;
    
    fetch('/api/update_user_setting', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            username: window.currentUser,
            setting: 'temporal_mode',
            value: mode
        })
    }).then(r => r.json()).then(res => {
        if (res.status === 'ok') {
            refreshTemporalModeUI(mode);
            if (mode === 'debug') {
                window.lastLogCount = 0;
                const logWin3 = document.getElementById('log-step-3');
                const logWin5 = document.getElementById('log-step-5');
                if (logWin3) logWin3.innerHTML = '';
                if (logWin5) logWin5.innerHTML = '';
            }
            const logWin3 = document.getElementById('log-step-3');
            const logWin5 = document.getElementById('log-step-5');
            if (logWin3) logWin3.innerHTML += `<br>[Temporal] Mode changed to ${mode.toUpperCase()}`;
            if (logWin5) logWin5.innerHTML += `<br>[Temporal] Mode changed to ${mode.toUpperCase()}`;
        }
    });
}

export function refreshTemporalModeUI(mode) {
    const segments = document.querySelectorAll('#temporal-mode-toggle .segment, #temporal-mode-toggle-hoi .segment');
    segments.forEach(s => {
        if (s.getAttribute('data-mode') === mode) {
            s.classList.add('active');
        } else {
            s.classList.remove('active');
        }
    });
}

window.persistenceLogInterval = null;
window.lastLogCount = 0;

export function startPersistenceLogPolling() {
    if (window.persistenceLogInterval) return;
    window.persistenceLogInterval = setInterval(() => {
        const step3 = document.getElementById('step-3-content');
        const step5 = document.getElementById('step-5-content');
        const isStep3Active = step3 && step3.classList.contains('active');
        const isStep5Active = step5 && step5.classList.contains('active');
        
        if (!isStep3Active && !isStep5Active) return;

        let isDebug = false;
        if (isStep3Active) {
            const active3 = document.querySelector('#temporal-mode-toggle .segment.active');
            if (active3 && active3.getAttribute('data-mode') === 'debug') isDebug = true;
        } else if (isStep5Active) {
            const active5 = document.querySelector('#temporal-mode-toggle-hoi .segment.active');
            if (active5 && active5.getAttribute('data-mode') === 'debug') isDebug = true;
        }

        if (!isDebug) return;

        fetch('/api/logs/persistence').then(r => r.json()).then(logs => {
            if (logs.length > window.lastLogCount) {
                const logWin3 = document.getElementById('log-step-3');
                const logWin5 = document.getElementById('log-step-5');
                
                const updateLog = (win) => {
                    if (win) {
                        for (let i = window.lastLogCount; i < logs.length; i++) {
                            win.innerHTML += `<br><span style="color: #fd7e14;">${logs[i]}</span>`;
                        }
                        win.scrollTop = win.scrollHeight;
                    }
                };

                updateLog(logWin3);
                updateLog(logWin5);
                window.lastLogCount = logs.length;
            }
        });
    }, 2000);
}
