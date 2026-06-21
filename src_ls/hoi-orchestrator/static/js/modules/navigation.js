import { state } from './state.js';

export function showStep(step, skipSave = false) {
    if (!state.currentProject && step > 0) {
        alert('Please select or create a project first.');
        showStep(0);
        return;
    }
    
    document.querySelectorAll('.step-content').forEach(c => c.classList.remove('active'));
    document.querySelectorAll('.nav-item').forEach(i => i.classList.remove('active'));
    
    document.getElementById('step-' + step + '-content').classList.add('active');
    if (step > 0) {
        document.getElementById('nav-' + step).classList.add('active');
    }
    
    // Auto-fetch data based on step
    if (step === 2) {
        window.fetchVideos?.();
        window.fetchSamplingStatus?.();
    }
    if (step === 3) window.fetchLabelingStats?.(true);
    if (step === 4) {
        window.fetchHOIStats?.();
        window.fetchModels?.();
    }
    if (step === 5) window.fetchLabelingStatsHOI?.(true);
    if (step === 6) window.fetchModels?.();
    if (step === 7) {
        window.fetchModels?.();
        window.refreshResultReports?.();
        window.refreshStatsList?.();
    }

    // Save active step persistence
    if (state.currentProject && !skipSave) {
        fetch('/api/save_wizard', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                project_name: state.currentProject,
                last_active_step: step
            })
        }).then(() => {
            if (state.projectConfigs[state.currentProject]) {
                state.projectConfigs[state.currentProject].last_active_step = step;
            }
        });
    }
}

export function updateStatusDots() {
    if (!state.currentProject) return;
    fetch('/api/project/status?project_name=' + state.currentProject)
        .then(r => r.json())
        .then(status => {
            window.currentSectionStatuses = status;
            let firstTodoFound = false;
            for (let i = 1; i <= 7; i++) {
                const nav = document.getElementById('nav-' + i);
                const btnDone = document.getElementById('btn-done-' + i);
                const btnTodo = document.getElementById('btn-todo-' + i);
                const header = document.getElementById('step-' + i + '-header');
                
                const isSectionDone = status['section_' + i] === 'done';
                
                nav.classList.remove('step-done', 'step-working', 'step-todo');
                if (isSectionDone) {
                    nav.classList.add('step-done');
                    if (btnDone) btnDone.style.display = 'none';
                    if (btnTodo) btnTodo.style.display = 'inline-block';
                    if (header) {
                        header.style.background = 'var(--accent-green)';
                        header.style.color = '#000';
                    }
                } else if (!firstTodoFound) {
                    nav.classList.add('step-working');
                    firstTodoFound = true;
                    if (btnDone) btnDone.style.display = 'inline-block';
                    if (btnTodo) btnTodo.style.display = 'none';
                    if (header) {
                        header.style.background = 'var(--accent-orange)';
                        header.style.color = '#000';
                    }
                } else {
                    nav.classList.add('step-todo');
                    if (btnDone) btnDone.style.display = 'inline-block';
                    if (btnTodo) btnTodo.style.display = 'none';
                    if (header) {
                        header.style.background = 'var(--bg-hover)';
                        header.style.color = 'var(--text-primary)';
                    }
                }
                
                // Update Parts
                const partCounts = { 1: 4, 2: 2, 3: 2, 4: 4, 5: 1, 6: 3 };
                const count = partCounts[i] || 0;
                const startPart = (i === 6) ? 0 : 1;
                for (let p = startPart; p <= count; p++) {
                    const partDone = status[`section_${i}_parts`]?.['part_' + p] === 'done';
                    const pDoneBtn = document.getElementById(`btn-done-${i}-${p}`);
                    const pTodoBtn = document.getElementById(`btn-todo-${i}-${p}`);
                    if (pDoneBtn) pDoneBtn.style.display = partDone ? 'none' : 'inline-block';
                    if (pTodoBtn) pTodoBtn.style.display = partDone ? 'inline-block' : 'none';
                }
            }
        });
}

export function toggleSectionStatus(sectionIdx, status) {
    if (status === 'done') {
        const parts = (window.currentSectionStatuses || {})[`section_${sectionIdx}_parts`] || {};
        const undoneParts = [];
        const partCounts = { 1: 4, 2: 2, 3: 2, 4: 4, 5: 1, 6: 3 };
        const count = partCounts[sectionIdx] || 0;
        const startPart = (sectionIdx === 6) ? 0 : 1;
        for (let p = startPart; p <= count; p++) {
            if (parts[`part_${p}`] !== 'done') undoneParts.push(p);
        }
        if (undoneParts.length > 0) {
            if (!confirm(`Warning: Parts [${undoneParts.join(', ')}] are not marked as done. Mark section as done anyway?`)) {
                return;
            }
        }
    }
    fetch('/api/project/set_section_status', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            project_name: state.currentProject,
            section_key: 'section_' + sectionIdx,
            status: status
        })
    }).then(r => r.json()).then(res => {
        if (res.status === 'ok') updateStatusDots();
    });
}

export function togglePartStatus(sectionIdx, partIdx, status) {
    fetch('/api/project/set_section_status', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            project_name: state.currentProject,
            section_key: 'section_' + sectionIdx,
            part_key: 'part_' + partIdx,
            status: status
        })
    }).then(r => r.json()).then(res => {
        if (res.status === 'ok') updateStatusDots();
    });
}
