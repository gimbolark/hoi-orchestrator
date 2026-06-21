import { state } from './state.js';

export function fetchVideos() {
    if (!state.currentProject) return;
    fetch('/api/videos/list?project_name=' + state.currentProject).then(r => r.json()).then(data => {
        state.videoData = data.videos;
        state.globalTotalVideos = state.videoData.length;
        state.globalTotalCycles = 0;
        const list = document.getElementById('video-list');
        list.innerHTML = '';
        
        let totalCycles = 0;
        let totalFrames = 0;
        
        state.videoData.forEach(v => {
            totalCycles += v.cycle_count || 0;
            totalFrames += v.frames || 0;
            
            const cycleError = (v.cycle_count !== (v.raw_lines - 1) && v.raw_lines > 0) 
                ? `<span style="color:red; font-size:0.8rem;">(Mismatch: ${v.raw_lines-1} lines in CSV)</span>` 
                : '';
            
            const el = document.createElement('div');
            el.className = 'video-item';
            el.innerHTML = `
                <div>
                    <b>${v.name}</b><br>
                    <small>${v.fps} FPS | ${v.frames} Frames | <b>${v.cycle_count || 0} Cycles</b> ${cycleError}</small>
                </div>
                <button class="btn btn-warning btn-sm" onclick="window.openCycleModal('${v.name}')">Edit Cycles</button>
            `;
            list.appendChild(el);
        });
        state.globalTotalCycles = totalCycles;
        
        const statsEl = document.getElementById('section-2-part-1-stats');
        if (statsEl) {
            statsEl.innerText = `| ${state.videoData.length} Videos | ${totalCycles} Cycles | ${totalFrames} Frames Total`;
        }
        
        updateSamplerCalc();
        window.validateSplit?.();
    });
}

export function fetchSamplingStatus() {
    if (!state.currentProject) return;
    fetch('/api/sampling/status?project_name=' + state.currentProject).then(r => r.json()).then(data => {
        const statsEl = document.getElementById('section-2-part-2-stats');
        if (!statsEl) return;
        
        const statusText = data.file_count > 0 
            ? `| ${data.file_count} Files Sampled (Detected)` 
            : `| No Files Found`;
        statsEl.innerText = statusText;
        statsEl.style.color = data.file_count > 0 ? 'var(--accent-green)' : 'var(--text-muted)';
    });
}

export function deleteSamplingFiles() {
    if (!confirm('Are you sure you want to delete all sampled frames? This cannot be undone.')) return;
    fetch('/api/sampling/delete', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ project_name: state.currentProject })
    }).then(r => r.json()).then(res => {
        if (res.status === 'ok') {
            fetchSamplingStatus();
            alert('Files deleted.');
        }
    });
}

export function openCycleModal(videoName) {
    window.editingVideo = videoName;
    document.getElementById('cycle-modal-title').innerText = 'Edit Cycles for ' + videoName;
    fetch(`/api/videos/cycles?project_name=${state.currentProject}&video_name=${videoName}`).then(r => r.json()).then(data => {
        document.getElementById('cycle-csv-content').value = data.content;
        document.getElementById('cycle-modal').style.display = 'block';
    });
}

export function closeCycleModal() {
    document.getElementById('cycle-modal').style.display = 'none';
}

export function saveCycles() {
    const content = document.getElementById('cycle-csv-content').value;
    fetch(`/api/videos/cycles?project_name=${state.currentProject}&video_name=${window.editingVideo}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ content: content })
    }).then(r => r.json()).then(res => {
        if (res.status === 'ok') {
            alert('Cycles saved for ' + window.editingVideo);
            closeCycleModal();
        }
    });
}

export function updateSamplerCalc() {
    const maxImg = parseInt(document.getElementById('cfg-sample-max').value) || 0;
    const fps = parseFloat(document.getElementById('cfg-sample-fps').value) || 0;
    
    let totalEstimated = 0;
    state.videoData.forEach(v => {
        const duration = v.frames / v.fps;
        totalEstimated += duration * fps;
    });
    
    const final = Math.min(maxImg, Math.round(totalEstimated));
    document.getElementById('sample-calc').innerHTML = `
        Total Duration: ${Math.round(state.videoData.reduce((acc, v) => acc + (v.frames/v.fps), 0))}s<br>
        Raw Samples: ~${Math.round(totalEstimated)}<br>
        <b>Final (Cap): ~${final} images</b>
    `;
}
