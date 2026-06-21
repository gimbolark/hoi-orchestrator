import { state } from './modules/state.js';
import * as nav from './modules/navigation.js';
import * as projects from './modules/projects.js';
import * as pre from './modules/preprocessing.js';
import * as yolo from './modules/yolo.js';
import * as hoiExt from './modules/hoi-extraction.js';
import * as hoiTrain from './modules/hoi-training.js';
import * as viz from './modules/visualization.js';
import * as ls from './modules/ls-integration.js';

// Expose functions to window for HTML event handlers
window.showStep = nav.showStep;
window.updateStatusDots = nav.updateStatusDots;
window.toggleSectionStatus = nav.toggleSectionStatus;
window.togglePartStatus = nav.togglePartStatus;

window.loadProjects = projects.loadProjects;
window.selectProject = projects.selectProject;
window.createProject = projects.createProject;
window.saveWizard = projects.saveWizard;
window.addConfigRow = projects.addConfigRow;
window.addVerbRow = projects.addVerbRow;
window.addScenario = projects.addScenario;
window.openProcedureModal = projects.openProcedureModal;
window.closeProcedureModal = projects.closeProcedureModal;
window.confirmProcedures = projects.confirmProcedures;

window.fetchVideos = pre.fetchVideos;
window.fetchSamplingStatus = pre.fetchSamplingStatus;
window.deleteSamplingFiles = pre.deleteSamplingFiles;
window.openCycleModal = pre.openCycleModal;
window.closeCycleModal = pre.closeCycleModal;
window.saveCycles = pre.saveCycles;
window.updateSamplerCalc = pre.updateSamplerCalc;

window.fetchModels = yolo.fetchModels;
window.updateActiveModel = yolo.updateActiveModel;
window.fetchLabelingStats = yolo.fetchLabelingStats;
window.updateBackendStatus = yolo.updateBackendStatus;
window.setBackendMode = yolo.setBackendMode;
window.runSync = yolo.runSync;
window.runTrain = yolo.runTrain;

window.fetchHOIStats = hoiExt.fetchHOIStats;
window.runPipeline = hoiExt.runPipeline;
window.stopPipeline = hoiExt.stopPipeline;
window.runHOIBatch = hoiExt.runHOIBatch;
window.deleteHOIFolder = hoiExt.deleteHOIFolder;

window.fetchHOIConfigs = hoiTrain.fetchHOIConfigs;
window.saveHOIConfigFile = hoiTrain.saveHOIConfigFile;
window.loadHOIConfigFile = hoiTrain.loadHOIConfigFile;
window.fetchModelResults = hoiTrain.fetchModelResults;
window.toggleDetailedReports = hoiTrain.toggleDetailedReports;
window.updateHoiModelNamePreview = hoiTrain.updateHoiModelNamePreview;
window.updateSplitUI = hoiTrain.updateSplitUI;
window.validateSplit = hoiTrain.validateSplit;
window.saveHOIConfig = hoiTrain.saveHOIConfig;
window.syncWeightsFromTables = hoiTrain.syncWeightsFromTables;

window.fetchSample = viz.fetchSample;
window.renderResultFrame = viz.renderResultFrame;
window.navResultViewer = viz.navResultViewer;
window.loadResultViewer = viz.loadResultViewer;
window.generateResultReport = viz.generateResultReport;
window.refreshResultReports = viz.refreshResultReports;
window.refreshStatsList = viz.refreshStatsList;
window.loadStatsOnly = viz.loadStatsOnly;

window.fetchLKS = ls.fetchLKS;
window.startLKSPolling = ls.startLKSPolling;
window.fetchTemporalMemory = ls.fetchTemporalMemory;
window.fetchLSProjects = ls.fetchLSProjects;
window.linkLSProjectHOI = ls.linkLSProjectHOI;
window.setupLSProjectHOI = ls.setupLSProjectHOI;
window.linkLSProject = ls.linkLSProject;
window.setupLSProject = ls.setupLSProject;
window.fetchLabelingStatsHOI = ls.fetchLabelingStatsHOI;
window.getActiveTemporalMode = ls.getActiveTemporalMode;
window.updateTemporalMode = ls.updateTemporalMode;
window.refreshTemporalModeUI = ls.refreshTemporalModeUI;
window.startPersistenceLogPolling = ls.startPersistenceLogPolling;

// Global Event Listeners for Temporal Mode Toggles
document.addEventListener('click', (e) => {
    const segment = e.target.closest('.segment');
    if (!segment) return;
    
    const toggle = segment.closest('#temporal-mode-toggle, #temporal-mode-toggle-hoi');
    if (toggle) {
        const mode = segment.getAttribute('data-mode');
        window.updateTemporalMode(mode);
    }

    const predToggle = segment.closest('#prediction-mode-toggle');
    if (predToggle) {
        const mode = segment.getAttribute('data-mode');
        window.setBackendMode(mode);
    }

    const hoiPredToggle = segment.closest('#prediction-mode-toggle-hoi');
    if (hoiPredToggle) {
        const mode = segment.getAttribute('data-mode');
        // If they click 'ON' for HOI prediction while backend is OFF, we enable temporal debug/on
        if (mode === 'on') {
            const currentTemporal = window.getActiveTemporalMode();
            if (currentTemporal === 'off') window.updateTemporalMode('on');
            window.setBackendMode('off');
        } else {
            // Turning it off means turning off temporal mode if backend is off
            window.updateTemporalMode('off');
        }
    }
});

// Initialization
document.addEventListener('DOMContentLoaded', () => {
    projects.loadProjects();
    nav.showStep(0);
    ls.startLKSPolling();
    ls.startPersistenceLogPolling();
    
    // Initial fetch for LKS and temporal memory if on relevant steps
    setInterval(() => {
        ls.fetchTemporalMemory();
    }, 5000);
});
