// X-Ray Vision AI - Frontend JavaScript

// API Base URL
const API_BASE = window.location.origin;

// DOM Elements
const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const browseBtn = document.getElementById('browseBtn');
const clearBtn = document.getElementById('clearBtn');
const analyzeBtn = document.getElementById('analyzeBtn');
const previewSection = document.getElementById('previewSection');
const imagePreview = document.getElementById('imagePreview');
const resultsSection = document.getElementById('resultsSection');
const loadingOverlay = document.getElementById('loadingOverlay');
const statusIndicator = document.getElementById('statusIndicator');

// State
let selectedFile = null;

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    checkSystemHealth();
    loadModelInfo();
    setupEventListeners();
});

// Event Listeners
function setupEventListeners() {
    // Browse button
    browseBtn.addEventListener('click', (e) => {
        e.stopPropagation(); // VALIDATION FIX: 196 - Prevent double file dialog
        fileInput.click();
    });

    // File input change
    fileInput.addEventListener('change', handleFileSelect);

    // Upload area click
    uploadArea.addEventListener('click', () => fileInput.click());

    // Drag and drop
    uploadArea.addEventListener('dragover', handleDragOver);
    uploadArea.addEventListener('dragleave', handleDragLeave);
    uploadArea.addEventListener('drop', handleDrop);

    // Clear button
    clearBtn.addEventListener('click', clearSelection);

    // Analyze button
    analyzeBtn.addEventListener('click', analyzeImage);
}

// File Selection
function handleFileSelect(event) {
    const file = event.target.files[0];
    if (file) {
        processFile(file);
    }
}

function handleDragOver(event) {
    event.preventDefault();
    uploadArea.classList.add('drag-over');
}

function handleDragLeave(event) {
    event.preventDefault();
    uploadArea.classList.remove('drag-over');
}

function handleDrop(event) {
    event.preventDefault();
    uploadArea.classList.remove('drag-over');

    const file = event.dataTransfer.files[0];
    if (file) {
        processFile(file);
    }
}

function processFile(file) {
    // Validate file type
    const validTypes = ['image/png', 'image/jpeg', 'image/jpg'];
    if (!validTypes.includes(file.type)) {
        showError('Invalid file type. Please upload a PNG or JPEG image.');
        return;
    }

    // Validate file size (16MB)
    const maxSize = 16 * 1024 * 1024;
    if (file.size > maxSize) {
        showError('File too large. Maximum size is 16MB.');
        return;
    }

    selectedFile = file;
    displayPreview(file);
    // Auto-analyze immediately
    analyzeImage();
}

function displayPreview(file) {
    const reader = new FileReader();

    reader.onload = (e) => {
        imagePreview.src = e.target.result;
        previewSection.style.display = 'flex'; // Use flex for centering
        // Hide upload area, show preview
        uploadArea.style.display = 'none';

        // We don't hide resultsSection here because analysis usually follows immediately,
        // and hiding/showing causes flickering with the loading overlay.
    };

    reader.readAsDataURL(file);
}

const resultsPlaceholder = document.getElementById('resultsPlaceholder');

function clearSelection() {
    selectedFile = null;
    fileInput.value = '';
    imagePreview.src = '';

    // Reset views
    previewSection.style.display = 'none';
    uploadArea.style.display = 'flex'; // Show upload area again

    resultsSection.style.display = 'none';
    if (resultsPlaceholder) resultsPlaceholder.style.display = 'flex';
}

// Analysis
async function analyzeImage() {
    if (!selectedFile) {
        showError('Please select an image first.');
        return;
    }

    // Show loading
    showLoading(true);

    try {
        // Prepare form data
        const formData = new FormData();
        formData.append('file', selectedFile);

        // Make API request
        const response = await fetch(`${API_BASE}/api/predict`, {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || 'Analysis failed');
        }

        // Display results
        displayResults(data);

    } catch (error) {
        console.error('Analysis error:', error);
        showError(`Analysis failed: ${error.message}`);
    } finally {
        showLoading(false);
    }
}

function displayResults(data) {
    // Hide placeholder, Show results section
    if (resultsPlaceholder) resultsPlaceholder.style.display = 'none';
    resultsSection.style.display = 'block';
    // No need to scroll in dashboard view
    // resultsSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });

    // Diagnosis
    const diagnosisValue = document.getElementById('diagnosisValue');
    diagnosisValue.textContent = data.predicted_label;

    // Confidence badge
    const confidenceBadge = document.getElementById('confidenceBadge');
    const confidencePercent = (data.confidence * 100).toFixed(1);
    confidenceBadge.textContent = data.is_confident ? 'High Confidence' : 'Low Confidence';
    confidenceBadge.className = 'confidence-badge ' + (data.is_confident ? 'high' : 'low');

    // Confidence meter
    const confidenceFill = document.getElementById('confidenceFill');
    const confidencePercentText = document.getElementById('confidencePercent');
    confidenceFill.style.width = `${confidencePercent}%`;
    confidencePercentText.textContent = `${confidencePercent}%`;

    // Probabilities
    const probabilitiesList = document.getElementById('probabilitiesList');
    probabilitiesList.innerHTML = '';

    for (const [label, probability] of Object.entries(data.probabilities)) {
        const item = document.createElement('div');
        item.className = 'probability-item';

        const labelSpan = document.createElement('span');
        labelSpan.className = 'probability-label';
        labelSpan.textContent = label;

        const valueSpan = document.createElement('span');
        valueSpan.className = 'probability-value';
        valueSpan.textContent = `${(probability * 100).toFixed(1)}%`;

        item.appendChild(labelSpan);
        item.appendChild(valueSpan);
        probabilitiesList.appendChild(item);
    }

    // Model Metrics
    if (data.metrics) {
        const metricsGrid = document.getElementById('metricsGrid');
        metricsGrid.innerHTML = '';

        const metricsToDisplay = [
            {
                label: 'Processing Time',
                value: `${data.metrics.processing_time_ms} ms`,
                highlight: false
            },
            {
                label: 'Certainty Score',
                value: `${data.metrics.certainty_score}%`,
                highlight: true
            },
            {
                label: 'Top-2 Gap',
                value: `${data.metrics.top2_gap}%`,
                highlight: false
            },
            {
                label: 'Architecture',
                value: data.metrics.model_architecture,
                highlight: false
            },
            {
                label: 'Resolution',
                value: data.metrics.input_resolution,
                highlight: false
            },
            {
                label: 'Classes',
                value: data.metrics.num_classes.toString(),
                highlight: false
            }
        ];

        metricsToDisplay.forEach(metric => {
            const card = document.createElement('div');
            card.className = metric.highlight ? 'metric-card highlight' : 'metric-card';

            const label = document.createElement('div');
            label.className = 'metric-label';
            label.textContent = metric.label;

            const value = document.createElement('div');
            value.className = 'metric-value';
            value.textContent = metric.value;

            card.appendChild(label);
            card.appendChild(value);
            metricsGrid.appendChild(card);
        });
    }


    // Recommendation
    const recommendationText = document.getElementById('recommendationText');
    recommendationText.textContent = data.recommendation;
}

// System Health Check
async function checkSystemHealth() {
    try {
        const response = await fetch(`${API_BASE}/api/health`);
        const data = await response.json();

        if (data.status === 'healthy' && data.model_loaded) {
            updateStatus('online', 'System Online');
        } else {
            updateStatus('offline', 'Model Not Loaded');
        }
    } catch (error) {
        console.error('Health check failed:', error);
        updateStatus('offline', 'System Offline');
    }
}

function updateStatus(status, text) {
    statusIndicator.className = `status-indicator ${status}`;
    statusIndicator.querySelector('.status-text').textContent = text;
}

// Model Information
async function loadModelInfo() {
    try {
        const response = await fetch(`${API_BASE}/api/model-info`);
        const data = await response.json();

        if (data.success) {
            displayModelInfo(data);
        }
    } catch (error) {
        console.error('Failed to load model info:', error);
    }
}

function displayModelInfo(data) {
    const modelInfo = document.getElementById('modelInfo');
    modelInfo.innerHTML = '';

    const infoItems = [
        { label: 'Base Model', value: data.base_model },
        { label: 'Input Shape', value: data.input_shape.join(' × ') },
        { label: 'Classes', value: data.num_classes },
        { label: 'Model Status', value: data.model_exists ? 'Trained' : 'Demo' }
    ];

    infoItems.forEach(item => {
        const div = document.createElement('div');
        div.className = 'info-item';

        const label = document.createElement('span');
        label.className = 'info-label';
        label.textContent = item.label;

        const value = document.createElement('span');
        value.className = 'info-value';
        value.textContent = item.value;

        div.appendChild(label);
        div.appendChild(value);
        modelInfo.appendChild(div);
    });
}

// Utility Functions
function showLoading(show) {
    loadingOverlay.style.display = show ? 'flex' : 'none';
}

function showError(message) {
    alert(message); // You can replace this with a better notification system
}

// Periodic health check
setInterval(checkSystemHealth, 30000); // Every 30 seconds
