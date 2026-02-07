// ========== Global State ==========
let selectedFile = null;
const API_BASE_URL = window.location.origin;

// ========== DOM Elements ==========
const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const browseBtn = document.getElementById('browseBtn');
const previewSection = document.getElementById('previewSection');
const previewImage = document.getElementById('previewImage');
const clearBtn = document.getElementById('clearBtn');
const analyzeBtn = document.getElementById('analyzeBtn');
const resultsSection = document.getElementById('resultsSection');
const errorToast = document.getElementById('errorToast');

// ========== Event Listeners ==========

// Browse button click
browseBtn.addEventListener('click', () => {
    fileInput.click();
});

// Upload area click
uploadArea.addEventListener('click', () => {
    fileInput.click();
});

// File input change
fileInput.addEventListener('change', (e) => {
    handleFileSelect(e.target.files[0]);
});

// Drag and drop
uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.classList.add('drag-over');
});

uploadArea.addEventListener('dragleave', () => {
    uploadArea.classList.remove('drag-over');
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.classList.remove('drag-over');
    
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) {
        handleFileSelect(file);
    } else {
        showError('Please drop a valid image file');
    }
});

// Clear button
clearBtn.addEventListener('click', () => {
    clearSelection();
});

// Analyze button
analyzeBtn.addEventListener('click', () => {
    analyzeImage();
});

// ========== Functions ==========

/**
 * Handle file selection
 */
function handleFileSelect(file) {
    if (!file) return;
    
    // Validate file type
    if (!file.type.startsWith('image/')) {
        showError('Please select a valid image file');
        return;
    }
    
    // Validate file size (10MB max)
    const maxSize = 10 * 1024 * 1024; // 10MB in bytes
    if (file.size > maxSize) {
        showError('File size must be less than 10MB');
        return;
    }
    
    selectedFile = file;
    
    // Show preview
    const reader = new FileReader();
    reader.onload = (e) => {
        previewImage.src = e.target.result;
        uploadArea.style.display = 'none';
        previewSection.style.display = 'block';
        resultsSection.style.display = 'none';
    };
    reader.readAsDataURL(file);
}

/**
 * Clear file selection
 */
function clearSelection() {
    selectedFile = null;
    fileInput.value = '';
    previewImage.src = '';
    uploadArea.style.display = 'block';
    previewSection.style.display = 'none';
    resultsSection.style.display = 'none';
}

/**
 * Analyze the selected image
 */
async function analyzeImage() {
    if (!selectedFile) return;
    
    // Show loading state
    const btnText = analyzeBtn.querySelector('.btn-text');
    const btnLoader = analyzeBtn.querySelector('.btn-loader');
    btnText.style.display = 'none';
    btnLoader.style.display = 'inline-flex';
    analyzeBtn.disabled = true;
    
    try {
        // Create form data
        const formData = new FormData();
        formData.append('file', selectedFile);
        
        // Send request to API
        const response = await fetch(`${API_BASE_URL}/predict`, {
            method: 'POST',
            body: formData
        });
        
        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || 'Prediction failed');
        }
        
        const data = await response.json();
        
        // Display results
        displayResults(data.prediction);
        
    } catch (error) {
        console.error('Error:', error);
        showError(error.message || 'Failed to analyze image. Please try again.');
    } finally {
        // Reset button state
        btnText.style.display = 'inline';
        btnLoader.style.display = 'none';
        analyzeBtn.disabled = false;
    }
}

/**
 * Display prediction results
 */
function displayResults(prediction) {
    // Update predicted class
    document.getElementById('predictedClass').textContent = prediction.predicted_class;
    
    // Update confidence
    const confidence = prediction.confidence * 100;
    document.getElementById('confidenceValue').textContent = prediction.confidence_percent;
    document.getElementById('confidenceFill').style.width = `${confidence}%`;
    
    // Update status badge
    const statusBadge = document.getElementById('statusBadge');
    statusBadge.textContent = 'Analysis Complete';
    statusBadge.className = 'status-badge success';
    
    // Display all probabilities
    const probabilitiesList = document.getElementById('probabilitiesList');
    probabilitiesList.innerHTML = '';
    
    if (prediction.all_probabilities) {
        let isFirst = true;
        for (const [className, probability] of Object.entries(prediction.all_probabilities)) {
            const item = document.createElement('div');
            item.className = 'probability-item' + (isFirst ? ' top' : '');
            
            const name = document.createElement('span');
            name.className = 'probability-name';
            name.textContent = className;
            
            const value = document.createElement('span');
            value.className = 'probability-value';
            value.textContent = `${(probability * 100).toFixed(2)}%`;
            
            item.appendChild(name);
            item.appendChild(value);
            probabilitiesList.appendChild(item);
            
            isFirst = false;
        }
    }
    
    // Show results section
    resultsSection.style.display = 'block';
    
    // Scroll to results
    resultsSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

/**
 * Show error toast
 */
function showError(message) {
    const toastMessage = document.getElementById('toastMessage');
    toastMessage.textContent = message;
    errorToast.classList.add('show');
    
    setTimeout(() => {
        errorToast.classList.remove('show');
    }, 4000);
}

/**
 * Check API health on page load
 */
async function checkAPIHealth() {
    try {
        const response = await fetch(`${API_BASE_URL}/health`);
        const data = await response.json();
        
        if (!data.model_loaded) {
            console.warn('Model not loaded. Please train the model first.');
        }
    } catch (error) {
        console.error('API health check failed:', error);
    }
}

// Initialize
checkAPIHealth();
