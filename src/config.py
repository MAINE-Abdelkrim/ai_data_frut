"""
Configuration file for the Fruit Quality AI project.

This centralizes all configuration settings for easy management.
"""

import os

# ========== Paths ==========
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, 'models')
MODEL_PATH = os.path.join(MODEL_DIR, 'fruit_quality_model.h5')
CLASS_NAMES_PATH = os.path.join(MODEL_DIR, 'class_names.txt')

# ========== Model Parameters ==========
IMG_SIZE = (64, 64)  # Image dimensions (width, height)
IMG_CHANNELS = 3       # RGB images

# ========== API Settings ==========
API_HOST = "0.0.0.0"
API_PORT = 8000
API_RELOAD = True  # Auto-reload on code changes (development only)

# ========== Prediction Settings ==========
CONFIDENCE_THRESHOLD = 0.5  # Minimum confidence to consider prediction valid
MAX_IMAGE_SIZE_MB = 10      # Maximum upload size in MB
ALLOWED_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}

# ========== Web Interface ==========
WEBAPP_DIR = os.path.join(BASE_DIR, 'src', 'webapp')
