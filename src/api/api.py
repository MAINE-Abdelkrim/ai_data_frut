"""
FastAPI application for serving fruit quality predictions.

This API provides endpoints to:
1. Check API health
2. Upload images and get predictions
3. Get available classes
"""

import os
import sys
import shutil
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.config import API_HOST, API_PORT, API_RELOAD, WEBAPP_DIR, MAX_IMAGE_SIZE_MB, ALLOWED_EXTENSIONS
from src.inference.predict import FruitQualityPredictor

# ========== Initialize FastAPI App ==========
app = FastAPI(
    title="Fruit Quality Detection API",
    description="API for detecting fruit and vegetable quality using deep learning",
    version="1.0.0"
)

# Add CORS middleware to allow requests from web interface
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize predictor (model will be loaded on first prediction)
predictor = FruitQualityPredictor()

# ========== Helper Functions ==========

def validate_image_file(filename: str, file_size: int) -> tuple[bool, Optional[str]]:
    """
    Validate uploaded image file.
    
    Args:
        filename (str): Name of the uploaded file
        file_size (int): Size of the file in bytes
        
    Returns:
        tuple: (is_valid, error_message)
    """
    # Check file extension
    file_ext = Path(filename).suffix.lower()
    if file_ext not in ALLOWED_EXTENSIONS:
        return False, f"Invalid file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
    
    # Check file size
    max_size_bytes = MAX_IMAGE_SIZE_MB * 1024 * 1024
    if file_size > max_size_bytes:
        return False, f"File too large. Maximum size: {MAX_IMAGE_SIZE_MB}MB"
    
    return True, None


# ========== API Endpoints ==========

@app.get("/", response_class=HTMLResponse)
async def root():
    """
    Root endpoint - serves the web interface.
    """
    index_path = os.path.join(WEBAPP_DIR, 'index.html')
    
    if os.path.exists(index_path):
        with open(index_path, 'r', encoding='utf-8') as f:
            return HTMLResponse(content=f.read())
    else:
        return HTMLResponse(
            content="""
            <html>
                <body>
                    <h1>Fruit Quality Detection API</h1>
                    <p>API is running! Web interface not found.</p>
                    <p>Available endpoints:</p>
                    <ul>
                        <li><a href="/docs">/docs</a> - API Documentation</li>
                        <li><a href="/health">/health</a> - Health Check</li>
                        <li><a href="/classes">/classes</a> - Available Classes</li>
                    </ul>
                </body>
            </html>
            """
        )


@app.get("/health")
async def health_check():
    """
    Health check endpoint.
    
    Returns:
        dict: API status and model information
    """
    # Try to load model if not already loaded
    model_loaded = predictor.model is not None
    if not model_loaded:
        model_loaded = predictor.load_model()
    
    return {
        "status": "healthy",
        "model_loaded": model_loaded,
        "num_classes": len(predictor.class_names) if predictor.class_names else 0
    }


@app.get("/classes")
async def get_classes():
    """
    Get list of available fruit/vegetable classes.
    
    Returns:
        dict: List of class names
    """
    # Ensure model is loaded
    if predictor.model is None:
        if not predictor.load_model():
            raise HTTPException(status_code=500, detail="Model not loaded. Please train the model first.")
    
    return {
        "classes": predictor.class_names,
        "num_classes": len(predictor.class_names)
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Upload an image and get quality prediction.
    
    Args:
        file: Image file to analyze
        
    Returns:
        dict: Prediction results including class and confidence
    """
    try:
        # Validate file
        file_size = 0
        contents = await file.read()
        file_size = len(contents)
        
        is_valid, error_msg = validate_image_file(file.filename, file_size)
        if not is_valid:
            raise HTTPException(status_code=400, detail=error_msg)
        
        # Save uploaded file temporarily
        temp_dir = "temp_uploads"
        os.makedirs(temp_dir, exist_ok=True)
        temp_path = os.path.join(temp_dir, file.filename)
        
        with open(temp_path, "wb") as f:
            f.write(contents)
        
        # Make prediction
        result = predictor.predict(temp_path, return_all_probabilities=True)
        
        # Clean up temporary file
        os.remove(temp_path)
        
        if result is None:
            raise HTTPException(status_code=500, detail="Prediction failed")
        
        return {
            "success": True,
            "filename": file.filename,
            "prediction": result
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")


# ========== Static Files ==========
# Serve static files (CSS, JS) from webapp directory
if os.path.exists(WEBAPP_DIR):
    app.mount("/static", StaticFiles(directory=WEBAPP_DIR), name="static")


# ========== Main Entry Point ==========

def start_server():
    """Start the FastAPI server."""
    print("=" * 60)
    print("FRUIT QUALITY DETECTION API")
    print("=" * 60)
    print(f"\nStarting server at http://{API_HOST}:{API_PORT}")
    print(f"API Documentation: http://localhost:{API_PORT}/docs")
    print(f"Web Interface: http://localhost:{API_PORT}/")
    print("\nPress Ctrl+C to stop the server")
    print("=" * 60)
    
    uvicorn.run(
        "api:app",
        host=API_HOST,
        port=API_PORT,
        reload=API_RELOAD
    )


if __name__ == "__main__":
    start_server()
