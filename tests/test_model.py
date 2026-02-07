"""
Unit tests for the Fruit Quality AI project.

Run with: pytest tests/test_model.py
"""

import os
import sys
import pytest
import numpy as np
from PIL import Image

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.inference.predict import FruitQualityPredictor
from src.config import MODEL_PATH, IMG_SIZE


class TestPredictor:
    """Test cases for the FruitQualityPredictor class."""
    
    @pytest.fixture
    def predictor(self):
        """Create a predictor instance for testing."""
        return FruitQualityPredictor()
    
    @pytest.fixture
    def sample_image(self, tmp_path):
        """Create a sample image for testing."""
        # Create a random RGB image
        img_array = np.random.randint(0, 255, (150, 150, 3), dtype=np.uint8)
        img = Image.fromarray(img_array)
        
        # Save to temporary file
        img_path = tmp_path / "test_image.jpg"
        img.save(img_path)
        
        return str(img_path)
    
    def test_predictor_initialization(self, predictor):
        """Test that predictor initializes correctly."""
        assert predictor.model is None
        assert predictor.class_names is None
        assert predictor.model_path == MODEL_PATH
    
    def test_preprocess_image(self, predictor, sample_image):
        """Test image preprocessing."""
        img_array, original_img = predictor.preprocess_image(sample_image)
        
        # Check that preprocessing returns valid data
        assert img_array is not None
        assert original_img is not None
        
        # Check array shape
        assert img_array.shape == (1, IMG_SIZE[0], IMG_SIZE[1], 3)
        
        # Check normalization (values should be between 0 and 1)
        assert img_array.min() >= 0
        assert img_array.max() <= 1
    
    def test_preprocess_invalid_image(self, predictor):
        """Test preprocessing with invalid image path."""
        img_array, original_img = predictor.preprocess_image("nonexistent.jpg")
        
        assert img_array is None
        assert original_img is None
    
    @pytest.mark.skipif(not os.path.exists(MODEL_PATH), 
                        reason="Model not trained yet")
    def test_model_loading(self, predictor):
        """Test model loading (only if model exists)."""
        success = predictor.load_model()
        
        assert success is True
        assert predictor.model is not None
        assert predictor.class_names is not None
        assert len(predictor.class_names) > 0
    
    @pytest.mark.skipif(not os.path.exists(MODEL_PATH), 
                        reason="Model not trained yet")
    def test_prediction(self, predictor, sample_image):
        """Test making a prediction (only if model exists)."""
        result = predictor.predict(sample_image, return_all_probabilities=True)
        
        # Check result structure
        assert result is not None
        assert 'predicted_class' in result
        assert 'confidence' in result
        assert 'confidence_percent' in result
        assert 'all_probabilities' in result
        
        # Check confidence is valid probability
        assert 0 <= result['confidence'] <= 1
        
        # Check all probabilities sum to approximately 1
        total_prob = sum(result['all_probabilities'].values())
        assert abs(total_prob - 1.0) < 0.01


class TestConfig:
    """Test configuration settings."""
    
    def test_image_size(self):
        """Test that image size is configured correctly."""
        assert IMG_SIZE == (64, 64)
    
    def test_model_path_format(self):
        """Test that model path is properly formatted."""
        assert MODEL_PATH.endswith('.h5')


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
