"""
Inference module for making predictions with the trained model.

This module provides functions to:
1. Load the trained model
2. Preprocess images
3. Make predictions on single or multiple images
"""

import os
import sys
import numpy as np
from PIL import Image

# Try to import Keras (using Keras 3 with JAX backend)
try:
    import os
    # Set Keras backend to JAX for Python 3.14 compatibility
    os.environ.setdefault('KERAS_BACKEND', 'jax')
    
    import keras
    # Also import tf_keras for loading older TensorFlow saved models
    try:
        import tf_keras
        TF_KERAS_AVAILABLE = True
    except ImportError:
        TF_KERAS_AVAILABLE = False
        
    KERAS_AVAILABLE = True
except ImportError as e:
    KERAS_AVAILABLE = False
    TF_KERAS_AVAILABLE = False
    print(f"WARNING: Keras not installed. Error: {e}")
    print("To use the full functionality, install dependencies: pip install -r requirements.txt")

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.config import MODEL_PATH, CLASS_NAMES_PATH, IMG_SIZE


class FruitQualityPredictor:
    """
    A class to handle fruit quality predictions.
    
    This encapsulates model loading and prediction logic for easy reuse.
    """
    
    def __init__(self, model_path=MODEL_PATH, class_names_path=CLASS_NAMES_PATH):
        """
        Initialize the predictor.
        
        Args:
            model_path (str): Path to the trained model file
            class_names_path (str): Path to the class names file
        """
        self.model_path = model_path
        self.class_names_path = class_names_path
        self.model = None
        self.class_names = None
        
    def load_model(self):
        """
        Load the trained model and class names.
        
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            # Check if Keras is available
            if not KERAS_AVAILABLE:
                print("ERROR: Keras is not installed.")
                print("Install it with: pip install -r requirements.txt")
                return False
            
            # Check if model file exists
            if not os.path.exists(self.model_path):
                print(f"ERROR: Model not found at {self.model_path}")
                print("Please train the model first using: python src/training/train_model.py")
                return False
            
            # Load the model (try tf-keras first for older models, then keras)
            print(f"Loading model from {self.model_path}...")
            try:
                if TF_KERAS_AVAILABLE:
                    # Try loading with tf_keras for backward compatibility
                    self.model = tf_keras.models.load_model(self.model_path)
                    print("Model loaded successfully with tf-keras!")
                else:
                    # Use Keras 3
                    self.model = keras.models.load_model(self.model_path)
                    print("Model loaded successfully with Keras 3!")
            except Exception as load_error:
                print(f"First load attempt failed: {load_error}")
                # Try the other loader
                if TF_KERAS_AVAILABLE:
                    self.model = keras.models.load_model(self.model_path)
                    print("Model loaded successfully with Keras 3!")
                else:
                    raise
            
            # Load class names
            if os.path.exists(self.class_names_path):
                with open(self.class_names_path, 'r') as f:
                    self.class_names = [line.strip() for line in f.readlines()]
                print(f"Loaded {len(self.class_names)} classes: {self.class_names}")
            else:
                print(f"WARNING: Class names file not found at {self.class_names_path}")
                # Generate generic class names
                num_classes = self.model.output_shape[-1]
                self.class_names = [f"Class_{i}" for i in range(num_classes)]
                print(f"Using generic class names: {self.class_names}")
            
            return True
            
        except Exception as e:
            print(f"ERROR loading model: {str(e)}")
            return False
    
    def preprocess_image(self, image_path):
        """
        Preprocess an image for prediction.
        
        Args:
            image_path (str): Path to the image file
            
        Returns:
            numpy.ndarray: Preprocessed image ready for prediction
            PIL.Image: Original image for display
        """
        try:
            # Load image
            img = Image.open(image_path)
            
            # Convert to RGB if necessary (handles RGBA, grayscale, etc.)
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Store original for display
            original_img = img.copy()
            
            # Resize to model's expected input size
            img = img.resize(IMG_SIZE)
            
            # Convert to numpy array
            img_array = np.array(img)
            
            # Normalize pixel values to [0, 1]
            img_array = img_array.astype('float32') / 255.0
            
            # Add batch dimension
            img_array = np.expand_dims(img_array, axis=0)
            
            return img_array, original_img
            
        except Exception as e:
            print(f"ERROR preprocessing image: {str(e)}")
            return None, None
    
    def predict(self, image_path, return_all_probabilities=False):
        """
        Make a prediction on a single image.
        
        Args:
            image_path (str): Path to the image file
            return_all_probabilities (bool): If True, return probabilities for all classes
            
        Returns:
            dict: Prediction results containing:
                - predicted_class: The predicted class name
                - confidence: Confidence score (0-1)
                - all_probabilities: Dict of all class probabilities (if requested)
        """
        # Ensure model is loaded
        if self.model is None:
            if not self.load_model():
                return None
        
        # Preprocess image
        img_array, original_img = self.preprocess_image(image_path)
        if img_array is None:
            return None
        
        # Make prediction
        predictions = self.model.predict(img_array, verbose=0)
        
        # Get predicted class and confidence
        predicted_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_idx])
        predicted_class = self.class_names[predicted_idx]
        
        # Build result dictionary
        result = {
            'predicted_class': predicted_class,
            'confidence': confidence,
            'confidence_percent': f"{confidence * 100:.2f}%"
        }
        
        # Add all probabilities if requested
        if return_all_probabilities:
            all_probs = {
                self.class_names[i]: float(predictions[0][i])
                for i in range(len(self.class_names))
            }
            # Sort by probability (highest first)
            all_probs = dict(sorted(all_probs.items(), key=lambda x: x[1], reverse=True))
            result['all_probabilities'] = all_probs
        
        return result
    
    def predict_batch(self, image_paths):
        """
        Make predictions on multiple images.
        
        Args:
            image_paths (list): List of paths to image files
            
        Returns:
            list: List of prediction results for each image
        """
        results = []
        
        for img_path in image_paths:
            result = self.predict(img_path, return_all_probabilities=True)
            if result:
                result['image_path'] = img_path
                results.append(result)
        
        return results


# ========== Convenience Functions ==========

def predict_image(image_path, return_all_probabilities=False):
    """
    Convenience function to make a quick prediction.
    
    Args:
        image_path (str): Path to the image file
        return_all_probabilities (bool): If True, return probabilities for all classes
        
    Returns:
        dict: Prediction results
    """
    predictor = FruitQualityPredictor()
    return predictor.predict(image_path, return_all_probabilities)


def predict_batch(image_paths):
    """
    Convenience function to predict multiple images.
    
    Args:
        image_paths (list): List of paths to image files
        
    Returns:
        list: List of prediction results
    """
    predictor = FruitQualityPredictor()
    return predictor.predict_batch(image_paths)
