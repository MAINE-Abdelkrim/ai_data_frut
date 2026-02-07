"""
Command-line script to test a single image.

Usage:
    python tests/test_single_image.py path/to/image.jpg
"""

import os
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.inference.predict import FruitQualityPredictor


def main():
    """Main function to test a single image."""
    
    # Check command line arguments
    if len(sys.argv) < 2:
        print("=" * 60)
        print("FRUIT QUALITY AI - SINGLE IMAGE TEST")
        print("=" * 60)
        print("\nUsage:")
        print("  python tests/test_single_image.py <image_path>")
        print("\nExample:")
        print("  python tests/test_single_image.py dataset/test/apple.jpg")
        print("=" * 60)
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    # Check if file exists
    if not os.path.exists(image_path):
        print(f"ERROR: Image file not found: {image_path}")
        sys.exit(1)
    
    print("=" * 60)
    print("FRUIT QUALITY AI - SINGLE IMAGE TEST")
    print("=" * 60)
    print(f"\nTesting image: {image_path}")
    print("-" * 60)
    
    # Create predictor
    predictor = FruitQualityPredictor()
    
    # Load model
    print("\nLoading model...")
    if not predictor.load_model():
        print("\nERROR: Failed to load model.")
        print("Please train the model first:")
        print("  python src/training/train_model.py")
        sys.exit(1)
    
    # Make prediction
    print("\nMaking prediction...")
    result = predictor.predict(image_path, return_all_probabilities=True)
    
    if result is None:
        print("ERROR: Prediction failed")
        sys.exit(1)
    
    # Display results
    print("\n" + "=" * 60)
    print("PREDICTION RESULTS")
    print("=" * 60)
    print(f"\n✓ Predicted Class: {result['predicted_class']}")
    print(f"✓ Confidence: {result['confidence_percent']}")
    
    # Display all probabilities
    if 'all_probabilities' in result:
        print("\n" + "-" * 60)
        print("ALL CLASS PROBABILITIES:")
        print("-" * 60)
        
        for i, (class_name, prob) in enumerate(result['all_probabilities'].items(), 1):
            bar_length = int(prob * 40)  # Scale to 40 characters
            bar = "█" * bar_length + "░" * (40 - bar_length)
            print(f"{i}. {class_name:30s} {bar} {prob*100:6.2f}%")
    
    print("\n" + "=" * 60)


if __name__ == '__main__':
    main()
