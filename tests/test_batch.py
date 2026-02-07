"""
Batch testing script for multiple images.

Usage:
    python tests/test_batch.py path/to/images/directory
"""

import os
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.inference.predict import FruitQualityPredictor
from src.config import ALLOWED_EXTENSIONS


def find_images(directory):
    """
    Find all image files in a directory.
    
    Args:
        directory (str): Path to directory
        
    Returns:
        list: List of image file paths
    """
    image_files = []
    
    for root, dirs, files in os.walk(directory):
        for file in files:
            if Path(file).suffix.lower() in ALLOWED_EXTENSIONS:
                image_files.append(os.path.join(root, file))
    
    return image_files


def main():
    """Main function for batch testing."""
    
    # Check command line arguments
    if len(sys.argv) < 2:
        print("=" * 60)
        print("FRUIT QUALITY AI - BATCH TEST")
        print("=" * 60)
        print("\nUsage:")
        print("  python tests/test_batch.py <directory_path>")
        print("\nExample:")
        print("  python tests/test_batch.py dataset/test/")
        print("=" * 60)
        sys.exit(1)
    
    directory = sys.argv[1]
    
    # Check if directory exists
    if not os.path.exists(directory):
        print(f"ERROR: Directory not found: {directory}")
        sys.exit(1)
    
    if not os.path.isdir(directory):
        print(f"ERROR: Path is not a directory: {directory}")
        sys.exit(1)
    
    print("=" * 60)
    print("FRUIT QUALITY AI - BATCH TEST")
    print("=" * 60)
    print(f"\nSearching for images in: {directory}")
    
    # Find all images
    image_files = find_images(directory)
    
    if not image_files:
        print(f"\nNo image files found in {directory}")
        print(f"Supported formats: {', '.join(ALLOWED_EXTENSIONS)}")
        sys.exit(1)
    
    print(f"Found {len(image_files)} images")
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
    
    # Process all images
    print("\nProcessing images...")
    print("-" * 60)
    
    results = []
    for i, image_path in enumerate(image_files, 1):
        print(f"[{i}/{len(image_files)}] {os.path.basename(image_path)}...", end=" ")
        
        result = predictor.predict(image_path)
        
        if result:
            results.append({
                'path': image_path,
                'prediction': result
            })
            print(f"✓ {result['predicted_class']} ({result['confidence_percent']})")
        else:
            print("✗ Failed")
    
    # Display summary
    print("\n" + "=" * 60)
    print("BATCH TEST SUMMARY")
    print("=" * 60)
    print(f"\nTotal images processed: {len(results)}/{len(image_files)}")
    
    if results:
        # Count predictions by class
        class_counts = {}
        for result in results:
            pred_class = result['prediction']['predicted_class']
            class_counts[pred_class] = class_counts.get(pred_class, 0) + 1
        
        print("\nPredictions by class:")
        for class_name, count in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
            print(f"  {class_name}: {count} images")
        
        # Average confidence
        avg_confidence = sum(r['prediction']['confidence'] for r in results) / len(results)
        print(f"\nAverage confidence: {avg_confidence*100:.2f}%")
    
    print("=" * 60)


if __name__ == '__main__':
    main()
