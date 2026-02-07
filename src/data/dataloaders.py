"""
Efficient data loading module.
Loads data into memory for maximum training speed.
"""

import os
# Set Keras backend to JAX for Python 3.14 compatibility
os.environ.setdefault('KERAS_BACKEND', 'jax')

import numpy as np
from PIL import Image
import random
import keras
from keras import utils

def load_dataset_in_memory(directory, img_size=(128, 128)):
    """
    Load all images into memory.
    
    Args:
        directory: Path to dataset directory
        img_size: Target size
        
    Returns:
        tuple: (X, y, class_names)
    """
    class_names = sorted([d for d in os.listdir(directory) 
                          if os.path.isdir(os.path.join(directory, d))])
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    num_classes = len(class_names)
    
    all_items = []
    print(f"Scanning {len(class_names)} classes...")
    for class_name in class_names:
        class_dir = os.path.join(directory, class_name)
        count = 0
        for img_name in os.listdir(class_dir):
            if img_name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                img_path = os.path.join(class_dir, img_name)
                all_items.append((img_path, class_to_idx[class_name]))
                count += 1
        print(f"  {class_name}: {count} images")
        
    # Shuffle
    random.shuffle(all_items)
    
    print(f"Loading {len(all_items)} images into memory (Target: {img_size})...")
    
    X_list = []
    y_list = []
    
    for i, (img_path, label_idx) in enumerate(all_items):
        try:
            img = Image.open(img_path)
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Resize with BILINEAR for speed/quality balance
            img = img.resize(img_size, Image.BILINEAR)
            
            # Convert to array
            # Note: We keep as uint8 [0, 255] to save memory until training?
            # No, model expects float input usually, but we can cast later.
            # But to be safe with Keras, let's use float32.
            # Rescaling layer handles [0, 255] -> [-1, 1].
            # So we pass [0, 255] floats.
            
            img_arr = np.array(img, dtype=np.float32)
            X_list.append(img_arr)
            y_list.append(label_idx)
            
            if (i + 1) % 1000 == 0:
                print(f"  Loaded {i + 1} images...")
                
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            
    X = np.array(X_list)
    y = utils.to_categorical(y_list, num_classes)
    
    print(f"Data loaded. Shape: {X.shape}, Memory: {X.nbytes / 1024 / 1024:.2f} MB")
    
    return X, y, class_names


def create_data_generators(train_dir, val_dir=None, img_size=(128, 128), batch_size=32):
    """
    Load data for training.
    
    Returns:
        tuple: (X_train, y_train, X_val, y_val, class_names)
    """
    
    # Load all data
    X, y, class_names = load_dataset_in_memory(train_dir, img_size)
    
    # Split manually
    split_idx = int(len(X) * 0.8)
    
    X_train = X[:split_idx]
    y_train = y[:split_idx]
    
    X_val = X[split_idx:]
    y_val = y[split_idx:]
    
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    
    return X_train, y_train, X_val, y_val, class_names
