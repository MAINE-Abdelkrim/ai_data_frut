"""
Training script for the fruit quality detection model using VGG16.

This script:
1. Loads the dataset using efficient Keras generators
2. Creates the VGG16 model
3. Trains the model
4. Saves the trained model
5. Plots training history
"""

import os
import sys
import matplotlib.pyplot as plt

# Add parent directory to path to import our modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.data.dataloaders import create_data_generators
from src.training.vgg16_model import create_vgg16_model

def plot_training_history(history, save_path='training_history.png'):
    """
    Plot and save training and validation accuracy/loss curves.
    """
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plot accuracy
    ax1.plot(history.history['accuracy'], label='Training Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)
    
    # Plot loss
    ax2.plot(history.history['loss'], label='Training Loss')
    ax2.plot(history.history['val_loss'], label='Validation Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Training history plot saved to {save_path}")
    plt.close()


def train():
    """
    Main training function.
    """
    
    # ========== Configuration ==========
    DATASET_DIR = os.path.join('dataset', 'train')
    VAL_DIR = None
    
    MODEL_SAVE_PATH = os.path.join('models', 'vgg16_fruit_quality_model.h5')
    
    # Training parameters
    IMG_SIZE = (224, 224)  # VGG16 standard size
    BATCH_SIZE = 32
    EPOCHS = 5            # Restore to 5 for full training
    
    print("=" * 60)
    print("FRUIT QUALITY DETECTION - VGG16 TRAINING")
    print("=" * 60)
    
    # ========== Step 1: Load Data ==========
    print("\n[1/4] Loading dataset...")
    print(f"Training data directory: {DATASET_DIR}")
    
    if not os.path.exists(DATASET_DIR):
        print(f"ERROR: Dataset directory not found: {DATASET_DIR}")
        return
    
    # Load data into memory
    X_train, y_train, X_val, y_val, class_names = create_data_generators(
        train_dir=DATASET_DIR,
        val_dir=VAL_DIR,
        img_size=IMG_SIZE,
        batch_size=BATCH_SIZE
    )
    
    num_classes = len(class_names)
    print(f"\nNumber of classes: {num_classes}")
    print(f"Classes: {class_names}")
    
    # ========== Step 2: Create Model ==========
    print("\n[2/4] Creating model...")
    print("Using VGG16 (Transfer Learning)")
    
    model = create_vgg16_model(num_classes=num_classes, img_size=IMG_SIZE)
    
    # Display model architecture
    print("\nModel architecture:")
    model.summary()
    
    # ========== Step 3: Train Model ==========
    print("\n[3/4] Training model...")
    print(f"Training for {EPOCHS} epochs with batch size {BATCH_SIZE}")
    
    # Train the model
    history = model.fit(
        X_train, y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_val, y_val),
        verbose=1
    )
    
    # ========== Step 4: Save Model and Results ==========
    print("\n[4/4] Saving model and results...")
    
    os.makedirs('models', exist_ok=True)
    
    # Save the trained model
    model.save(MODEL_SAVE_PATH)
    print(f"Model saved to: {MODEL_SAVE_PATH}")
    
    # Save class names (optional, but good for consistency)
    class_names_path = os.path.join('models', 'vgg16_class_names.txt')
    with open(class_names_path, 'w') as f:
        f.write('\n'.join(class_names))
    print(f"Class names saved to: {class_names_path}")
    
    # Plot history
    plot_training_history(history, save_path='models/vgg16_training_history.png')
    
    # ========== Training Summary ==========
    print("\n" + "=" * 60)
    print("TRAINING COMPLETED!")
    print("=" * 60)
    
    final_train_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    
    print(f"\nFinal Training Accuracy: {final_train_acc:.4f} ({final_train_acc*100:.2f}%)")
    print(f"Final Validation Accuracy: {final_val_acc:.4f} ({final_val_acc*100:.2f}%)")
    
    print(f"\nModel saved to: {MODEL_SAVE_PATH}")


if __name__ == '__main__':
    train()
