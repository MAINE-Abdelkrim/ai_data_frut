"""
Model architecture definition for fruit quality classification.

This module defines a professional-grade model using Transfer Learning (MobileNetV2).
"""

import os
# Set Keras backend to JAX for Python 3.14 compatibility
os.environ.setdefault('KERAS_BACKEND', 'jax')

import keras
from keras import layers, models, applications


def create_model(num_classes, img_size=(224, 224)):
    """
    Create a Transfer Learning model using MobileNetV2.
    
    Args:
        num_classes (int): Number of output classes
        img_size (tuple): Input image size (height, width)
    
    Returns:
        keras.Model: Compiled model ready for training
    """
    
    inputs = layers.Input(shape=(img_size[0], img_size[1], 3))
    
    # Data Augmentation Layers (active only during training)
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.1)(x)
    x = layers.RandomZoom(0.1)(x)
    
    # Preprocessing for MobileNetV2 (expects [-1, 1])
    x = layers.Rescaling(1./127.5, offset=-1)(x)
    
    # MobileNetV2 Backbone (Pre-trained on ImageNet)
    # include_top=False means we exclude the final classification layers
    # alpha=0.35 reduces model size and computation for faster CPU training
    base_model = applications.MobileNetV2(
        input_shape=(img_size[0], img_size[1], 3),
        include_top=False,
        weights='imagenet',
        alpha=0.35
    )
    
    # Freeze the base model to prevent destroying learned features
    base_model.trainable = False
    
    # Pass inputs through base model
    x = base_model(x, training=False)
    
    # Classification Head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)  # Regularization
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = models.Model(inputs, outputs)
    
    # Compile the model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def unfreeze_model(model, num_layers=20):
    """
    Unfreeze the top layers of the model for fine-tuning.
    
    Args:
        model (keras.Model): The model to unfreeze
        num_layers (int): Number of layers to unfreeze from the end
    """
    # Find the base model (it's the second layer after input, aug, rescaling)
    # Or we can just iterate layers and find MobileNetV2
    base_model = None
    for layer in model.layers:
        if isinstance(layer, keras.Model) or 'mobilenet' in layer.name:
            base_model = layer
            break
            
    if base_model:
        base_model.trainable = True
        # Freeze all layers except the last N
        for layer in base_model.layers[:-num_layers]:
            layer.trainable = False
            
        # Recompile with lower learning rate
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-5),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        print(f"Unfroze top {num_layers} layers for fine-tuning.")
    else:
        print("Could not find base model to unfreeze.")
    
    return model
