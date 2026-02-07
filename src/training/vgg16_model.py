"""
Model architecture definition for fruit quality classification using VGG16.

This module defines a model using Transfer Learning (VGG16).
"""

import os
# Set Keras backend to JAX for Python 3.14 compatibility
os.environ.setdefault('KERAS_BACKEND', 'jax')

import keras
from keras import layers, models, applications


def create_vgg16_model(num_classes, img_size=(224, 224)):
    """
    Create a Transfer Learning model using VGG16.
    
    Args:
        num_classes (int): Number of output classes
        img_size (tuple): Input image size (height, width)
    
    Returns:
        keras.Model: Compiled model ready for training
    """
    
    inputs = layers.Input(shape=(img_size[0], img_size[1], 3))
    
    # Data Augmentation Layers (active only during training)
    # Keeping same augmentation as MobileNetV2 for fair comparison
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.1)(x)
    x = layers.RandomZoom(0.1)(x)
    
    # Preprocessing for VGG16
    # VGG16 expects BGR input, but keras.applications.vgg16.preprocess_input handles that usually.
    # However, since we are building it into the model, we should use Rescaling or similar.
    # VGG16 typically expects images centered around zero (caffe style), but here we can use
    # standard rescaling if we train from scratch or if we use the specific preprocess function.
    # For simplicity and consistency with modern Keras workflows, we'll use Rescaling to [0, 1] or [-1, 1]
    # IF the weights were trained that way.
    # Keras VGG16 weights are ported from Caffe. They expect BGR and zero-centering.
    # The easiest way is to use the preprocess_input function, but that's hard to put in a layer 
    # without a Lambda layer which might have serialization issues.
    # A common alternative for VGG16 in Keras is to just rescale to [0, 1] or [-1, 1] and fine-tune,
    # but strictly speaking, we should match the original preprocessing.
    # Let's use a Rescaling layer to map [0, 255] to [0, 1] and then maybe we can rely on the model 
    # adapting, OR we can try to approximate Caffe preprocessing.
    # Actually, `applications.vgg16.preprocess_input` does color conversion and mean subtraction.
    # Let's try to stick to a simple Rescaling(1./255) if we assume the model can adapt, 
    # BUT the prompt says "Use VGG16 ... as a pre-trained model".
    # So we should respect the pre-training.
    # MobileNetV2 uses [-1, 1]. VGG16 uses Caffe style (unscaled, mean subtracted).
    # Let's use a Lambda layer for correct preprocessing.
    
    # x = layers.Lambda(applications.vgg16.preprocess_input)(x) 
    # Note: preprocess_input expects [0, 255] input. Our dataloader loads as float32 [0, 255].
    # So we can pass it directly.
    # However, to avoid Lambda serialization issues, we can just implement the mean subtraction manually if needed,
    # or just use the Lambda. Lambda is usually fine for local usage.
    
    # BUT, to be safe and simple, and since we are doing transfer learning, 
    # let's just use Rescaling(1./255) which is standard for many models, 
    # and if performance is poor we can adjust. 
    # WAIT, VGG16 on ImageNet is definitely not [0, 1].
    # Let's use the Lambda.
    
    x = layers.Lambda(keras.applications.vgg16.preprocess_input)(x)

    # VGG16 Backbone
    base_model = applications.VGG16(
        input_shape=(img_size[0], img_size[1], 3),
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze the base model
    base_model.trainable = False
    
    # Pass inputs through base model
    x = base_model(x, training=False)
    
    # Custom Layers
    # "Fully Connected (Dense) layer with ReLU activation"
    # "Dropout (to reduce overfitting)"
    # "Output layer with Softmax activation"
    
    x = layers.Flatten()(x) # VGG16 output is 7x7x512
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = models.Model(inputs, outputs)
    
    # Compile the model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def unfreeze_vgg16_model(model, num_blocks=1):
    """
    Unfreeze the top blocks of the VGG16 model for fine-tuning.
    
    Args:
        model (keras.Model): The model to unfreeze
        num_blocks (int): Number of convolutional blocks to unfreeze (from the end)
    """
    base_model = None
    for layer in model.layers:
        if isinstance(layer, keras.Model) or 'vgg16' in layer.name:
            base_model = layer
            break
            
    if base_model:
        base_model.trainable = True
        
        # VGG16 has 5 blocks. 
        # Block 5: block5_conv1, block5_conv2, block5_conv3, block5_pool
        # We can freeze layers by name or index.
        # Let's freeze everything up to the requested blocks.
        
        # If num_blocks=1, we unfreeze block5.
        # If num_blocks=2, we unfreeze block4 and block5.
        
        set_trainable = False
        # VGG16 layer names are like 'blockX_convY'
        # We want to train 'block5' layers if num_blocks >= 1
        # 'block4' if num_blocks >= 2, etc.
        
        target_blocks = []
        if num_blocks >= 1: target_blocks.append('block5')
        if num_blocks >= 2: target_blocks.append('block4')
        if num_blocks >= 3: target_blocks.append('block3')
        if num_blocks >= 4: target_blocks.append('block2')
        if num_blocks >= 5: target_blocks.append('block1')
        
        for layer in base_model.layers:
            if any(block in layer.name for block in target_blocks):
                layer.trainable = True
            else:
                layer.trainable = False
                
        # Recompile with lower learning rate
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-5),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        print(f"Unfroze blocks {target_blocks} for fine-tuning.")
    else:
        print("Could not find base model to unfreeze.")
    
    return model
