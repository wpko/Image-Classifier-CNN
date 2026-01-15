import tensorflow as tf
from keras import layers, models

data_augmentation = models.Sequential([
    layers.RandomFlip('historizontal'),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1)
])

def build_model():
    model = models.Sequential([
        data_augmentation,
        
        layers.Conv2D(32,(3,3),padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(),
        
        layers.Conv2D(64,(3,3),padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(),
        
        layers.Conv2D(128,(3,3),padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        
        layers.Flatten(),
        layers.Dense(256,activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(10,activation='softmax')
    ])
    return model
    