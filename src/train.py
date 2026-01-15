import tensorflow as tf
import keras
from model import build_model

#load Data
(x_train,y_train),(x_test,y_test) = keras.datasets.cifar10.load_data()

#Normalize
x_train,x_test = x_train/255.0,x_test/255.0

#Build Model
model = build_model()

#Compiling
model.compile(
    optimizer = 'adam',
    loss = 'sparse_categorical_crossentropy',
    metrics=['accuracy']
)

#Train
history = model.fit(
    x_train,y_train,
    epochs = 40,
    validation_split = 0.2,
    batch_size = 64
)

#save model
model.save("cnn_image_classifier.h5")