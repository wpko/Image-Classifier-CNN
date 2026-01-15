import tensorflow as tf
import numpy as np
from sklearn.metrics import classification_report
import keras

model = keras.models.load_model("cnn_image_classifier.h5")
(_, _),(x_test,y_test) = tf.keras.datasets.cifar10.load_data()
x_test = x_test/255.0

prediction = model.predict(x_test)
y_pred = np.argmax(prediction,axis=1)

print(classification_report(y_test,y_pred))