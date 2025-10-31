import os
import numpy as np
import cv2
from keras.utils import to_categorical
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from keras.optimizers import Adam
from sklearn.model_selection import train_test_split

# Gesture classes and data directory
gesture_classes = ['fist', 'five', 'none', 'okay', 'peace', 'rad', 'straight', 'thumbs']
data_dir = os.path.join('data', 'train')
img_size = 256
num_classes = len(gesture_classes)

# Load images and labels
def load_data():
    X, y = [], []
    for idx, gesture in enumerate(gesture_classes):
        gesture_path = os.path.join(data_dir, gesture)
        if not os.path.exists(gesture_path):
            continue
        for img_name in os.listdir(gesture_path):
            img_path = os.path.join(gesture_path, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, (img_size, img_size))
            X.append(img)
            y.append(idx)
    X = np.array(X, dtype='float32') / 255.0
    X = X[..., np.newaxis]
    y = to_categorical(y, num_classes)
    return X, y

# Model definition (same as in demo.py)
def create_model(outputSize):
    model = Sequential()
    model.add(Conv2D(32, (3,3), activation='relu', input_shape=(img_size, img_size, 1)))
    model.add(Conv2D(32, (3,3), activation='relu'))
    model.add(MaxPooling2D(2))
    model.add(Conv2D(64, (3,3), activation='relu'))
    model.add(Conv2D(64, (3,3), activation='relu'))
    model.add(MaxPooling2D(2))
    model.add(Conv2D(128, (3,3), activation='relu'))
    model.add(Conv2D(128, (3,3), activation='relu'))
    model.add(MaxPooling2D(2))
    model.add(Flatten())
    model.add(Dropout(0.5))
    model.add(Dense(512, activation='relu'))
    model.add(Dense(outputSize, activation='softmax'))
    model.compile(optimizer=Adam(learning_rate=1e-4), loss='categorical_crossentropy', metrics=['accuracy'])
    return model

if __name__ == '__main__':
    print('Loading data...')
    X, y = load_data()
    print(f'Total samples: {len(X)}')
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    print('Building model...')
    model = create_model(num_classes)
    print('Training model...')
    model.fit(X_train, y_train, epochs=20, batch_size=32, validation_data=(X_val, y_val))
    print('Saving weights...')
    model.save_weights('my_model_weights.weights.h5')
    print('Training complete! Weights saved as my_model_weights.weights.h5')
