import os
import numpy as np
import cv2
from keras.utils import to_categorical
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from keras.optimizers import Adam
from sklearn.model_selection import train_test_split
try:
    from keras.preprocessing.image import ImageDataGenerator
except ImportError:
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Gesture classes and data directory
gesture_classes = ['fist', 'five', 'none', 'okay', 'peace', 'rad', 'straight', 'thumbs']
data_dir = os.path.join('data', 'train')
img_size = 256
num_classes = len(gesture_classes)

# Load images and labels
def load_data():
    X, y = [], []
    gesture_idx_map = {}
    current_idx = 0
    
    for gesture in gesture_classes:
        gesture_path = os.path.join(data_dir, gesture)
        if not os.path.exists(gesture_path):
            print(f'Skipping {gesture}: directory does not exist')
            continue
        
        # Count images in this folder
        images = [f for f in os.listdir(gesture_path) if f.endswith('.png')]
        if len(images) == 0:
            print(f'Skipping {gesture}: no images found')
            continue
        
        gesture_idx_map[gesture] = current_idx
        current_idx += 1
        
        print(f'Loading {len(images)} images for {gesture}...')
        loaded_count = 0
        for img_name in images:
            img_path = os.path.join(gesture_path, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                print(f'  Warning: Could not read {img_path}')
                continue
            img = cv2.resize(img, (img_size, img_size))
            X.append(img)
            y.append(gesture_idx_map[gesture])
            loaded_count += 1
        print(f'  Successfully loaded {loaded_count} images')
    
    if len(X) == 0:
        print('\nERROR: No images were loaded!')
        print(f'Checked directory: {os.path.abspath(data_dir)}')
        exit(1)
    
    X = np.array(X, dtype='float32') / 255.0
    X = X[..., np.newaxis]
    num_classes_loaded = len(gesture_idx_map)
    y = np.array(y)
    
    if len(y) == 0:
        print('\nERROR: No labels were created!')
        exit(1)
    
    print(f'Converting labels: {len(y)} labels for {num_classes_loaded} classes')
    y = to_categorical(y, num_classes_loaded)
    print(f'\nLoaded {len(X)} images from {num_classes_loaded} gesture classes')
    return X, y, num_classes_loaded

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
    X, y, num_classes_loaded = load_data()
    print(f'Total samples: {len(X)}')
    
    # Check if we have enough data
    if len(X) < 10:
        print('ERROR: Not enough images to train. Need at least 10 images total.')
        print(f'Current: {len(X)} images')
        exit(1)
    
    # Adjust test size based on dataset size
    test_size = 0.2 if len(X) >= 50 else 0.1
    
    # Try stratified split, fall back to regular split if it fails
    try:
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)
    except ValueError:
        print('Warning: Cannot use stratified split with current data distribution. Using random split.')
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=test_size, random_state=42)
    
    print(f'Training samples: {len(X_train)}, Validation samples: {len(X_val)}')
    print('Building model...')
    model = create_model(num_classes_loaded)
    
    # Data augmentation for small datasets
    datagen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=False
    )
    
    print('Training model...')
    model.fit(
        datagen.flow(X_train, y_train, batch_size=8),
        epochs=30,
        validation_data=(X_val, y_val),
        steps_per_epoch=len(X_train) // 8 + 1
    )
    
    print('Saving weights...')
    model.save_weights('my_model_weights.weights.h5')
    print('Training complete! Weights saved as my_model_weights.weights.h5')
