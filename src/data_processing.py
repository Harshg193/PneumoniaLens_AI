import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.data import Dataset

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

def create_data_generators(train_dir, val_dir, test_dir=None):
    """
    Creates ImageDataGenerators for training, validation, and testing.
    Includes data augmentation for training to handle dataset variability.
    """
    # Data Augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1./255,           # Normalization
        rotation_range=20,        # Rotate by up to 20 degrees
        width_shift_range=0.1,    # Horizontal shift
        height_shift_range=0.1,   # Vertical shift
        shear_range=0.1,          # Shearing
        zoom_range=0.1,           # Zooming
        horizontal_flip=True,     # Horizontal flip
        fill_mode='nearest'
    )

    # Only normalization for validation and testing
    val_test_datagen = ImageDataGenerator(rescale=1./255)

    print(f"Loading training data from {train_dir}...")
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical' # 'binary' if 2 classes, 'categorical' if >2
    )

    print(f"Loading validation data from {val_dir}...")
    val_generator = val_test_datagen.flow_from_directory(
        val_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )

    test_generator = None
    if test_dir and os.path.exists(test_dir):
        print(f"Loading testing data from {test_dir}...")
        test_generator = val_test_datagen.flow_from_directory(
            test_dir,
            target_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            class_mode='categorical',
            shuffle=False
        )
    
    return train_generator, val_generator, test_generator

def get_class_weights(train_generator):
    """
    Computes class weights to handle class imbalance.
    """
    from sklearn.utils.class_weight import compute_class_weight
    classes = train_generator.classes
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(classes),
        y=classes
    )
    # Convert to dict for Keras
    class_weight_dict = dict(enumerate(class_weights))
    print(f"Computed class weights: {class_weight_dict}")
    return class_weight_dict

if __name__ == "__main__":
    print("Data processing module loaded.")
    # Example usage:
    # train_gen, val_gen, test_gen = create_data_generators('data/train', 'data/val', 'data/test')
    # class_weights = get_class_weights(train_gen)
