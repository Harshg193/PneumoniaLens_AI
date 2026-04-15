import os
os.environ['TF_USE_LEGACY_KERAS'] = '1'
import argparse
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import matplotlib.pyplot as plt

# Import custom modules
from data_processing import create_data_generators, get_class_weights
from models import get_custom_cnn, get_mobilenetv2_tlearning, get_efficientnet_tlearning, get_efficientnet_lite_tlearning, get_hybrid_mobilenet_efficientnet
def train_model(model_name, train_dir, val_dir, epochs=20, batch_size=32, fine_tune=False):
    # Setup directories
    os.makedirs('models/saved_models', exist_ok=True)
    os.makedirs('models/logs', exist_ok=True)
    
    # 1. Load Data Generators
    print("Initializing Data Generators...")
    train_gen, val_gen, _ = create_data_generators(train_dir, val_dir)
    
    num_classes = train_gen.num_classes
    class_weights = get_class_weights(train_gen)
    
    # 2. Initialize Model based on selection
    print(f"Building Model: {model_name}")
    if fine_tune:
        model_path = f"models/saved_models/best_{model_name}.h5"
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Cannot fine-tune. Pretrained model not found at {model_path}.")
        print("Loading pre-trained model for fine-tuning...")
        model = tf.keras.models.load_model(model_path)
        
        # Unfreeze the top 30% of layers for fine-tuning
        total_layers = len(model.layers)
        unfreeze_start = int(total_layers * 0.7)
        for i, layer in enumerate(model.layers):
            layer.trainable = i >= unfreeze_start
            
        print(f"Fine-tuning applied: Top {total_layers - unfreeze_start} layers unfrozen.")
    else:
        if model_name == "custom_cnn":
            model = get_custom_cnn(num_classes=num_classes)
        elif model_name == "mobilenetv2":
            model = get_mobilenetv2_tlearning(num_classes=num_classes)
        elif model_name == "efficientnet":
            model = get_efficientnet_tlearning(num_classes=num_classes)
        elif model_name == "efficientnet_lite":
            model = get_efficientnet_lite_tlearning(num_classes=num_classes)
        elif model_name == "hybrid":
            model = get_hybrid_mobilenet_efficientnet(num_classes=num_classes)
        else:
            raise ValueError("Invalid model name.")
            
    # 3. Setup Optimizer and Compile
    lr = 1e-5 if fine_tune else 1e-3
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
    loss = 'categorical_crossentropy' if num_classes > 2 else 'binary_crossentropy'
    metrics = ['accuracy', 
               tf.keras.metrics.Precision(name='precision'), 
               tf.keras.metrics.Recall(name='recall'),
               tf.keras.metrics.AUC(name='auc')]
    
    model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
    model.summary()
    
    # 4. Callbacks
    # Early stopping to prevent overfitting
    early_stop = EarlyStopping(
        monitor='val_loss', 
        patience=5, 
        restore_best_weights=True,
        verbose=1
    )
    
    # ModelCheckpoint to save the best model
    checkpoint_path = f"models/saved_models/best_{model_name}.h5"
    checkpoint = ModelCheckpoint(
        checkpoint_path, 
        monitor='val_accuracy', 
        save_best_only=True,
        mode='max',
        verbose=1
    )
    
    # Reduce learning rate when validation loss plateaus
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss', 
        factor=0.2, 
        patience=3, 
        min_lr=1e-6,
        verbose=1
    )
    
    callbacks = [early_stop, checkpoint, reduce_lr]
    
    # 5. Training Loop
    print(f"Starting Training for {epochs} epochs...")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=callbacks
    )
    
    # 6. Save Training History
    save_history_plots(history, model_name)
    print(f"Training completed! Best model saved at {checkpoint_path}")
    return model, history

def save_history_plots(history, model_name):
    # Plot training & validation accuracy values
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title(f'{model_name} Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper left')
    
    # Plot training & validation loss values
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title(f'{model_name} Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper left')
    
    plt.tight_layout()
    plt_path = f"models/logs/{model_name}_training_history.png"
    plt.savefig(plt_path)
    print(f"Saved training history plots to {plt_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Medical Image Analysis Models")
    parser.add_argument('--model', type=str, required=True, choices=['custom_cnn', 'mobilenetv2', 'efficientnet', 'efficientnet_lite', 'hybrid'], help="Model architecture")
    parser.add_argument('--train_dir', type=str, required=True, help="Path to training data directory")
    parser.add_argument('--val_dir', type=str, required=True, help="Path to validation data directory")
    parser.add_argument('--epochs', type=int, default=20, help="Number of training epochs")
    parser.add_argument('--fine_tune', action='store_true', help="Use fine-tuning on an existing saved model")
    
    args = parser.parse_args()
    
    train_model(args.model, args.train_dir, args.val_dir, epochs=args.epochs, fine_tune=args.fine_tune)
