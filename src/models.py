import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2, EfficientNetB0
import tensorflow_hub as hub

def get_custom_cnn(input_shape=(224, 224, 3), num_classes=2):
    """
    A Custom Lightweight CNN tailored for edge devices.
    """
    model = models.Sequential([
        layers.InputLayer(input_shape=input_shape),
        
        # Conv Block 1
        layers.Conv2D(16, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.BatchNormalization(),
        
        # Conv Block 2
        layers.Conv2D(32, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.BatchNormalization(),
        
        # Conv Block 3
        layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.BatchNormalization(),
        
        # Flatten and Dense
        layers.GlobalAveragePooling2D(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5), # Regularization
        
        # Output Layer
        layers.Dense(num_classes, activation='softmax' if num_classes > 2 else 'sigmoid')
    ])
    return model

def get_mobilenetv2_tlearning(input_shape=(224, 224, 3), num_classes=2, freeze_base=True):
    """
    MobileNetV2 pretrained model adapted for the current task using transfer learning.
    """
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=input_shape)
    
    if freeze_base:
        base_model.trainable = False
        
    x = base_model.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    
    predictions = layers.Dense(num_classes, activation='softmax' if num_classes > 2 else 'sigmoid')(x)
    
    model = models.Model(inputs=base_model.input, outputs=predictions)
    return model

def get_efficientnet_tlearning(input_shape=(224, 224, 3), num_classes=2, freeze_base=True):
    """
    EfficientNetB0 (Lightweight variant) pretrained model.
    """
    base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=input_shape)
    
    if freeze_base:
        base_model.trainable = False
        
    x = base_model.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    
    predictions = layers.Dense(num_classes, activation='softmax' if num_classes > 2 else 'sigmoid')(x)
    
    model = models.Model(inputs=base_model.input, outputs=predictions)
    return model

def get_efficientnet_lite_tlearning(input_shape=(224, 224, 3), num_classes=2, freeze_base=True):
    """
    EfficientNet-Lite0 pretrained model from TensorFlow Hub.
    """
    # EfficientNet-Lite0 feature vector URL
    model_url = "https://tfhub.dev/tensorflow/efficientnet/lite0/feature-vector/2"
    
    hub_layer = hub.KerasLayer(model_url, trainable=not freeze_base, input_shape=input_shape)
    
    model = models.Sequential([
        hub_layer,
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax' if num_classes > 2 else 'sigmoid')
    ])
    
    return model

def get_hybrid_mobilenet_efficientnet(input_shape=(224, 224, 3), num_classes=2, freeze_base=True):
    """
    Hybrid model combining features from pretrained MobileNetV2 and EfficientNetB0.
    """
    # 1. Inputs
    inputs = layers.Input(shape=input_shape)

    # 2. Base Models
    mobilenet_base = MobileNetV2(weights='imagenet', include_top=False, input_tensor=inputs)
    efficientnet_base = EfficientNetB0(weights='imagenet', include_top=False, input_tensor=inputs)
    
    if freeze_base:
        for layer in mobilenet_base.layers:
            layer.trainable = False
        for layer in efficientnet_base.layers:
            layer.trainable = False

    # 3. Extract Features
    # Naming the layers to avoid conflicts, though they are inherently scoped.
    # Note: Keras applications apply global names, so we just use the output tensors.
    mn_out = mobilenet_base.output
    en_out = efficientnet_base.output

    mn_features = layers.GlobalAveragePooling2D()(mn_out)
    en_features = layers.GlobalAveragePooling2D()(en_out)

    # 4. Concatenate Features
    merged = layers.Concatenate()([mn_features, en_features])

    # 5. Diagnostic Head
    x = layers.Dense(256, activation='relu')(merged)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    
    predictions = layers.Dense(num_classes, activation='softmax' if num_classes > 2 else 'sigmoid')(x)
    
    model = models.Model(inputs=inputs, outputs=predictions)
    return model

def compile_model(model, num_classes=2, learning_rate=1e-3):
    """
    Compiles the given model with Adam optimizer and appropriate loss/metrics.
    """
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    
    if num_classes > 2:
        loss = 'categorical_crossentropy'
    else:
        loss = 'binary_crossentropy'
        
    metrics = ['accuracy', 
               tf.keras.metrics.Precision(name='precision'), 
               tf.keras.metrics.Recall(name='recall'),
               tf.keras.metrics.AUC(name='auc')]
               
    model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
    return model

if __name__ == "__main__":
    print("Models module loaded.")
    # Example usage:
    # model = get_custom_cnn()
    # model = compile_model(model)
    # model.summary()
