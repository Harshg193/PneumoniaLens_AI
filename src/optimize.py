import os
os.environ['TF_USE_LEGACY_KERAS'] = '1'
import argparse
import tensorflow as tf
import tensorflow_hub as hub
import tensorflow_model_optimization as tfmot
import numpy as np
import time

def optimize_and_export(model_path, output_dir="models/optimized", rep_data_dir=None):
    os.makedirs(output_dir, exist_ok=True)
    model_name = os.path.basename(model_path).split('.')[0]
    
    print(f"Loading Base Model: {model_name}...")
    model = tf.keras.models.load_model(model_path, custom_objects={'KerasLayer': hub.KerasLayer})
    
    # 1. Pruning
    has_hub_layer = any(isinstance(layer, hub.KerasLayer) for layer in model.layers)
    if has_hub_layer:
        print("\\n--- Model contains TensorFlow Hub KerasLayer. Skipping Pruning ---")
        pruned_model = model
    else:
        print("\\n--- Applying Model Pruning ---")
        prune_low_magnitude = tfmot.sparsity.keras.prune_low_magnitude
        
        pruning_params = {
            'pruning_schedule': tfmot.sparsity.keras.PolynomialDecay(
                initial_sparsity=0.0, final_sparsity=0.50,
                begin_step=0, end_step=1000
            )
        }
        
        try:
            model_for_pruning = prune_low_magnitude(model, **pruning_params)
            model_for_pruning.compile(optimizer='adam',
                                      loss='categorical_crossentropy' if model.output_shape[-1] > 2 else 'binary_crossentropy',
                                      metrics=['accuracy'])
            pruned_model = tfmot.sparsity.keras.strip_pruning(model_for_pruning)
            pruned_model_path = os.path.join(output_dir, f"{model_name}_pruned.h5")
            tf.keras.models.save_model(pruned_model, pruned_model_path, include_optimizer=False)
            print(f"Saved pruned model to {pruned_model_path}")
        except Exception as e:
            print(f"Warning: Pruning failed ({e}). This model architecture might not support pruning easily. Skipping pruning and proceeding to quantization with the base model.")
            pruned_model = model

    # 2. Quantization (TFLite Export)
    print("\\n--- Applying Post-Training Quantization (TFLite) ---")
    converter = tf.lite.TFLiteConverter.from_keras_model(pruned_model)
    
    # Set the optimization flag
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    # If representative dataset is provided, do full integer quantization
    if rep_data_dir and os.path.exists(rep_data_dir):
        print("Using representative dataset for Full Integer Quantization...")
        from tensorflow.keras.preprocessing.image import ImageDataGenerator
        
        datagen = ImageDataGenerator(rescale=1./255)
        gen = datagen.flow_from_directory(rep_data_dir, target_size=(224, 224), batch_size=1, class_mode=None, shuffle=True)
        
        def representative_data_gen():
            for i in range(100): # use 100 samples
                img = next(gen)
                yield [img]
                
        converter.representative_dataset = representative_data_gen
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8

    tflite_quant_model = converter.convert()
    
    tflite_model_path = os.path.join(output_dir, f"{model_name}_quantized.tflite")
    with open(tflite_model_path, 'wb') as f:
        f.write(tflite_quant_model)
        
    print(f"Saved quantized TFLite model to {tflite_model_path}")
    
    # 3. Size Comparison
    original_size = os.path.getsize(model_path) / (1024 * 1024)
    tflite_size = os.path.getsize(tflite_model_path) / (1024 * 1024)
    
    print("\\n--- Size Comparison ---")
    print(f"Original Model Size: {original_size:.2f} MB")
    print(f"Quantized TFLite Model Size: {tflite_size:.2f} MB")
    print(f"Size Reduction: {(1 - tflite_size/original_size)*100:.2f}%")
    
    # 4. Latency Benchmark
    benchmark_tflite(tflite_model_path)

def benchmark_tflite(tflite_model_path, num_runs=50):
    print("\\n--- Benchmarking CPU Latency ---")
    interpreter = tf.lite.Interpreter(model_path=tflite_model_path)
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    input_shape = input_details[0]['shape']
    
    # Create dummy input data matching model requirements
    if input_details[0]['dtype'] == np.float32:
        input_data = np.random.rand(*input_shape).astype(np.float32)
    else:
        input_data = np.random.randint(-128, 127, size=input_shape, dtype=np.int8)

    # Warm-up runs
    for _ in range(10):
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        
    start_time = time.time()
    for _ in range(num_runs):
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        _ = interpreter.get_tensor(output_details[0]['index'])
    end_time = time.time()

    avg_latency = (end_time - start_time) / num_runs * 1000 # ms
    print(f"Average Inference Latency over {num_runs} runs: {avg_latency:.2f} ms")
    if avg_latency < 1000:
        print("Success: Inference time is < 1 second on CPU.")
    else:
        print("Warning: Inference time exceeded 1 second threshold.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Optimize and Export Keras Models to TFLite")
    parser.add_argument('--model_path', type=str, required=True, help="Path to saved model (.h5)")
    parser.add_argument('--rep_data', type=str, default=None, help="Path to representative dataset for INT8 quantization")
    
    args = parser.parse_args()
    optimize_and_export(args.model_path, rep_data_dir=args.rep_data)
