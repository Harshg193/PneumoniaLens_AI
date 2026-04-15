import os
import argparse
import tensorflow as tf
import numpy as np
import time

def convert_to_tflite(model_path, output_dir="models/optimized"):
    os.makedirs(output_dir, exist_ok=True)
    model_name = os.path.basename(model_path).split('.')[0]
    
    print(f"Loading Model: {model_name}...")
    model = tf.keras.models.load_model(model_path)
    
    print("\\n--- Applying Post-Training Quantization (TFLite) ---")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    tflite_quant_model = converter.convert()
    
    tflite_model_path = os.path.join(output_dir, f"{model_name}_quantized.tflite")
    with open(tflite_model_path, 'wb') as f:
        f.write(tflite_quant_model)
        
    print(f"Saved quantized TFLite model to {tflite_model_path}")
    
    original_size = os.path.getsize(model_path) / (1024 * 1024)
    tflite_size = os.path.getsize(tflite_model_path) / (1024 * 1024)
    
    print("\\n--- Size Comparison ---")
    print(f"Original Model Size: {original_size:.2f} MB")
    print(f"Quantized TFLite Model Size: {tflite_size:.2f} MB")
    print(f"Size Reduction: {(1 - tflite_size/original_size)*100:.2f}%")
    
    benchmark_tflite(tflite_model_path)

def benchmark_tflite(tflite_model_path, num_runs=50):
    print("\\n--- Benchmarking CPU Latency ---")
    interpreter = tf.lite.Interpreter(model_path=tflite_model_path)
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    input_shape = input_details[0]['shape']
    
    if input_details[0]['dtype'] == np.float32:
        input_data = np.random.rand(*input_shape).astype(np.float32)
    else:
        input_data = np.random.randint(0, 255, size=input_shape, dtype=np.int8)

    # Warm-up
    for _ in range(5):
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        
    start_time = time.time()
    for _ in range(num_runs):
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
    end_time = time.time()

    avg_latency = (end_time - start_time) / num_runs * 1000 # ms
    print(f"Average Inference Latency over {num_runs} runs: {avg_latency:.2f} ms")
    if avg_latency < 1000:
        print("Success: Inference time is < 1 second on CPU.")
    else:
        print("Warning: Inference time exceeded 1 second threshold.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert Keras Models to TFLite")
    parser.add_argument('--model_path', type=str, required=True, help="Path to saved model (.h5)")
    args = parser.parse_args()
    convert_to_tflite(args.model_path)
