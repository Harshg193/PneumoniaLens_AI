import os
os.environ['TF_USE_LEGACY_KERAS'] = '1'
import argparse
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc

from data_processing import create_data_generators

def evaluate_model(model_path, test_dir):
    # Load Model
    print(f"Loading model from {model_path}...")
    model = tf.keras.models.load_model(model_path, custom_objects={'KerasLayer': hub.KerasLayer})
    
    # Load Test Data
    print("Initializing Test Data Generator...")
    # Using validation datagen logic for test dataset (only rescaling)
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    test_datagen = ImageDataGenerator(rescale=1./255)
    test_gen = test_datagen.flow_from_directory(
        test_dir,
        target_size=(224, 224),
        batch_size=32,
        class_mode='categorical',
        shuffle=False
    )
    
    # Evaluate
    print("Evaluating Model...")
    results = model.evaluate(test_gen, verbose=1)
    
    metrics = {name: val for name, val in zip(model.metrics_names, results)}
    print(f"\\nEvaluation Metrics:")
    for metric_name, value in metrics.items():
        print(f"{metric_name}: {value:.4f}")
    
    # Predict to get confusion matrix
    print("\\nGenerating Predictions...")
    predictions = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(predictions, axis=1)
    y_true = test_gen.classes
    
    class_labels = list(test_gen.class_indices.keys())
    
    # Classification Report
    print("\\nClassification Report:")
    report = classification_report(y_true, y_pred, target_names=class_labels)
    print(report)
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, class_labels, model_path)
    
    # ROC-AUC if Binary Classification
    if len(class_labels) == 2:
        plot_roc_curve(y_true, predictions[:, 1], model_path)
        
    print("Evaluation completed!")

def plot_confusion_matrix(cm, class_labels, model_path):
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_labels, yticklabels=class_labels)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    model_name = os.path.basename(model_path).split('.')[0]
    out_path = f"models/logs/{model_name}_confusion_matrix.png"
    plt.savefig(out_path)
    print(f"Saved confusion matrix to {out_path}")

def plot_roc_curve(y_true, y_pred_probs, model_path):
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_probs)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    
    model_name = os.path.basename(model_path).split('.')[0]
    out_path = f"models/logs/{model_name}_roc_curve.png"
    plt.savefig(out_path)
    print(f"Saved ROC curve to {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Medical Image Analysis Models")
    parser.add_argument('--model_path', type=str, required=True, help="Path to saved model (.h5)")
    parser.add_argument('--test_dir', type=str, required=True, help="Path to test data directory")
    
    args = parser.parse_args()
    evaluate_model(args.model_path, args.test_dir)
