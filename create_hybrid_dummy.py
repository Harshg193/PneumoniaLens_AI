import sys
sys.path.append('src')
from models import get_hybrid_mobilenet_efficientnet
import tensorflow as tf

print("Building hybrid model...")
model = get_hybrid_mobilenet_efficientnet(num_classes=2)

print("Exporting initial model to models/saved_models/best_hybrid.h5")
model.save("models/saved_models/best_hybrid.h5")
print("Done!")
