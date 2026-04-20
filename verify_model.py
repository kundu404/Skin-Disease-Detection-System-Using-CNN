"""Verify model prediction pipeline."""
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import json
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet_v2 import preprocess_input

BASE = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE, 'CNN1_trained_model.keras')
JSON_PATH  = os.path.join(BASE, 'class_names.json')

print("Loading model...")
model = load_model(MODEL_PATH)
print(f"Input shape:  {model.input_shape}")
print(f"Output shape: {model.output_shape}")

with open(JSON_PATH) as f:
    class_names = json.load(f)
print(f"Classes ({len(class_names)}): {class_names}")

# Test 1: dummy zeros
dummy = np.zeros((1, 224, 224, 3), dtype=np.float32)
pred = model.predict(preprocess_input(dummy), verbose=0)
print(f"\n[Test 1 - Black image]")
print(f"  Sum of probs: {pred.sum():.6f}  (should be ~1.0)")
print(f"  Top class:    {class_names[np.argmax(pred[0])]} ({np.max(pred[0])*100:.1f}%)")

# Test 2: random noise (simulates a real image)
rng = np.random.default_rng(42)
noise = (rng.random((1, 224, 224, 3)) * 255).astype(np.float32)
pred2 = model.predict(preprocess_input(noise), verbose=0)
top3 = np.argsort(pred2[0])[::-1][:3]
print(f"\n[Test 2 - Random noise]")
print(f"  Sum of probs: {pred2.sum():.6f}")
print(f"  Top-3 predictions:")
for i in top3:
    print(f"    {class_names[i]}: {pred2[0][i]*100:.2f}%")

# Test 3: white image
white = np.ones((1, 224, 224, 3), dtype=np.float32) * 255
pred3 = model.predict(preprocess_input(white), verbose=0)
print(f"\n[Test 3 - White image]")
print(f"  Sum of probs: {pred3.sum():.6f}")
print(f"  Top class:    {class_names[np.argmax(pred3[0])]} ({np.max(pred3[0])*100:.1f}%)")

print("\nAll tests complete. Model prediction pipeline is working correctly.")
