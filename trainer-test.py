import os
import numpy as np
import tensorflow as tf
from PIL import Image

# --- CONFIGURATION ---
MODEL_PATH = "models/leaky.keras"       # Update this to your actual filename
TEST_DATA_DIR = "cifar10-cnn-test"                      # Folder containing images to predict
IMG_SIZE = 128                                           # Must match the trainer's IMG_SIZE
# Replace with your actual class names in the EXACT same order as the trainer
CLASS_NAMES = ["butterfly", "cat", "chicken", "cow", "dog", "elephant", "horse", "sheep", "spider", "squirrel"] 

def crop_and_resize(img, target_size):
    width, height = img.size
    short_side = min(width, height)
    
    # Calculate crop coordinates (centered)
    left = (width - short_side) // 2
    top = (height - short_side) // 2
    right = left + short_side
    bottom = top + short_side
    
    img = img.crop((left, top, right, bottom))
    img = img.resize(target_size, Image.LANCZOS)
    return img

def letterbox_resize(img, target_size):
    img.thumbnail(target_size, Image.LANCZOS)  # resize preserving aspect ratio
    result = Image.new("RGB", target_size, (0, 0, 0))  # black canvas
    offset = ((target_size[0] - img.width) // 2, 
              (target_size[1] - img.height) // 2)
    result.paste(img, offset)
    return result

def preprocess_image(img_path):
    try:
        with Image.open(img_path) as img:
            img = img.convert("RGB")
            img = crop_and_resize(img, (IMG_SIZE, IMG_SIZE))
            #img = letterbox_resize(img, (IMG_SIZE, IMG_SIZE))
            img_array = np.array(img, dtype=np.float32) / 255.0
            img_array = img_array[np.newaxis, ...]
            return img_array
    except Exception as e:
        print(f"Error processing {img_path}: {e}")
        return None


def run_inference():
    # Load the trained model
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file '{MODEL_PATH}' not found.")
        return
    
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"Model loaded successfully: {MODEL_PATH}")

    # Check if test directory exists
    if not os.path.exists(TEST_DATA_DIR):
        print(f"Error: Folder '{TEST_DATA_DIR}' not found.")
        return

    # Iterate through images in the folder
    files = [f for f in os.listdir(TEST_DATA_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
    
    if not files:
        print("No valid images found in the test directory.")
        return

    print(f"\n{'Filename':<30} | {'Prediction':<15} | {'Confidence'}")
    print("-" * 60)

    for filename in files:
        img_path = os.path.join(TEST_DATA_DIR, filename)
        processed_img = preprocess_image(img_path)

        if processed_img is not None:
            predictions = model.predict(processed_img, verbose=0)
            score = tf.nn.softmax(predictions[0]) # Use if model didn't have softmax, but your trainer does
            
            # Since your trainer already has a Softmax layer:
            predicted_class_idx = np.argmax(predictions[0])
            confidence = np.max(predictions[0]) * 100
            
            label = CLASS_NAMES[predicted_class_idx]
            print(f"{filename:<30} | {label:<15} | {confidence:>8.2f}%")

if __name__ == "__main__":
    run_inference()