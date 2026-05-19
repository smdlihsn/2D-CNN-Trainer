import os
import datetime
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization, RandomFlip, RandomRotation, RandomZoom
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.utils.class_weight import compute_class_weight

#  GPU SETUP

gpus = tf.config.list_physical_devices("GPU")
if gpus:
    print(f"GOOD. GPU(s) found: {[g.name for g in gpus]}")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
else:
    print("WARNING. No GPU detected - training on CPU.")

# GLOBALS
DATA_DIR = "dataset128RGBfull_squarecropped"
MODEL_DIR = "models"
CLASS_NAMES = sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))])
NUM_CLASSES = len(CLASS_NAMES)
IMG_SIZE = 128
EPOCHS = 120
BATCH_SIZE = 32
    
class CombinedMetric(tf.keras.callbacks.Callback):  # val_loss and val_acc are not enough alone so we did this compromise
    def on_epoch_end(self, epoch, logs=None):
        val_acc = logs.get("val_accuracy")
        val_loss = logs.get("val_loss")
        combined = val_acc - (0.1 * val_loss)
        logs["val_combined"] = combined
        print(f" — val_combined: {combined:.4f}")

os.makedirs(MODEL_DIR, exist_ok=True)
print(f"Found {NUM_CLASSES} classes: {CLASS_NAMES}")

datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_generator = datagen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="rgb",
    batch_size=BATCH_SIZE,
    class_mode="sparse",
    subset="training",
    shuffle=True
)

val_generator = datagen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="rgb",
    batch_size=BATCH_SIZE,
    class_mode="sparse",
    subset="validation",
    shuffle=False
)

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_generator.classes),
    y=train_generator.classes
)
class_weight_dict = dict(enumerate(class_weights))
print("\nClass weights:")
for i, w in class_weight_dict.items():
    print(f"  {CLASS_NAMES[i]}: {w:.3f}")

model = Sequential([
    tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),

    RandomFlip("horizontal"),
    RandomRotation(0.1),
    RandomZoom(0.1),

    Conv2D(32, (3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling2D(2, 2),

    Conv2D(128, (3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling2D(2, 2),

    Conv2D(256, (3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling2D(2, 2),

    Flatten(),
    Dense(512, activation="relu"),
    Dropout(0.4),
    Dense(256, activation="relu"),
    Dropout(0.3),
    Dense(NUM_CLASSES, activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
model.summary()

timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
model_path = os.path.join(MODEL_DIR, f"model_{timestamp}.keras")

checkpoint = ModelCheckpoint(
    filepath=model_path,
    monitor="val_combined",
    save_best_only=True,
    mode="max",
    verbose=1
)

early_stop = EarlyStopping(
    monitor="val_combined",
    patience=15,
    mode="max",
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_combined",
    factor=0.80,
    patience=4,
    mode="max",
    min_lr=1e-7,
    verbose=1
)

combined_metric = CombinedMetric()

history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=val_generator,
    callbacks=[combined_metric, checkpoint, early_stop, reduce_lr],
    class_weight=class_weight_dict
)

print(f"Training complete. Model saved to: {model_path}")

model.load_weights(model_path)                                              # save model in ".h5" legacy filetype to avoid version conflicts
h5_path = os.path.join(MODEL_DIR, f"model_{timestamp}.h5")
model.save(h5_path)
weights_path = os.path.join(MODEL_DIR, f"model_{timestamp}.weights.h5")     # weights too, so we can reconstruct it if need be
model.save_weights(weights_path)

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Train Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plot_path = os.path.join(MODEL_DIR, f"training_plot_{timestamp}.png")
plt.savefig(plot_path)
plt.show()
print(f"Training diagnostics saved to: {plot_path}")