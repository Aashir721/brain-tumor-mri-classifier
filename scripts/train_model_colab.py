# ============================================================
# 🧠 BRAIN TUMOR CLASSIFICATION WITH EXPLAINABLE AI
# ============================================================
# Run this notebook in Google Colab with GPU runtime
# Runtime > Change runtime type > GPU
# ============================================================

# ============ CELL 1: Install Dependencies ============
# !pip install tensorflow keras opencv-python matplotlib seaborn scikit-learn tf-keras-vis grad-cam

# ============ CELL 2: Mount Google Drive & Import Libraries ============
from google.colab import drive
drive.mount('/content/drive')

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0, ResNet50V2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

print(f"TensorFlow Version: {tf.__version__}")
print(f"GPU Available: {tf.config.list_physical_devices('GPU')}")

# ============ CELL 3: Set Paths ============
# Upload your dataset to Google Drive or use Kaggle API
# Dataset structure:
# /content/drive/MyDrive/BrainTumor/
#     Training/
#         glioma/
#         meningioma/
#         pituitary/
#         notumor/
#     Testing/
#         glioma/
#         meningioma/
#         pituitary/
#         notumor/

BASE_PATH = '/content/drive/MyDrive/BrainTumor'  # Update this path
TRAIN_PATH = os.path.join(BASE_PATH, 'Training')
TEST_PATH = os.path.join(BASE_PATH, 'Testing')

# Hyperparameters
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 30
NUM_CLASSES = 4
CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']

# ============ CELL 4: Data Exploration ============
def explore_dataset():
    print("=" * 50)
    print("📊 DATASET EXPLORATION")
    print("=" * 50)
    
    for split, path in [("Training", TRAIN_PATH), ("Testing", TEST_PATH)]:
        print(f"\n{split} Set:")
        total = 0
        for class_name in os.listdir(path):
            class_path = os.path.join(path, class_name)
            if os.path.isdir(class_path):
                count = len(os.listdir(class_path))
                print(f"  {class_name}: {count} images")
                total += count
        print(f"  Total: {total} images")

explore_dataset()

# ============ CELL 5: Visualize Sample Images ============
def visualize_samples():
    fig, axes = plt.subplots(4, 5, figsize=(15, 12))
    fig.suptitle('Sample MRI Images from Each Class', fontsize=16)
    
    for i, class_name in enumerate(CLASS_NAMES):
        class_path = os.path.join(TRAIN_PATH, class_name)
        images = os.listdir(class_path)[:5]
        
        for j, img_name in enumerate(images):
            img_path = os.path.join(class_path, img_name)
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            axes[i, j].imshow(img)
            axes[i, j].axis('off')
            if j == 0:
                axes[i, j].set_title(class_name.upper(), fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('/content/sample_images.png', dpi=150)
    plt.show()

visualize_samples()

# ============ CELL 6: Data Preprocessing & Augmentation ============
def create_data_generators():
    # Training data augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.15
    )
    
    # Test data - only rescaling
    test_datagen = ImageDataGenerator(rescale=1./255)
    
    # Create generators
    train_generator = train_datagen.flow_from_directory(
        TRAIN_PATH,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        shuffle=True
    )
    
    val_generator = train_datagen.flow_from_directory(
        TRAIN_PATH,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        shuffle=False
    )
    
    test_generator = test_datagen.flow_from_directory(
        TEST_PATH,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )
    
    return train_generator, val_generator, test_generator

train_gen, val_gen, test_gen = create_data_generators()
print(f"\nClass Indices: {train_gen.class_indices}")

# ============ CELL 7: Build Model with Transfer Learning ============
def build_model(model_name='efficientnet'):
    """Build model using transfer learning"""
    
    if model_name == 'efficientnet':
        base_model = EfficientNetB0(
            weights='imagenet',
            include_top=False,
            input_shape=(IMG_SIZE, IMG_SIZE, 3)
        )
    else:
        base_model = ResNet50V2(
            weights='imagenet',
            include_top=False,
            input_shape=(IMG_SIZE, IMG_SIZE, 3)
        )
    
    # Freeze base model layers
    base_model.trainable = False
    
    # Build model
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(NUM_CLASSES, activation='softmax')
    ])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model, base_model

model, base_model = build_model('efficientnet')
model.summary()

# ============ CELL 8: Define Callbacks ============
callbacks = [
    EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.2,
        patience=3,
        min_lr=1e-7,
        verbose=1
    ),
    ModelCheckpoint(
        '/content/drive/MyDrive/brain_tumor_model_best.h5',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
]

# ============ CELL 9: Train Model (Phase 1 - Feature Extraction) ============
print("=" * 50)
print("🚀 PHASE 1: FEATURE EXTRACTION TRAINING")
print("=" * 50)

history1 = model.fit(
    train_gen,
    epochs=10,
    validation_data=val_gen,
    callbacks=callbacks,
    verbose=1
)

# ============ CELL 10: Fine-Tuning ============
print("\n" + "=" * 50)
print("🔧 PHASE 2: FINE-TUNING")
print("=" * 50)

# Unfreeze last 20 layers
base_model.trainable = True
for layer in base_model.layers[:-20]:
    layer.trainable = False

# Recompile with lower learning rate
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history2 = model.fit(
    train_gen,
    epochs=EPOCHS,
    initial_epoch=10,
    validation_data=val_gen,
    callbacks=callbacks,
    verbose=1
)

# ============ CELL 11: Plot Training History ============
def plot_training_history(history1, history2):
    # Combine histories
    acc = history1.history['accuracy'] + history2.history['accuracy']
    val_acc = history1.history['val_accuracy'] + history2.history['val_accuracy']
    loss = history1.history['loss'] + history2.history['loss']
    val_loss = history1.history['val_loss'] + history2.history['val_loss']
    
    epochs_range = range(1, len(acc) + 1)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy
    axes[0].plot(epochs_range, acc, 'b-', label='Training Accuracy')
    axes[0].plot(epochs_range, val_acc, 'r-', label='Validation Accuracy')
    axes[0].axvline(x=10, color='gray', linestyle='--', label='Fine-tuning Start')
    axes[0].set_title('Training & Validation Accuracy', fontsize=14)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)
    
    # Loss
    axes[1].plot(epochs_range, loss, 'b-', label='Training Loss')
    axes[1].plot(epochs_range, val_loss, 'r-', label='Validation Loss')
    axes[1].axvline(x=10, color='gray', linestyle='--', label='Fine-tuning Start')
    axes[1].set_title('Training & Validation Loss', fontsize=14)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig('/content/drive/MyDrive/training_history.png', dpi=150)
    plt.show()

plot_training_history(history1, history2)

# ============ CELL 12: Evaluate Model ============
print("\n" + "=" * 50)
print("📈 MODEL EVALUATION")
print("=" * 50)

# Load best model
model = keras.models.load_model('/content/drive/MyDrive/brain_tumor_model_best.h5')

# Evaluate
test_loss, test_accuracy = model.evaluate(test_gen, verbose=1)
print(f"\n✅ Test Accuracy: {test_accuracy * 100:.2f}%")
print(f"📉 Test Loss: {test_loss:.4f}")

# ============ CELL 13: Classification Report & Confusion Matrix ============
# Get predictions
test_gen.reset()
predictions = model.predict(test_gen, verbose=1)
predicted_classes = np.argmax(predictions, axis=1)
true_classes = test_gen.classes

# Classification Report
print("\n📋 CLASSIFICATION REPORT:")
print("=" * 50)
print(classification_report(true_classes, predicted_classes, target_names=CLASS_NAMES))

# Confusion Matrix
def plot_confusion_matrix():
    cm = confusion_matrix(true_classes, predicted_classes)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES
    )
    plt.title('Confusion Matrix', fontsize=16)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.tight_layout()
    plt.savefig('/content/drive/MyDrive/confusion_matrix.png', dpi=150)
    plt.show()

plot_confusion_matrix()

# ============ CELL 14: Grad-CAM Explainability ============
def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    """Generate Grad-CAM heatmap"""
    
    # Create model that maps input to activations and predictions
    grad_model = keras.models.Model(
        model.inputs,
        [model.get_layer(last_conv_layer_name).output, model.output]
    )
    
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]
    
    # Gradient of the predicted class with respect to conv layer output
    grads = tape.gradient(class_channel, conv_outputs)
    
    # Mean intensity of gradient over feature map
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # Weight feature maps by gradient importance
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    
    # Normalize
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    
    return heatmap.numpy()

def apply_gradcam(image_path, model, last_conv_layer='top_conv'):
    """Apply Grad-CAM to an image"""
    
    # Load and preprocess image
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_array = np.expand_dims(img_resized / 255.0, axis=0)
    
    # Get prediction
    pred = model.predict(img_array, verbose=0)
    predicted_class = CLASS_NAMES[np.argmax(pred)]
    confidence = np.max(pred) * 100
    
    # Generate heatmap
    heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer)
    
    # Resize heatmap to match image
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    # Superimpose heatmap on image
    superimposed = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)
    
    return img, superimposed, predicted_class, confidence, pred[0]

def visualize_gradcam_samples():
    """Visualize Grad-CAM for sample images from each class"""
    
    fig, axes = plt.subplots(4, 3, figsize=(12, 16))
    fig.suptitle('Grad-CAM Explainability Analysis', fontsize=16, fontweight='bold')
    
    # Find last conv layer name
    last_conv_layer = None
    for layer in reversed(model.layers):
        if 'conv' in layer.name.lower():
            last_conv_layer = layer.name
            break
    
    print(f"Using layer: {last_conv_layer}")
    
    for i, class_name in enumerate(CLASS_NAMES):
        class_path = os.path.join(TEST_PATH, class_name)
        sample_img = os.listdir(class_path)[0]
        img_path = os.path.join(class_path, sample_img)
        
        original, gradcam, pred_class, conf, probs = apply_gradcam(
            img_path, model, last_conv_layer
        )
        
        # Original
        axes[i, 0].imshow(original)
        axes[i, 0].set_title(f'Original\n(True: {class_name})', fontsize=10)
        axes[i, 0].axis('off')
        
        # Grad-CAM
        axes[i, 1].imshow(gradcam)
        axes[i, 1].set_title(f'Grad-CAM\n(Pred: {pred_class}, {conf:.1f}%)', fontsize=10)
        axes[i, 1].axis('off')
        
        # Probability distribution
        colors = ['red' if c == pred_class else 'steelblue' for c in CLASS_NAMES]
        axes[i, 2].barh(CLASS_NAMES, probs * 100, color=colors)
        axes[i, 2].set_xlim(0, 100)
        axes[i, 2].set_title('Class Probabilities', fontsize=10)
        axes[i, 2].set_xlabel('Probability (%)')
    
    plt.tight_layout()
    plt.savefig('/content/drive/MyDrive/gradcam_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()

visualize_gradcam_samples()

# ============ CELL 15: Save Final Model ============
print("\n" + "=" * 50)
print("💾 SAVING MODEL")
print("=" * 50)

# Save in multiple formats
model.save('/content/drive/MyDrive/brain_tumor_model_final.h5')
model.save('/content/drive/MyDrive/brain_tumor_model_final.keras')

# Save as SavedModel format (for TensorFlow Serving)
model.save('/content/drive/MyDrive/brain_tumor_savedmodel')

print("✅ Model saved successfully!")
print("📁 Files saved to Google Drive:")
print("   - brain_tumor_model_final.h5")
print("   - brain_tumor_model_final.keras")
print("   - brain_tumor_savedmodel/")

# ============ CELL 16: Single Image Prediction Function ============
def predict_single_image(image_path, model):
    """Predict tumor type for a single image with Grad-CAM explanation"""
    
    # Load image
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_array = np.expand_dims(img_resized / 255.0, axis=0)
    
    # Predict
    predictions = model.predict(img_array, verbose=0)[0]
    predicted_class = CLASS_NAMES[np.argmax(predictions)]
    confidence = np.max(predictions) * 100
    
    # Get all class probabilities
    results = {
        'predicted_class': predicted_class,
        'confidence': confidence,
        'probabilities': {
            CLASS_NAMES[i]: float(predictions[i] * 100) 
            for i in range(len(CLASS_NAMES))
        }
    }
    
    print(f"\n🔍 Diagnosis Results:")
    print(f"   Predicted: {predicted_class.upper()}")
    print(f"   Confidence: {confidence:.2f}%")
    print(f"\n   All Probabilities:")
    for cls, prob in results['probabilities'].items():
        print(f"   - {cls}: {prob:.2f}%")
    
    return results

# Example usage:
# result = predict_single_image('/path/to/image.jpg', model)

# ============ CELL 17: Download Model to Local Machine ============
from google.colab import files

# Download the model file
# files.download('/content/drive/MyDrive/brain_tumor_model_final.h5')

print("\n" + "=" * 50)
print("🎉 TRAINING COMPLETE!")
print("=" * 50)
print("""
Next Steps:
1. Download the model file to your local machine
2. Use the Flask backend for local inference
3. Connect with the React frontend

Model Performance Summary:
- Test Accuracy: Check above results
- Classes: Glioma, Meningioma, Pituitary, No Tumor
- Explainability: Grad-CAM visualizations available
""")
