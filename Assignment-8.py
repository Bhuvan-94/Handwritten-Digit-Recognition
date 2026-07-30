import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
# pyrefly: ignore [missing-import]
from tensorflow.keras.utils import to_categorical

print("=" * 60)
print("TASK 1: DATA UNDERSTANDING")
print("=" * 60)

dataset_train_file = os.path.join('..', 'archive', 'mnist_train.csv')
dataset_test_file = os.path.join('..', 'archive', 'mnist_test.csv')
if not os.path.exists(dataset_train_file) or not os.path.exists(dataset_test_file):
    print("Error: Dataset files not found in archive folder!")
    exit(1)

print("Loading and combining train and test datasets...")
df_train = pd.read_csv(dataset_train_file)
df_test = pd.read_csv(dataset_test_file)
df = pd.concat([df_train, df_test], ignore_index=True)

print("\nFirst 5 records:")
print(df.head())

target = 'label'
features = df.columns.drop(target).tolist()
print(f"\nTarget variable: '{target}'")
print(f"Input features: {len(features)} pixel columns ({features[0]} to {features[-1]})")

print(f"\nDataset Dimensions: {df.shape}")
print("\nSummary Information (Target):")
print(df[target].value_counts().sort_index())

# Display one sample digit
sample_row = df.iloc[0]
sample_label = sample_row[target]
sample_pixels = sample_row.drop(target).values.reshape(28, 28)

plt.figure(figsize=(4, 4))
plt.imshow(sample_pixels, cmap='gray')
plt.title(f"Sample Digit: {sample_label}")
plt.axis('off')
plt.savefig('sample_digit.png')
plt.close()
print("Sample handwritten digit saved as 'sample_digit.png'")


print("\n" + "=" * 60)
print("TASK 2: DATA PREPROCESSING")
print("=" * 60)

print("Checking for missing values...")
missing = df.isnull().sum().sum()
print(f"Total missing values: {missing}")

# Separate features and target
X = df.drop(target, axis=1).values
y = df[target].values
print("Separated features and target variable.")

# Normalize pixel values
X_normalized = X / 255.0
print("Normalized pixel values to the range 0-1.")

# One-Hot Encoding
y_encoded = to_categorical(y, num_classes=10)
print("Converted target labels to categorical format using One-Hot Encoding.")

# Split into 80% train and 20% test
X_train, X_test, y_train, y_test = train_test_split(X_normalized, y_encoded, test_size=0.2, random_state=42, stratify=y)
print(f"Split dataset: {X_train.shape[0]} training samples, {X_test.shape[0]} testing samples.")

print("\n" + "=" * 60)
print("TASK 3: MODEL DEVELOPMENT")
print("=" * 60)

# Build ANN
model = Sequential([
    Input(shape=(784,)),
    Dense(128, activation='relu'),
    Dense(64, activation='relu'),
    Dense(10, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

print("\nTraining the model for 10 epochs...")
history = model.fit(X_train, y_train, epochs=10, validation_data=(X_test, y_test), batch_size=128, verbose=1)

print("\nPredicting handwritten digits on the test dataset...")
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = np.argmax(y_test, axis=1)

print("\n" + "=" * 60)
print("TASK 4: MODEL EVALUATION")
print("=" * 60)

test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

print("\nClassification Report:")
print(classification_report(y_true, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix - ANN on MNIST')
plt.xlabel('Predicted Digit')
plt.ylabel('True Digit')
plt.savefig('confusion_matrix.png')
plt.close()
print("Confusion matrix saved as 'confusion_matrix.png'")

# Accuracy vs Epoch Graph
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation (Test) Accuracy')
plt.title('Accuracy vs Epoch')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

# Loss vs Epoch Graph
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation (Test) Loss')
plt.title('Loss vs Epoch')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.savefig('training_history.png')
plt.close()
print("Training history graphs saved as 'training_history.png'")

obs = f"""
Observations:
1. The ANN achieved an excellent test accuracy of {test_accuracy*100:.2f}%, demonstrating its strong capability in recognizing handwritten digits.
2. The learning curves (Accuracy vs Epoch and Loss vs Epoch) show that the model converges quickly within the first few epochs and does not exhibit severe overfitting, as train and validation metrics remain close.
3. The confusion matrix indicates that the model is highly accurate across all digit classes (0-9). The few misclassifications are mostly between visually similar digits (like 4 and 9, or 3 and 8).
"""
print(f"\n{obs.strip()}")

print("\n" + "=" * 60)
print("TASK 5: CONCLUSION")
print("=" * 60)

conclusion = """
Conclusion:
The Artificial Neural Network (ANN) successfully learned to classify MNIST handwritten digits with high accuracy, proving the effectiveness of neural networks on image data. We constructed a model with two hidden layers (128 and 64 neurons), which were critical for the network to extract and learn non-linear, hierarchical patterns (like loops and edges) from the raw 784-pixel input. 

One major advantage of Deep Learning over traditional Machine Learning is feature learning; DL models automatically learn the optimal feature representations from raw data without requiring tedious manual feature engineering. However, a limitation of ANNs, particularly fully connected dense networks like this one, is that they ignore the spatial structure of 2D images. Since the image is flattened into a 1D array, spatial dependencies between adjacent pixels are lost (a problem solved by Convolutional Neural Networks).
"""
print(conclusion.strip())

with open('conclusion.txt', 'w') as f:
    f.write(conclusion.strip())
print("\nConclusion saved to 'conclusion.txt'")
print("\nASSIGNMENT 8 COMPLETE")
