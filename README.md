# Handwritten Digit Recognition using Artificial Neural Networks (ANN)

## Objective
Develop an Artificial Neural Network (ANN) to classify handwritten digits (0–9) using the MNIST dataset. This automates the recognition of handwritten digits for applications like postal code reading.

## Dataset Link
**MNIST Handwritten Digits Dataset**
Kaggle: [https://www.kaggle.com/datasets/oddrationale/mnist-in-csv](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv)

*(Note: The dataset is excluded from this repository to comply with licensing and file size best practices. The dataset can be downloaded from Kaggle.)*

## Libraries Used
- `pandas` - Data loading and manipulation
- `numpy` - Numerical computations
- `matplotlib` & `seaborn` - Visualization (sample digits, graphs, and confusion matrix)
- `scikit-learn` - Data splitting (`train_test_split`) and evaluation metrics
- `tensorflow` / `keras` - Building, compiling, and training the Artificial Neural Network

## Methodology
1. **Data Understanding**: Loaded the MNIST dataset (`mnist_train.csv` and `mnist_test.csv`) via Pandas. Identified 784 input features (representing 28x28 pixel values) and a single target variable (`label`). 
2. **Data Preprocessing**: 
   - Checked for missing values.
   - Separated the pixel features from the target variable.
   - Normalized pixel values by dividing by 255.0 to scale them down to the 0–1 range.
   - Split the combined dataset into 80% training and 20% testing sets.
   - Applied One-Hot Encoding (`to_categorical`) to the target labels.
3. **Model Development**: Constructed a Sequential ANN using TensorFlow/Keras with the following architecture:
   - **Input Layer**: 784 input neurons
   - **Hidden Layer 1**: 128 neurons, ReLU activation
   - **Hidden Layer 2**: 64 neurons, ReLU activation
   - **Output Layer**: 10 neurons (for digits 0-9), Softmax activation
   - Compiled with the `adam` optimizer and `categorical_crossentropy` loss.
   - Trained for 10 epochs using a batch size of 128.
4. **Model Evaluation**: 
   - Evaluated the test dataset to calculate final accuracy.
   - Generated a Classification Report and Confusion Matrix.
   - Plotted the Accuracy vs. Epoch and Loss vs. Epoch training history.

## Results
- **Test Accuracy**: 97.27%
- The learning curves demonstrate that the model converges quickly within the first few epochs and does not exhibit severe overfitting, as train and validation metrics remain close.
- The confusion matrix confirms high accuracy across all digit classes (0-9). The few misclassifications are mostly between visually similar digits (like 4 and 9, or 3 and 8).

## Conclusion
The Artificial Neural Network (ANN) successfully learned to classify MNIST handwritten digits with high accuracy, proving the effectiveness of neural networks on image data. We constructed a model with two hidden layers (128 and 64 neurons), which were critical for the network to extract and learn non-linear, hierarchical patterns (like loops and edges) from the raw 784-pixel input. 

One major advantage of Deep Learning over traditional Machine Learning is feature learning; DL models automatically learn the optimal feature representations from raw data without requiring tedious manual feature engineering. However, a limitation of ANNs, particularly fully connected dense networks like this one, is that they ignore the spatial structure of 2D images. Since the image is flattened into a 1D array, spatial dependencies between adjacent pixels are lost (a problem solved by Convolutional Neural Networks).
