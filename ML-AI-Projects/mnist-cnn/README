# MNIST Handwritten Digit Classification Using CNN

## Project Overview

This project implements a Convolutional Neural Network (CNN) using **PyTorch** to classify handwritten digits from the MNIST dataset.

The model is trained to recognize digits from 0 to 9 using grayscale images of handwritten numbers. It uses two convolutional blocks followed by a fully connected classification layer.

## Project Objectives

- Load and preprocess the MNIST dataset using Torchvision.
- Build a CNN architecture using PyTorch.
- Train the model to recognize handwritten digits.
- Evaluate model performance using training and testing data.
- Understand how convolutional layers extract features from images.

## Dataset

The project uses the **MNIST Handwritten Digit Dataset**, which contains 70,000 grayscale images of handwritten digits.

| Dataset | Number of Images |
|---|---:|
| Training set | 60,000 |
| Testing set | 10,000 |
| Total | 70,000 |

**Dataset characteristics:**
- Image dimensions: 28 × 28 pixels
- Image type: Grayscale
- Number of classes: 10
- Classes: Digits 0–9
- Batch size: 64

The dataset is downloaded automatically using `torchvision.datasets.MNIST`.

## Technologies and Libraries

- **Python** – Programming language.
- **PyTorch** – Deep learning framework.
- **Torchvision** – Dataset loading and image transformations.
- **Scikit-learn** – Accuracy calculation.
- **Matplotlib** – Data visualization.

## Model Architecture

The CNN consists of two convolutional blocks and a fully connected classifier.

### Architecture Details

| Layer | Configuration | Output Shape |
|---|---|---|
| Input | Grayscale image | 1 × 28 × 28 |
| Block 1 | Conv2D (1 → 10), ReLU, MaxPool2D | 10 × 14 × 14 |
| Block 2 | Conv2D (10 → 10), ReLU, MaxPool2D | 10 × 7 × 7 |
| Flatten | Converts feature maps into a vector | 490 |
| Output layer | Linear (490 → 10) | 10 classes |

### Architecture Flow

```text
Input Image (1 × 28 × 28)
          |
          v
    Convolutional Block 1
    - Conv2D (1 → 10)
    - ReLU
    - MaxPool2D
          |
          v
    Convolutional Block 2
    - Conv2D (10 → 10)
    - ReLU
    - MaxPool2D
          |
          v
       Flatten
       (490 features)
          |
          v
    Fully Connected Layer
       (490 → 10)
          |
          v
    Digit Classification
       (0–9)
```

## Model Training

The model is trained using the following configuration:

| Parameter | Value |
|---|---|
| Optimizer | Stochastic Gradient Descent (SGD) |
| Learning rate | 0.1 |
| Loss function | CrossEntropyLoss |
| Batch size | 64 |
| Number of epochs | 10 |
| Hidden channels | 10 |
| Input channels | 1 |
| Output classes | 10 |

The training process includes:
1. Forward propagation through the CNN.
2. Calculation of prediction loss using CrossEntropyLoss.
3. Backpropagation to calculate gradients.
4. Parameter updates using the SGD optimizer.
5. Evaluation on the test dataset.

## Model Evaluation

The model is evaluated using the 10,000 images in the MNIST test dataset.

The evaluation process uses:
- Test loss
- Test accuracy

**Final test results:**

| Metric | Result |
|---|---|
| Test Loss | To be added |
| Test Accuracy | To be added |

*The final evaluation values will be added after running the complete training and testing process.*

## Installation and Usage

### 1. Clone the Repository

```bash
git clone <your-repository-url>
```

### 2. Navigate to the Project Directory

```bash
cd <repository-folder>
```

### 3. Install Dependencies

```bash
pip install torch torchvision matplotlib scikit-learn
```

### 4. Run the Notebook

Open the Jupyter Notebook:

```bash
jupyter notebook
```

Run the notebook cells to download the dataset, initialize the CNN, train the model, and evaluate its performance.

## Project Structure

```text
MNIST-CNN/
│
├── data/
│   └── MNIST/
│
├── MNIST_CNN.ipynb
│
└── README.md
```

The MNIST dataset is downloaded into the `data/` directory when the notebook is executed.

## Future Improvements

- Implement a confusion matrix to examine classification performance across all ten digit classes.
- Visualize training and testing loss and accuracy.
- Experiment with different CNN architectures.
- Compare optimizers and learning rates.
- Save trained model weights for later use.
- Develop a web-based interface for handwritten digit prediction.

## Conclusion

This project demonstrates the implementation of a CNN for handwritten digit classification using PyTorch. It covers dataset preparation, convolutional neural network design, model training, and evaluation.

The project provides practical experience with fundamental deep learning concepts and image classification.

## Author

**Joshua Aforue**

Computer Science Graduate | Machine Learning & Deep Learning Enthusiast

GitHub: `<your-github-profile-url>`
