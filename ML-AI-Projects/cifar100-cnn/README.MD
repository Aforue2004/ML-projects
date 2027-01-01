# CIFAR-100 Image Classification Using Convolutional Neural Networks (CNN)

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![PyTorch](https://img.shields.io/badge/Framework-PyTorch-orange?logo=pytorch)
![Dataset](https://img.shields.io/badge/Dataset-CIFAR--100-green)
![Status](https://img.shields.io/badge/Project-Model%20Trained-success)
![Deployment](https://shields.io)

## 1. Project Overview

This project focuses on developing a Convolutional Neural Network (CNN) using PyTorch to perform image classification on the CIFAR-100 dataset.

The model is designed to recognize and classify images into 100 different object categories by learning visual features and patterns through multiple convolutional layers.

The implementation covers the complete deep learning workflow, including dataset preparation, image preprocessing, data augmentation, CNN architecture development, model training, performance evaluation, prediction visualization, and an interactive Streamlit web application (`predict.py`) for real-time image inference.

## 2. Project Objectives

The primary objectives of this project are to:

- Develop a custom Convolutional Neural Network for image classification.
- Implement image preprocessing and normalization.
- Apply data augmentation to improve model generalization.
- Train and evaluate the model using PyTorch.
- Monitor training and testing loss and accuracy.
- Analyze model performance through visualizations.
- Save the trained model weights for future inference.
- Build an interactive Streamlit application for image classification.

## 3. Dataset Description

The project uses the **CIFAR-100 dataset**, a benchmark dataset commonly used for evaluating image classification models.

The dataset contains 60,000 colour images divided into 100 different object classes.

### Dataset Distribution

| Dataset Information | Details |
|---|---|
| Total Images | 60,000 |
| Training Images | 50,000 |
| Testing Images | 10,000 |
| Number of Classes | 100 |
| Image Dimensions | 32 × 32 pixels |
| Image Channels | 3 (RGB) |
| Training Batch Size | 64 |
| Testing Batch Size | 64 |

The dataset is loaded using `torchvision.datasets.CIFAR100` and downloaded automatically when required.

### Sample Dataset Images

![CIFAR-100 Dataset Samples](Images/dataset_sample.png)

## 4. Technologies and Libraries

The following technologies and libraries are used in this project:

| Technology | Purpose |
|---|---|
| Python | Primary programming language |
| PyTorch | Deep learning model development and training |
| Torchvision | Dataset loading and image transformations |
| Pillow (PIL) | Image loading and RGB conversion for inference |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Pandas | Correlation analysis |
| Streamlit | Interactive web application for image classification |

## 5. Data Preprocessing and Augmentation

Before training, the images undergo preprocessing to ensure consistency and improve model performance.

### Training Data Transformations

The following transformations are applied to the training dataset:

- Random Cropping: Applies random cropping with padding of 4 pixels.
- Random Horizontal Flipping: Flips images horizontally with a probability of 0.5.
- Tensor Conversion: Converts images into PyTorch tensors.
- Normalization: Normalizes image channels using the CIFAR-100 dataset mean and standard deviation.

### Testing and Inference Data Transformations

The testing dataset and uploaded images in the Streamlit app undergo:

- Resizing to 32 × 32 pixels (for user-uploaded images).
- Tensor Conversion.
- Image Normalization.

Random augmentation is not applied during testing or inference to maintain consistent evaluation.

## 6. CNN Model Architecture

A custom CNN architecture named `CIFAR100_model` was developed using PyTorch.

The architecture consists of three convolutional blocks followed by a fully connected classification network.

### Convolutional Blocks

Each convolutional block contains:

- Two convolutional layers.
- Batch Normalization.
- ReLU activation functions.
- Max Pooling.

The model uses 128 hidden channels across its convolutional blocks.

### Classification Network

The classification component consists of:

1. Flatten layer.
2. Dropout layer (0.3).
3. Fully connected layer (128 neurons).
4. ReLU activation.
5. Fully connected layer (128 neurons).
6. ReLU activation.
7. Output layer (100 neurons).

### Architecture Summary

| Component | Configuration |
|---|---|
| Input Channels | 3 |
| Input Dimensions | 32 × 32 |
| Convolutional Blocks | 3 |
| Convolutional Layers | 6 |
| Hidden Channels | 128 |
| Kernel Size | 3 × 3 |
| Activation | ReLU |
| Normalization | Batch Normalization |
| Pooling | Max Pooling |
| Dropout | 0.3 |
| Output Classes | 100 |

## 7. Model Training Configuration

The model was trained using PyTorch with the following configurations:

| Hyperparameter | Value |
|---|---|
| Model Architecture | Custom CNN |
| Optimizer | AdamW |
| Learning Rate | 0.001 |
| Loss Function | CrossEntropyLoss |
| Batch Size | 64 |
| Training Epochs | 100 |
| Hidden Channels | 128 |
| Dropout | 0.3 |
| Random Seed | 42 |
| Hardware | CUDA if available, otherwise CPU |

The training process uses forward propagation, loss calculation, backpropagation, and optimizer updates.

After each epoch, the model is evaluated against the testing dataset. Training and testing metrics are recorded in a history dictionary for subsequent visualization and analysis.

## 8. Model Performance and Results

After 100 training epochs, the model achieved the following final evaluation results:

### Final Performance

| Evaluation Metric | Result |
|---|---:|
| Training Accuracy | 79.83% |
| Testing Accuracy | 62.60% |
| Training Loss | 0.639 |
| Testing Loss | 1.590 |
| Total Training Epochs | 100 |

### Best Testing Accuracy

The highest testing accuracy recorded during training was:

**64.09% at Epoch 90.**

### Accuracy Progression

| Epoch | Training Accuracy | Testing Accuracy |
|---:|---:|---:|
| 10 | 49.79% | 49.13% |
| 20 | 60.50% | 56.84% |
| 30 | 66.44% | 59.43% |
| 40 | 70.00% | 60.69% |
| 50 | 72.95% | 61.74% |
| 60 | 74.84% | 62.41% |
| 70 | 76.45% | 63.76% |
| 80 | 77.54% | 63.25% |
| 90 | 78.60% | 64.09% |
| 100 | 79.83% | 62.60% |

## 9. Training Performance Visualization

The training process was monitored using training loss, testing loss, training accuracy, and testing accuracy.

The graph below illustrates how the model's performance changed over 100 epochs.

![Training and Testing Loss and Accuracy](Images/training_performance.png)

### Training Performance Analysis

The training graph demonstrates the following observations:

- Training loss consistently decreased throughout the training process.
- Training accuracy improved progressively.
- Testing accuracy improved during the earlier epochs before showing fluctuations.
- Testing loss initially decreased but fluctuated during later epochs.
- The difference between training and testing performance suggests overfitting.

These observations indicate that although the model learned useful image features, further optimization could improve its generalization to unseen images.

## 10. Correlation Analysis

Correlation analysis is included to examine the relationships between the recorded training metrics.

A correlation heatmap can be generated using the training history containing:

- Training Loss.
- Testing Loss.
- Training Accuracy.
- Testing Accuracy.

![Correlation Heatmap](Images/correlation_heatmap.png)

The heatmap provides a numerical representation of the relationships between the recorded metrics across training epochs.

## 11. Model Evaluation and Predictions

After training, the model was evaluated using the complete CIFAR-100 testing dataset.

The evaluation process calculates:

- Average testing loss.
- Overall testing accuracy.
- Correctly classified images.
- Predicted image classes.

The project also includes a visualization comparing input images, their actual labels, and the model's predicted labels.

### Sample Predictions

![Model Prediction Results](Images/Sample_prediction.png)

This visualization provides a practical demonstration of how the trained CNN performs on previously unseen testing images.

## 12. Model Saving and Reusability

The trained model parameters are saved using PyTorch's `state_dict()` functionality.

The saved model weights are located at:

`data/Model/model_1_weights.pth`

These weights are loaded into `predict.py` with automatic CPU/CUDA device mapping (`map_location`) for portable inference across different hardware environments.

## 13. Interactive Application (Streamlit)

An interactive web application (`predict.py`) built with Streamlit allows users to upload custom images and receive real-time classification predictions from the trained CNN model.

### Application Features

- Image upload support (`JPG`, `JPEG`, `PNG`).
- Uploaded image preview.
- Cached model loading (`@st.cache_resource`) with automatic CPU/GPU detection.
- Automatic image resizing (`32 × 32`), RGB conversion, and CIFAR-100 normalization.
- Classification across all 100 CIFAR-100 categories.
- Top predicted class display alongside Top-5 confidence probabilities.

### Application Workflow

1. User launches the Streamlit web interface.
2. User uploads an image file.
3. The application converts the image to RGB, resizes it to `32 × 32`, and normalizes the tensor.
4. The trained `CIFAR100_model` runs forward inference in evaluation mode (`torch.no_grad()`).
5. The top predicted class and Top-5 probability scores are displayed on screen.

### Application Screenshot

![Streamlit Application Screenshot](Images/streamlit_app.png)

### Running the Application

Launch the Streamlit application from the project root directory using:

```bash
streamlit run predict.py
```

## 14. Author

**Joshua Aforue**

Computer Science Graduate | Machine Learning | Deep Learning | Data Science

*Developed with Python and PyTorch.*
