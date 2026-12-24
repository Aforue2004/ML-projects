# CIFAR-100 Image Classification Using Convolutional Neural Networks (CNN)

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![PyTorch](https://img.shields.io/badge/Framework-PyTorch-orange?logo=pytorch)
![Dataset](https://img.shields.io/badge/Dataset-CIFAR--100-green)
![Status](https://img.shields.io/badge/Project-Model%20Trained-success)
![Deployment](https://img.shields.io/badge/Deployment-Streamlit%20Planned-red)

## 1. Project Overview

This project focuses on developing a Convolutional Neural Network (CNN) using PyTorch to perform image classification on the CIFAR-100 dataset.

The model is designed to recognize and classify images into 100 different object categories by learning visual features and patterns through multiple convolutional layers.

The implementation covers the complete deep learning workflow, including dataset preparation, image preprocessing, data augmentation, CNN architecture development, model training, performance evaluation, and prediction visualization.

A separate Python application using Streamlit is also planned to provide an interactive interface where users can upload images and obtain classification predictions from the trained model.

## 2. Project Objectives

The primary objectives of this project are to:

- Develop a custom Convolutional Neural Network for image classification.
- Implement image preprocessing and normalization.
- Apply data augmentation to improve model generalization.
- Train and evaluate the model using PyTorch.
- Monitor training and testing loss and accuracy.
- Analyze model performance through visualizations.
- Save the trained model weights for future inference.
- Develop an interactive Streamlit application for image classification.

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

**[ADD HERE: Screenshot showing sample CIFAR-100 images from your notebook]**

Suggested image filename: `dataset_samples.png`

## 4. Technologies and Libraries

The following technologies and libraries are used in this project:

| Technology | Purpose |
|---|---|
| Python | Primary programming language |
| PyTorch | Deep learning model development and training |
| Torchvision | Dataset loading and image transformations |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Pandas | Correlation analysis |
| Streamlit | Planned interactive web application |

## 5. Data Preprocessing and Augmentation

Before training, the images undergo preprocessing to ensure consistency and improve model performance.

### Training Data Transformations

The following transformations are applied to the training dataset:

- Random Cropping: Applies random cropping with padding of 4 pixels.
- Random Horizontal Flipping: Flips images horizontally with a probability of 0.5.
- Tensor Conversion: Converts images into PyTorch tensors.
- Normalization: Normalizes image channels using the CIFAR-100 dataset mean and standard deviation.

### Testing Data Transformations

The testing dataset undergoes:

- Tensor Conversion.
- Image Normalization.

Random augmentation is not applied to the testing dataset to maintain consistent evaluation.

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

### Model Architecture Visualization

**[ADD HERE: CNN architecture diagram, if you create one]**

Suggested filename: `model_architecture.png`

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

**[ADD HERE: YOUR ACTUAL TRAINING GRAPH]**

Suggested filename: `training_curves.png`

![Training and Testing Loss and Accuracy](training_curves.png)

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

**[ADD HERE: CORRELATION HEATMAP AFTER GENERATING IT]**

Suggested filename: `correlation_heatmap.png`

![CNN Training Metrics Correlation Heatmap](correlation_heatmap.png)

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

**[ADD HERE: SCREENSHOT OF YOUR MODEL'S SAMPLE PREDICTIONS]**

Suggested filename: `prediction_results.png`

This visualization provides a practical demonstration of how the trained CNN performs on previously unseen testing images.

## 12. Model Saving and Reusability

The trained model parameters are saved using PyTorch's `state_dict()` functionality.

The saved model weights are located at:

`data/Model/model_1_weights.pth`

These weights will be loaded into a separate Python application for image classification and inference.

## 13. Interactive Application (Streamlit) — Planned

The next phase of the project involves developing a simple interactive web application using Streamlit.

The application will allow users to upload images and receive classification predictions from the trained CNN model.

### Planned Features

- Image upload functionality.
- Image preview.
- Loading the trained CNN model.
- Image preprocessing and normalization.
- Classification across the 100 CIFAR-100 categories.
- Displaying predicted class labels.
- Simple and user-friendly interface.

### Planned Application Workflow

1. User opens the Streamlit application.
2. User uploads an image.
3. The application preprocesses the uploaded image.
4. The trained CNN model processes the image.
5. The predicted class is displayed to the user.

### Planned Application Screenshot

**[ADD HERE: STREAMLIT APPLICATION SCREENSHOT AFTER DEVELOPMENT]**

Suggested filename: `streamlit_app.png`

### Running the Application

Once the application has been implemented, it will be launched using:

```bash
streamlit run app.py
```

*Note: The Streamlit application is planned and has not yet been implemented.*

## 14. Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/CIFAR-100-CNN.git
```

### Step 2: Navigate to the Project Directory

```bash
cd CIFAR-100-CNN
```

### Step 3: Install Dependencies

```bash
pip install torch torchvision numpy matplotlib pandas jupyter
```

### Step 4: Launch Jupyter Notebook

```bash
jupyter notebook
```

Open `cifar100_cnn.ipynb` and execute the notebook cells.

The CIFAR-100 dataset will be downloaded automatically if it is not already available.

## 15. Project Structure

The expected repository structure is:

```text
CIFAR-100-CNN/
│
├── cifar100_cnn.ipynb
│
├── data/
│   └── Model/
│       └── model_1_weights.pth
│
├── app.py
│
├── requirements.txt
│
├── README.md
│
├── training_curves.png
│
├── correlation_heatmap.png
│
├── dataset_samples.png
│
├── prediction_results.png
│
└── streamlit_app.png       # Planned
```

*Note: Some files in this structure are optional or will be created during subsequent development.*

## 16. Future Improvements

Potential improvements for this project include:

- Implementing a Streamlit-based image classification application.
- Experimenting with deeper CNN architectures.
- Exploring ResNet and other advanced architectures.
- Implementing learning rate scheduling.
- Applying additional data augmentation techniques.
- Introducing early stopping to reduce overfitting.
- Performing hyperparameter optimization.
- Generating a confusion matrix and classification report.
- Improving testing accuracy and model generalization.

## 17. Conclusion

This project demonstrates the development and evaluation of a custom Convolutional Neural Network for multi-class image classification using the CIFAR-100 dataset.

The model was trained for 100 epochs and achieved a final testing accuracy of 62.60%, with a peak testing accuracy of 64.09% at epoch 90.

The project provides practical experience in deep learning, computer vision, image preprocessing, CNN architecture development, model training, evaluation, and visualization using PyTorch.

The planned Streamlit application will further extend the project by making the trained model accessible through an interactive interface.

## 18. Author

**Joshua Aforue**

Computer Science Graduate | Machine Learning | Deep Learning | Data Science

*Developed with Python and PyTorch.*
