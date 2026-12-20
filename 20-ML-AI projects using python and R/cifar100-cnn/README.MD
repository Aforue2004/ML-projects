# MNIST CNN

A convolutional neural network in PyTorch that classifies handwritten digits (0 to 9).

## Result

- Test accuracy: **98.35%** after 10 epochs (test loss 0.048)
- Starting loss was about 2.31, which is what random guessing gives across 10 classes.

## Model

- Two convolutional blocks (Conv, ReLU, MaxPool), then Flatten and a Linear layer (490 inputs, 10 outputs).
- Optimizer: [fill in from your notebook]. Learning rate: [fill in].
- Data: MNIST, 60,000 training and 10,000 test images, batch size 64.

## What I learned

[Write three or four bullets in your own words, for example: working out the Linear layer's input size by hand, why model.train() and model.eval() matter, why inference mode is used for testing.]

## Run it

Install PyTorch and torchvision, then open `mnist_cnn.ipynb`. The dataset downloads automatically.
