# CIFAR-100 CNN

A CNN in PyTorch for CIFAR-100: 100 classes of 32x32 colour images. Random guessing gets 1%.

## Setup

| Item | Value |
|---|---|
| Model | 3 blocks of 2 x (Conv 3x3, BatchNorm, ReLU), 128 channels, MaxPool. Head: Flatten, Dropout 0.3, Linear 2048 to 128 to 128 to 100 |
| Optimizer | AdamW, learning rate 1e-3 |
| Transforms | ToTensor and Normalize(0.5, 0.5, 0.5), no augmentation |
| Data | Full CIFAR-100, 50,000 train and 10,000 test, batch size 64 |
| Epochs | 50 |
| Hardware | Core i5 4th gen | Google colab (Gpu) |

## Result

Train accuracy about 57.4% and test accuracy about 54.6% at the last epoch I recorded. The gap between train and test is small, so the model was not badly overfitting.

## What went wrong first

An earlier version sat at chance level for many epochs: loss 4.606, accuracy 1%. That earlier model had no BatchNorm and used SGD with a very low learning rate. After adding BatchNorm and switching to AdamW it started learning. I did not isolate which change mattered, and that is a next step.

## Next steps

- [ ] Add data augmentation (random crop and flip)
- [ ] Add a learning rate schedule
- [ ] Run one change at a time and record each result in a table

## Run it

Open `cifar100_cnn.ipynb`. The dataset downloads automatically.
