# PyTorch Image Classifier — FashionMNIST CNN

A convolutional neural network trained **from scratch in PyTorch** to classify FashionMNIST images (10 clothing classes). Includes data augmentation, GPU training, an accuracy curve and a confusion matrix.

## Highlights
- Custom **CNN** (3 conv blocks with BatchNorm + Dropout) built in PyTorch
- **Data augmentation** (random crop + horizontal flip)
- **GPU training** (CUDA), Adam optimizer + cosine LR schedule
- Reproducible: dataset auto-downloads, one command to train

## Tech
`Python` · `PyTorch` · `torchvision` · `NumPy` · `Matplotlib`

## Run
```bash
pip install -r requirements.txt
python train.py --epochs 12    # downloads FashionMNIST on first run
```

## Results
Trained on an NVIDIA GTX 1660 Ti. Final **test accuracy: 91.9%** (12 epochs).

| Training vs test accuracy | Confusion matrix |
|:---:|:---:|
| ![accuracy](outputs/accuracy.png) | ![confusion](outputs/confusion_matrix.png) |

## Model
Three convolutional blocks (32 → 64 → 128 channels), each: `Conv → BatchNorm → ReLU → Conv → BatchNorm → ReLU → MaxPool → Dropout`, then adaptive pooling and a fully-connected classifier. The same architecture also handles CIFAR-10 (set `in_channels=3`). See `model.py`.

## Data & confidentiality
This project uses **FashionMNIST**, a public dataset (MIT License) — free to use. It demonstrates the training methodology. The real proprietary datasets I worked with in production **cannot be shared** for confidentiality reasons.

## About
Built by **Ahmed Mehouachi** — Software Engineer, Applied AI & Computer Vision.
🔗 [linkedin.com/in/mehouachiahmed](https://www.linkedin.com/in/mehouachiahmed) · 💻 [github.com/mehouachiahmed](https://github.com/mehouachiahmed)
