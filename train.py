"""
Train a small CNN on CIFAR-10 with PyTorch (uses GPU if available).

Saves training curves, a confusion matrix and the trained model, and prints
the final test accuracy.

Usage:
    python train.py --epochs 12
"""
import argparse
import os
import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader
from model import SmallCNN

CLASSES = ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat',
           'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']


def get_loaders(batch=128):
    mean, std = (0.5,), (0.5,)
    train_tf = T.Compose([
        T.RandomCrop(28, padding=4), T.RandomHorizontalFlip(),
        T.ToTensor(), T.Normalize(mean, std),
    ])
    test_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    train = torchvision.datasets.FashionMNIST('data', train=True, download=True, transform=train_tf)
    test = torchvision.datasets.FashionMNIST('data', train=False, download=True, transform=test_tf)
    return (DataLoader(train, batch, shuffle=True, num_workers=0),
            DataLoader(test, batch, shuffle=False, num_workers=0))


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    cm = np.zeros((10, 10), dtype=int)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(1)
        correct += (pred == y).sum().item()
        total += y.size(0)
        for t, p in zip(y.cpu().numpy(), pred.cpu().numpy()):
            cm[t, p] += 1
    return correct / total, cm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=12)
    args = ap.parse_args()
    os.makedirs('outputs', exist_ok=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('Device:', device)

    train_loader, test_loader = get_loaders()
    model = SmallCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    criterion = nn.CrossEntropyLoss()

    hist = {'train_acc': [], 'test_acc': []}
    for ep in range(1, args.epochs + 1):
        model.train()
        correct = total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            opt.step()
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)
        sched.step()
        tr_acc = correct / total
        te_acc, cm = evaluate(model, test_loader, device)
        hist['train_acc'].append(tr_acc)
        hist['test_acc'].append(te_acc)
        print(f"Epoch {ep:2d}/{args.epochs}  train_acc={tr_acc:.3f}  test_acc={te_acc:.3f}")

    torch.save(model.state_dict(), 'outputs/model.pt')
    final = hist['test_acc'][-1] * 100
    print(f"\nFinal test accuracy: {final:.1f}%")

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.figure()
    plt.plot(hist['train_acc'], label='train')
    plt.plot(hist['test_acc'], label='test')
    plt.xlabel('epoch'); plt.ylabel('accuracy'); plt.ylim(0, 1)
    plt.title('FashionMNIST — training vs test accuracy'); plt.legend()
    plt.tight_layout(); plt.savefig('outputs/accuracy.png', dpi=110)

    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap='Blues')
    plt.xticks(range(10), CLASSES, rotation=45, ha='right')
    plt.yticks(range(10), CLASSES)
    plt.xlabel('predicted'); plt.ylabel('true')
    plt.title('Confusion matrix (test set)'); plt.colorbar()
    plt.tight_layout(); plt.savefig('outputs/confusion_matrix.png', dpi=110)

    print("Saved: outputs/accuracy.png, outputs/confusion_matrix.png, outputs/model.pt")


if __name__ == '__main__':
    main()
