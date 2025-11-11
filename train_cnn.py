# Train a small CNN on CIFAR-10 with common training optimizations.
# Usage example:
# python train_cnn.py --epochs 5 --batch-size 128 --save-path models/cnn.pth

import argparse, os, time
import torch
import torch.nn as nn
import torch.optim as optim
from utils import SmallCNN, get_dataloaders, evaluate
from tqdm import tqdm

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    trainloader, testloader = get_dataloaders(batch_size=args.batch_size)
    model = SmallCNN().to(device)

    # Optimizer + scheduler + loss
    optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss()

    best_acc = 0.0
    os.makedirs(os.path.dirname(args.save_path) or '.', exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        pbar = tqdm(trainloader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for inputs, targets in pbar:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = loss_fn(outputs, targets)
            loss.backward()
            # gradient clipping — helps stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)
        scheduler.step()

        train_loss = running_loss / len(trainloader.dataset)
        val_acc, val_loss = evaluate(model, testloader, device)
        print(f"Epoch {epoch+1}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, val_acc={val_acc:.2f}%")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), args.save_path)
            print(f"Saved best model to {args.save_path} (val_acc={best_acc:.2f}%)")

    print('Training completed. Best val_acc=%.2f' % best_acc)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--save-path', type=str, default='models/cnn.pth')
    args = parser.parse_args()
    train(args)
