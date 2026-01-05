import torch
import torch.nn as nn
from torch.optim import Adam
import os

from config import DEVICE, EPOCHS, LR, SAVE_PATH, SAVE_DIR
from dataset import get_dataloader
from model import build_model
from train import train_one_epoch, validate
from evaluate import evaluate_model

def main():
    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs("results", exist_ok=True)

    train_loader = get_dataloader("train")
    val_loader = get_dataloader("val")
    test_loader = get_dataloader("test")

    model = build_model().to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=LR)

    best_acc = 0

    for epoch in range(EPOCHS):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion)
        val_loss, val_acc = validate(model, val_loader, criterion)

        print(f"Epoch [{epoch+1}/{EPOCHS}] "
              f"Train Loss: {train_loss:.4f} "
              f"Val Loss: {val_loss:.4f} "
              f"Val Acc: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), SAVE_PATH)

    print("\nLoading best model for test evaluation...")
    model.load_state_dict(torch.load(SAVE_PATH))
    evaluate_model(model, test_loader)

if __name__ == "__main__":
    main()
