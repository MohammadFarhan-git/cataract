import torch
import os

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 20
LR = 1e-4
NUM_CLASSES = 2

TRAIN_DIR = r"C:\Users\MohammadFarhan\Desktop\cataract\output\train"
VAL_DIR = r"C:\Users\MohammadFarhan\Desktop\cataract\output\val"
TEST_DIR = r"C:\Users\MohammadFarhan\Desktop\cataract\output\test"

MODEL_NAME = "resnet18"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAVE_PATH = os.path.join(BASE_DIR, "checkpoints", "best_model.pth")