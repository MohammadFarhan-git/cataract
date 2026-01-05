from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from config import IMG_SIZE, BATCH_SIZE, TRAIN_DIR, VAL_DIR, TEST_DIR

def get_transforms(train=True):
    if train:
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

def get_dataloader(split="train"):
    if split == "train":
        dataset = datasets.ImageFolder(TRAIN_DIR, transform=get_transforms(True))
        shuffle = True
    elif split == "val":
        dataset = datasets.ImageFolder(VAL_DIR, transform=get_transforms(False))
        shuffle = False
    else:
        dataset = datasets.ImageFolder(TEST_DIR, transform=get_transforms(False))
        shuffle = False

    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle)
