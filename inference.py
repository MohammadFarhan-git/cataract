import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import argparse

from model import build_model
from config import DEVICE, IMG_SIZE, SAVE_PATH

# Image preprocessing (same as validation!)
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

CLASS_NAMES = [ "Cataract", "Normal"]


def load_model():
    model = build_model()
    model.load_state_dict(torch.load(SAVE_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model


def predict_image(image_path, model):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(image)
        probs = F.softmax(outputs, dim=1)
        confidence, pred = torch.max(probs, dim=1)

    return CLASS_NAMES[pred.item()], confidence.item()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cataract Classification Inference")
    parser.add_argument("--image", type=str, required=True, help="Path to image")
    args = parser.parse_args()

    model = load_model()
    label, confidence = predict_image(args.image, model)

    print(f"\n🩺 Prediction: {label}")
    print(f"📊 Confidence: {confidence * 100:.2f}%")
