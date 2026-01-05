import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import os

from model import build_model
from config import DEVICE, IMG_SIZE, SAVE_PATH

# -------------------------------
# Streamlit Page Config
# -------------------------------
st.set_page_config(
    page_title="Cataract Detection",
    layout="centered"
)

st.title("🩺 Cataract Detection System")
st.write("Upload a fundus image to detect **Cataract vs Normal**")

# -------------------------------
# Image Transform
# -------------------------------
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

CLASS_NAMES = ["Cataract", "Normal"]  # ⚠️ MUST match training folders


# -------------------------------
# Load Model (cached)
# -------------------------------
@st.cache_resource
def load_model():
    model = build_model()
    model.load_state_dict(torch.load(SAVE_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

model = load_model()

# -------------------------------
# Image Upload
# -------------------------------
uploaded_file = st.file_uploader(
    "Upload Fundus Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    input_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(input_tensor)
        probs = F.softmax(output, dim=1)
        confidence, pred = torch.max(probs, dim=1)

    st.subheader("🔍 Prediction Result")
    st.write(f"**Diagnosis:** {CLASS_NAMES[pred.item()]}")
    st.write(f"**Confidence:** {confidence.item() * 100:.2f}%")

    if confidence.item() < 0.6:
        st.warning("⚠️ Low confidence prediction. Image quality may be poor.")

