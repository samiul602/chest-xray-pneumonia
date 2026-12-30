import torch
import torch.nn as nn
import streamlit as st
from PIL import Image
from torchvision import models, transforms

MODELS = {
    "ResNet18 head v2 (safest)": "models/resnet18_head_v2.pt",
    "ResNet18 fine-tuned v2 (best AUC)": "models/resnet18_ft_v2.pt",
}
CLASSES = ["NORMAL", "PNEUMONIA"]

# same eval preprocessing as common.py
TFM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


@st.cache_resource
def load_model(path):
    m = models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 2)
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.eval()


st.set_page_config(page_title="Chest X-ray demo", layout="centered")
st.title("Chest X-ray classifier (demo)")
st.warning("Educational project only. Not a medical tool and not validated for clinical use.")

choice = st.selectbox("Model", list(MODELS))
files = st.file_uploader("Upload chest X-ray image(s)", type=["jpg", "jpeg", "png"],
                         accept_multiple_files=True)

if files:
    try:
        model = load_model(MODELS[choice])
    except FileNotFoundError:
        st.error(f"Weights not found: {MODELS[choice]}. Run this app from the project folder.")
        st.stop()

    for f in files:
        img = Image.open(f).convert("RGB")      # some files are grayscale
        x = TFM(img).unsqueeze(0)               # [1, 3, 224, 224]
        with torch.no_grad():
            p = torch.softmax(model(x), dim=1)[0]

        pred = CLASSES[int(p.argmax())]
        col1, col2 = st.columns([1, 1])
        col1.image(img, caption=f.name, use_container_width=True)
        col2.subheader(f"Prediction: {pred}")
        col2.progress(float(p[0]), text=f"NORMAL {p[0]:.3f}")
        col2.progress(float(p[1]), text=f"PNEUMONIA {p[1]:.3f}")
        st.divider()

    st.caption("On the test set these models called about 1 in 3 normal X-rays pneumonia, "
               "so a PNEUMONIA result on a normal image is a known weakness.")
