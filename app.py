import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import os
import pandas as pd

st.set_page_config(page_title="SatMap Waste Detector", layout="wide")
st.title("🛰️ SatMap – AI Waste Detection Dashboard")

model_path  = "/content/drive/MyDrive/SatMap_Project/runs_backup/satmap_full/weights/best.pt"

if not os.path.exists(model_path):
    st.error(f"Model not found at {model_path}. Train model first or update path.")
    st.stop()

@st.cache_resource
def load_model():
    return YOLO(model_path)

model = load_model()

st.sidebar.header("Settings")
conf = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.15, 0.01)
st.sidebar.info("Lower confidence (0.05–0.15) to detect smaller objects. Tune based on dataset.")

# sample image buttons
st.markdown("### Sample images")
sample_paths = []
for p in sorted(os.listdir("data/images/val")[:6]):
    sample_paths.append(os.path.join("data/images/val", p))

cols = st.columns(len(sample_paths))
for i, p in enumerate(sample_paths):
    try:
        img = Image.open(p).convert("RGB")
        cols[i].image(img.resize((160,120)))
        if cols[i].button(f"Use {os.path.basename(p)}", key=i):
            st.session_state["img_path"] = p
    except Exception:
        pass

uploaded_file = st.file_uploader("Upload image", type=["jpg","jpeg","png"])

img_source = st.session_state.get("img_path") or uploaded_file

if img_source:
    try:
        if isinstance(img_source, str):
            image = Image.open(img_source).convert("RGB")
        else:
            image = Image.open(img_source).convert("RGB")
        st.image(image, caption="Input image", use_container_width=True)

        # predict
        results = model.predict(source=np.array(image), conf=conf, imgsz=640, verbose=False)
        res = results[0]
        plotted = res.plot()
        st.image(plotted, caption="Detections", use_container_width=True)

        if res.boxes is not None and len(res.boxes) > 0:
            try:
                df = res.to_df().to_pandas()
            except Exception:
                # fallback
                df = pd.DataFrame({
                    "Class": [model.names[int(c)] for c in res.boxes.cls.cpu().numpy()],
                    "Confidence": [float(c) for c in res.boxes.conf.cpu().numpy()]
                })
            st.write(df)
            st.success(f"Detected {len(df)} objects")
        else:
            st.warning("No detections. Try lowering confidence or another image.")

        # download
        Image.fromarray(plotted).save("annotated.jpg")
        with open("annotated.jpg","rb") as f:
            st.download_button("Download annotated image", f, file_name="annotated.jpg")

    except Exception as e:
        st.error(f"Error: {e}")
else:
    st.info("Upload image or pick a sample above.")
