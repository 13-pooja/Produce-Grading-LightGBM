import streamlit as st
import numpy as np
import cv2
import joblib
import lightgbm as lgb
from skimage.feature import hog, local_binary_pattern
from pathlib import Path
import urllib.request
import zipfile

st.set_page_config(page_title="AI Produce Grading", page_icon="🍎", layout="centered")

MODEL_DIR = Path("model_files")
MODEL_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODEL_DIR / "lightgbm_model.txt"
ENCODER_PATH = MODEL_DIR / "label_encoder.joblib"
MODEL_ZIP_URL = "https://github.com/user-attachments/files/36385796/lightgbm_model.zip"

IMG_SIZE = 128
HSV_BINS = (16, 4, 4)
LBP_SCALES = [(8, 1), (24, 3)]

@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists() or not ENCODER_PATH.exists():
        zip_path = MODEL_DIR / "lightgbm_model.zip"
        urllib.request.urlretrieve(MODEL_ZIP_URL, zip_path)
        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(MODEL_DIR)
    model_file = next(MODEL_DIR.rglob("lightgbm_model.txt"), None)
    encoder_file = next(MODEL_DIR.rglob("label_encoder.joblib"), None)
    if model_file is None or encoder_file is None:
        raise FileNotFoundError("Release ZIP must contain lightgbm_model.txt and label_encoder.joblib.")
    return lgb.Booster(model_file=str(model_file)), joblib.load(encoder_file)

def extract_features(img_bgr):
    img = cv2.resize(img_bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    colour = cv2.calcHist([hsv], [0, 1, 2], None, list(HSV_BINS), [0, 180, 0, 256, 0, 256]).ravel()
    colour /= colour.sum()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    texture = []
    for points, radius in LBP_SCALES:
        codes = local_binary_pattern(gray, points, radius, method="uniform")
        hist = np.bincount(codes.astype(int).ravel(), minlength=points + 2).astype(np.float32)
        texture.append(hist / hist.sum())
    shape = hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=True)
    return np.concatenate([colour, *texture, shape]).astype(np.float32)

st.title("🍎 AI-Based Agricultural Produce Grading")
st.caption("LightGBM + HSV, LBP and HOG feature extraction")
st.write("Upload a clear fruit or vegetable image to classify it as Fresh or Rotten.")

try:
    with st.spinner("Loading trained model..."):
        model, encoder = load_artifacts()
except Exception as error:
    st.error(f"Could not load the model: {error}")
    st.info("Check that the GitHub Release ZIP contains both required model files.")
    st.stop()

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp", "bmp"])
if uploaded_file:
    image_bytes = np.frombuffer(uploaded_file.getvalue(), np.uint8)
    image_bgr = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
    if image_bgr is None:
        st.error("Image could not be read. Please choose another image.")
    else:
        st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), caption="Uploaded image", use_container_width=True)
        if st.button("Grade Produce", type="primary", use_container_width=True):
            with st.spinner("Analysing image..."):
                probabilities = model.predict(extract_features(image_bgr)[None, :])[0]
                best = int(np.argmax(probabilities))
                predicted_class = str(encoder.inverse_transform([best])[0])
                condition = "Fresh" if predicted_class.startswith("Fresh") else "Rotten"
                produce = predicted_class[len(condition):]
                confidence = float(probabilities[best])
            st.subheader("Prediction Result")
            col1, col2 = st.columns(2)
            col1.metric("Produce", produce)
            col2.metric("Condition", condition)
            st.metric("Model confidence", f"{confidence:.2%}")
            st.progress(confidence)
            if condition == "Fresh":
                st.success(f"Predicted class: {predicted_class}")
            else:
                st.warning(f"Predicted class: {predicted_class}")
            st.caption("Confidence is not calibrated. The model always selects one of its 20 trained classes, even for unfamiliar images. This is an academic demonstration, not a food-safety guarantee.")

st.divider()
st.caption("Academic project demonstration | LightGBM image classification")
