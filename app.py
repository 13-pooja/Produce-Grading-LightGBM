import json
import os
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import cv2
import joblib
import lightgbm as lgb
import numpy as np
import streamlit as st
from skimage.feature import hog, local_binary_pattern

# Direct GitHub Release asset URL provided by the project owner.
MODEL_ZIP_URL = "https://github.com/13-pooja/Produce-Grading-LightGBM/releases/download/v1.0/lightbgm.model.file.zip"
MODEL_DIR = Path("model_files")
MODEL_ZIP_PATH = MODEL_DIR / "lightgbm_model.zip"

IMG_SIZE = (128, 128)
HSV_BINS = (16, 4, 4)
LBP_SCALES = [(8, 1), (24, 3)]


def find_file(root: Path, filename: str) -> Path:
    matches = list(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"{filename} was not found inside the downloaded ZIP.")
    return matches[0]


@st.cache_resource(show_spinner="Downloading and loading the grading model...")
def load_artifacts():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if not MODEL_ZIP_PATH.exists():
        urlretrieve(MODEL_ZIP_URL, MODEL_ZIP_PATH)

    extract_dir = MODEL_DIR / "extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(MODEL_ZIP_PATH, "r") as archive:
        archive.extractall(extract_dir)

    model_path = find_file(extract_dir, "lightgbm_model.txt")
    encoder_path = find_file(extract_dir, "label_encoder.joblib")

    model = lgb.Booster(model_file=str(model_path))
    label_encoder = joblib.load(encoder_path)

    config_path = next(iter(extract_dir.rglob("config.json")), None)
    config = {}
    if config_path:
        with open(config_path, "r", encoding="utf-8") as file:
            config = json.load(file)

    return model, label_encoder, config


def extract_features(image_bytes: bytes) -> np.ndarray:
    data = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not read this image. Please upload a JPG or PNG image.")

    image = cv2.resize(image, IMG_SIZE)
    features = []

    # HSV histogram features
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, list(HSV_BINS),
                        [0, 180, 0, 256, 0, 256])
    hist = cv2.normalize(hist, hist).flatten()
    features.extend(hist)

    # Local Binary Pattern features
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    for points, radius in LBP_SCALES:
        lbp = local_binary_pattern(gray, points, radius, method="uniform")
        bins = points + 2
        hist_lbp, _ = np.histogram(lbp.ravel(), bins=bins,
                                   range=(0, bins), density=True)
        features.extend(hist_lbp)

    # HOG features (same settings as the training notebook)
    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    features.extend(hog_features)

    return np.asarray(features, dtype=np.float32).reshape(1, -1)


st.set_page_config(page_title="AI Produce Grading", page_icon="🍎", layout="centered")
st.title("🍎 AI-Based Agricultural Produce Grading")
st.write("Upload an image of a fruit or vegetable to predict its produce type and quality.")

uploaded_file = st.file_uploader("Choose a produce image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    st.image(uploaded_file, caption="Uploaded image", use_container_width=True)

    if st.button("Grade Produce", type="primary"):
        try:
            model, label_encoder, _ = load_artifacts()
            features = extract_features(uploaded_file.getvalue())

            probabilities = model.predict(features)
            if probabilities.ndim == 2 and probabilities.shape[1] > 1:
                predicted_index = int(np.argmax(probabilities[0]))
                confidence = float(np.max(probabilities[0]))
            else:
                predicted_index = int(np.rint(probabilities.ravel()[0]))
                confidence = None

            prediction = label_encoder.inverse_transform([predicted_index])[0]
            st.success(f"Prediction: **{prediction}**")
            if confidence is not None:
                st.metric("Model confidence", f"{confidence * 100:.2f}%")

            text_prediction = str(prediction).lower()
            if "fresh" in text_prediction or "good" in text_prediction:
                st.info("Quality: Fresh / Good")
            elif "rotten" in text_prediction or "bad" in text_prediction:
                st.warning("Quality: Rotten / Bad")

        except Exception as error:
            st.error(f"Unable to grade this image: {error}")
            st.info("Please check that the ZIP release contains both lightgbm_model.txt and label_encoder.joblib.")
