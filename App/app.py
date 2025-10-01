import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import tensorflow as tf
import os

# ---------------------------
# Settings
# ---------------------------
MODEL_PATH = os.path.join("Notebook", "brain_tumor_mobilenetv2.h5")

IMG_SIZE = (224, 224)

# ---------------------------
# Load Model
# ---------------------------
@st.cache_resource
def load_brain_tumor_model():
    return load_model(MODEL_PATH)

model = load_brain_tumor_model()

# ---------------------------
# Class names
# ---------------------------
class_names = ["Glioma", "Meningioma", "Pituitary", "No Tumor"]  # Change as per your dataset

# ---------------------------
# Streamlit UI
# ---------------------------
st.title("🧠 Brain Tumor Classification")
st.write("Upload a brain MRI image and get the predicted tumor type.")

uploaded_file = st.file_uploader("Choose an MRI image...", type=["jpg", "jpeg", "png"])

if uploaded_file:
    # Display image
    img = image.load_img(uploaded_file, target_size=IMG_SIZE)
    st.image(img, caption="Uploaded MRI Image", use_container_width=True)

    # Preprocess
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    predictions = model.predict(img_array)
    predicted_class = class_names[np.argmax(predictions)]
    confidence = 100 * np.max(predictions)

    # Display results
    st.markdown(f"**Prediction:** {predicted_class}")
    st.markdown(f"**Confidence:** {confidence:.2f}%")

    st.progress(int(confidence))

