import streamlit as st
from PIL import Image
import numpy as np
import pandas as pd
import joblib

# Load model
model = joblib.load(r"D:\Evolve IT\Human_Emotion_detection\dtc_model_trained.pkl")

# --------------------------
# Function to predict class
# --------------------------
def class_predict(image):
    ary = np.array(image).flatten()
    ary_df = pd.DataFrame([ary])
    pred = model.predict(ary_df)
    return pred[0]

# --------------------------
# Streamlit UI
# --------------------------
st.set_page_config(page_title="Emotion Detection App", page_icon="🧠", layout="centered")

# Custom CSS for styling
st.markdown("""
    <style>
        .main {
            background-color: #f9f9f9;
            padding: 2rem;
            border-radius: 10px;
        }
        h1 {
            text-align: center;
            color: #2e3a59;
        }
        .stButton>button {
            background-color: #4CAF50;
            color: white;
            border-radius: 8px;
            height: 3em;
            width: 100%;
            font-size: 16px;
        }
        .stButton>button:hover {
            background-color: #45a049;
        }
        .uploadedImage {
            border: 2px solid #ccc;
            border-radius: 10px;
            padding: 5px;
            margin-top: 10px;
        }
    </style>
""", unsafe_allow_html=True)

# --------------------------
# Title and description
# --------------------------
st.title(" Emotion Detection App")
st.write("Upload an image and let the AI model predict the emotion displayed in it.")

st.markdown("---")

# --------------------------
# File Upload
# --------------------------
file = st.file_uploader(" Upload an Image", type=["png", "jpg", "jpeg"])

if file:
    image = Image.open(file)
    st.image(image, caption='🖼️ Uploaded Image', use_container_width=True)

    st.markdown("---")
    st.subheader("⚙️ Processing Options")

    # Sidebar for processing options
    grayscale = st.checkbox("Convert to Grayscale")
    resize = st.checkbox("Resize to 100x100 (Recommended)")

    process_button = st.button(" Process & Predict")

    # Image processing
    if grayscale:
        image = image.convert("L")

    if resize:
        image = image.resize((100, 100))

    # Show processed image
    if grayscale or resize:
        st.markdown(" Processed Image")
        st.image(image, caption="Processed Image", use_container_width=True)

    # Prediction
    if process_button:
        if not resize:
            image = image.resize((100, 100))  # ensure correct model input size

        result = class_predict(image)
        st.success(f"###  Predicted Emotion: **{result}**")

else:
    st.info(" Please upload an image to begin.")

# --------------------------
# Footer
# --------------------------
st.markdown("""
---
<div style='text-align: center; color: #777;'>
    Made  <b>Mahesh Lamsal</b>
</div>
""", unsafe_allow_html=True)
