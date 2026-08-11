import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from PIL import Image

# ---------------- PAGE SETTINGS ----------------
st.set_page_config(
    page_title="Image-Based Digit Recognition",
    page_icon="✍️",
    layout="centered"
)

# ---------------- CSS ----------------
st.markdown("""
<style>

.stApp{
    background: linear-gradient(135deg,#E3F2FD,#E8F5E9,#FFFDE7);
}

/* Main Title */
h1{
    text-align:center;
    color:#1565C0;
    font-size:46px;
    font-weight:bold;
}

/* Upload Heading */
.upload-heading{
    color:#1565C0;
    font-size:34px;
    font-weight:bold;
    margin-bottom:10px;
}

/* Uploaded Image Heading */
.image-heading{
    text-align:center;
    color:#2E7D32;
    font-size:30px;
    font-weight:bold;
}

/* Upload Box */
[data-testid="stFileUploaderDropzone"]{
    min-height:100px;
    padding:25px;
    border-radius:12px;
}

/* Uploaded File Name */
[data-testid="stFileUploaderFile"]{
    font-size:20px !important;
    font-weight:bold !important;
}

/* File Size */
[data-testid="stFileUploaderFile"] small{
    font-size:16px !important;
}

/* Predict Button */
.stButton>button{
    width:100%;
    height:60px;
    background:#2E7D32;
    color:white;
    font-size:22px;
    font-weight:bold;
    border-radius:12px;
    border:none;
}

.stButton>button:hover{
    background:#1B5E20;
}

</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------
st.title("✍️ Image-Based Digit Recognition")

# ---------------- LOAD MODEL ----------------
model = joblib.load("svm_model.pkl")
scaler = joblib.load("scaler.pkl")
df = pd.read_csv("digits_dataset.csv")

# ---------------- FILE UPLOAD ----------------
st.markdown(
    "<div class='upload-heading'>📁 Upload Digit Image</div>",
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.markdown(
        "<div class='image-heading'>📤 Uploaded Digit Image</div>",
        unsafe_allow_html=True
    )

    # Smaller Image
    fig, ax = plt.subplots(figsize=(4,4))
    ax.imshow(image, cmap="gray", interpolation="nearest")
    ax.axis("off")
    st.pyplot(fig)

    if st.button("🔍 Predict Digit"):

        try:

            filename = uploaded_file.name

            # Example:
            # digit_45_label_3.png
            index = int(filename.split("_")[1])
            actual_digit = int(filename.split("_label_")[1].split(".")[0])

            pixels = df.iloc[index, :-1].values.reshape(1, -1)

            pixels = scaler.transform(pixels)

            prediction = model.predict(pixels)[0]

            st.markdown("---")

            col1, col2 = st.columns(2)

            with col1:
                st.success("✅ Actual Digit")
                st.markdown(
                    f"<h1 style='text-align:center;color:#2E7D32;'>{actual_digit}</h1>",
                    unsafe_allow_html=True
                )

            with col2:
                st.success("🤖 Predicted Digit")
                st.markdown(
                    f"<h1 style='text-align:center;color:#1565C0;'>{prediction}</h1>",
                    unsafe_allow_html=True
                )

            st.markdown("---")

            if actual_digit == prediction:
                st.success("✅ Prediction Correct!")
            else:
                st.error("❌ Prediction Incorrect!")

        except Exception as e:
            st.error(f"Error: {e}")