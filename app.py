import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

st.set_page_config(page_title="Brain Tumor Detection | Abdullah Arshad", page_icon="🧠")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model('brain_tumor_model.h5')

model = load_model()
class_names = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']

st.title("🧠 Brain Tumor Detection")
st.subheader("Developed by Abdullah Arshad")
st.write("Upload a Brain MRI scan (JPG, PNG, JPEG) to check for tumor classification.")

uploaded_file = st.file_uploader("Choose an MRI image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='Uploaded MRI Image', use_container_width=True)
    
    img = image.resize((150, 150))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    if st.button("Predict", type="primary"):
        prediction = model.predict(img_array)
        result = class_names[np.argmax(prediction)]
        confidence = np.max(prediction) * 100
        
        if result == "No Tumor":
            st.success(f"**Result:** {result} (Confidence: {confidence:.2f}%)")
        else:
            st.error(f"**Result:** {result} (Confidence: {confidence:.2f}%)")

st.markdown("---")
st.caption("Brain Tumor Detection System — Developed by **Abdullah Arshad** | For educational and screening support only.")