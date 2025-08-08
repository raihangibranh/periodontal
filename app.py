import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image

# ======================
# 🔃 Load model
# ======================
@st.cache_resource
def load_mobilenet_model():
    model = load_model("periodontal_mobilenetv2.h5")
    return model

model = load_mobilenet_model()
class_names = ['inflammation', 'normal']  # Ubah jika label berbeda

# ======================
# 🌐 Judul dan Deskripsi
# ======================
st.title("🦷 Klasifikasi Penyakit Periodontal")
st.write("Upload foto rongga mulut untuk memprediksi apakah terdapat **penyakit periodontal (radang gusi)** atau tidak.")

# ======================
# 📤 Upload Gambar
# ======================
uploaded_file = st.file_uploader("Unggah gambar", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert('RGB')
    st.image(img, caption="Gambar yang diunggah", use_column_width=True)

    # ======================
    # 🔍 Preprocessing
    # ======================
    img_resized = img.resize((224, 224))
    img_array = image.img_to_array(img_resized)
    img_array = img_array / 255.0
    img_batch = np.expand_dims(img_array, axis=0)

    # ======================
    # 🧠 Prediksi
    # ======================
    prediction = model.predict(img_batch)[0]
    pred_class = class_names[np.argmax(prediction)]
    confidence = np.max(prediction) * 100

    # ======================
    # ✅ Hasil
    # ======================
    st.markdown("---")
    st.subheader("📊 Hasil Prediksi:")
    st.success(f"**{pred_class.upper()}** dengan keyakinan **{confidence:.2f}%**")
