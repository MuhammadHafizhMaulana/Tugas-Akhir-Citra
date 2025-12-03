import streamlit as st
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops
from PIL import Image

st.title("🍌 Deteksi Tingkat Kematangan Buah (HSV + Tekstur)")

uploaded_file = st.file_uploader("Upload gambar buah", type=["jpg", "png", "jpeg"])

# Rentang warna HSV (contoh pisang)
range_hijau = [(35, 40, 40), (85, 255, 255)]
range_kuning = [(20, 50, 50), (35, 255, 255)]
range_coklat = [(0, 50, 20), (20, 255, 200)]

def masking(hsv_img, lower, upper):
    lower = np.array(lower)
    upper = np.array(upper)
    mask = cv2.inRange(hsv_img, lower, upper)
    return mask

if uploaded_file:
    # Convert ke array
    image = Image.open(uploaded_file)
    img = np.array(image)
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    st.subheader("🖼️ Gambar Asli")
    st.image(img, use_column_width=True)

    # Masking
    mask_hijau = masking(img_hsv, *range_hijau)
    mask_kuning = masking(img_hsv, *range_kuning)
    mask_coklat = masking(img_hsv, *range_coklat)

    total_pixels = img.shape[0] * img.shape[1]

    perc_hijau  = np.sum(mask_hijau  > 0) / total_pixels * 100
    perc_kuning = np.sum(mask_kuning > 0) / total_pixels * 100
    perc_coklat = np.sum(mask_coklat > 0) / total_pixels * 100

    st.subheader("🎨 Segmentasi Warna HSV")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.write("Hijau (Mentah)")
        st.image(mask_hijau, clamp=True)
    with col2:
        st.write("Kuning (Matang)")
        st.image(mask_kuning, clamp=True)
    with col3:
        st.write("Coklat (Lewat Matang)")
        st.image(mask_coklat, clamp=True)

    st.subheader("📊 Persentase Warna")
    st.write(f"- Hijau  : **{perc_hijau:.2f}%**")
    st.write(f"- Kuning : **{perc_kuning:.2f}%**")
    st.write(f"- Coklat : **{perc_coklat:.2f}%**")

    # Penentuan kategori warna
    if perc_hijau > perc_kuning and perc_hijau > perc_coklat:
        warna_kategori = "Mentah"
    elif perc_kuning > perc_hijau and perc_kuning > perc_coklat:
        warna_kategori = "Matang"
    else:
        warna_kategori = "Lewat Matang / Busuk"

    st.info(f"### 🍏 Kategori Berdasarkan Warna: **{warna_kategori}**")

    # ====== TEKSTUR ======
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (256, 256))

    glcm = graycomatrix(gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)

    contrast = graycoprops(glcm, 'contrast')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]

    st.subheader("🔍 Analisis Tekstur (GLCM)")
    st.write(f"- Contrast    : **{contrast:.2f}**")
    st.write(f"- Homogeneity : **{homogeneity:.2f}**")

    # Penentuan kategori tekstur
    if homogeneity > 0.6:
        tekstur_kategori = "Halus → Matang"
    elif contrast > 50:
        tekstur_kategori = "Kasar → Mentah atau Busuk"
    else:
        tekstur_kategori = "Sedang → Matang Normal"

    st.info(f"### 🍌 Kategori Berdasarkan Tekstur: **{tekstur_kategori}**")

    # =============================
    # FINAL RESULT
    # =============================
    st.subheader("📢 Hasil Akhir Kematangan Buah")
    st.success(
        f"### 🌟 Kesimpulan:\n"
        f"- **Warna   : {warna_kategori}**\n"
        f"- **Tekstur : {tekstur_kategori}**\n\n"
        f"🎉 **Prediksi Tingkat Kematangan Berhasil Dibuat!**"
    )

else:
    st.write("Silakan upload gambar untuk mulai")
