import streamlit as st
import cv2
import numpy as np
from skimage.feature import local_binary_pattern
from PIL import Image

st.set_page_config(layout="wide")
st.title("🍌 Deteksi Kematangan Pisang Cavendish – HSV + LBP (Background Removed)")

uploaded_file = st.file_uploader(
    "Upload gambar buah pisang", type=["jpg", "png", "jpeg"]
)

# =====================================
#   HSV RANGE BANANA (FINAL FIX)
# =====================================
RANGE_HIJAU  = [(35, 40, 40), (85, 255, 255)]
RANGE_KUNING = [(18, 60, 70), (35, 255, 255)]
RANGE_COKLAT = [(5, 20, 20), (20, 255, 180)]
RANGE_HITAM  = [(0, 0, 0), (180, 255, 55)]

def masking(hsv, r):
    return cv2.inRange(hsv, np.array(r[0]), np.array(r[1]))

# =====================================
#     REMOVE BACKGROUND (ROBUST)
# =====================================
def remove_background(img_bgr):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    mask_hijau  = masking(hsv, RANGE_HIJAU)
    mask_kuning = masking(hsv, RANGE_KUNING)
    mask_coklat = masking(hsv, RANGE_COKLAT)

    fruit_mask = mask_hijau | mask_kuning | mask_coklat

    kernel = np.ones((7, 7), np.uint8)
    fruit_mask = cv2.morphologyEx(fruit_mask, cv2.MORPH_CLOSE, kernel)
    fruit_mask = cv2.morphologyEx(fruit_mask, cv2.MORPH_OPEN, kernel)

    img_fg = cv2.bitwise_and(img_bgr, img_bgr, mask=fruit_mask)
    return img_fg, fruit_mask

# =====================================
#        LBP FEATURES (FOREGROUND)
# =====================================
def compute_lbp_features(gray):
    radius = 2
    points = 8 * radius

    lbp = local_binary_pattern(gray, points, radius, method="uniform")

    hist, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(0, points + 3),
        range=(0, points + 2)
    )

    hist = hist.astype("float")
    hist /= (hist.sum() + 1e-6)

    energy = np.sum(hist ** 2)
    entropy = -np.sum(hist * np.log2(hist + 1e-6))
    uniformity = np.max(hist)

    return energy, entropy, uniformity

# =====================================
#     CLASSIFY LBP TEXTURE (FIX)
# =====================================
def classify_lbp(energy, entropy, uniformity):

    if entropy > 3.6 or energy < 0.08:
        return "Busuk"

    if energy > 0.18 and uniformity > 0.17:
        return "Matang"

    if energy > 0.12:
        return "Menuju Matang"

    return "Mentah"

# =====================================
#                MAIN
# =====================================
if uploaded_file:

    image = Image.open(uploaded_file).convert("RGB")
    img = np.array(image)
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    st.subheader("🖼️ Gambar Asli")
    st.image(img, use_container_width=True)

    # =====================================
    #        BACKGROUND REMOVAL
    # =====================================
    img_fg, fg_mask = remove_background(img_bgr)

    st.subheader("🧼 Segmentasi Pisang (Foreground)")
    col1, col2 = st.columns(2)
    with col1:
        st.image(fg_mask, caption="Mask Pisang", use_container_width=True)
    with col2:
        st.image(
            cv2.cvtColor(img_fg, cv2.COLOR_BGR2RGB),
            caption="Pisang Tanpa Background",
            use_container_width=True
        )

    hsv = cv2.cvtColor(img_fg, cv2.COLOR_BGR2HSV)

    # =====================================
    #           MASKING WARNA
    # =====================================
    mask_hijau  = cv2.bitwise_and(masking(hsv, RANGE_HIJAU), fg_mask)
    mask_kuning = cv2.bitwise_and(masking(hsv, RANGE_KUNING), fg_mask)
    mask_coklat = cv2.bitwise_and(masking(hsv, RANGE_COKLAT), fg_mask)
    mask_hitam  = cv2.bitwise_and(masking(hsv, RANGE_HITAM), fg_mask)

    st.subheader("🎨 Masking Warna (Area Pisang)")
    col1, col2 = st.columns(2)
    with col1:
        st.image(mask_hijau, caption="Hijau", use_container_width=True)
        st.image(mask_coklat, caption="Coklat", use_container_width=True)
    with col2:
        st.image(mask_kuning, caption="Kuning", use_container_width=True)
        st.image(mask_hitam, caption="Hitam (Busuk)", use_container_width=True)

    # =====================================
    #        PERSENTASE WARNA
    # =====================================
    total_px = np.sum(fg_mask > 0) + 1e-6

    p_hijau  = np.sum(mask_hijau > 0) / total_px * 100
    p_kuning = np.sum(mask_kuning > 0) / total_px * 100
    p_coklat = np.sum(mask_coklat > 0) / total_px * 100
    p_hitam  = np.sum(mask_hitam > 0) / total_px * 100

    st.subheader("📊 Persentase Warna (Foreground)")
    st.write(f"- Hijau  : **{p_hijau:.2f}%**")
    st.write(f"- Kuning : **{p_kuning:.2f}%**")
    st.write(f"- Coklat : **{p_coklat:.2f}%**")
    st.write(f"- Hitam  : **{p_hitam:.2f}%**")

    # =====================================
    #          CLASSIFY WARNA
    # =====================================
    if p_hitam > 15:
        warna_label = "Busuk"
    elif p_coklat > 30:
        warna_label = "Menuju Busuk"
    elif p_hijau > 40:
        warna_label = "Mentah"
    elif p_kuning > 50:
        warna_label = "Matang"
    else:
        warna_label = "Menuju Matang"

    st.info(f"### 🎨 Kategori Warna: **{warna_label}**")

    # =====================================
    #            LBP TEXTURE
    # =====================================
    gray = cv2.cvtColor(img_fg, cv2.COLOR_BGR2GRAY)
    gray[fg_mask == 0] = 0
    gray = cv2.resize(gray, (256, 256))

    energy, entropy, uniformity = compute_lbp_features(gray)

    st.subheader("🔍 Tekstur LBP (Foreground Only)")
    st.write(f"- Energy     : **{energy:.4f}**")
    st.write(f"- Entropy    : **{entropy:.4f}**")
    st.write(f"- Uniformity : **{uniformity:.4f}**")

    tekstur_label = classify_lbp(energy, entropy, uniformity)
    st.info(f"### 🍌 Kategori Tekstur: **{tekstur_label}**")

    # =====================================
    #          FINAL DECISION
    # =====================================
    if warna_label == "Busuk":
        final = "Busuk"
    elif warna_label == "Menuju Busuk":
        final = "Menuju Busuk"
    elif warna_label == "Matang" and tekstur_label == "Matang":
        final = "Matang"
    elif warna_label == "Mentah":
        final = "Mentah"
    else:
        final = "Menuju Matang"

    st.success(f"### 🌟 HASIL AKHIR: **{final}**")

else:
    st.write("📂 Silakan upload gambar pisang untuk mulai 😊")
