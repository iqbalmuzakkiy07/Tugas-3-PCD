import cv2
import numpy as np
import math
import time
import matplotlib.pyplot as plt

# ======================================================
# LOAD IMAGE
# ======================================================

img_ref = cv2.imread("lurus.jpeg")      # foto lurus (ground truth)
img_skew = cv2.imread("miring.jpeg")   # foto miring

if img_ref is None or img_skew is None:
    print("Gambar tidak ditemukan!")
    exit()

h, w = img_ref.shape[:2]
img_ref_float = img_ref.astype(np.float32)

# ======================================================
# 1️⃣ TRANSFORMASI DASAR (MATRIKS HOMOGEN 3x3)
# ======================================================

# ---------- TRANSLASI ----------
tx, ty = 80, 50
T = np.array([[1,0,tx],
              [0,1,ty],
              [0,0,1]], dtype=np.float32)

img_trans = cv2.warpAffine(img_skew, T[:2,:], (w,h))


# ---------- ROTASI ----------
theta = 15
rad = math.radians(theta)

R = np.array([[math.cos(rad),-math.sin(rad),0],
              [math.sin(rad), math.cos(rad),0],
              [0,0,1]], dtype=np.float32)

img_rot = cv2.warpAffine(img_skew, R[:2,:], (w,h))


# ---------- SCALING ----------
sx, sy = 1.2, 1.2
S = np.array([[sx,0,0],
              [0,sy,0],
              [0,0,1]], dtype=np.float32)

img_scale = cv2.warpAffine(img_skew, S[:2,:], (int(w*sx), int(h*sy)))

# ======================================================
# 2️⃣ TRANSFORMASI AFFINE (3 TITIK)
# ======================================================

pts_src_aff = np.float32([[50,50],
                          [w-50,50],
                          [50,h-50]])

pts_dst_aff = np.float32([[0,100],
                          [w-100,50],
                          [100,h-50]])

M_affine = cv2.getAffineTransform(pts_src_aff, pts_dst_aff)
img_affine = cv2.warpAffine(img_skew, M_affine, (w,h))

# ======================================================
# 3️⃣ TRANSFORMASI PERSPEKTIF (4 TITIK)
# ======================================================

pts_src = np.float32([[100,100],
                      [500,120],
                      [520,700],
                      [80,680]])

pts_dst = np.float32([[0,0],
                      [w,0],
                      [w,h],
                      [0,h]])

M_pers = cv2.getPerspectiveTransform(pts_src, pts_dst)

# ======================================================
# 4️⃣ INTERPOLASI + EVALUASI (PERSPEKTIF)
# ======================================================

methods = {
    "Nearest": cv2.INTER_NEAREST,
    "Bilinear": cv2.INTER_LINEAR,
    "Bicubic": cv2.INTER_CUBIC
}

def mse(img1, img2):
    img2 = img2.astype(np.float32)
    return np.mean((img1 - img2) ** 2)

def psnr(img1, img2):
    mse_val = mse(img1, img2)
    if mse_val == 0:
        return 100
    return 10 * np.log10((255**2)/mse_val)

results = {}

print("\n===== HASIL EVALUASI PERSPEKTIF =====\n")

for name, method in methods.items():

    start = time.time()

    warped = cv2.warpPerspective(img_skew, M_pers, (w,h), flags=method)

    end = time.time()

    mse_val = mse(img_ref_float, warped)
    psnr_val = psnr(img_ref_float, warped)
    waktu = end - start

    results[name] = warped

    print(name)
    print("MSE  :", mse_val)
    print("PSNR :", psnr_val)
    print("Time :", waktu, "detik")
    print("-"*40)

# ======================================================
# VISUALISASI
# ======================================================

def show(title, image, pos):
    plt.subplot(3,3,pos)
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title(title)
    plt.axis("off")

plt.figure(figsize=(15,12))

show("Citra Lurus (Reference)", img_ref, 1)
show("Citra Miring", img_skew, 2)
show("Translasi", img_trans, 3)
show("Rotasi", img_rot, 4)
show("Scaling", img_scale, 5)
show("Affine", img_affine, 6)
show("Perspective - Nearest", results["Nearest"], 7)
show("Perspective - Bilinear", results["Bilinear"], 8)
show("Perspective - Bicubic", results["Bicubic"], 9)

plt.tight_layout()
plt.show()