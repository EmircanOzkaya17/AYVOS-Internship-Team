import cv2
import numpy as np
import time

# --- Kendi kernel'ımızı üreten fonksiyon ---
def gaussian_kernel(size, sigma):
    ax = np.arange(-(size // 2), size // 2 + 1)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return kernel / kernel.sum()

# Fotoğrafı oku
orijinal = cv2.imread("Red_Kitten_01.jpg")

size = 5
sigma = 1.0

# ---------- 1. YÖNTEM: KENDİ kernel'ımız (filter2D) ----------
kernel = gaussian_kernel(size, sigma)
t0 = time.time()
benim = cv2.filter2D(orijinal, -1, kernel)
t1 = time.time()

# ---------- 2. YÖNTEM: OpenCV'nin hazır fonksiyonu ----------
t2 = time.time()
opencv = cv2.GaussianBlur(orijinal, (size, size), sigma)
t3 = time.time()

# ---------- HIZ karşılaştırması ----------
print(f"Benim yöntemim : {t1 - t0:.6f} saniye")
print(f"OpenCV         : {t3 - t2:.6f} saniye")
print(f"OpenCV kaç kat hızlı: {(t1 - t0) / (t3 - t2):.1f}x")

# ---------- KALİTE karşılaştırması ----------
fark = cv2.absdiff(benim, opencv)          # iki görüntünün piksel farkı
print(f"\nMaksimum piksel farkı: {fark.max()}")   # en büyük fark (0-255 arası)
print(f"Ortalama piksel farkı: {fark.mean():.4f}")

# Görsel olarak da göster
cv2.imshow("Benim yontemim", benim)
cv2.imshow("OpenCV", opencv)
cv2.imshow("Fark (buyutulmus)", fark * 20)   # farkı görünür yapmak için 20x parlat
cv2.waitKey(0)
cv2.destroyAllWindows()