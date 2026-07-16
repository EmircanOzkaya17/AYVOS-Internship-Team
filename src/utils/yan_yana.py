import cv2
import numpy as np
import os

# =========================================================
#  YARDIMCI FONKSIYON: iki fotografi yan yana birlestir
# =========================================================
def yan_yana(sol, sag, sol_baslik="", sag_baslik="", aralik=10):
    """
    Iki fotografi yan yana koyup tek bir goruntu dondurur.
    - Gri (tek kanal) ve renkli (3 kanal) goruntuleri karistirabilir.
    - Yukseklikleri farkliysa ayni yukseklige olceklendirir.
    - Ustlerine baslik yazar.
    """
    # gri goruntuleri renkliye cevir ki yan yana koyabilelim
    if len(sol.shape) == 2:
        sol = cv2.cvtColor(sol, cv2.COLOR_GRAY2BGR)
    if len(sag.shape) == 2:
        sag = cv2.cvtColor(sag, cv2.COLOR_GRAY2BGR)

    # yukseklikleri esitle (sagi solun yuksekligine gore olcekle)
    h = min(sol.shape[0], sag.shape[0])
    sol = cv2.resize(sol, (int(sol.shape[1] * h / sol.shape[0]), h))
    sag = cv2.resize(sag, (int(sag.shape[1] * h / sag.shape[0]), h))

    # baslik icin ustte bosluk birak
    ust = 40 if (sol_baslik or sag_baslik) else 0
    sol = cv2.copyMakeBorder(sol, ust, 0, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    sag = cv2.copyMakeBorder(sag, ust, 0, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))

    # basliklari yaz
    if ust:
        cv2.putText(sol, sol_baslik, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2)
        cv2.putText(sag, sag_baslik, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2)

    # aradaki ayirici cizgi
    ayirici = np.full((h + ust, aralik, 3), (0, 0, 0), np.uint8)

    return np.hstack([sol, ayirici, sag])


def kaydet_ve_goster(isim, goruntu, goster=True):
    """Klasore kaydet + istege bagli ekranda goster."""
    os.makedirs("karsilastirmalar", exist_ok=True)
    yol = os.path.join("karsilastirmalar", isim)
    cv2.imwrite(yol, goruntu)
    print(f"kaydedildi -> {yol}")
    if goster:
        cv2.imshow(isim, goruntu)


# =========================================================
#  ORNEK 1: iki farkli threshold degeri yan yana
# =========================================================
img = cv2.imread("sunny_road.png")
if img is None:
    raise FileNotFoundError("sunny_road.png bulunamadi, adi/yolu kontrol et")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

t1 = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                           cv2.THRESH_BINARY, 35, -30)
t2 = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                           cv2.THRESH_BINARY, 45, -70)

kaydet_ve_goster("threshold_farki.png",
                 yan_yana(t1, t2, "block=35 C=-30", "block=45 C=-70"))


# =========================================================
#  ORNEK 2: opening vs closing (ayni maske uzerinde)
# =========================================================
mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                             cv2.THRESH_BINARY, 35, -30)
kernel = np.ones((3, 3), np.uint8)

opening = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
closing = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

# orijinal maske vs opening
kaydet_ve_goster("sunny_road_opening.png",
                 yan_yana(mask, opening, "orijinal maske", "opening sonrasi"))

# orijinal maske vs closing
kaydet_ve_goster("sunny_road_closing.png",
                 yan_yana(mask, closing, "orijinal maske", "closing sonrasi"))

# opening vs closing (ikisi yan yana)
kaydet_ve_goster("opening_vs_closing.png",
                 yan_yana(opening, closing, "opening", "closing"))


# =========================================================
#  ORNEK 3: blur farklari (kedi fotografi uzerinde)
# =========================================================
kedi = cv2.imread("Red_Kitten_01.jpg")
if kedi is None:
    raise FileNotFoundError("Red_Kitten_01.jpg bulunamadi, adi/yolu kontrol et")

# size farki (sigma sabit) -> kernel buyudukce daha bulanik
kucuk_size = cv2.GaussianBlur(kedi, (5, 5), 3)
buyuk_size = cv2.GaussianBlur(kedi, (25, 25), 3)
kaydet_ve_goster("blur_size_farki.png",
                 yan_yana(kucuk_size, buyuk_size, "size=5 sigma=3", "size=25 sigma=3"))

# sigma farki (size sabit) -> sigma buyudukce daha bulanik
kucuk_sigma = cv2.GaussianBlur(kedi, (25, 25), 1)
buyuk_sigma = cv2.GaussianBlur(kedi, (25, 25), 10)
kaydet_ve_goster("blur_sigma_farki.png",
                 yan_yana(kucuk_sigma, buyuk_sigma, "size=25 sigma=1", "size=25 sigma=10"))


cv2.waitKey(0)
cv2.destroyAllWindows()
