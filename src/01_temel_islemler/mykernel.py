import cv2
import numpy as np

# kernel fonksiyonu
def gaussian_kernel(size, sigma):
    ax = np.arange(-(size // 2), size // 2 + 1)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return kernel / kernel.sum()


orijinal = cv2.imread("Red_Kitten_01.jpg")
if orijinal is None:
    print("HATA: Fotoğraf bulunamadı. Lütfen dosya adını kontrol et.")
else:
    
    kernel = gaussian_kernel(5, 1.0)   #5 demek 5x5 demek diğeri de sigma boyutu

    
    bulanik = cv2.filter2D(orijinal, -1, kernel) #-1 girdiyle aynı tipte  olsun demek

    
    maske = cv2.subtract(orijinal, bulanik)
    keskin = cv2.addWeighted(orijinal, 1.0, maske, 3.0, 1)

    cv2.imshow("keskin", keskin)
    cv2.imshow("maske", maske)
    cv2.imshow("original", orijinal)
    cv2.imshow("bulanık",bulanik)
    cv2.waitKey(0)
   