import cv2


orijinal = cv2.imread("Red_Kitten_01.jpg")

if orijinal is None:
    print("Fotoğraf bulunamadı. Lütfen dosya adını kontrol et.")
else:
    
    bulanik = cv2.GaussianBlur(orijinal, (25, 25), 3)

    maske=cv2.subtract(orijinal, bulanik)

    keskin=cv2.addWeighted(orijinal,1.0  , maske,3.0 ,1)

    cv2.imshow("keskin", keskin)
    cv2.imshow("bulanık", bulanik)
    cv2.imshow("original", orijinal)
    cv2.imshow("maske",maske)
    cv2.waitKey(0)

    
    