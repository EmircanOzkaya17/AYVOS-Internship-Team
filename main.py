import subprocess
import sys

# =========================================================
#  DEMO MENUSU
#  Istenen scripti ayri bir Python sureci olarak calistirir.
#  Not: Bu dosyayi proje kokunden calistir -> python main.py
# =========================================================

DEMOLAR = {
    "1": ("Keskinlestirme (unsharp mask)",       "src/01_temel_islemler/main.py"),
    "2": ("Kendi Gaussian kernel'imiz",          "src/01_temel_islemler/mykernel.py"),
    "3": ("Kernel hiz/kalite karsilastirmasi",   "src/01_temel_islemler/kaşılaştırma.py"),
    "4": ("Otsu threshold",                      "src/02_thresholding/treshold.py"),
    "5": ("Adaptif threshold",                   "src/02_thresholding/adaptive.py"),
    "6": ("Morfolojik islemler (closing)",       "src/03_morfoloji/morphological_operations.py"),
    "7": ("Canny kenar algilama",                "src/04_kenar_algilama/canny.py"),
    "8": ("SIFT keypoint tespiti",               "src/05_ozellik_tespiti/SIFT.py"),
    "9": ("ORB keypoint tespiti",                "src/05_ozellik_tespiti/orb.py"),
    "10": ("SIFT ile eslestirme",                "src/05_ozellik_tespiti/eslestirme_sift.py"),
    "11": ("ORB ile eslestirme",                 "src/05_ozellik_tespiti/eslestirme_orb.py"),
    "12": ("Nesne bulma (homografi)",            "src/05_ozellik_tespiti/nesne_bulma.py"),
    "13": ("YOLOv1 nesne tespiti",               "src/06_nesne_tespiti_yolo/yolov1.py"),
    "14": ("YOLOv3 nesne tespiti",               "src/06_nesne_tespiti_yolo/yolov3.py"),
    "15": ("Yan yana karsilastirmalar",          "src/utils/yan_yana.py"),
}


def main():
    print("=== OpenCV Demo Menusu ===")
    for no, (isim, _) in DEMOLAR.items():
        print(f"  {no:>2}) {isim}")

    secim = input("\nHangi demoyu calistirmak istersin? (numara): ").strip()

    if secim not in DEMOLAR:
        print("Gecersiz secim.")
        return

    isim, yol = DEMOLAR[secim]
    print(f"\n-> {isim} calistiriliyor: {yol}\n")
    subprocess.run([sys.executable, yol])


if __name__ == "__main__":
    main()
