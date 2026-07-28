"""Ortak özellik çıkarma — v3 boru hattının kalbi.

Ham piksel koordinatı yerine KONUMDAN VE ÖLÇEKTEN BAĞIMSIZ özellikler:
  - 34 normalize koordinat: (eklem - kalça merkezi) / gövde uzunluğu
    -> kişi ekranın neresinde olursa olsun aynı sayılar
  - 4 eklem açısı: sol/sağ diz (kalça-diz-bilek), sol/sağ kalça
    (omuz-kalça-diz) -> pozu doğrudan anlatır, kameradan tamamen bağımsız

Görünmeyen eklemler SENTINEL (-9) ile işaretlenir (normalize uzayda
gerçek değerler ~[-2, 2] aralığındadır; -9 açıkça "yok" demektir).
Açı hesaplanamıyorsa -1 yazılır.

Eğitim (veri_v3) ve test (test_v3) AYNI fonksiyonu kullanır — dönüşüm
farkı olursa model çalışmaz, o yüzden tek yerde tanımlıdır.
"""
import sys

import numpy as np

sys.path.append("src/07_pose_estimation")
from pre_procesing import (estimate_scale, joint_angle, mask_invisible,
                           midpoint, torso_inclination)

SENTINEL = -9.0
CONF_THR = 0.35

ACILAR = [
    ("l_hip", "l_kne", "l_ank"),   # sol diz
    ("r_hip", "r_kne", "r_ank"),   # sağ diz
    ("l_sho", "l_hip", "l_kne"),   # sol kalça (uyluk açıklığı)
    ("r_sho", "r_hip", "r_kne"),   # sağ kalça
]


def ozellik_cikar(xy, conf, bbox_h=None):
    """(17,2) keypoint + (17,) güven -> 38 özellik listesi, ya da None.

    None dönerse o kişi/kare atlanmalıdır (kalça görünmüyor veya ölçek
    kestirilemiyor -> güvenilir özellik üretilemez)."""
    xy = np.asarray(xy, dtype=float)
    conf = np.asarray(conf, dtype=float)
    xym = mask_invisible(xy, conf, CONF_THR)

    kalca, _ = midpoint(xym, conf, "l_hip", "r_hip", CONF_THR)
    if kalca is None:
        return None
    olcek = estimate_scale(xym, conf, CONF_THR, bbox_h)
    if olcek is None or olcek < 1e-3:
        return None

    norm = (xym - kalca) / olcek

    ozellikler = []
    for p in norm:
        if np.all(np.isfinite(p)):
            ozellikler += [float(p[0]), float(p[1])]
        else:
            ozellikler += [SENTINEL, SENTINEL]

    for a, b, c in ACILAR:
        aci = joint_angle(xym, conf, a, b, c, CONF_THR)
        ozellikler.append(float(aci) if np.isfinite(aci) else -1.0)

    return ozellikler


# ---------------- v4: örtülmeye dayanıklı ek özellikler ----------------
# Bacak görünmese bile çalışan iki sinyal:
#   - kutu boy/en oranı  (ayakta insan ince-uzun; kural sistemin Plan C'si)
#   - gövde eğim açısı   (dik duran vs eğilen; sadece omuz+kalça ister)

def ozellik_cikar_v4(xy, conf, bbox_wh=None):
    """38 temel özellik + kutu oranı + gövde eğimi = 40 özellik.
    bbox_wh: (genişlik, yükseklik) — yoksa oran -1 yazılır."""
    bbox_h = bbox_wh[1] if bbox_wh else None
    temel = ozellik_cikar(xy, conf, bbox_h)
    if temel is None:
        return None

    if bbox_wh and bbox_wh[0] > 1e-3:
        oran = float(bbox_wh[1] / bbox_wh[0])
    else:
        oran = -1.0

    xym = mask_invisible(np.asarray(xy, float), np.asarray(conf, float),
                         CONF_THR)
    egim = torso_inclination(xym, np.asarray(conf, float), CONF_THR)
    egim = float(abs(egim)) if np.isfinite(egim) else -1.0

    return temel + [oran, egim]


# Augmentation için: bacak özelliklerinin vektördeki yerleri
# (keypoint 13-16 = dizler ve bilekler -> indeks 26..33; 4 açı -> 34..37)
BACAK_IDX = list(range(26, 34))
ACI_IDX = list(range(34, 38))
ORAN_IDX = 38   # kutu oranı
