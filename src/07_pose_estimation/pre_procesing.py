"""
pre_procesing.py — Keypoint ön işleme çekirdeği
--------------------------------------------------------------------
Amaç: YOLOv11-pose'un ham piksel keypoint'lerini, kameraya/uzaklığa/
çözünürlüğe bağımlı OLMAYAN bir temsile çevirmek.

Temel fikir:  piksel  →  (kalça merkezine göre konum) / (gövde uzunluğu)
Böylece tüm mesafeler "gövde boyu" birimindedir; kişi kameradan 2 m de
olsa 20 m de olsa aynı sayıları üretir.

--------------------------------------------------------------------
BU SÜRÜMDEKİ REVİZYONLAR (walk.py ile birlikte çalışmak için)
--------------------------------------------------------------------
1) OneEuroFilter — kritik hata düzeltmesi:
   Eski sürümde NaN (görünmeyen eklem) geldiğinde `x_prev` NaN oluyor ve
   filtre O ELEMAN İÇİN KALICI OLARAK bozuluyordu (sonraki tüm kareler
   NaN üretiyordu). Artık görünmeyen elemanlarda filtre durumu DONDURULUR,
   çıkışa NaN yazılır, eklem geri geldiğinde durumu SIFIRDAN başlatılır
   (uzun kayıp sonrası eski konuma "yapışma" olmaz).
2) estimate_scale — aykırı kemik ayıklama:
   Sadece medyan değil; medyandan %35'ten fazla sapan adaylar (perspektif
   kısalması / yanlış keypoint) elenip medyan yeniden hesaplanır. Ayrıca
   kaç kemikten hesaplandığı (n) döndürülebilir → güvenilirlik ölçüsü.
3) PoseNormalizer — ölçek sıçraması koruması:
   Tek karelik hatalı tespitin EMA'yı kaçırmaması için ham ölçek, mevcut
   EMA'nın [1/1.6x, 1.6x] bandına kırpılır. reset() ve n_bones eklendi.
4) gait_angles() — yürüyüş analizinde kullanılan eklem açıları tek yerde.
"""

import numpy as np

__all__ = [
    "K", "BONE_TO_TORSO", "midpoint", "estimate_scale", "joint_angle",
    "torso_inclination", "gait_angles", "PoseNormalizer", "OneEuroFilter",
    "mask_invisible",
]

# --- COCO-17: YOLOv11-pose çıktısının keypoint sırası --------------
K = {
    "nose": 0,  "l_eye": 1,  "r_eye": 2,  "l_ear": 3,  "r_ear": 4,
    "l_sho": 5, "r_sho": 6,  "l_elb": 7,  "r_elb": 8,
    "l_wri": 9, "r_wri": 10, "l_hip": 11, "r_hip": 12,
    "l_kne": 13, "r_kne": 14, "l_ank": 15, "r_ank": 16,
}

# Ölçek kestirimi için kullanılan kemikler ve bunların gövde uzunluğuna
# oranı. Poz değişse de bu kemiklerin GERÇEK uzunluğu sabittir; sadece
# perspektif kısaltması (foreshortening) etkiler. Bu yüzden birden çok
# aday üretip MEDYAN alıyoruz -> kısalan/gizlenen kemikler elenir.
BONE_TO_TORSO = {
    ("l_sho", "l_hip"): 1.00,   # gövde sol kenarı  (referans)
    ("r_sho", "r_hip"): 1.00,   # gövde sağ kenarı
    ("l_sho", "r_sho"): 0.62,   # omuz genişliği
    ("l_hip", "r_hip"): 0.40,   # kalça genişliği
    ("l_hip", "l_kne"): 0.85,   # sol uyluk
    ("r_hip", "r_kne"): 0.85,   # sağ uyluk
}


def mask_invisible(xy, conf, thr=0.35):
    """Güveni düşük keypoint'leri NaN yapar.
    YOLO görünmeyen eklem için (0,0) gibi GEÇERLİ GÖRÜNEN sayılar döndürür;
    bunlar filtreye/özniteliğe girerse sahte devasa hareket üretir."""
    out = np.asarray(xy, dtype=float).copy()
    out[np.asarray(conf) < thr] = np.nan
    return out


def midpoint(xy, conf, a, b, thr=0.35):
    """İki keypoint'in orta noktası. Biri görünmüyorsa diğerini döndürür
    (güven düşürülerek), ikisi de yoksa None."""
    ia, ib = K[a], K[b]
    va = conf[ia] >= thr and np.all(np.isfinite(xy[ia]))
    vb = conf[ib] >= thr and np.all(np.isfinite(xy[ib]))
    if va and vb:
        return 0.5 * (xy[ia] + xy[ib]).astype(float), 1.0
    if va:
        return xy[ia].astype(float).copy(), 0.5
    if vb:
        return xy[ib].astype(float).copy(), 0.5
    return None, 0.0


def estimate_scale(xy, conf, thr=0.35, bbox_h=None, reject=0.35, return_n=False):
    """Kişinin piksel ölçeği ~ gövde uzunluğu.

    Neden bbox yüksekliği DEĞİL: bbox, kol kaldırma/oturma/kısmi kadraj
    ile %40'a varan oranda değişir; kemik medyanı çok daha kararlıdır.

    Yöntem: 6 kemikten ölçek adayı üret (d / oran) → medyan al →
    medyandan `reject` oranından fazla sapanları at → medyanı yenile.
    Aykırı ayıklama, perspektifle kısalmış (öne uzatılmış bacak gibi) veya
    yanlış eşleşmiş keypoint'lerin ölçeği aşağı çekmesini engeller.
    """
    cand = []
    for (a, b), ratio in BONE_TO_TORSO.items():
        ia, ib = K[a], K[b]
        if conf[ia] >= thr and conf[ib] >= thr:
            v = xy[ia] - xy[ib]
            if not np.all(np.isfinite(v)):
                continue
            d = float(np.linalg.norm(v))
            if d > 1e-3:
                cand.append(d / ratio)

    if cand:
        c = np.asarray(cand, dtype=float)
        m = float(np.median(c))
        n = int(c.size)
        if n >= 3 and m > 1e-6:
            keep = np.abs(c - m) / m <= reject
            if int(keep.sum()) >= 2:
                m = float(np.median(c[keep]))
                n = int(keep.sum())
        return (m, n) if return_n else m

    if bbox_h:                      # gövde tamamen kapalıysa son çare
        s = float(0.30 * bbox_h)
        return (s, 0) if return_n else s
    return (None, 0) if return_n else None


def joint_angle(xy, conf, a, b, c, thr=0.35):
    """b eklemindeki iç açı (derece). Görünürlük yetersizse np.nan.
    ÖNEMLİ: açı, ölçekten ve kameraya uzaklıktan bağımsızdır -> hareketli
    kamerada hayatta kalan en değerli öznitelik ailesidir."""
    ia, ib, ic = K[a], K[b], K[c]
    if min(conf[ia], conf[ib], conf[ic]) < thr:
        return np.nan
    v1, v2 = xy[ia] - xy[ib], xy[ic] - xy[ib]
    if not (np.all(np.isfinite(v1)) and np.all(np.isfinite(v2))):
        return np.nan
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return np.nan
    cosang = np.clip(float(np.dot(v1, v2)) / (n1 * n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cosang)))


def torso_inclination(xy, conf, thr=0.35):
    """Gövdenin görüntü dikeyi ile yaptığı açı (derece).
    0 = dik duruş, pozitif = sağa/öne eğik. Koşuda tipik 5–20 derece,
    sandalyeden kalkarken geçici olarak 25–40 derece tepe yapar."""
    hip, _ = midpoint(xy, conf, "l_hip", "r_hip", thr)
    sho, _ = midpoint(xy, conf, "l_sho", "r_sho", thr)
    if hip is None or sho is None:
        return np.nan
    v = sho - hip
    return float(np.degrees(np.arctan2(v[0], -v[1])))   # görüntüde yukarı = -y


def gait_angles(xy, conf, thr=0.35):
    """Yürüyüş analizinin ihtiyaç duyduğu eklem açıları (derece).

    Diz açısı yürüyüşün EN GÜVENİLİR sinyalidir: ölçek, kamera uzaklığı ve
    kamera dönmesinden tamamen bağımsızdır. Kişi kameraya doğru yürürken
    ayak bileği mesafesi görüntüde neredeyse sabit kalır ama diz açısı yine
    de 40–60 derecelik salınım yapar."""
    return {
        "knee_l": joint_angle(xy, conf, "l_hip", "l_kne", "l_ank", thr),
        "knee_r": joint_angle(xy, conf, "r_hip", "r_kne", "r_ank", thr),
        "hip_l":  joint_angle(xy, conf, "l_sho", "l_hip", "l_kne", thr),
        "hip_r":  joint_angle(xy, conf, "r_sho", "r_hip", "r_kne", thr),
    }


class PoseNormalizer:
    """Kare bazında: origin (kalça merkezi) + scale (gövde uzunluğu) +
    normalize keypoint matrisi üretir.

    scale'e EMA uygulanır çünkü tek karelik keypoint gürültüsü ölçeği
    %10-15 zıplatabilir ve bu, TÜM türev özniteliklere gürültü olarak
    yansır. Ek olarak ham ölçek, mevcut EMA'nın [1/max_jump, max_jump]
    bandına kırpılır: tek karelik hatalı iskelet EMA'yı kaçıramaz.

    align: "image" | "body"
      image → eksenler görüntü eksenleridir. Yerçekimine göre ölçüm
              (gövde eğimi) mümkündür, ama kamera YALPALARSA (roll) bozulur.
      body  → iskelet, gövde ekseni "yukarı" olacak şekilde döndürülür.
              Kamera yalpasına, dönmesine ve ölçeğine TAM bağışıktır.
              Elde/drone/araç kamerası için varsayılan bu olmalıdır.
              Yerçekimi bilgisi kaybolur; eğimi ayrıca ölçün.
    """

    def __init__(self, conf_thr=0.35, scale_alpha=0.25, align="image",
                 max_jump=1.6):
        self.conf_thr = conf_thr
        self.alpha = scale_alpha
        self.align = align
        self.max_jump = max_jump
        self.scale = None
        self.roll_cs = None      # gövde ekseninin (cos, sin) EMA'sı

    def reset(self):
        self.scale = None
        self.roll_cs = None

    def __call__(self, xy, conf, bbox_h=None):
        thr = self.conf_thr
        xy = np.asarray(xy, dtype=float)
        conf = np.asarray(conf, dtype=float)

        s_raw, n_bones = estimate_scale(xy, conf, thr, bbox_h, return_n=True)
        if s_raw is not None:
            if self.scale is None:
                self.scale = s_raw
            else:
                # tek karelik saçma ölçeği bantla sınırla, sonra EMA
                lo, hi = self.scale / self.max_jump, self.scale * self.max_jump
                s_clip = float(np.clip(s_raw, lo, hi))
                self.scale = (1 - self.alpha) * self.scale + self.alpha * s_clip
        if self.scale is None or self.scale < 1e-3:
            return None

        origin, _ = midpoint(xy, conf, "l_hip", "r_hip", thr)
        if origin is None:                       # kalça görünmüyorsa
            vis = (conf >= thr) & np.all(np.isfinite(xy), axis=1)
            if not vis.any():
                return None
            origin = xy[vis].mean(axis=0)

        norm = (xy - origin) / self.scale

        roll = 0.0
        if self.align == "body":
            sho, _ = midpoint(xy, conf, "l_sho", "r_sho", thr)
            if sho is not None:
                u = sho - origin                       # kalça → omuz vektörü
                if np.linalg.norm(u) > 1e-6:
                    phi = np.arctan2(u[0], -u[1])      # gövdenin görüntü dikeyiyle açısı
                    # Açıyı DOĞRUDAN kullanmayın: omuz/kalça keypoint gürültüsü
                    # her karede ±3-5° dönme üretir ve tüm iskelete yayılır.
                    # (cos, sin) üzerinden EMA, ±180° atlamasına da bağışıktır.
                    cs = np.array([np.cos(phi), np.sin(phi)])
                    self.roll_cs = cs if self.roll_cs is None else \
                        0.75 * self.roll_cs + 0.25 * cs
                    phi = float(np.arctan2(self.roll_cs[1], self.roll_cs[0]))
                    c, s = np.cos(phi), np.sin(phi)
                    R = np.array([[c, s], [-s, c]])    # gövdeyi "yukarı"ya çevir
                    norm = norm @ R.T
                    roll = float(np.degrees(phi))

        norm[conf < thr] = np.nan                # görünmeyeni UYDURMA
        return {"norm": norm, "origin": origin.astype(float),
                "scale": float(self.scale), "conf": conf,
                "roll_deg": roll, "n_bones": int(n_bones)}


class OneEuroFilter:
    """Keypoint titreşimini bastırır ama hızlı hareketi geciktirmez.
    EMA'nın sabit alpha'sı ya titreşimi geçirir ya da gecikme yaratır;
    One-Euro alpha'yı anlık hıza göre uyarlar. (Casiez et al., 2012)

    Öneri: min_cutoff 1.0–1.7, beta 0.007–0.05. Küçük modellerde
    (yolo11n-pose) beta'yı düşürüp min_cutoff'u azaltın.

    NaN davranışı (revize): girişte NaN olan elemanlar için filtre durumu
    DONDURULUR ve çıkışa NaN yazılır. Bir eleman `gap_reset` saniyeden uzun
    süre kayıp kaldıktan sonra geri gelirse durumu sıfırlanır — aksi halde
    filtre eski konumdan yenisine yavaşça sürünür ve sahte "hareket" üretir.

    Dizi girişleriyle çalışır: (17,2) keypoint matrisi tek çağrıda,
    eleman bazında filtrelenir.
    """

    def __init__(self, min_cutoff=1.2, beta=0.02, d_cutoff=1.0, gap_reset=0.4):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.gap_reset = gap_reset
        self.x_prev = self.dx_prev = self.t_prev = self.t_valid = None

    def reset(self):
        self.x_prev = self.dx_prev = self.t_prev = self.t_valid = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        x = np.asarray(x, dtype=float)
        valid = np.isfinite(x)

        if self.t_prev is None:                      # ilk kare
            self.x_prev = np.where(valid, x, 0.0)
            self.dx_prev = np.zeros_like(self.x_prev)
            self.t_valid = np.where(valid, t, -np.inf)
            self.t_prev = t
            return np.where(valid, x, np.nan)

        dt = max(t - self.t_prev, 1e-3)

        # uzun süredir kayıp olup geri dönen elemanlar: durumu sıfırla
        stale = valid & ((t - self.t_valid) > self.gap_reset)
        x_prev = np.where(stale, x, self.x_prev)
        dx_prev = np.where(stale, 0.0, self.dx_prev)

        dx = np.where(valid, (np.where(valid, x, x_prev) - x_prev) / dt, 0.0)
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * dx_prev

        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * np.where(valid, x, x_prev) + (1 - a) * x_prev

        # görünmeyen elemanlarda durumu DONDUR (NaN ile kirletme)
        self.x_prev = np.where(valid, x_hat, x_prev)
        self.dx_prev = np.where(valid, dx_hat, dx_prev)
        self.t_valid = np.where(valid, t, self.t_valid)
        self.t_prev = t
        return np.where(valid, x_hat, np.nan)