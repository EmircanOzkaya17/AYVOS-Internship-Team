"""
====================================================================
 run.py — YOLOv11-Pose ile Koşan İnsan Tespiti
====================================================================
Boru hattı (her kişi / her kare) — pre_procesing.py DEĞİŞTİRİLMEDEN kullanılır:

  YOLOv11-pose  →  düşük güvenli keypoint'leri NaN'la (mask_invisible)
                →  One-Euro filtresi (piksel uzayında titreşim giderme)
                →  PoseNormalizer: 6 kemikten ölçek adayı → MEDYAN → normalize
                →  ölçekten bağımsız yürüyüş/koşu öznitelikleri
                →  zaman penceresinde ritim (FFT) + genlik analizi
                →  histerezisli 3 durumlu karar: Duruyor / Yuruyor / KOSUYOR

--------------------------------------------------------------------
NEDEN 3 DURUM?
--------------------------------------------------------------------
"Koşuyor mu?" sorusunun zor kısmı hareketi tespit etmek değil, koşuyu
YÜRÜMEDEN ayırmaktır. Hızlı yürüyen biri de ritmik, hızlı ve büyük
genlikli hareket üretir. Bu yüzden önce "ayak ritmi var mı" kapısı
geçilir, sonra koşu-yürüme ayrımı ayrı bir puanla yapılır. İkisini tek
eşiğe sıkıştırmak, hızlı yürüyeni koşucu ilan eder.

--------------------------------------------------------------------
KOŞUYU YÜRÜMEDEN AYIRAN SİNYALLER
--------------------------------------------------------------------
1) UÇUŞ FAZI (en güçlü kanıt, tanımlayıcı fark):
   Yürümede her an EN AZ BİR ayak yerdedir; koşuda iki ayağın da havada
   olduğu bir faz vardır. Ölçüm: "alçak ayak yüksekliği" =
   max(sol_ayak_y, sağ_ayak_y) — yani o an daha AŞAĞIDA olan ayak.
   Yürümede bu değer neredeyse sabittir (basan ayak hep aynı seviyede);
   koşuda uçuş fazında ikisi de yukarı çekildiği için salınır.
   Kalça merkezine göre ölçüldüğü için kamera hareketinden bağımsızdır.

2) DİZ BÜKÜLME AÇIKLIĞI: yürümede ~40-60 derece, koşuda topuk kalçaya
   yaklaştığı için 90-130 derece. Ölçekten VE kamera dönüşünden bağımsız.

3) ADIM FREKANSI: yürüme ~90-120 adım/dk, koşu ~150-190 adım/dk.
   Tek başına yeterli değildir (hızlı yürüme örtüşür), oy olarak katılır.

4) DİRSEK AÇISI: koşuda kollar ~90 derece bükülü pompalanır, yürümede
   ~150-170 derece ile neredeyse düzdür. Bacaklardan BAĞIMSIZ bir kanıt
   olduğu için bacakların kapandığı kalabalık sahnelerde değerlidir.

5) KALÇA DİKEY SALINIMI: koşudaki sıçrama, kalça merkezini gövde
   biriminde belirgin şekilde zıplatır. (Kamera sarsıntısına duyarlı,
   düşük ağırlıklı oy.)

AYAKLAR GÖRÜNMEDİĞİNDE (kadraj dışı, kalabalık, uzun çim):
   Ayak bilekleri kaybolunca YALNIZ ayak sinyalleri değil, DİZ AÇISI da
   ölür — çünkü diz açısı kalça-diz-ayak üçlüsünden hesaplanır. Bu çok
   yaygın bir durum olduğu için diz seviyesinden çalışan yedekler var:
     • diz yatay farkı  → adım ritmi ve frekansı (kapı sinyali)
     • diz yükselişi    → "alçak diz" seviyesinin salınımı; koşuda dizler
                          yükseğe çekildiği için uçuş fazının vekilidir
     • uyluk açıklığı   → omuz-kalça-diz açısının salınımı
   Bunlar sadece omuz, kalça ve diz gerektirir.

Hiçbir sinyal tek başına belirleyici değildir; ağırlıklı puan toplanır
ve RUN_SCORE_MIN eşiği aranır. Böylece tek bir sinyalin bozulduğu
durumda (ör. ayaklar kadraj dışı) karar çökmez.

Gereksinimler:
    pip install ultralytics opencv-python
    (GPU için torch'un CUDA destekli sürümü)
    pre_procesing.py bu dosyayla AYNI klasörde olmalı.

Kullanım:
    python run.py           # çıkmak için görüntü penceresinde 'q'
====================================================================
"""

# ====================================================================
# 1) PARAMETRELER
# ====================================================================

# --- Model ve giriş kaynağı ---
MODEL_PATH = "yolo11n-pose.pt"   # yolo11 n/s/m/l/x -pose.pt (n=hızlı ... x=doğru)
SOURCE     = "assets/07_pose_estimation/futbol_match.mp4"   # "0" = webcam | "video.mp4" | RTSP adresi
DEVICE     = "auto"           # "auto" | "cpu" | "0" (ilk GPU) | "cuda" | "mps"
USE_HALF   = True                # GPU'da FP16 ile hızlandır

# --- Tespit / takip ---
CONF_THRESHOLD = 0.5             # kişi tespiti güven eşiği
IOU_THRESHOLD  = 0.5             # NMS IoU eşiği
TRACKER        = "bytetrack.yaml"   # "bytetrack.yaml" | "botsort.yaml"
KPT_CONF_THR   = 0.35            # keypoint'e güvenmek için min. güven

# --- Ön işleme (pre_procesing.py) ---
ALIGN_MODE   = "body"    # "body": kamera yalpasına bağışık (elde/drone kamera)
                         # "image": görüntü eksenleri (sabit tripod kamera)
SCALE_ALPHA  = 0.25      # ölçek EMA katsayısı (küçük = daha kararlı, daha yavaş)
MIN_BONES    = 2         # ölçek en az kaç kemikten gelmeli (güvenilirlik kapısı)
SMOOTH_SPACE = "pixel"   # One-Euro nerede uygulansın: "pixel" | "norm" | "both"
OE_MIN_CUTOFF = 1.5      # koşuda hareket hızlı: gecikmeyi azaltmak için yüksek
OE_BETA       = 0.03     # büyük = hızlı harekette daha az gecikme
OE_GAP_RESET  = 0.4      # bu süreden uzun kaybolan eklemin filtresi sıfırlanır (sn)

# --- Adım ritmi kapısı (önce "ayak hareketi var mı?") ---
WINDOW_SEC      = 1.6    # analiz penceresi (sn). Koşu döngüsü hızlı olduğundan
                         # yürüyüşe göre kısa tutulur -> daha hızlı tepki.
MIN_SAMPLES     = 14     # karar için gereken min. örnek sayısı
MIN_SPAN_SEC    = 0.9    # karar için gereken min. gözlem süresi (sn)
GAIT_FMIN       = 0.4    # adım döngüsü alt frekansı (Hz)
GAIT_FMAX       = 3.0    # üst frekans (Hz) — sprint için yürüyüşe göre yükseltildi
PERIODICITY_MIN = 0.10   # ritim gücü eşiği (bant tepesi / toplam spektrum)
FFT_PAD         = 4      # FFT sıfır dolgu katı — adım frekansı çözünürlüğü
SCISSOR_AMP_MIN = 0.25   # ayak yatay farkı genliği (gövde boyu birimi)
ANKDY_AMP_MIN   = 0.10   # ayak dikey farkı genliği (gövde boyu birimi)
KNEESC_AMP_MIN  = 0.30   # DİZ yatay farkı genliği — ayaklar görünmediğinde yedek
KNEE_RANGE_MIN  = 15.0   # diz açısı salınımı (derece)
HIP_RANGE_MIN   = 12.0   # uyluk açıklığı (derece) — ayaklar görünmediğinde yedek

# --- Koşu ayırt edici eşikleri (puan tablosu) ---
FLIGHT_AMP_MIN   = 0.25   # uçuş fazı: alçak ayak yüksekliği salınımı  [+3 puan]
RUN_KNEE_RANGE   = 60.0   # diz açısı salınımı, derece                  [+2 puan]
RUN_KNEE_DEEP    = 95.0   # en derin diz bükülmesi bunun ALTINA inmeli  [+1 puan]
RUN_HIGHKNEE_MIN = 0.13   # diz yükselişi — ayaklar gizliyken uçuş vekili [+1 puan]
RUN_HIP_RANGE    = 32.0   # uyluk açıklığı, derece                      [+1 puan]
RUN_CADENCE_MIN  = 140.0  # adım/dakika                                 [+1 puan]
RUN_ELBOW_MAX    = 120.0  # dirsek açısı medyanı, derece (koşuda ~90)   [+1 puan]
RUN_HIPBOB_MIN   = 0.10   # kalça dikey salınımı (gövde birimi)         [+1 puan]
RUN_SPEED_MIN    = 1.20   # kalça hızı (gövde-boyu/saniye)              [+1 puan]
RUN_SCORE_MIN    = 4      # koşu kararı için gereken toplam puan (maks 11)
SPEED_VOTE       = False  # True: hız da oy verir. Sabit kamerada faydalı,
                          #   kamera hareketliyse yanıltıcı -> False bırakın.

# --- Histerezis (etiketin kare kare zıplamasını engeller) ---
ENTER_RUN   = 4          # "Kosuyor"a geçmek için üst üste kare
ENTER_WALK  = 5          # "Yuruyor"a geçmek için üst üste kare
ENTER_STOP  = 10         # "Duruyor"a dönmek için üst üste kare
LEG_VIS_MIN = 0.30       # Penceredeki karelerin en az bu oranında BİR bacak
                         # sinyali okunabilmeli. Aksi halde karar "Duruyor"
                         # değil "Analiz..." olur: bacak hakkında hiç bilgi
                         # yokken "duruyor" demek yanlış bir İDDİA olurdu,
                         # oysa belirsizliği bildirmek dürüst davranıştır.
TRACK_MAX_AGE = 45       # bu kadar kare görülmeyen kişinin durumu silinir

# --- Görselleştirme / çıktı ---
SHOW_WINDOW   = False        # canlı görüntü penceresi (True yaparsan izlerken görürsün)
DRAW_SKELETON = True         # iskelet + keypoint çiz (yumuşatılmış konumlardan)
DRAW_DEBUG    = True         # kutu altına öznitelik değerlerini yaz
ONLY_RUNNERS  = False        # True: sadece koşanları çiz (kalabalık sahnede sade)
SAVE_OUTPUT   = True         # işlenmiş videoyu kaydet
OUTPUT_PATH   = "results/07_pose_estimation/futbol_match_pozisyon.mp4"

# --- Pozisyon süresi loglama (görev 16) ---
LOG_CSV  = "results/07_pose_estimation/futbol_match_pozisyon_log.csv"
LOG_JSON = "results/07_pose_estimation/futbol_match_pozisyon_ozet.json"
VERBOSE       = False        # Ultralytics kare-kare logları


# ====================================================================
# 2) İçe aktarmalar
# ====================================================================
import csv
import json
import time
from collections import deque

import cv2
import numpy as np

from pre_procesing import (
    K, PoseNormalizer, OneEuroFilter, gait_angles, joint_angle, mask_invisible,
)

# torch / ultralytics BİLEREK main() içinde import edilir:
# böylece bu modül (ve koşu mantığı) model kurulu olmadan da
# import edilip sentetik veriyle test edilebilir.


# ====================================================================
# 3) Çizim sabitleri
# ====================================================================
SKELETON = [
    ("nose", "l_eye"), ("nose", "r_eye"), ("l_eye", "l_ear"), ("r_eye", "r_ear"),
    ("l_sho", "r_sho"),
    ("l_sho", "l_elb"), ("l_elb", "l_wri"), ("r_sho", "r_elb"), ("r_elb", "r_wri"),
    ("l_sho", "l_hip"), ("r_sho", "r_hip"), ("l_hip", "r_hip"),
    ("l_hip", "l_kne"), ("l_kne", "l_ank"), ("r_hip", "r_kne"), ("r_kne", "r_ank"),
]
SKELETON_IDX = [(K[a], K[b]) for a, b in SKELETON]

COLOR_RUN     = (0, 0, 235)      # koşuyor        -> kırmızı
COLOR_WALK    = (0, 200, 0)      # yürüyor        -> yeşil
COLOR_STATIC  = (0, 140, 255)    # duruyor        -> turuncu
COLOR_UNKNOWN = (150, 150, 150)  # veri toplanıyor -> gri
COLOR_KPT     = (0, 255, 255)

# OpenCV varsayılan fontu Türkçe karakter basamaz -> ASCII etiketler
STATUS_RUN, STATUS_WALK = "KOSUYOR", "Yuruyor"
STATUS_STATIC, STATUS_UNKNOWN = "Duruyor", "Analiz..."

STATE_COLOR = {
    STATUS_RUN: COLOR_RUN, STATUS_WALK: COLOR_WALK,
    STATUS_STATIC: COLOR_STATIC, STATUS_UNKNOWN: COLOR_UNKNOWN,
}


# ====================================================================
# 4) Sinyal işleme yardımcıları
# ====================================================================
def _resample(sig, ts, n=None):
    """Düzensiz aralıklı ve NaN içeren sinyali düzgün zaman ızgarasına taşır.
    FFT düzgün örnekleme varsayar; kare düşmesi olan webcam'de bu şart."""
    sig = np.asarray(sig, dtype=float)
    ts = np.asarray(ts, dtype=float)
    ok = np.isfinite(sig)
    if int(ok.sum()) < 4 or ts[-1] - ts[0] < 1e-6:
        return None, 0.0
    n = int(n or sig.size)
    grid = np.linspace(ts[0], ts[-1], n)
    y = np.interp(grid, ts[ok], sig[ok])
    fps = (n - 1) / (ts[-1] - ts[0])
    return y, float(fps)


def _detrend(y):
    """Doğrusal eğilimi çıkarır. Kişi dönerken/kayarken oluşan yavaş kayma
    genliği şişirir; ritim analizinden önce temizlenmeli."""
    n = y.size
    if n < 3:
        return y - y.mean()
    t = np.arange(n, dtype=float)
    a, b = np.polyfit(t, y, 1)
    return y - (a * t + b)


def _amp(y, lo=10, hi=90):
    """Gürbüz tepe-tepe genliği (yüzdelik farkı) — tek aykırı örnek şişirmez."""
    if y is None or y.size < 3:
        return 0.0
    return float(np.percentile(y, hi) - np.percentile(y, lo))


def _dominant_freq(y, fps, fmin, fmax):
    """Yürüyüş/koşu bandındaki baskın frekans (Hz) ve ritim gücü (0-1).
    Ritim gücü = bant tepesinin toplam spektruma oranı; rastgele
    sallanma ile düzenli adım döngüsünü ayırt eden şey budur.

    ÖNEMLİ — çözünürlük: 1.6 sn'lik pencerede ham FFT bin aralığı ~0.6 Hz'dir,
    yani tepe okuması adım frekansını 75 adım/dk'lık basamaklara yuvarlar ve
    kadans oyu anlamsızlaşır. İki düzeltme uygulanır:
      1) FFT_PAD kat sıfır dolgu -> spektrum ara noktalarda örneklenir
      2) tepe bininin komşularına parabol oturtma -> alt-bin çözünürlük
    Koşu bandında (1.4-2.0 Hz) sonuç pratikte hatasızdır. Yavaş yürümede
    (<1 Hz) pencereye 1.5 döngü sığdığı için kadans bir miktar DÜŞÜK okunur;
    bu güvenli yöndür (koşu oyunu yanlışlıkla tetiklemez). Yavaş kadansı da
    hassas ölçmek gerekirse WINDOW_SEC ~2.5 sn yapılmalıdır.

    Ritim gücü dolgu katıyla çarpılarak düzeltilir: dolgu spektrumu ara
    noktalarla doldurduğu için toplam yaklaşık FFT_PAD katına çıkar."""
    if y is None or y.size < 8 or fps <= 0:
        return 0.0, 0.0
    x = _detrend(y) * np.hanning(y.size)
    n_fft = y.size * FFT_PAD
    spec = np.abs(np.fft.rfft(x, n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fps)
    band = np.where((freqs >= fmin) & (freqs <= fmax))[0]
    if band.size == 0:
        return 0.0, 0.0
    tot = float(spec[1:].sum()) + 1e-9      # DC bileşenini say(ma)
    k = int(band[int(np.argmax(spec[band]))])
    df = freqs[1] - freqs[0] if freqs.size > 1 else 0.0

    delta = 0.0
    if 0 < k < spec.size - 1:               # tepe kenarda değilse interpole et
        a, b, c = spec[k - 1], spec[k], spec[k + 1]
        den = a - 2.0 * b + c
        if abs(den) > 1e-12:
            delta = float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
    f = float(np.clip(freqs[k] + delta * df, fmin, fmax))
    return f, float(spec[k] / tot) * FFT_PAD


def _nanmed(vals, default=0.0):
    a = np.asarray([v for v in vals if np.isfinite(v)], dtype=float)
    return float(np.median(a)) if a.size else default


def _pct(vals, q, default=np.nan):
    a = np.asarray([v for v in np.asarray(vals, float).ravel()
                    if np.isfinite(v)], dtype=float)
    return float(np.percentile(a, q)) if a.size else default


def _lower_of(a, b):
    """İki ayaktan görüntüde daha AŞAĞIDA olanın y'si (y aşağı doğru artar).
    Biri görünmüyorsa diğerini kullanır; ikisi de yoksa NaN."""
    va, vb = np.isfinite(a), np.isfinite(b)
    if va and vb:
        return float(max(a, b))
    if va:
        return float(a)
    if vb:
        return float(b)
    return np.nan


# ====================================================================
# 5) Kişi başına durum + koşu/yürüme kararı
# ====================================================================
class PersonTrack:
    """Tek bir track_id için ön işleme durumu, öznitelik geçmişi ve karar."""

    BUF = 256   # zamana göre kırpıldığı için cömert tutulabilir

    def __init__(self, track_id):
        self.id = track_id
        self.normalizer = PoseNormalizer(conf_thr=KPT_CONF_THR,
                                         scale_alpha=SCALE_ALPHA,
                                         align=ALIGN_MODE)
        self.f_px = OneEuroFilter(OE_MIN_CUTOFF, OE_BETA, gap_reset=OE_GAP_RESET)
        self.f_nm = OneEuroFilter(OE_MIN_CUTOFF, OE_BETA, gap_reset=OE_GAP_RESET)

        self.t = deque(maxlen=self.BUF)          # zaman damgaları (sn)
        self.scissor = deque(maxlen=self.BUF)    # ayaklar: işaretli yatay fark
        self.ank_dy = deque(maxlen=self.BUF)     # ayaklar: işaretli dikey fark
        self.low_ank = deque(maxlen=self.BUF)    # ALÇAK ayağın yüksekliği (uçuş fazı)
        self.kne_sc = deque(maxlen=self.BUF)     # dizler: işaretli yatay fark (yedek)
        self.low_kne = deque(maxlen=self.BUF)    # ALÇAK dizin yüksekliği (yedek)
        self.knee_l = deque(maxlen=self.BUF)
        self.knee_r = deque(maxlen=self.BUF)
        self.hip_l = deque(maxlen=self.BUF)      # uyluk açısı (omuz-kalça-diz)
        self.hip_r = deque(maxlen=self.BUF)
        self.elbow = deque(maxlen=self.BUF)      # dirsek açısı (kol pompalama)
        self.hip_y = deque(maxlen=self.BUF)      # kalça dikey konumu (gövde birimi)
        self.speed = deque(maxlen=self.BUF)      # gövde-boyu / saniye

        self.prev_origin = None
        self.prev_t = None
        self.xy_draw = None                      # çizim için yumuşatılmış pikseller

        self.state = STATUS_UNKNOWN
        self.pending = STATUS_UNKNOWN
        self.count = 0
        self.last_seen = 0
        self.info = {"f": 0.0, "p": 0.0, "flight": 0.0, "hiknee": 0.0,
                     "knee": 0.0, "deep": np.nan, "hip": 0.0, "elb": np.nan,
                     "bob": 0.0, "v": 0.0, "score": 0}

        # görev 16: durum başına toplam süre + durum geçiş geçmişi
        self.durations = {STATUS_RUN: 0.0, STATUS_WALK: 0.0,
                          STATUS_STATIC: 0.0, STATUS_UNKNOWN: 0.0}
        self.history = []      # [durum, baslangic_sn, bitis_sn]
        self.last_t = None

    # ---------------- kare güncellemesi ----------------
    def update(self, xy_raw, conf, bbox_h, t, frame_idx):
        self.last_seen = frame_idx

        # 0) zaman GERİ giderse (video başa sardı, kaynak yeniden açıldı)
        #    geçmiş anlamsızlaşır: pencere seçimi ve FFT bozulur -> sıfırla.
        if self.t and t < self.t[-1]:
            self.__init__(self.id)
            self.last_seen = frame_idx

        # 1) görünmeyen eklemleri NaN yap -> One-Euro onları atlar,
        #    (0,0) sahte konumları sinyale sızmaz
        xy = mask_invisible(xy_raw, conf, KPT_CONF_THR)

        # 2) piksel uzayında One-Euro (ölçek kestirimini de kararlı yapar)
        if SMOOTH_SPACE in ("pixel", "both"):
            xy = self.f_px(xy, t)
        self.xy_draw = xy

        # 3) 6 kemik → ölçek adayları → medyan → normalize
        out = self.normalizer(xy, conf, bbox_h)
        if out is None or out["n_bones"] < MIN_BONES:
            return
        nm, origin, scale = out["norm"], out["origin"], out["scale"]

        # 4) istenirse normalize uzayda ikinci bir yumuşatma
        if SMOOTH_SPACE in ("norm", "both"):
            nm = self.f_nm(nm, t)

        # --- öznitelikler (hepsi gövde boyu biriminde / derece) ---
        yl, yr = nm[K["l_ank"], 1], nm[K["r_ank"], 1]
        scissor = float(nm[K["l_ank"], 0] - nm[K["r_ank"], 0])
        ank_dy = float(yl - yr)
        low_ank = _lower_of(yl, yr)      # UÇUŞ FAZI sinyali

        # diz seviyesi yedekleri: ayaklar görünmese de çalışır
        kyl, kyr = nm[K["l_kne"], 1], nm[K["r_kne"], 1]
        kne_sc = float(nm[K["l_kne"], 0] - nm[K["r_kne"], 0])
        low_kne = _lower_of(kyl, kyr)    # koşuda dizler yükselir -> salınır

        ang = gait_angles(xy, conf, KPT_CONF_THR)
        elb = _nanmed([joint_angle(xy, conf, "l_sho", "l_elb", "l_wri", KPT_CONF_THR),
                       joint_angle(xy, conf, "r_sho", "r_elb", "r_wri", KPT_CONF_THR)],
                      np.nan)

        # kalça merkezinin dikey konumu ve hızı, gövde boyuna göre normalize
        hip_y = float(origin[1] / scale)
        v = np.nan
        if self.prev_origin is not None and self.prev_t is not None:
            dt = t - self.prev_t
            if dt > 1e-3:
                v = float(np.linalg.norm(origin - self.prev_origin) / scale / dt)
        self.prev_origin, self.prev_t = origin, t

        self.t.append(t)
        self.scissor.append(scissor)
        self.ank_dy.append(ank_dy)
        self.low_ank.append(low_ank)
        self.kne_sc.append(kne_sc)
        self.low_kne.append(low_kne)
        self.knee_l.append(ang["knee_l"])
        self.knee_r.append(ang["knee_r"])
        self.hip_l.append(ang["hip_l"])
        self.hip_r.append(ang["hip_r"])
        self.elbow.append(elb)
        self.hip_y.append(hip_y)
        self.speed.append(v)

    # ---------------- pencere ----------------
    def _window(self):
        """Son WINDOW_SEC saniyelik dilimi döndürür."""
        if len(self.t) < MIN_SAMPLES:
            return None
        ts = np.asarray(self.t, dtype=float)
        m = ts >= ts[-1] - WINDOW_SEC
        if int(m.sum()) < MIN_SAMPLES or ts[-1] - ts[m][0] < MIN_SPAN_SEC:
            return None
        arr = lambda d: np.asarray(d, dtype=float)[m]
        return (ts[m], arr(self.scissor), arr(self.ank_dy), arr(self.low_ank),
                arr(self.kne_sc), arr(self.low_kne),
                arr(self.knee_l), arr(self.knee_r),
                arr(self.hip_l), arr(self.hip_r), arr(self.elbow),
                arr(self.hip_y), arr(self.speed))

    # ---------------- karar ----------------
    def decide(self):
        w = self._window()
        if w is None:
            return self.state, STATE_COLOR[self.state]
        ts, sc, dy, low, ksc, klow, kl, kr, hl, hr, el, hy, sp = w

        def rhythm_of(sig, detrended=True):
            """Bir sinyalin (genlik, frekans, ritim gücü) üçlüsü."""
            y, fs = _resample(sig, ts)
            if y is None:
                return 0.0, 0.0, 0.0
            f, p = _dominant_freq(y, fs, GAIT_FMIN, GAIT_FMAX)
            return _amp(_detrend(y) if detrended else y), f, p

        # ================= A) ADIM RİTMİ KAPISI =================
        # "Bu kişi bacaklarıyla ritmik hareket ediyor mu?"
        amp_sc, f_sc, p_sc = rhythm_of(sc)      # ayak yatay farkı
        amp_dy, f_dy, p_dy = rhythm_of(dy)      # ayak dikey farkı
        amp_ks, f_ks, p_ks = rhythm_of(ksc)     # DİZ yatay farkı (yedek)

        # diz açısı: iki bacaktan ritmi güçlü olanı
        knee_range, p_kn, f_kn = 0.0, 0.0, 0.0
        for k in (kl, kr):
            a_i, f_i, p_i = rhythm_of(k, detrended=False)
            knee_range = max(knee_range, a_i)
            if p_i > p_kn:
                f_kn, p_kn = f_i, p_i

        # uyluk açısı (omuz-kalça-diz): ayak görünmese de çalışan yedek
        hip_range, p_hp, f_hp = 0.0, 0.0, 0.0
        for h in (hl, hr):
            a_i, f_i, p_i = rhythm_of(h, detrended=False)
            hip_range = max(hip_range, a_i)
            if p_i > p_hp:
                f_hp, p_hp = f_i, p_i

        rhythm = max(p_sc, p_dy, p_ks, p_kn, p_hp) >= PERIODICITY_MIN
        limb = (amp_sc >= SCISSOR_AMP_MIN or amp_dy >= ANKDY_AMP_MIN
                or amp_ks >= KNEESC_AMP_MIN or knee_range >= KNEE_RANGE_MIN
                or hip_range >= HIP_RANGE_MIN)
        gait = rhythm and limb

        # Bacak sinyallerinin hiçbiri okunamıyorsa (ayaklar VE dizler kapalı)
        # "yürümüyor" sonucu çıkarılamaz — sadece bilinmiyordur.
        leg_seen = float(np.mean(np.isfinite(sc) | np.isfinite(ksc)
                                 | np.isfinite(kl) | np.isfinite(kr)
                                 | np.isfinite(hl) | np.isfinite(hr)))
        legs_blind = leg_seen < LEG_VIS_MIN

        # Adım frekansı: en güçlü ritme sahip sinyalden okunur.
        # DİKKAT — frekans katlanması:
        #   • işaretli sinyaller (ayak/diz yatay-dikey farkı) tam adım
        #     döngüsünde işaret değiştirir  -> doğrudan f
        #   • diz açısı her bacakta döngü başına bir kez bükülüp açılır -> f
        #   • uyluk açısı İŞARETSİZdir (uyluk ileri de geri de gitse açı
        #     büyür), bu yüzden 2f'te tepe verir -> ikiye bölünmeli
        cands = [(p_sc, f_sc), (p_dy, f_dy), (p_ks, f_ks),
                 (p_kn, f_kn), (p_hp, f_hp / 2.0)]
        f_use = max(cands)[1]
        cadence = f_use * 2.0 * 60.0        # bir döngü = 2 adım

        # ================= B) KOŞU AYRIMI =================
        # 1) UÇUŞ FAZI — en güçlü kanıt.
        #    Yürümede basan ayak hep aynı seviyededir; koşuda iki ayak da
        #    havalandığı için "alçak ayak" seviyesi salınır.
        y_lo, _ = _resample(low, ts)
        flight = _amp(_detrend(y_lo)) if y_lo is not None else 0.0

        # 1b) Uçuş VEKİLİ: ayaklar görünmüyorsa "alçak diz" seviyesinin
        #     salınımı. Koşuda dizler yükseğe çekilir, yürümede taşıyıcı
        #     bacak dik kaldığı için bu seviye neredeyse sabittir.
        y_lk, _ = _resample(klow, ts)
        hiknee = _amp(_detrend(y_lk)) if y_lk is not None else 0.0

        # 2) Diz: en derin bükülme (5. yüzdelik = aykırı kareye dayanıklı "min")
        deep = _pct(np.concatenate([kl, kr]), 5)

        # 3) Dirsek: koşuda ~90 derece bükülü, yürümede ~160 derece düz
        elb_med = _nanmed(el, np.nan)

        # 4) Kalça dikey salınımı (sıçrama)
        y_hy, _ = _resample(hy, ts)
        bob = _amp(_detrend(y_hy)) if y_hy is not None else 0.0

        # 5) Yatay hız
        v = _nanmed(sp, 0.0)

        score = 0
        if flight >= FLIGHT_AMP_MIN:
            score += 3                       # tanımlayıcı fark -> en ağır oy
        if knee_range >= RUN_KNEE_RANGE:
            score += 2
        if np.isfinite(deep) and deep <= RUN_KNEE_DEEP:
            score += 1
        if hiknee >= RUN_HIGHKNEE_MIN:
            score += 1
        if hip_range >= RUN_HIP_RANGE:
            score += 1
        if cadence >= RUN_CADENCE_MIN:
            score += 1
        if np.isfinite(elb_med) and elb_med <= RUN_ELBOW_MAX:
            score += 1
        if bob >= RUN_HIPBOB_MIN:
            score += 1
        if SPEED_VOTE and v >= RUN_SPEED_MIN:
            score += 1
        running = gait and score >= RUN_SCORE_MIN

        self.info = {"f": f_use, "p": max(p_sc, p_dy, p_ks, p_kn, p_hp),
                     "flight": flight, "hiknee": hiknee, "knee": knee_range,
                     "deep": deep, "hip": hip_range, "elb": elb_med,
                     "bob": bob, "v": v, "score": score}

        # ================= C) HİSTEREZİS =================
        if legs_blind:
            target = STATUS_UNKNOWN
        else:
            target = STATUS_RUN if running else (STATUS_WALK if gait
                                                 else STATUS_STATIC)
        if target == self.pending:
            self.count += 1
        else:
            self.pending, self.count = target, 1

        need = {STATUS_RUN: ENTER_RUN, STATUS_WALK: ENTER_WALK,
                STATUS_STATIC: ENTER_STOP, STATUS_UNKNOWN: ENTER_STOP}[target]
        if self.count >= need:
            self.state = target
        return self.state, STATE_COLOR[self.state]

    @property
    def cadence(self):
        """Adım/dakika. Sinyalin bir periyodu = 2 adım."""
        return self.info["f"] * 2.0 * 60.0

    def log_state(self, t):
        """Görev 16: mevcut durumda geçen süreyi biriktirir ve
        durum değişimlerini (geçmiş) kaydeder."""
        if self.last_t is not None:
            self.durations[self.state] += max(0.0, t - self.last_t)
        if not self.history or self.history[-1][0] != self.state:
            self.history.append([self.state, t, t])   # yeni durum dilimi
        else:
            self.history[-1][2] = t                   # mevcut dilimi uzat
        self.last_t = t


# ====================================================================
# 6) Çizim
# ====================================================================
def draw_person(frame, track, bbox, status, color):
    x1, y1, x2, y2 = (int(v) for v in bbox)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color,
                  3 if status == STATUS_RUN else 2)

    xy = track.xy_draw
    if DRAW_SKELETON and xy is not None:
        for a, b in SKELETON_IDX:
            pa, pb = xy[a], xy[b]
            if np.all(np.isfinite(pa)) and np.all(np.isfinite(pb)):
                cv2.line(frame, (int(pa[0]), int(pa[1])),
                         (int(pb[0]), int(pb[1])), color, 2)
        for p in xy:
            if np.all(np.isfinite(p)):
                cv2.circle(frame, (int(p[0]), int(p[1])), 3, COLOR_KPT, -1)

    label = f"ID {track.id} | {status}"
    if status in (STATUS_RUN, STATUS_WALK):
        label += f" | {track.cadence:.0f} adim/dk"
    # görev 17: kişinin o ana kadarki yürüme/koşma süresi kutunun yanında
    label += (f" | Kosu {track.durations[STATUS_RUN]:.0f}s"
              f" Yuru {track.durations[STATUS_WALK]:.0f}s")
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
    cv2.putText(frame, label, (x1 + 3, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255)
                if status == STATUS_RUN else (0, 0, 0), 2, cv2.LINE_AA)

    if DRAW_DEBUG:
        i = track.info
        dbg = (f"ucus={i['flight']:.2f} dizyuk={i['hiknee']:.2f} "
               f"diz={i['knee']:.0f} derin={i['deep']:.0f} "
               f"uyluk={i['hip']:.0f} dirsek={i['elb']:.0f} "
               f"zipl={i['bob']:.2f} v={i['v']:.2f}")
        cv2.putText(frame, dbg, (x1, min(y2 + 16, frame.shape[0] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)


# ====================================================================
# 7) Cihaz ve zaman kaynağı
# ====================================================================
def select_device(pref, torch):
    """'auto' ise sırasıyla CUDA -> MPS -> CPU seçer."""
    if pref != "auto":
        return pref
    if torch.cuda.is_available():
        return 0
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def probe_fps(source):
    """Video dosyasının nominal FPS'i (webcam/stream için None)."""
    try:
        cap = cv2.VideoCapture(source)
        fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0.0
        cap.release()
        return float(fps) if 1.0 < fps < 240.0 else None
    except Exception:
        return None


class TimeSource:
    """Öznitelikler ZAMAN tabanlı olduğu için doğru saat kritiktir.
    Dosya  → her kare işlendiğinden kare_no / fps doğrudur.
    Webcam → yavaş çıkarımda kareler DÜŞER, bu yüzden duvar saati doğrudur.

    Koşu tespitinde bu daha da kritik: adım frekansı yanlış ölçeklenirse
    koşucu yürüyor sanılır (ya da tersi)."""

    def __init__(self, source):
        is_stream = isinstance(source, int) or \
            str(source).lower().startswith(("rtsp", "http", "udp", "tcp"))
        self.fps = None if is_stream else probe_fps(source)
        self.n = 0
        self.t0 = time.perf_counter()

    def __call__(self):
        self.n += 1
        if self.fps:
            return self.n / self.fps
        return time.perf_counter() - self.t0


# ====================================================================
# 8) Ana döngü
# ====================================================================
def main():
    import torch
    from ultralytics import YOLO

    device = select_device(DEVICE, torch)
    is_cuda = torch.cuda.is_available() and str(device) not in ("cpu", "mps")
    print(f"[BILGI] Cihaz: {device} | FP16: {USE_HALF and is_cuda} | "
          f"hizalama: {ALIGN_MODE}")

    model = YOLO(MODEL_PATH)
    source = int(SOURCE) if str(SOURCE).isdigit() else SOURCE
    clock = TimeSource(source)
    print(f"[BILGI] Zaman kaynagi: "
          f"{'video fps=' + str(clock.fps) if clock.fps else 'duvar saati'}")

    results = model.track(
        source=source, stream=True, persist=True,
        conf=CONF_THRESHOLD, iou=IOU_THRESHOLD, tracker=TRACKER,
        device=device, half=(USE_HALF and is_cuda),
        classes=[0], verbose=VERBOSE,
    )

    tracks = {}
    arsiv = {}      # görev 16: silinen izlerin logu kaybolmasın
    writer = None
    frame_idx = 0
    t_disp = cv2.getTickCount()

    for r in results:
        frame = r.orig_img.copy()
        frame_idx += 1
        t = clock()

        boxes, kpts = r.boxes, r.keypoints
        if boxes is not None and kpts is not None and boxes.id is not None:
            ids = boxes.id.int().cpu().numpy()
            xyxy = boxes.xyxy.cpu().numpy()               # [N, 4]
            kxy = kpts.xy.cpu().numpy()                   # [N, 17, 2]
            kconf = (kpts.conf.cpu().numpy() if kpts.conf is not None
                     else np.ones(kxy.shape[:2], dtype=np.float32))

            for i, tid in enumerate(ids):
                tid = int(tid)
                tr = tracks.get(tid)
                if tr is None:
                    tr = tracks[tid] = PersonTrack(tid)
                bbox = xyxy[i]
                tr.update(kxy[i], kconf[i], float(bbox[3] - bbox[1]), t, frame_idx)
                status, color = tr.decide()
                tr.log_state(t)                       # görev 16: süreyi biriktir
                if ONLY_RUNNERS and status != STATUS_RUN:
                    continue
                draw_person(frame, tr, bbox, status, color)

        # eski track'leri temizle (bellek + ID geri kullanımı)
        for tid in [k for k, v in tracks.items()
                    if frame_idx - v.last_seen > TRACK_MAX_AGE]:
            arsiv[tid] = tracks.pop(tid)      # logu arşive taşı, silme

        t_now = cv2.getTickCount()
        fps_disp = cv2.getTickFrequency() / max(t_now - t_disp, 1)
        t_disp = t_now
        runners = sum(1 for v in tracks.values() if v.state == STATUS_RUN)
        walkers = sum(1 for v in tracks.values() if v.state == STATUS_WALK)
        cv2.putText(frame, f"FPS: {fps_disp:.1f} | Kosan: {runners} | "
                           f"Yuruyen: {walkers}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2, cv2.LINE_AA)

        if SAVE_OUTPUT:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(OUTPUT_PATH,
                                         cv2.VideoWriter_fourcc(*"mp4v"),
                                         clock.fps or 25, (w, h))
            writer.write(frame)

        if SHOW_WINDOW:
            frame=cv2.resize(frame, (960,960))
            cv2.imshow("YOLOv11 Pose - Kosan Insan Tespiti", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

    # ============== görev 16: CSV + JSON döküm ==============
    tum = {**arsiv, **tracks}

    # CSV: her satır bir durum dilimi (kim, hangi durum, ne zaman, ne kadar)
    with open(LOG_CSV, "w", newline="") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["id", "durum", "baslangic_sn", "bitis_sn", "sure_sn"])
        for tid in sorted(tum):
            for durum, t0, t1 in tum[tid].history:
                wcsv.writerow([tid, durum, round(t0, 2), round(t1, 2),
                               round(t1 - t0, 2)])

    # JSON: kişi başına toplam süre özeti
    ozet = {str(tid): {durum: round(sn, 2)
                       for durum, sn in tum[tid].durations.items()}
            for tid in sorted(tum)}
    with open(LOG_JSON, "w") as f:
        json.dump(ozet, f, indent=2, ensure_ascii=False)

    print(f"[BILGI] Davranış geçmişi  -> {LOG_CSV}")
    print(f"[BILGI] Süre özeti (JSON) -> {LOG_JSON}")


if __name__ == "__main__":
    main()