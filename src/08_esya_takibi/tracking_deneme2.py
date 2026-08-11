"""
tracking.py
===========
YOLOv11 + ByteTrack ile insan ve eşya (telefon, el çantası, sırt çantası, dizüstü
bilgisayar) takibi.

Mantık:
  1. Her nesne YOLOv11 ile tespit edilir, ByteTrack ile kalıcı bir ID alır.
  2. Her sınıf farklı renkte kutu ile çizilir (aynı sınıf = aynı renk).
  3. İnsan olmayan bir nesne ilk görüldüğü anda, o karedeki EN YAKIN insana
     sahiplendirilir (owner). Bu eşleşme kalıcıdır.
  4. Eşya ile sahibi arasındaki mesafe SEPARATION_DISTANCE pikselini
     SEPARATION_SECONDS saniyeden uzun süre aşarsa ekrana
     "X ID'li kişi Y ID'li eşyasını unuttu" uyarısı basılır.

Tüm parametreler .env dosyasından okunur.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # Pillow yoksa OpenCV fontuna düşülür (Türkçe karakter bozulur)
    Image = ImageDraw = ImageFont = None  # type: ignore

Box = Tuple[float, float, float, float]          # (x1, y1, x2, y2)
PersonDet = Tuple[int, Box, float]               # (track_id, box, conf)
ItemDet = Tuple[int, int, Box, float]            # (track_id, class_id, box, conf)


# ======================================================================================
# 1) .env okuma ve konfigürasyon
# ======================================================================================

def load_env_file(path: Path) -> None:
    """.env dosyasını ortam değişkenlerine yükler. python-dotenv yoksa basit parser kullanır."""
    try:
        from dotenv import load_dotenv
        load_dotenv(path, override=False)
        return
    except ImportError:
        pass

    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.split(" #")[0].strip().strip('"').strip("'")
        os.environ.setdefault(key.strip(), value)


def env_str(key: str, default: str) -> str:
    return os.getenv(key, default).strip()


def env_int(key: str, default: int) -> int:
    try:
        return int(float(env_str(key, str(default))))
    except ValueError:
        return default


def env_float(key: str, default: float) -> float:
    try:
        return float(env_str(key, str(default)))
    except ValueError:
        return default


def env_bool(key: str, default: bool) -> bool:
    return env_str(key, str(default)).lower() in ("1", "true", "yes", "y", "on", "evet")


def env_color(key: str, default: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """BGR renk: '0,255,0' formatında."""
    raw = env_str(key, "")
    if not raw:
        return default
    try:
        b, g, r = (int(v) for v in raw.split(","))
        return (b, g, r)
    except ValueError:
        return default


def env_int_list(key: str, default: Sequence[int]) -> List[int]:
    raw = env_str(key, "")
    if not raw:
        return list(default)
    return [int(v) for v in raw.replace(" ", "").split(",") if v]


@dataclass
class Config:
    # --- Model ---
    model_path: str
    device: str
    conf: float
    iou: float
    imgsz: int
    half: bool

    # --- Kaynak / çıktı ---
    source: str
    save_video: bool
    output_path: str
    show_window: bool
    window_name: str
    log_file: str

    # --- ByteTrack ---
    tracker_config: str
    tracker_autogen: bool
    track_high_thresh: float
    track_low_thresh: float
    new_track_thresh: float
    track_buffer: int
    match_thresh: float
    fuse_score: bool

    # --- Sınıflar ---
    person_class_id: int
    item_class_ids: List[int]

    # --- Sahiplik / uyarı mantığı ---
    owner_max_assign_distance: float
    separation_distance: float
    separation_seconds: float
    distance_mode: str                      # "center" | "bbox"
    owner_missing_counts_as_separation: bool
    suppress_if_any_person_near: bool
    track_memory_seconds: float
    ghost_memory_seconds: float             # İYİLEŞTİRME 3: durağan eşya hafızası süresi
    ghost_min_tenure_seconds: float         # DENEME (İYİLEŞTİRME 6): hayalet için min. konum kıdemi
    warning_banner_seconds: float
    alert_template: str
    time_source: str                        # "auto" | "video" | "wall"

    # --- Görselleştirme ---
    colors: Dict[int, Tuple[int, int, int]]
    warning_color: Tuple[int, int, int]
    box_thickness: int
    font_path: str
    font_size: int
    show_owner_line: bool
    show_hud: bool

    @property
    def all_class_ids(self) -> List[int]:
        return [self.person_class_id] + list(self.item_class_ids)

    @classmethod
    def from_env(cls) -> "Config":
        person_id = env_int("PERSON_CLASS_ID", 0)
        item_ids = env_int_list("ITEM_CLASS_IDS", [24, 26, 63, 67])

        colors: Dict[int, Tuple[int, int, int]] = {
            person_id: env_color("COLOR_PERSON", (0, 255, 0)),
            24: env_color("COLOR_BACKPACK", (0, 165, 255)),
            26: env_color("COLOR_HANDBAG", (255, 0, 255)),
            63: env_color("COLOR_LAPTOP", (0, 255, 255)),
            67: env_color("COLOR_CELLPHONE", (255, 128, 0)),
        }
        # Listede olup rengi tanımlı olmayan sınıflara otomatik renk ata
        palette = [(180, 120, 0), (0, 200, 120), (200, 0, 120), (120, 200, 0), (0, 120, 200)]
        for i, cid in enumerate(item_ids):
            colors.setdefault(cid, palette[i % len(palette)])

        return cls(
            model_path=env_str("MODEL_PATH", "yolo11x.pt"),
            device=env_str("DEVICE", ""),
            conf=env_float("CONF_THRESHOLD", 0.35),
            iou=env_float("IOU_THRESHOLD", 0.5),
            imgsz=env_int("IMG_SIZE", 640),
            half=env_bool("HALF", False),

            source=env_str("SOURCE", "assets/08_esya_takibi/source_1.mp4"),
            save_video=env_bool("SAVE_VIDEO", True),
            output_path=env_str("OUTPUT_PATH", "output/annotated.mp4"),
            show_window=env_bool("SHOW_WINDOW", True),
            window_name=env_str("WINDOW_NAME", "Esya Takip"),
            log_file=env_str("LOG_FILE", "logs/warnings.log"),

            tracker_config=env_str("TRACKER_CONFIG", "bytetrack.yaml"),
            tracker_autogen=env_bool("TRACKER_AUTOGEN", True),
            track_high_thresh=env_float("TRACK_HIGH_THRESH", 0.5),
            track_low_thresh=env_float("TRACK_LOW_THRESH", 0.1),
            new_track_thresh=env_float("NEW_TRACK_THRESH", 0.6),
            track_buffer=env_int("TRACK_BUFFER", 60),
            match_thresh=env_float("MATCH_THRESH", 0.8),
            fuse_score=env_bool("FUSE_SCORE", True),

            person_class_id=person_id,
            item_class_ids=item_ids,

            owner_max_assign_distance=env_float("OWNER_MAX_ASSIGN_DISTANCE", 250.0),
            separation_distance=env_float("SEPARATION_DISTANCE", 100.0),
            separation_seconds=env_float("SEPARATION_SECONDS", 5.0),
            distance_mode=env_str("DISTANCE_MODE", "center").lower(),
            owner_missing_counts_as_separation=env_bool("OWNER_MISSING_COUNTS_AS_SEPARATION", True),
            suppress_if_any_person_near=env_bool("SUPPRESS_IF_ANY_PERSON_NEAR", True),
            track_memory_seconds=env_float("TRACK_MEMORY_SECONDS", 300.0),
            ghost_memory_seconds=env_float("GHOST_MEMORY_SECONDS", 60.0),
            ghost_min_tenure_seconds=env_float("GHOST_MIN_TENURE_SECONDS", 1.5),
            warning_banner_seconds=env_float("WARNING_BANNER_SECONDS", 10.0),
            alert_template=env_str(
                "ALERT_TEMPLATE",
                "UYARI: {person_id} ID'li kişi {item_id} ID'li eşyasını unuttu!",
            ),
            time_source=env_str("TIME_SOURCE", "auto").lower(),

            colors=colors,
            warning_color=env_color("COLOR_WARNING", (0, 0, 255)),
            box_thickness=env_int("BOX_THICKNESS", 2),
            font_path=env_str("FONT_PATH", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
            font_size=env_int("FONT_SIZE", 18),
            show_owner_line=env_bool("SHOW_OWNER_LINE", True),
            show_hud=env_bool("SHOW_HUD", True),
        )


# COCO sınıf isimleri (Türkçe etiketler)
CLASS_LABELS_TR: Dict[int, str] = {
    0: "İnsan",
    24: "Sırt Çantası",
    26: "El Çantası",
    63: "Dizüstü",
    67: "Telefon",
    28: "Bavul",
}


def class_label(cls_id: int) -> str:
    return CLASS_LABELS_TR.get(cls_id, f"Sınıf {cls_id}")


# ======================================================================================
# 2) Geometri yardımcıları
# ======================================================================================

def box_center(b: Box) -> Tuple[float, float]:
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def euclid(p: Tuple[float, float], q: Tuple[float, float]) -> float:
    return math.hypot(p[0] - q[0], p[1] - q[1])


def box_gap(a: Box, b: Box) -> float:
    """İki kutunun kenarları arasındaki en kısa mesafe (kesişiyorlarsa 0)."""
    dx = max(a[0] - b[2], b[0] - a[2], 0.0)
    dy = max(a[1] - b[3], b[1] - a[3], 0.0)
    return math.hypot(dx, dy)


def box_iou(a: Box, b: Box) -> float:
    """İki kutunun kesişim/birleşim oranı (0-1)."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


# İYİLEŞTİRME 2 — sınıf grupları: iz mirası eşleştirmesinde "bavul" ile
# "el çantası" aynı tür eşya sayılır (YOLO ikisi arasında gidip gelebiliyor).
CLASS_GROUP: Dict[int, str] = {24: "canta", 26: "canta", 28: "canta",
                               63: "laptop", 67: "telefon"}

# İz mirası ayarları: kaybolan eşya izinin kimliği, bu süre içinde aynı
# konumda beliren yeni ize devredilir (eşyalar kendiliğinden hareket etmez,
# bu yüzden konum eşleşmesi çok güvenilirdir).
INHERIT_SECONDS = 3.0    # kayıp izi en fazla bu kadar süre geriye ara
INHERIT_IOU = 0.3        # kutu örtüşmesi en az bu kadar olmalı


def pair_distance(a: Box, b: Box, mode: str) -> float:
    if mode == "bbox":
        return box_gap(a, b)
    return euclid(box_center(a), box_center(b))


# ======================================================================================
# 3) Takip durumları
# ======================================================================================

@dataclass
class PersonTrack:
    tid: int
    bbox: Box
    conf: float
    first_seen_t: float
    last_seen_t: float
    visible: bool = True
    # DENEME2 (İYİLEŞTİRME 7) — hareket senkronu için kişinin son konumları
    son_merkezler: deque = field(default_factory=lambda: deque(maxlen=12))


@dataclass
class ItemTrack:
    tid: int
    cls_id: int
    bbox: Box
    conf: float
    first_seen_t: float
    last_seen_t: float
    visible: bool = True
    owner_id: Optional[int] = None
    owner_assigned_t: Optional[float] = None
    owner_distance: float = 0.0
    separated_since: Optional[float] = None
    alerted: bool = False
    # İYİLEŞTİRME 1 — sınıf çoğunluk oyu: YOLO'nun kare kare değişen sınıf
    # tahminleri (Bavul <-> El Çantası) burada birikir; etiket olarak anlık
    # tahmin değil, en çok görülen sınıf kullanılır -> dalgalanma biter.
    cls_history: Dict[int, int] = field(default_factory=dict)
    # İYİLEŞTİRME 3b — son konum izleri: eşya kaybolmadan önce HAREKET
    # ediyorduysa (elde taşınıyordu) hafıza kurulmaz; hayalet kutu ancak
    # yere konmuş (durağan) eşyalar için açılır.
    son_merkezler: deque = field(default_factory=lambda: deque(maxlen=12))
    # İYİLEŞTİRME 4 — sahiplik oyları: sahip tek karede değil, birkaç
    # karelik kanıt birikimiyle seçilir (aday kişi -> toplam puan)
    sahip_oylari: Dict[int, float] = field(default_factory=dict)

    @property
    def hareketsiz(self) -> bool:
        """Son gözlemlerde eşya yerinde duruyor muydu?"""
        if len(self.son_merkezler) < 4:
            return False                      # yeterli gözlem yok -> güvenme
        (x0, y0), (x1, y1) = self.son_merkezler[0], self.son_merkezler[-1]
        kutu_boy = max(self.bbox[2] - self.bbox[0],
                       self.bbox[3] - self.bbox[1], 1.0)
        return math.hypot(x1 - x0, y1 - y0) < 0.5 * kutu_boy

    def gozlemle(self, cls_id: int) -> None:
        self.cls_history[cls_id] = self.cls_history.get(cls_id, 0) + 1

    @property
    def stable_cls(self) -> int:
        if not self.cls_history:
            return self.cls_id
        return max(self.cls_history.items(), key=lambda kv: kv[1])[0]


@dataclass
class Alert:
    person_id: int
    item_id: int
    cls_id: int
    message: str
    created_t: float
    last_active_t: float


# ======================================================================================
# 4) Unutulan eşya mantığı
# ======================================================================================

class ForgottenItemMonitor:
    """Sahiplik ataması + ayrılma süresi takibi + uyarı üretimi."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.persons: Dict[int, PersonTrack] = {}
        self.items: Dict[int, ItemTrack] = {}
        self.alerts: Dict[Tuple[int, int], Alert] = {}

    # ---------------------------------------------------------------- sahiplik
    def _assign_owner(self, item: ItemTrack, visible_persons: List[PersonTrack], t: float) -> None:
        """İYİLEŞTİRME 4 — sahiplik OYLAMAYLA atanır, tek karede değil.

        Eski mantık ilk karedeki en yakın merkeze atıyordu; ham piksel
        mesafesi perspektif bilmediği için arka plandaki küçük/silik bir
        insan, eşyayı fiilen taşıyan yakın kişiyi yenebiliyordu.

        Yeni puanlama (her karede, sahip atanana kadar birikir):
          - KAPSAMA: eşya kutusunun kişinin kutusu içindeki payı
            (eşya eldeyse ~1.0 -> en güçlü taşıma kanıtı, ağırlık x2)
          - NORMALİZE YAKINLIK: kutular arası boşluk, ADAYIN KENDİ BOYUNA
            oranlanır -> küçük görünen (uzaktaki) insan için 80px "uzak",
            iri görünen (yakındaki) insan için 120px "bitişik" sayılır.
        Yeterli kanıt birikince (>=4 gözlem ve toplam oy >= 1.5) en çok
        oyu toplayan kişi sahip olur."""
        for p in visible_persons:
            gap = box_gap(item.bbox, p.bbox)
            if gap > self.cfg.owner_max_assign_distance:
                continue
            ix1 = max(item.bbox[0], p.bbox[0]); iy1 = max(item.bbox[1], p.bbox[1])
            ix2 = min(item.bbox[2], p.bbox[2]); iy2 = min(item.bbox[3], p.bbox[3])
            kesisim = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            esya_alan = max(1.0, (item.bbox[2] - item.bbox[0]) *
                            (item.bbox[3] - item.bbox[1]))
            kapsama = kesisim / esya_alan
            boy = max(1.0, p.bbox[3] - p.bbox[1])
            yakinlik = max(0.0, 1.0 - gap / (0.9 * boy))

            # DENEME2 (İYİLEŞTİRME 7) — HAREKET SENKRONU: sahipliğin asıl
            # kanıtı birlikte hareket etmektir. Eşyanın son yer değiştirme
            # vektörü, adayınkiyle aynı yön ve hızdaysa taşıyan odur; yanından
            # geçen yabancı bir an yakın olabilir ama senkron olamaz.
            # (Eşya durağansa senkron 0 kalır -> mevcut kapsama+yakınlık
            # sistemi devrede kalır; iki yöntem birbirini tamamlar.)
            senkron = 0.0
            if len(item.son_merkezler) >= 4 and len(p.son_merkezler) >= 4:
                iv = (item.son_merkezler[-1][0] - item.son_merkezler[-4][0],
                      item.son_merkezler[-1][1] - item.son_merkezler[-4][1])
                pv = (p.son_merkezler[-1][0] - p.son_merkezler[-4][0],
                      p.son_merkezler[-1][1] - p.son_merkezler[-4][1])
                ih, ph = math.hypot(*iv), math.hypot(*pv)
                if ih > 3.0 and ph > 3.0:          # ikisi de gerçekten hareketli
                    yon = (iv[0]*pv[0] + iv[1]*pv[1]) / (ih * ph)   # yön benzerliği
                    hiz = min(ih, ph) / max(ih, ph)                  # hız benzerliği
                    senkron = max(0.0, yon) * hiz

            puan = 2.0 * kapsama + yakinlik + 2.0 * senkron
            if puan > 0:
                item.sahip_oylari[p.tid] = item.sahip_oylari.get(p.tid, 0.0) + puan

        if len(item.son_merkezler) >= 4 and item.sahip_oylari:
            aday, oy = max(item.sahip_oylari.items(), key=lambda kv: kv[1])
            if oy >= 1.5:
                item.owner_id = aday
                item.owner_assigned_t = t

    # ---------------------------------------------------------------- ana döngü
    def update(
        self,
        t: float,
        person_dets: List[PersonDet],
        item_dets: List[ItemDet],
    ) -> Tuple[List[Alert], List[Alert]]:
        cfg = self.cfg

        # 1) Görünürlük bayraklarını sıfırla
        for p in self.persons.values():
            p.visible = False
        for it in self.items.values():
            it.visible = False

        # 2) İnsanları güncelle
        visible_persons: List[PersonTrack] = []
        for tid, bbox, conf in person_dets:
            p = self.persons.get(tid)
            if p is None:
                p = PersonTrack(tid=tid, bbox=bbox, conf=conf, first_seen_t=t, last_seen_t=t)
                self.persons[tid] = p
            else:
                p.bbox, p.conf, p.last_seen_t = bbox, conf, t
            p.son_merkezler.append(box_center(bbox))   # senkron izi (DENEME2)
            p.visible = True
            visible_persons.append(p)

        # 3) Eşyaları güncelle
        new_alerts: List[Alert] = []
        for tid, cls_id, bbox, conf in item_dets:
            it = self.items.get(tid)
            if it is None:
                # İYİLEŞTİRME 2 — iz mirası: takipçi ID'yi değiştirdiyse
                # (kısa tespit kaybı), aynı konumda az önce kaybolan eşya
                # izini bul ve kimliğini devral. Sahiplik, ayrılık sayacı
                # ve uyarı durumu SIFIRLANMAZ.
                eski = self._find_lost_match(bbox, cls_id, t)
                if eski is not None:
                    self.items.pop(eski.tid, None)
                    if eski.owner_id is not None:      # aktif uyarıyı yeni ID'ye taşı
                        a = self.alerts.pop((eski.owner_id, eski.tid), None)
                        if a is not None:
                            a.item_id = tid
                            self.alerts[(eski.owner_id, tid)] = a
                    eski.tid = tid
                    it = eski
                    self.items[tid] = it
                else:
                    it = ItemTrack(tid=tid, cls_id=cls_id, bbox=bbox, conf=conf,
                                   first_seen_t=t, last_seen_t=t)
                    self.items[tid] = it
            # DENEME2 (İYİLEŞTİRME 8b) — DİRİLİŞ TUTARLILIK KONTROLÜ:
            # ByteTrack, kayıp bir izi (track_buffer) başka bir çantaya
            # yapıştırabilir — bu bizim miras korumamızın ÜSTÜNDEN geçer
            # (aynı tid geldiği için). Fiziksel imkansızlık testi: kayıt
            # bir süredir görünmüyordu VE bambaşka konumda VE bir insanın
            # üstünde dirildi ise -> yerdeki çanta ışınlanıp ele geçemez,
            # bu BAŞKA çantadır: kaydın içi sıfırlanır, sahiplik oylaması
            # gerçek taşıyıcısıyla sıfırdan başlar.
            if (not it.visible and (t - it.last_seen_t) > 1.0
                    and box_iou(bbox, it.bbox) < 0.1):
                esya_alan = max(1.0, (bbox[2]-bbox[0]) * (bbox[3]-bbox[1]))
                for p_ in visible_persons:
                    kx1 = max(bbox[0], p_.bbox[0]); ky1 = max(bbox[1], p_.bbox[1])
                    kx2 = min(bbox[2], p_.bbox[2]); ky2 = min(bbox[3], p_.bbox[3])
                    kes = max(0.0, kx2-kx1) * max(0.0, ky2-ky1)
                    if kes / esya_alan > 0.5:          # insanın üstünde dirildi
                        if it.alerted:                  # eski uyarıyı da kapat
                            self.alerts.pop((it.owner_id, it.tid), None)
                        it.owner_id = None
                        it.owner_assigned_t = None
                        it.separated_since = None
                        it.alerted = False
                        it.sahip_oylari.clear()
                        it.son_merkezler.clear()
                        it.first_seen_t = t
                        break

            it.bbox, it.conf, it.cls_id, it.last_seen_t = bbox, conf, cls_id, t
            it.gozlemle(cls_id)                        # sınıf oyu biriktir
            it.son_merkezler.append(box_center(bbox))  # hareketsizlik izi
            it.visible = True

            # 3a) İlk görüldüğünde (veya sahip atanamamışken) en yakın insanla eşleştir
            if it.owner_id is None:
                self._assign_owner(it, visible_persons, t)
                if it.owner_id is None:
                    continue  # ortada insan yok, sonraki karede tekrar denenir

            # 3b-3d) Mesafe + bastırma + ayrılık süresi (ortak metod)
            self._ayrilik_isle(it, visible_persons, t, new_alerts)

        # 3e) İYİLEŞTİRME 3 — DURAĞAN EŞYA HAFIZASI:
        # Eşya tespitten düşse bile (tepeden bakışta yerdeki çanta modele
        # görünmez olabiliyor) eşyalar kendiliğinden HAREKET ETMEZ; son
        # bilinen konumuyla ayrılık mantığı işlemeye devam eder. Böylece
        # "bırakılma anında bir kez görülen" eşya için uyarı, tespit koptu
        # diye susmaz.
        # İYİLEŞTİRME 5 — tek-hayalet kuralı (bkz. _hayalet_adaylari)
        adaylar = self._hayalet_adaylari(t)
        for it in self.items.values():
            if it.tid in adaylar:
                self._ayrilik_isle(it, visible_persons, t, new_alerts)

        # 4) Eski kayıtları temizle
        self._purge(t)
        return new_alerts, self.active_alerts(t)

    # --------------------------------------------- hayalet seçimi (İYİLEŞTİRME 5)
    def _hayalet_adaylari(self, t: float) -> set:
        """Hayalet olarak yaşatılacak eşya kimlikleri.

        Kural zinciri: görünmez + sahipli + süre içinde + hareketsiz
        VE aynı sahip+tür çifti için:
          - görünür gerçek varken hiç hayalet yok,
          - yoksa SADECE EN SON görülen kayıt hayalet olur.
        (Bir çanta iki yerde olamaz; en güncel gözlem gerçek konumdur —
        bırakılma anından kalan eski yarım tespitler böylece bastırılır.)"""
        cfg = self.cfg
        gorunur = {(i.owner_id, CLASS_GROUP.get(i.stable_cls))
                   for i in self.items.values()
                   if i.visible and i.owner_id is not None}
        en_yeni: Dict[Tuple[int, Optional[str]], ItemTrack] = {}
        for i in self.items.values():
            if i.visible or i.owner_id is None:
                continue
            if (t - i.last_seen_t) > cfg.ghost_memory_seconds or not i.hareketsiz:
                continue
            # İYİLEŞTİRME 6 (DENEME) — konum kıdemi: hayalet hakkı, o noktada
            # yeterince uzun gözlemlenmiş eşyaya tanınır. Yoldan geçen birinin
            # duraksama anındaki <1 sn'lik çanta parlaması hayalet olamaz;
            # gerçekten bırakılmış çanta (aralıklı da olsa saniyelerce görülür,
            # iz mirası gözlemleri birleştirir) hakkını korur.
            if (i.last_seen_t - i.first_seen_t) < cfg.ghost_min_tenure_seconds:
                continue
            cift = (i.owner_id, CLASS_GROUP.get(i.stable_cls))
            if cift in gorunur:
                continue
            mevcut = en_yeni.get(cift)
            if mevcut is None or i.last_seen_t > mevcut.last_seen_t:
                en_yeni[cift] = i
        return {i.tid for i in en_yeni.values()}

    # ------------------------------------------------- ayrılık mantığı (ortak)
    def _ayrilik_isle(self, it: ItemTrack, visible_persons: List[PersonTrack],
                      t: float, new_alerts: List[Alert]) -> None:
        """Sahibe mesafe + yanlış alarm bastırma + ayrılık süresi + uyarı.
        Hem görünen hem hafızadaki (görünmeyen) eşyalar için çağrılır."""
        cfg = self.cfg
        owner = self.persons.get(it.owner_id)
        if owner is None:
            distance = float("inf")                       # sahip hafızadan silinmiş
        elif owner.visible:
            distance = pair_distance(it.bbox, owner.bbox, cfg.distance_mode)
        elif cfg.owner_missing_counts_as_separation:
            distance = float("inf")                       # sahip kareden çıkmış
        else:
            distance = pair_distance(it.bbox, owner.bbox, cfg.distance_mode)
        it.owner_distance = distance

        separated = distance > cfg.separation_distance

        # Eşyanın dibinde başka bir insan varsa "unutulmuş" sayma
        if separated and cfg.suppress_if_any_person_near:
            for p in visible_persons:
                if pair_distance(it.bbox, p.bbox, cfg.distance_mode) <= cfg.separation_distance:
                    separated = False
                    break

        if separated:
            if it.separated_since is None:
                it.separated_since = t
            if (t - it.separated_since) >= cfg.separation_seconds:
                key = (it.owner_id, it.tid)
                if not it.alerted:
                    it.alerted = True
                    alert = Alert(
                        person_id=it.owner_id,
                        item_id=it.tid,
                        cls_id=it.stable_cls,
                        message=cfg.alert_template.format(
                            person_id=it.owner_id,
                            item_id=it.tid,
                            item_name=class_label(it.stable_cls),
                        ),
                        created_t=t,
                        last_active_t=t,
                    )
                    self.alerts[key] = alert
                    new_alerts.append(alert)
                else:
                    self.alerts[key].last_active_t = t
        else:
            it.separated_since = None
            if it.alerted:
                it.alerted = False
                self.alerts.pop((it.owner_id, it.tid), None)

    def _find_lost_match(self, bbox: Box, cls_id: int, t: float) -> Optional[ItemTrack]:
        """Yeni beliren eşya kutusuna, yakın zamanda kaybolmuş ve aynı tür
        (sınıf grubu) olan en iyi örtüşen eski izi bulur (iz mirası)."""
        # DENEME2 (İYİLEŞTİRME 8) — KİMLİĞE BÜRÜNME KORUMASI:
        # Bırakılmış eşya YERDE geri görünür; bir İNSANIN ÜSTÜNDE geri
        # görünmez. Yeni tespit büyük ölçüde bir kişinin kutusunun
        # içindeyse (taşınıyorsa), o BAŞKA bir çantadır -> ölü kaydın
        # kimliğini/sahibini devralamaz. (Yoldan geçenin çantasının eski
        # konumdan geçerken "sahip #2" kapması böylece biter. Örtülme
        # sonrası yerde beliren gerçek çanta etkilenmez.)
        esya_alan = max(1.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
        for p in self.persons.values():
            if not p.visible:
                continue
            ix1 = max(bbox[0], p.bbox[0]); iy1 = max(bbox[1], p.bbox[1])
            ix2 = min(bbox[2], p.bbox[2]); iy2 = min(bbox[3], p.bbox[3])
            kesisim = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if kesisim / esya_alan > 0.5:      # eşya bir insanın üstünde
                return None

        grup = CLASS_GROUP.get(cls_id)
        best: Optional[ItemTrack] = None
        best_iou = INHERIT_IOU
        # hafıza açıksa miras penceresi hafıza süresine uzar: durağan eşyanın
        # dakikalar sonra yeniden tespit edilmesi de aynı kimliğe bağlanır
        pencere = max(INHERIT_SECONDS, self.cfg.ghost_memory_seconds)
        for it in self.items.values():
            if it.visible or (t - it.last_seen_t) > pencere:
                continue
            if CLASS_GROUP.get(it.stable_cls) != grup:
                continue
            iou = box_iou(bbox, it.bbox)
            if iou >= best_iou:
                best, best_iou = it, iou
        return best

    def _purge(self, t: float) -> None:
        cfg = self.cfg
        for tid in [k for k, v in self.items.items() if t - v.last_seen_t > cfg.track_memory_seconds]:
            self.items.pop(tid, None)
        for tid in [k for k, v in self.persons.items() if t - v.last_seen_t > cfg.track_memory_seconds]:
            self.persons.pop(tid, None)
        for key in [k for k, a in self.alerts.items()
                    if t - a.last_active_t > cfg.warning_banner_seconds]:
            self.alerts.pop(key, None)

    def active_alerts(self, t: float) -> List[Alert]:
        return sorted(
            (a for a in self.alerts.values() if t - a.last_active_t <= self.cfg.warning_banner_seconds),
            key=lambda a: a.created_t,
        )


# ======================================================================================
# 5) Türkçe karakter destekli metin çizimi (PIL)
# ======================================================================================

_TR_MAP = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
_FALLBACK_FONTS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
]


class TextDrawer:
    """Kare başına tek PIL dönüşümü yapan toplu metin çizici."""

    def __init__(self, font_path: str, size: int):
        self.font = None
        if ImageFont is not None:
            for path in [font_path, *_FALLBACK_FONTS]:
                if path and os.path.exists(path):
                    try:
                        self.font = ImageFont.truetype(path, size)
                        break
                    except Exception:
                        continue
        self.size = size
        self.queue: List[Tuple[str, Tuple[int, int], Tuple[int, int, int], Optional[Tuple[int, int, int]]]] = []

    def measure(self, text: str) -> Tuple[int, int]:
        if self.font is not None:
            left, top, right, bottom = self.font.getbbox(text)
            return int(right - left), int(bottom - top)
        scale = self.size / 30.0
        (w, h), _ = cv2.getTextSize(self._safe(text), cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        return w, h

    @staticmethod
    def _safe(text: str) -> str:
        return text.translate(_TR_MAP)

    def add(self, text: str, org: Tuple[int, int], color: Tuple[int, int, int],
            bg: Optional[Tuple[int, int, int]] = None) -> None:
        """org = metnin SOL-ÜST köşesi. color/bg BGR."""
        self.queue.append((text, org, color, bg))

    def flush(self, frame: np.ndarray) -> np.ndarray:
        if not self.queue:
            return frame
        if self.font is None:
            scale = self.size / 30.0
            for text, (x, y), color, bg in self.queue:
                txt = self._safe(text)
                (w, h), base = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
                if bg is not None:
                    cv2.rectangle(frame, (x - 3, y - 3), (x + w + 3, y + h + base + 3), bg, -1)
                cv2.putText(frame, txt, (x, y + h), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
            self.queue.clear()
            return frame

        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(image)
        for text, (x, y), color, bg in self.queue:
            if bg is not None:
                l, t_, r, b = draw.textbbox((x, y), text, font=self.font)
                draw.rectangle([l - 4, t_ - 3, r + 4, b + 3], fill=(bg[2], bg[1], bg[0]))
            draw.text((x, y), text, font=self.font, fill=(color[2], color[1], color[0]))
        self.queue.clear()
        return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


# ======================================================================================
# 6) Görselleştirme
# ======================================================================================

def draw_frame(frame: np.ndarray, monitor: ForgottenItemMonitor, cfg: Config,
               drawer: TextDrawer, t: float, fps: float) -> np.ndarray:
    h, w = frame.shape[:2]
    th = cfg.box_thickness

    def anchor(x: float, y: float, text: str) -> Tuple[int, int]:
        """Etiketi kare sınırları içinde tutar."""
        tw, thh = drawer.measure(text)
        return (int(max(2, min(x, w - tw - 6))), int(max(2, min(y, h - thh - 6))))

    # --- İnsan kutuları ---
    for p in monitor.persons.values():
        if not p.visible:
            continue
        x1, y1, x2, y2 = (int(v) for v in p.bbox)
        color = cfg.colors.get(cfg.person_class_id, (0, 255, 0))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, th)
        label = f"İnsan #{p.tid}"
        drawer.add(label, anchor(x1 + 2, y1 - cfg.font_size - 8, label), (255, 255, 255), color)

    # --- Eşya kutuları + sahibine bağlantı çizgisi ---
    # tek-hayalet kuralı (İYİLEŞTİRME 5) çizimde de aynı seçiciden gelir
    hayalet_tidler = monitor._hayalet_adaylari(t)
    for it in monitor.items.values():
        # İYİLEŞTİRME 3: tespitten düşen ama hafızada yaşayan eşya,
        # son konumunda soluk "hafıza kutusu" olarak çizilmeye devam eder
        hayalet = (not it.visible and it.tid in hayalet_tidler)
        if not it.visible and not hayalet:
            continue
        x1, y1, x2, y2 = (int(v) for v in it.bbox)
        base_color = (140, 140, 140) if hayalet else cfg.colors.get(
            it.stable_cls, (200, 200, 200))
        color = cfg.warning_color if it.alerted else base_color
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, th + (2 if it.alerted else 0))

        owner_txt = f" → sahip #{it.owner_id}" if it.owner_id is not None else " → sahipsiz"
        label = f"{class_label(it.stable_cls)} #{it.tid}{owner_txt}"
        if hayalet:
            label += " (hafiza)"
        if it.alerted:
            label += "  [UNUTULDU]"
        drawer.add(label, anchor(x1 + 2, y1 - cfg.font_size - 8, label), (255, 255, 255), color)

        # Geri sayım: ayrılık başladıysa kalan süreyi göster
        if it.separated_since is not None and not it.alerted:
            remain = max(0.0, cfg.separation_seconds - (t - it.separated_since))
            warn = f"ayrılık {remain:0.1f}s"
            drawer.add(warn, anchor(x1 + 2, y2 + 4, warn), (255, 255, 255), (0, 140, 255))

        if cfg.show_owner_line and it.owner_id is not None:
            owner = monitor.persons.get(it.owner_id)
            if owner is not None and owner.visible:
                ic = tuple(int(v) for v in box_center(it.bbox))
                pc = tuple(int(v) for v in box_center(owner.bbox))
                line_color = cfg.warning_color if it.alerted else (
                    (0, 140, 255) if it.separated_since is not None else (0, 255, 0)
                )
                cv2.line(frame, ic, pc, line_color, 1, cv2.LINE_AA)
                mid = ((ic[0] + pc[0]) // 2, (ic[1] + pc[1]) // 2)
                if math.isfinite(it.owner_distance):
                    drawer.add(f"{it.owner_distance:0.0f}px", mid, line_color, None)

    # --- Uyarı bandı ---
    alerts = monitor.active_alerts(t)
    if alerts:
        line_h = cfg.font_size + 12
        band_h = line_h * len(alerts) + 10
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, band_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
        cv2.rectangle(frame, (0, 0), (w, band_h), cfg.warning_color, 3)
        for i, a in enumerate(alerts):
            drawer.add(a.message, (12, 8 + i * line_h), (255, 255, 255), cfg.warning_color)

    # --- HUD ---
    if cfg.show_hud:
        persons_now = sum(1 for p in monitor.persons.values() if p.visible)
        items_now = sum(1 for i in monitor.items.values() if i.visible)
        hud = f"FPS {fps:0.1f} | İnsan: {persons_now} | Eşya: {items_now} | Uyarı: {len(alerts)}"
        drawer.add(hud, (12, h - cfg.font_size - 14), (255, 255, 255), (40, 40, 40))

    return drawer.flush(frame)


# ======================================================================================
# 7) Yardımcılar: tracker yaml, kaynak, tespit ayrıştırma
# ======================================================================================

def ensure_tracker_config(cfg: Config) -> str:
    """ByteTrack yaml dosyasını .env değerleriyle üretir/günceller."""
    path = Path(cfg.tracker_config)
    if path.exists() and not cfg.tracker_autogen:
        return str(path)
    content = (
        "# Bu dosya tracking.py tarafindan .env degerlerinden uretilir.\n"
        "# Elle duzenlemek icin .env icinde TRACKER_AUTOGEN=false yapin.\n"
        "tracker_type: bytetrack\n"
        f"track_high_thresh: {cfg.track_high_thresh}\n"
        f"track_low_thresh: {cfg.track_low_thresh}\n"
        f"new_track_thresh: {cfg.new_track_thresh}\n"
        f"track_buffer: {cfg.track_buffer}\n"
        f"match_thresh: {cfg.match_thresh}\n"
        f"fuse_score: {str(cfg.fuse_score).lower()}\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return str(path)


def parse_source(source: str):
    """'0' -> webcam index 0, aksi halde dosya yolu / RTSP adresi."""
    return int(source) if source.isdigit() else source


def split_detections(result, cfg: Config) -> Tuple[List[PersonDet], List[ItemDet]]:
    persons: List[PersonDet] = []
    items: List[ItemDet] = []
    boxes = getattr(result, "boxes", None)
    if boxes is None or boxes.id is None or len(boxes) == 0:
        return persons, items

    xyxy = boxes.xyxy.cpu().numpy()
    ids = boxes.id.int().cpu().numpy()
    clss = boxes.cls.int().cpu().numpy()
    confs = boxes.conf.cpu().numpy()

    for bb, tid, cid, cf in zip(xyxy, ids, clss, confs):
        box: Box = (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))
        if int(cid) == cfg.person_class_id:
            persons.append((int(tid), box, float(cf)))
        elif int(cid) in cfg.item_class_ids:
            items.append((int(tid), int(cid), box, float(cf)))
    return persons, items


def log_alert(alert: Alert, log_path: str) -> None:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {alert.message} (sinif={class_label(alert.cls_id)})"
    print(line, flush=True)
    if not log_path:
        return
    p = Path(log_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


# ======================================================================================
# 8) Ana akış
# ======================================================================================

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="YOLOv11 + ByteTrack unutulan eşya takibi")
    ap.add_argument("--env", default="src/08_esya_takibi/esya_takip.env",
                    help="ayar dosyasi yolu")
    ap.add_argument("--source", default=None, help="Video yolu, webcam indeksi veya RTSP adresi")
    ap.add_argument("--model", default=None, help="YOLOv11 ağırlık dosyası (örn. yolo11s.pt)")
    ap.add_argument("--no-show", action="store_true", help="Pencereyi açma")
    ap.add_argument("--no-save", action="store_true", help="Çıktı videosunu kaydetme")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    load_env_file(Path(args.env))
    cfg = Config.from_env()

    if args.source:
        cfg.source = args.source
    if args.model:
        cfg.model_path = args.model
    if args.no_show:
        cfg.show_window = False
    if args.no_save:
        cfg.save_video = False

    try:
        from ultralytics import YOLO
    except ImportError:
        print("HATA: ultralytics kurulu degil.  ->  pip install -r requirements.txt", file=sys.stderr)
        return 1

    tracker_path = ensure_tracker_config(cfg)
    print(f"[i] Model      : {cfg.model_path}")
    print(f"[i] Kaynak     : {cfg.source}")
    print(f"[i] Tracker    : {tracker_path}")
    print(f"[i] Siniflar   : {cfg.all_class_ids}")
    print(f"[i] Esik       : {cfg.separation_distance}px / {cfg.separation_seconds}s "
          f"(mesafe modu: {cfg.distance_mode})")

    model = YOLO(cfg.model_path)

    cap = cv2.VideoCapture(parse_source(cfg.source))
    if not cap.isOpened():
        print(f"HATA: Kaynak acilamadi: {cfg.source}", file=sys.stderr)
        return 1

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or math.isnan(src_fps) or src_fps <= 1:
        src_fps = 30.0
    is_stream = isinstance(parse_source(cfg.source), int) or str(cfg.source).lower().startswith(
        ("rtsp://", "http://", "https://")
    )
    use_wall_clock = cfg.time_source == "wall" or (cfg.time_source == "auto" and is_stream)

    writer = None
    monitor = ForgottenItemMonitor(cfg)
    drawer = TextDrawer(cfg.font_path, cfg.font_size)
    if drawer.font is None:
        print("[!] Uygun TTF font bulunamadi, Turkce karakterler sadelestirilecek. "
             "FONT_PATH degerini .env icinde ayarlayin.")

    frame_idx = 0
    start_wall = time.time()
    fps_smooth = 0.0
    window_ok = cfg.show_window

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            loop_t0 = time.time()

            # Zaman ekseni: video dosyasinda video saati, canli akista duvar saati
            if use_wall_clock:
                t = time.time() - start_wall
            else:
                pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                t = (pos_ms / 1000.0) if pos_ms and pos_ms > 0 else (frame_idx / src_fps)

            result = model.track(
                frame,
                persist=True,
                tracker=tracker_path,
                conf=cfg.conf,
                iou=cfg.iou,
                imgsz=cfg.imgsz,
                classes=cfg.all_class_ids,
                device=cfg.device or None,
                half=cfg.half,
                verbose=False,
            )[0]

            persons, items = split_detections(result, cfg)
            new_alerts, _ = monitor.update(t, persons, items)
            for alert in new_alerts:
                log_alert(alert, cfg.log_file)

            inst_fps = 1.0 / max(1e-6, time.time() - loop_t0)
            fps_smooth = inst_fps if fps_smooth == 0 else 0.9 * fps_smooth + 0.1 * inst_fps
            frame = draw_frame(frame, monitor, cfg, drawer, t, fps_smooth)

            if cfg.save_video:
                if writer is None:
                    out_path = Path(cfg.output_path)
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(out_path), fourcc, src_fps,
                                             (frame.shape[1], frame.shape[0]))
                writer.write(frame)

            if window_ok:
                try:
                    frame=cv2.resize(frame,(1280,720))
                    cv2.imshow(cfg.window_name, frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                except cv2.error:
                    print("[!] GUI kullanilamiyor (headless ortam). Pencere kapatildi.")
                    window_ok = False
    except KeyboardInterrupt:
        print("\n[i] Kullanici tarafindan durduruldu.")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
            print(f"[i] Cikti videosu: {cfg.output_path}")
        cv2.destroyAllWindows()

    print(f"[i] Toplam {frame_idx} kare islendi.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
