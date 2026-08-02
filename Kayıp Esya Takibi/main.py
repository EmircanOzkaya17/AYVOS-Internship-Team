"""
main.py
=======
 
Orkestrasyon katmani: tum modulleri sirasiyla calistirir ve sistemi yonetir.
 
--------------------------------------------------------------------
KARE BASINA AKIS
--------------------------------------------------------------------
    frame
      |
      v
    detector.py      -> on isleme (CLAHE + gamma) + YOLO tespiti
      |
      v
    tracker.py       -> BoT-SORT, gecici Track ID
      |
      +--- kisiler ---> utils.crop_bbox -> reid.py (OSNet)
      |                     |
      |                     v
      |                 Kalici Person UUID
      |                     |
      +--- esyalar ---------+--> association_memory.py
      |                          (sahiplik + Item UUID)
      v
    distance.py      -> sahip ile esya arasindaki mesafe
      |
      v
    [BU DOSYA]       -> unutulma / terk edilme KARARI
      |
      v
    visualization.py -> cizim
--------------------------------------------------------------------
 
Unutulan esya (abandoned object) IS KURALI yalnizca bu dosyada bulunur.
Diger modullerin hicbiri bu karari vermez; `distance.py` sadece mesafeyi
hesaplar, `association_memory.py` sadece sonucu saklar.
 
Kullanim:
    python main.py
    python main.py --video assets/deneme.mp4 --output results/cikti.mp4
    python main.py --video 0 --no-save          # web kamerasi
"""
 
from __future__ import annotations
 
import argparse
import logging
import math
import sys
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
 
import cv2
import numpy as np
 
from src.association_memory import (
    PERSON_CLASS_NAME,
    ItemMemory,
    ItemStatus,
    MemoryManager,
)
from src.config import Config, load_config
from src.detector import Detector
from src.distance import box_overlap_ratio, distance_between_boxes
from src.reid import ReID
from src.tracker import Tracker, Track
from src.utils import crop_bbox, setup_logger
from src.visualization import VisualObject, Visualizer, WarningMessage
 
logger = logging.getLogger(__name__)
 
WINDOW_NAME = "Unutulan Esya Tespit Sistemi"
QUIT_KEYS = (ord("q"), ord("Q"), 27)  # q veya ESC
FPS_WINDOW = 30          # FPS ortalamasinin alindigi kare sayisi
PROGRESS_INTERVAL = 100  # Kac karede bir ilerleme loglanacagi
 
BBox = Tuple[float, float, float, float]
 
# HUD'da gosterilecek sinif basliklari
_HUD_LABELS = {
    "person": "Persons",
    "backpack": "Backpacks",
    "handbag": "Handbags",
    "laptop": "Laptops",
    "cell phone": "Cell Phones",
}
 
 
# =====================================================================
#  FPS OLCUMU
# =====================================================================
 
 
class FPSMeter:
    """Isleme hizini olcer.
 
    Hesaplama burada yapilir; `visualization.py` yalnizca hazir degeri
    ekrana yazar.
    """
 
    def __init__(self, window: int = FPS_WINDOW) -> None:
        self._durations: deque = deque(maxlen=window)
        self._last: Optional[float] = None
 
    def tick(self) -> float:
        # Her yeni kare işlendiğinde çağrılır. İki kare arasındaki süreyi hesaplar, kaydeder ve güncel FPS değerini döndürür.
        now = time.perf_counter()
        if self._last is not None:
            self._durations.append(now - self._last)
        self._last = now
        return self.value
 
    @property
    def value(self) -> float:
        # Kaydedilen sürelerin ortalamasını kullanarak anlık ortalama FPS değerini hesaplayıp döndürür.
        if not self._durations:
            return 0.0
        average = sum(self._durations) / len(self._durations)
        return 1.0 / average if average > 0 else 0.0
 
 
# =====================================================================
#  UNUTULAN ESYA IS KURALI
# =====================================================================
 
 
class AbandonmentMonitor:
    # Bu sınıf, bir eşyanın unutulup unutulmadığını veya terk edilip edilmediğini belirlemek için kullanılır.

    """Bir esyanin unutulup unutulmadigina karar veren is kurali.

    Karar IKI kosulun birlikte saglanmasina baglidir: sahip esyasindan
    yeterince UZAKLASMALI ve bu durum yeterince SURMELIDIR. Tek basina
    mesafe veya tek basina sure yeterli degildir.

        ortusme >= OWNER_OVERLAP_TOLERANCE               -> NORMAL (tampon, mesafeye bakilmaz)
        mesafe <= FORGET_DISTANCE                        -> NORMAL (sayac sifirlanir)
        mesafe >  FORGET_DISTANCE, sure >= FORGET_TIME   -> LOST (unutuldu)
        mesafe >  ABANDONED_DISTANCE,
                  sure >= ABANDONED_TIME                 -> ABANDONED (terk edildi)

    TAMPON (ortusme kontrolu)
    -------------------------
    Mesafe olcutu kutu MERKEZLERI arasindadir. Kisi kutusunun merkezi govde
    hizasindadir; yerde, ayaginin dibinde duran bir cantanin merkezine olan
    uzaklik perspektife gore yuzlerce piksel cikabilir. Bu durumda sahip
    esyanin uzerinde durmasina ragmen "uzaklasti" sayilir ve yanlis uyari
    uretilir.

    Kutular ortusuyorsa sahip esyanin yanindadir; bu, mesafe olcumunden
    daha kuvvetli bir kanittir ve mesafeyi gecersiz kilar. Ortusme orani
    kucuk kutunun alanina gore olculur, boylece olcek ve perspektiften
    bagimsizdir.

    Sahip goruntude hic yoksa mesafe sonsuz kabul edilir: sahibinin
    kadraji terk etmesi, unutmanin en tipik halidir.
    """

    def __init__(self, config: Config) -> None:
        self.forget_distance = config.FORGET_DISTANCE
        self.forget_time = config.FORGET_TIME
        self.abandoned_distance = config.ABANDONED_DISTANCE
        self.abandoned_time = config.ABANDONED_TIME
        self.overlap_tolerance = config.OWNER_OVERLAP_TOLERANCE
        self._away_since: Dict[str, float] = {}

    def is_within_tolerance(
            # Sahibin kutusu ile eşyanın kutusunun yeterince örtüşüp örtüşmediğini kontrol eder. 
            # Yeterli örtüşme varsa eşyanın sahibinin yanında olduğu kabul edilir.
        self, item: ItemMemory, owner_bbox: Optional[BBox]
    ) -> bool:
        """Sahip kutusu ile esya kutusu tampon esigi kadar ortusuyor mu?

        Tolerans 0 ise tampon devre disidir; aksi halde ortusmeyen kutular
        icin oran 0.0 doner ve `0.0 >= 0.0` her zaman dogru olacagi icin
        tum uyarilar bastirilirdi.
        """
        if self.overlap_tolerance <= 0.0:
            return False
        if owner_bbox is None or item.last_bbox is None:
            return False
        return box_overlap_ratio(item.last_bbox, owner_bbox) >= self.overlap_tolerance

    def evaluate(
            # Eşyanın mevcut durumunu değerlendirir.    NORMAL, LOST (unutulmuş) veya ABANDONED (terk edilmiş)
        self, item: ItemMemory, owner_bbox: Optional[BBox], now: float
    ) -> ItemStatus:
        """Esyanin guncel durumunu belirler."""
        if item.last_bbox is None:
            return item.status

        # TAMPON: kutular ortusuyorsa sahip esyanin yanindadir. Mesafe
        # hesabina hic girilmez ve bekleme sayaci sifirlanir; aksi halde
        # ortusme bittigi an esya aninda LOST'a duserdi.
        if self.is_within_tolerance(item, owner_bbox):
            if item.status is not ItemStatus.NORMAL:
                logger.debug(
                    "%s tampon nedeniyle NORMAL'e cekildi: sahip %s ile ortusme "
                    "%.1f%% >= %.1f%%",
                    item.uuid,
                    item.owner_uuid,
                    box_overlap_ratio(item.last_bbox, owner_bbox) * 100.0,
                    self.overlap_tolerance * 100.0,
                )
            self._away_since.pop(item.uuid, None)
            return ItemStatus.NORMAL

        distance = (
            math.inf
            if owner_bbox is None
            else distance_between_boxes(item.last_bbox, owner_bbox)
        )

        # Sahip geri geldi: sayac sifirlanir.
        if distance <= self.forget_distance:
            self._away_since.pop(item.uuid, None)
            return ItemStatus.NORMAL

        started = self._away_since.setdefault(item.uuid, now)
        elapsed = now - started

        if distance > self.abandoned_distance and elapsed >= self.abandoned_time:
            return ItemStatus.ABANDONED
        if elapsed >= self.forget_time:
            return ItemStatus.LOST
        return ItemStatus.NORMAL
 
    def elapsed_away(self, item_uuid: str, now: float) -> float:
        # Bir eşyanın sahibinden ne kadar süredir uzakta olduğunu saniye cinsinden döndürür.
        started = self._away_since.get(item_uuid)
        return 0.0 if started is None else now - started
 
    def prune(self, known_uuids: Sequence[str]) -> None:
        # Artık sistemde bulunmayan (bellekten silinmiş) eşyalara ait zaman sayaçlarını temizler.
        """Bellekten dusmus esyalarin sayaclarini temizler."""
        alive = set(known_uuids)
        for uuid in [u for u in self._away_since if u not in alive]:
            del self._away_since[uuid]
 
 
# =====================================================================
#  SISTEM
# =====================================================================
 
 
class ForgottenItemSystem:
    """Tum modulleri bir araya getiren orkestrasyon katmani."""
 
    def __init__(self, config: Config, frame_rate: Optional[int] = None) -> None:
        self.config = config
 
        self.detector = Detector(config)
        self.tracker = Tracker(
            class_names=self.detector.class_names, frame_rate=frame_rate, config=config
        )
        self.reid = ReID(config)
        self.memory = MemoryManager(config)
        self.visualizer = Visualizer(config)
        self.monitor = AbandonmentMonitor(config)
 
        # ReID galerisini hafizadan besle. `reid.py` galeriyi yalnizca
        # OKUR; kayitlari degistirmez.
        self.reid.set_gallery_provider(self.memory.get_gallery)
 
        # Track ID -> son ReID calistirilan kare. Kimligi bilinen bir
        # kisi icin OSNet'i her karede calistirmak gereksizdir.
        self._last_reid_frame: Dict[int, int] = {}
        self.fps_meter = FPSMeter()
 
        logger.info("Sistem hazir: %s", self.detector)
 
    # ----------------------------------------------------------------
    #  KARE ISLEME
    # ----------------------------------------------------------------
 
    def process_frame(
            # Tek bir video karesini işler. Sırasıyla nesne tespiti, takip, kimlik belirleme, sahip eşleştirme, unutulan eşya kontrolü, 
            # bellek temizliği ve görselleştirme işlemlerini gerçekleştirir.
        self, frame: np.ndarray, timestamp: float, frame_index: int
    ) -> np.ndarray:
        """Tek bir kareyi bastan sona isler ve cizilmis kareyi dondurur.
 
        Args:
            frame: Ham BGR kare.
            timestamp: VIDEO zamani (saniye) = frame_index / fps.
                Gercek zaman degil; boylece sonuclar isleme hizindan
                bagimsiz ve tekrarlanabilir olur.
            frame_index: Kare sirasi.
        """
        # --- 1) Tespit ---
        processed = self.detector.preprocess(frame)
        detections = self.detector.detect(processed, preprocess=False)
 
        # --- 2) Takip ---
        # GMC (kamera hareketi telafisi) HAM kare ile beslenir: CLAHE
        # uyarlanir oldugundan ayni noktanin parlakligi kareden kareye
        # degisir ve optik akisin parlaklik sabitligi varsayimini bozar.
        tracks = self.tracker.update(detections, frame)
 
        persons = [t for t in tracks if t.class_name == PERSON_CLASS_NAME]
        items = [t for t in tracks if t.class_name != PERSON_CLASS_NAME]
 
        # --- 3) Kalici kimlik ---
        person_boxes, uuid_by_track = self._identify_persons(
            frame, persons, timestamp, frame_index
        )
 
        # --- 4) Sahiplik ---
        candidates = [(uuid, box) for uuid, box in person_boxes.items()]
        item_records = self._register_items(items, candidates, timestamp)
 
        # --- 5) Unutulan esya karari ---
        warnings = self._evaluate_items(item_records, person_boxes, timestamp)
 
        # --- 6) Bellek bakimi ---
        self.memory.remove_expired_tracks(timestamp)
        self.monitor.prune(list(self.memory.items))
 
        # --- 7) Cizim ---
        return self._render(
            frame, persons, items, item_records, person_boxes, uuid_by_track, warnings
        )
 
    # ----------------------------------------------------------------
    #  3) KIMLIK COZUMLEME
    # ----------------------------------------------------------------
 
    def _identify_persons(
            # Takip edilen kişileri kalıcı UUID kimlikleriyle eşleştirir. Gerekli durumlarda ReID işlemini başlatır.
        self,
        frame: np.ndarray,
        persons: Sequence[Track],
        timestamp: float,
        frame_index: int,
    ) -> Tuple[Dict[str, BBox], Dict[int, str]]:
        """Her kisi Track'ini kalici bir Person UUID'ye baglar.
 
        Returns:
            (Person UUID -> bbox, Track ID -> Person UUID)
        """
        resolved: Dict[str, BBox] = {}
        uuid_by_track: Dict[int, str] = {}
        pending: List[Track] = []
 
        # Track ID'si zaten bir UUID'ye bagli olanlar: ReID'e gerek yok.
        for track in persons:
            person = self.memory.find_person_by_track(track.track_id)
            if person is None:
                pending.append(track)
                continue
 
            last = self._last_reid_frame.get(track.track_id, -self.config.REID_INTERVAL)
            if frame_index - last >= self.config.REID_INTERVAL:
                pending.append(track)  # embedding tazelenecek
            else:
                self.memory.observe_person(
                    person.uuid, track.track_id, track.bbox, timestamp=timestamp
                )
                resolved[person.uuid] = track.bbox
                uuid_by_track[track.track_id] = person.uuid
 
        if pending:
            self._run_reid(
                frame, pending, resolved, uuid_by_track, timestamp, frame_index
            )
        return resolved, uuid_by_track
 
    def _run_reid(
            # OSNet kullanarak kişilerin embeddinglerini çıkarır, mevcut kişilerle eşleştirir veya yeni bir kişi oluşturur.
        self,
        frame: np.ndarray,
        pending: Sequence[Track],
        resolved: Dict[str, BBox],
        uuid_by_track: Dict[int, str],
        timestamp: float,
        frame_index: int,
    ) -> None:
        """OSNet ile kimlik tahmini yapar ve hafizayi gunceller.
 
        Embedding'ler tek bir toplu cagrida uretilir (GPU verimliligi),
        eslestirme ise tek tek yapilir; boylece ayni UUID'nin ayni karede
        iki kisiye atanmasi engellenebilir.
        """
        crops = [crop_bbox(frame, track.bbox) for track in pending]
        usable = [
            index
            for index, crop in enumerate(crops)
            if ReID.is_valid_crop(crop, self.config.REID_MIN_CROP_HEIGHT)
        ]
        if not usable:
            return
 
        embeddings = self.reid.extract_embeddings([crops[i] for i in usable])
        gallery = self.memory.get_gallery()
        used = set(resolved)  # Bu karede baska kisiye verilmis UUID'ler
 
        for index, embedding in zip(usable, embeddings):
            track = pending[index]
            result = (
                self.reid.match(embedding, gallery, exclude=used)
                if gallery
                else None
            )
 
            if result is not None and result.is_matched and result.uuid:
                person = self.memory.observe_person(
                    result.uuid, track.track_id, track.bbox, embedding, timestamp
                )
                uuid = result.uuid
            elif result is not None and result.is_uncertain:
                # Emin degiliz: yanlis UUID atamaktansa bu kareyi atla.
                # Kisi yalnizca Track ID ile gosterilir.
                continue
            else:
                person = self.memory.add_person(
                    track_id=track.track_id,
                    bbox=track.bbox,
                    embedding=embedding,
                    timestamp=timestamp,
                )
                uuid = person.uuid
                logger.info("Yeni kisi: %s (track=%d)", uuid, track.track_id)
 
            used.add(uuid)
            resolved[uuid] = track.bbox
            uuid_by_track[track.track_id] = uuid
            self._last_reid_frame[track.track_id] = frame_index
 
    # ----------------------------------------------------------------
    #  4) SAHIPLIK
    # ----------------------------------------------------------------
 
    def _register_items(
            # Tespit edilen eşyaları hafızaya kaydeder ve uygun kişilere sahiplik atamasını yapar.
        self,
        items: Sequence[Track],
        candidates: Sequence[Tuple[str, BBox]],
        timestamp: float,
    ) -> Dict[int, ItemMemory]:
        """Esyalari hafizaya kaydeder ve gerekiyorsa sahiplerini atar.

        Sahiplik KARARI tamamen association_memory'deki
        register_item -> try_assign_owner zincirinde verilir. Burada
        mesafe kontrolunu tekrarlayan veya ATLAYAN kod bulunmamalidir.

        Returns:
            Track ID -> ItemMemory
        """
        records: Dict[int, ItemMemory] = {}
        for track in items:
            records[track.track_id] = self.memory.register_item(
                class_id=track.class_id,
                class_name=track.class_name,
                track_id=track.track_id,
                bbox=track.bbox,
                person_candidates=candidates,
                timestamp=timestamp,
            )
        return records
 
    # ----------------------------------------------------------------
    #  5) UNUTULAN ESYA KARARI
    # ----------------------------------------------------------------
 
    def _evaluate_items(
            # Her eşyanın durumunu değerlendirir.
        self,
        records: Dict[int, ItemMemory],
        person_boxes: Dict[str, BBox],
        timestamp: float,
    ) -> List[WarningMessage]:
        """Gorunen esyalarin durumunu gunceller ve uyarilari uretir."""
        warnings: List[WarningMessage] = []
 
        for item in records.values():
            if item.owner_uuid is None:
                continue  # Sahibi bilinmeyen esya icin karar verilemez
 
            owner_bbox = person_boxes.get(item.owner_uuid)
            previous = item.status
            status = self.monitor.evaluate(item, owner_bbox, timestamp)
            self.memory.set_status(item.uuid, status)
 
            if status is not previous:
                logger.info(
                    "%s (%s) durumu: %s -> %s | sahip=%s | sure=%.1f sn",
                    item.uuid,
                    item.class_name,
                    previous.value,
                    status.value,
                    item.owner_uuid,
                    self.monitor.elapsed_away(item.uuid, timestamp),
                )
 
            if status is ItemStatus.ABANDONED:
                warnings.append(
                    WarningMessage(
                        "ABANDONED ITEM",
                        [f"{item.class_name.title()} {item.uuid}"],
                    )
                )
            elif status is ItemStatus.LOST:
                warnings.append(
                    WarningMessage(
                        "WARNING",
                        [
                            f"Person {item.owner_uuid}",
                            f"Forgot {item.class_name.title()} {item.uuid}",
                        ],
                    )
                )
        return warnings
 
    # ----------------------------------------------------------------
    #  7) CIZIM
    # ----------------------------------------------------------------
 
    def _render(
            # Çizim için gerekli tüm bilgileri hazırlar ve sonuçların ekrana çizilmesini Visualizer sınıfına bırakır.
        self,
        frame: np.ndarray,
        persons: Sequence[Track],
        items: Sequence[Track],
        records: Dict[int, ItemMemory],
        person_boxes: Dict[str, BBox],
        uuid_by_track: Dict[int, str],
        warnings: Sequence[WarningMessage],
    ) -> np.ndarray:
        """Cizilecek verileri hazirlar ve `visualization.py`'ye devreder."""
        objects: List[VisualObject] = []
        associations: List[Tuple[BBox, BBox]] = []
 
        for track in persons:
            objects.append(
                VisualObject(
                    bbox=track.bbox,
                    class_name=track.class_name,
                    track_id=track.track_id,
                    uuid=uuid_by_track.get(track.track_id),
                    confidence=track.confidence,
                )
            )
 
        for track in items:
            item = records.get(track.track_id)
            if item is None:
                continue
            objects.append(
                VisualObject(
                    bbox=track.bbox,
                    class_name=track.class_name,
                    track_id=track.track_id,
                    uuid=item.uuid,
                    owner_uuid=item.owner_uuid,
                    confidence=track.confidence,
                    status=None if item.status is ItemStatus.NORMAL else item.status.value,
                )
            )
            owner_bbox = person_boxes.get(item.owner_uuid or "")
            if owner_bbox is not None:
                associations.append((owner_bbox, track.bbox))
 
        return self.visualizer.draw_frame(
            frame,
            objects=objects,
            associations=associations,
            warnings=warnings,
            stats=self._build_stats(persons, items, records),
            fps=self.fps_meter.value,
        )
 
    def _build_stats(
            # Ekranda gösterilecek istatistikleri (kişi sayısı, eşya sayısı, unutulan eşya sayısı, aktif takip sayısı vb.) hesaplar.
        self,
        persons: Sequence[Track],
        items: Sequence[Track],
        records: Dict[int, ItemMemory],
    ) -> Dict[str, int]:
        """HUD sayimlarini hazirlar (sayim burada yapilir, cizimde degil)."""
        counts = {label: 0 for label in _HUD_LABELS.values()}
        counts[_HUD_LABELS[PERSON_CLASS_NAME]] = len(persons)
        for track in items:
            label = _HUD_LABELS.get(track.class_name)
            if label:
                counts[label] += 1
 
        forgotten = sum(
            1
            for item in records.values()
            if item.status in (ItemStatus.LOST, ItemStatus.ABANDONED)
        )
        counts["Forgotten Items"] = forgotten
        counts["Active Tracks"] = self.tracker.active_track_count
        return counts
 
    # ----------------------------------------------------------------
    #  ANA DONGU
    # ----------------------------------------------------------------
 
    def run(self, source, output_path: Optional[Path], show_window: bool) -> None:
        # Sistemin ana çalışma döngüsüdür. Videoyu kare kare okuyarak tüm işleme sürecini yürütür, 
        # görüntüyü gösterir ve istenirse çıktı videosunu kaydeder.
        """Video kaynagini bastan sona isler."""
        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            raise RuntimeError(f"Video kaynagi acilamadi: {source}")
 
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0 or math.isnan(fps):
            fps = float(self.config.TRACKER_FPS)
            logger.warning("Video FPS okunamadi. %.0f varsayildi.", fps)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
 
        writer = self._create_writer(output_path, fps, width, height)
        frame_index = 0
 
        logger.info(
            "Isleme basliyor | %dx%d @ %.1f FPS | %s kare",
            width, height, fps, total if total > 0 else "?",
        )
 
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
 
                # VIDEO zamani: sonuclar isleme hizindan bagimsiz olur.
                timestamp = frame_index / fps
                annotated = self.process_frame(frame, timestamp, frame_index)
                self.fps_meter.tick()
 
                if writer is not None:
                    writer.write(annotated)
                if show_window:
                    annotated=cv2.resize(annotated,(1280,720))
                    cv2.imshow(WINDOW_NAME, annotated)
                    if cv2.waitKey(1) & 0xFF in QUIT_KEYS:
                        logger.info("Kullanici tarafindan durduruldu.")
                        break
 
                frame_index += 1
                if frame_index % PROGRESS_INTERVAL == 0:
                    stats = self.memory.stats()
                    logger.info(
                        "Kare %d%s | %.1f FPS | kisi=%d esya=%d terk=%d",
                        frame_index,
                        f"/{total}" if total > 0 else "",
                        self.fps_meter.value,
                        stats["persons_total"],
                        stats["items_total"],
                        stats["items_abandoned"],
                    )
        finally:
            capture.release()
            if writer is not None:
                writer.release()
            if show_window:
                cv2.destroyAllWindows()
 
        self._log_summary(frame_index, output_path if writer is not None else None)
 
    def _create_writer(
            # Çıktı videosu kaydedilecekse VideoWriter nesnesini oluşturur ve hazırlar.
        self, output_path: Optional[Path], fps: float, width: int, height: int
    ) -> Optional[cv2.VideoWriter]:
        if output_path is None:
            return None
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            logger.error("Cikti dosyasi olusturulamadi: %s", output_path)
            return None
        return writer
 
    def _log_summary(self, frame_count: int, output_path: Optional[Path]) -> None:
        # Video işleme tamamlandıktan sonra toplam kişi, eşya, sahiplik ilişkisi ve unutulan eşya gibi özet bilgileri log olarak yazdırır.
        stats = self.memory.stats()
        logger.info("=" * 58)
        logger.info("Islenen kare      : %d", frame_count)
        logger.info("Toplam kisi       : %d", stats["persons_total"])
        logger.info("Toplam esya       : %d", stats["items_total"])
        logger.info("Sahiplik iliskisi : %d", stats["associations"])
        logger.info("Terk edilmis esya : %d", stats["items_abandoned"])
 
        for item in self.memory.abandoned_items():
            logger.info(
                "  ! %s (%s) - sahip: %s",
                item.uuid, item.class_name, item.owner_uuid or "bilinmiyor",
            )
        if output_path is not None:
            logger.info("Cikti             : %s", output_path)
        logger.info("=" * 58)
 
 
# =====================================================================
#  GIRIS NOKTASI
# =====================================================================
 
 
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    # Komut satırından girilen parametreleri (video, output, no-save, no-show, env vb.) okuyup programa aktarır.
    parser = argparse.ArgumentParser(
        description="Kisi-esya sahipligi takibi ve unutulan esya tespiti."
    )
    parser.add_argument("--video", help="Video dosyasi veya kamera indeksi (ornek: 0)")
    parser.add_argument("--output", help="Cikti videosunun yolu")
    parser.add_argument("--no-save", action="store_true", help="Cikti videosu kaydetme")
    parser.add_argument("--no-show", action="store_true", help="Pencere acma")
    parser.add_argument("--env", help="Alternatif .env dosyasi")
    return parser.parse_args(argv)
 
 
def _resolve_source(config: Config):
    # Kullanılacak video kaynağını belirler. Girilen değer kamera indeksi ise kamerayı, dosya yolu ise ilgili video dosyasını kullanır.
    """Video kaynagini cozer; sayisal deger kamera indeksi kabul edilir."""
    value = config.VIDEO_PATH
    if str(value).isdigit():
        return int(value)
    path = config.resolve_path(value)
    if not path.exists():
        raise FileNotFoundError(f"Video bulunamadi: {path}")
    return str(path)
 
 
def main(argv: Optional[Sequence[str]] = None) -> int:
    # Programın ana başlangıç fonksiyonudur
    args = parse_args(argv)
 
    overrides = {}
    if args.video:
        overrides["VIDEO_PATH"] = args.video
    if args.output:
        overrides["OUTPUT_PATH"] = args.output
    if args.no_save:
        overrides["SAVE_OUTPUT"] = False
    if args.no_show:
        overrides["SHOW_WINDOW"] = False
 
    config = load_config(env_path=Path(args.env) if args.env else None, **overrides)
    setup_logger(
        level=config.LOG_LEVEL,
        log_file=config.resolve_path(config.LOG_FILE) if config.LOG_TO_FILE else None,
    )
 
    try:
        source = _resolve_source(config)
        output = config.resolve_path(config.OUTPUT_PATH) if config.SAVE_OUTPUT else None
        system = ForgottenItemSystem(config)
        system.run(source, output, config.SHOW_WINDOW)
    except (FileNotFoundError, RuntimeError) as exc:
        logger.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        logger.info("Kullanici tarafindan kesildi.")
        return 130
    return 0
 
 
if __name__ == "__main__":
    sys.exit(main())