#!/usr/bin/env python3
"""
install.py
==========

Projenin ihtiyac duydugu kutuphaneleri kontrol eder ve **yalnizca eksik
olanlari** kurar. Zaten kurulu olan paketlere dokunmaz.

Kullanim:
    python install.py                 # eksikleri kur
    python install.py --dry-run       # hicbir sey kurma, sadece rapor ver
    python install.py --cuda cu121    # PyTorch icin CUDA surumunu sec
    python install.py --cuda cpu      # GPU yoksa / istemiyorsan
    python install.py --reid boxmot   # ReID arka ucunu sec

Onemli ayrinti:
    PyTorch, ultralytics'ten ONCE kurulur. Aksi halde ultralytics kendi
    bagimliligi olarak torch'un CPU surumunu ceker ve ekran karti
    kullanilamaz hale gelir.
"""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import importlib.util
import platform
import re
import subprocess
import sys
import sysconfig
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent
MIN_PYTHON = (3, 9)

OK, MISSING, OLD, FAIL = "[VAR]", "[YOK]", "[ESKI]", "[HATA]"

# --break-system-packages gibi tum pip cagrilarina eklenecek argumanlar
EXTRA_PIP_ARGS: List[str] = []

TORCH_INDEX = "https://download.pytorch.org/whl"
PYTORCH_HELP = "https://pytorch.org/get-started/locally/"

# Surucunun bildirdigi CUDA surumune gore tekerlek (wheel) etiketi.
# En yeniden eskiye dogru denenir.
CUDA_WHEELS: Tuple[Tuple[float, str], ...] = (
    (12.6, "cu126"),
    (12.4, "cu124"),
    (12.1, "cu121"),
    (11.8, "cu118"),
)


@dataclass
class Package:
    """Kurulumu kontrol edilecek tek bir paket."""

    import_name: str          # import ederken kullanilan ad (cv2)
    pip_name: str             # pip ile kurulurken kullanilan ad (opencv-python)
    purpose: str              # ne ise yaradigi
    min_version: Optional[str] = None
    # Surum sorgusu icin denenecek dagitim adlari. opencv gibi paketlerin
    # birden fazla dagitimi ayni modulu saglar.
    dist_names: Sequence[str] = field(default_factory=tuple)

    def candidates(self) -> Sequence[str]:
        return tuple(self.dist_names) or (self.pip_name,)


# ---------------------------------------------------------------------
#  PAKET LISTESI
#  requirements.txt duz `pip install -r` icindir; buradaki tablo ek
#  olarak import adlarini ve amaclari da tasir (kontrol icin gerekli).
# ---------------------------------------------------------------------

CORE_PACKAGES: List[Package] = [
    Package("numpy", "numpy", "Dizi ve embedding islemleri", "1.26.0"),
    Package(
        "cv2",
        "opencv-python",
        "Video okuma/yazma, CLAHE, cizim",
        "4.9.0",
        dist_names=("opencv-python", "opencv-contrib-python", "opencv-python-headless"),
    ),
    Package("dotenv", "python-dotenv", ".env dosyasinin okunmasi", "1.0.0"),
]

TORCH_PACKAGES: List[Package] = [
    Package("torch", "torch", "Derin ogrenme calisma zamani", "2.2.0"),
    Package("torchvision", "torchvision", "Goruntu modelleri ve donusumler", "0.17.0"),
]

YOLO_PACKAGES: List[Package] = [
    Package("ultralytics", "ultralytics", "YOLO tespiti + BoT-SORT takibi", "8.3.0"),
]

REID_BACKENDS = {
    "boxmot": Package(
        "boxmot", "boxmot", "OSNet ReID arka ucu (pip ile kurulur)", None
    ),
    "torchreid": Package(
        "torchreid",
        "git+https://github.com/KaiyangZhou/deep-person-reid.git",
        "OSNet ReID arka ucu (resmi kaynak, git ile kurulur)",
        None,
        dist_names=("torchreid",),
    ),
}

REQUIRED_DIRS = ("assets", "results", "models")


# =====================================================================
#  KONTROL YARDIMCILARI
# =====================================================================


def parse_version(text: str) -> Tuple[int, ...]:
    """'4.13.0.post1' -> (4, 13, 0)"""
    parts: List[int] = []
    for chunk in re.split(r"[.\-+_]", text):
        match = re.match(r"^(\d+)", chunk)
        if not match:
            break
        parts.append(int(match.group(1)))
    return tuple(parts) or (0,)


def version_satisfies(installed: Optional[str], minimum: Optional[str]) -> bool:
    """Surum yeterli mi? Surum okunamazsa yeterli kabul edilir."""
    if minimum is None or installed is None:
        return True
    return parse_version(installed) >= parse_version(minimum)


def installed_version(package: Package) -> Optional[str]:
    for name in package.candidates():
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return None


def is_importable(import_name: str) -> bool:
    """Modulu CALISTIRMADAN varligini kontrol eder."""
    try:
        return importlib.util.find_spec(import_name) is not None
    except (ImportError, ValueError):
        return False


def inspect(package: Package) -> Tuple[str, Optional[str]]:
    """Paketin durumunu dondurur: (OK | MISSING | OLD, surum)"""
    if not is_importable(package.import_name):
        return MISSING, None
    version = installed_version(package)
    if not version_satisfies(version, package.min_version):
        return OLD, version
    return OK, version


# =====================================================================
#  KURULUM
# =====================================================================


def in_virtualenv() -> bool:
    """Sanal ortam (venv) icinde mi calisiyoruz?"""
    return sys.prefix != sys.base_prefix


def is_externally_managed() -> bool:
    """PEP 668: dagitim tarafindan yonetilen Python mu?

    Debian/Ubuntu gibi dagitimlarda sistem Python'una dogrudan pip ile
    kurulum yapilmasi engellenir. Bu durumda venv kullanilmalidir.
    """
    stdlib = sysconfig.get_paths().get("stdlib")
    return bool(stdlib) and (Path(stdlib) / "EXTERNALLY-MANAGED").exists()


def print_venv_help() -> None:
    """Sanal ortam olusturma talimatlarini yazdirir."""
    windows = platform.system() == "Windows"
    activate = ".venv\\Scripts\\activate" if windows else "source .venv/bin/activate"
    print()
    print("  Bu Python dagitim tarafindan yonetiliyor (PEP 668); sisteme")
    print("  dogrudan kurulum yapilamaz. Iki secenek var:")
    print()
    print("  1) Sanal ortam kullanin (ONERILEN):")
    print(f"       {Path(sys.executable).name} -m venv .venv")
    print(f"       {activate}")
    print("       python install.py")
    print()
    print("  2) Sistem Python'una kurmayi zorlayin (isletim sisteminizin")
    print("     paketlerini bozabilir):")
    print("       python install.py --break-system-packages")
    print()


def pip_install(targets: Sequence[str], extra_args: Sequence[str] = ()) -> bool:
    """Paketleri MEVCUT Python yorumlayicisina kurar.

    `sys.executable -m pip` kullanmak kritiktir: sistemde birden fazla
    Python varsa paketlerin dogru ortama gitmesini garanti eder.
    """
    command = [sys.executable, "-m", "pip", "install", *EXTRA_PIP_ARGS, *extra_args, *targets]
    print(f"    $ {' '.join(command[2:])}")
    try:
        result = subprocess.run(command, check=False)
    except OSError as exc:
        print(f"    {FAIL} pip calistirilamadi: {exc}")
        return False
    return result.returncode == 0


def detect_gpu() -> Optional[float]:
    """nvidia-smi uzerinden surucunun destekledigi CUDA surumunu okur."""
    try:
        result = subprocess.run(
            ["nvidia-smi"], capture_output=True, text=True, timeout=15
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    match = re.search(r"CUDA Version:\s*([\d.]+)", result.stdout)
    if not match:
        return 0.0  # GPU var ama surum okunamadi
    try:
        return float(match.group(1))
    except ValueError:
        return 0.0


def wheel_tag_for(cuda_version: float) -> str:
    for minimum, tag in CUDA_WHEELS:
        if cuda_version >= minimum:
            return tag
    return CUDA_WHEELS[-1][1]


def torch_index_args(choice: str, cuda_version: Optional[float]) -> Tuple[List[str], str]:
    """PyTorch icin pip argumanlarini ve aciklamasini uretir."""
    if choice == "cpu":
        return ["--index-url", f"{TORCH_INDEX}/cpu"], "CPU surumu"
    if choice != "auto":
        return ["--index-url", f"{TORCH_INDEX}/{choice}"], f"{choice} surumu"

    if cuda_version is None:
        return ["--index-url", f"{TORCH_INDEX}/cpu"], "GPU bulunamadi, CPU surumu"

    # Linux'ta PyPI'daki varsayilan tekerlek zaten CUDA icerir.
    # Windows'ta varsayilan tekerlek CPU'dur; CUDA icin index gerekir.
    if platform.system() == "Windows":
        tag = wheel_tag_for(cuda_version or 0.0)
        return ["--index-url", f"{TORCH_INDEX}/{tag}"], f"Windows + GPU, {tag}"
    return [], "Linux varsayilan tekerlegi (CUDA dahil)"


# =====================================================================
#  ADIMLAR
# =====================================================================


def report(packages: Sequence[Package]) -> List[Package]:
    """Durumu yazdirir ve kurulmasi gerekenleri dondurur."""
    needed: List[Package] = []
    for package in packages:
        status, version = inspect(package)
        detail = f"{version}" if version else "kurulu degil"
        if status is OK:
            print(f"  {OK:7s} {package.pip_name:22s} {detail:14s} {package.purpose}")
        else:
            reason = (
                f"{detail} < {package.min_version} gerekli"
                if status is OLD
                else "kurulacak"
            )
            print(f"  {status:7s} {package.pip_name:22s} {reason:14s} {package.purpose}")
            needed.append(package)
    return needed


def install_group(
    title: str,
    packages: Sequence[Package],
    dry_run: bool,
    extra_args: Sequence[str] = (),
    note: str = "",
) -> bool:
    print(f"\n{title}")
    if note:
        print(f"  ({note})")
    needed = report(packages)

    if not needed:
        print("  -> Hepsi kurulu, atlaniyor.")
        return True
    if dry_run:
        print(f"  -> Kurulacakti: {', '.join(p.pip_name for p in needed)}")
        return True

    targets = [
        f"{p.pip_name}>={p.min_version}" if p.min_version else p.pip_name
        for p in needed
    ]
    if not pip_install(targets, extra_args):
        print(f"  {FAIL} Kurulum basarisiz: {', '.join(targets)}")
        return False
    print("  -> Tamamlandi.")
    return True


def ensure_directories(dry_run: bool) -> None:
    print("\n[5/7] Proje klasorleri")
    for name in REQUIRED_DIRS:
        path = PROJECT_ROOT / name
        if path.exists():
            print(f"  {OK:7s} {name}/")
        elif dry_run:
            print(f"  {MISSING:7s} {name}/  olusturulacakti")
        else:
            path.mkdir(parents=True, exist_ok=True)
            print(f"  {OK:7s} {name}/  olusturuldu")


def check_weights() -> None:
    """Model agirliklarini kontrol eder; eksikse ne yapilacagini soyler."""
    print("\n[6/7] Model agirliklari")

    yolo = PROJECT_ROOT / "yolo11m.pt"
    if yolo.exists():
        size = yolo.stat().st_size / 1e6
        print(f"  {OK:7s} yolo11m.pt ({size:.0f} MB)")
    else:
        print(f"  {MISSING:7s} yolo11m.pt")
        print("          Ultralytics ilk calistirmada otomatik indirir; islem yok.")

    osnet = PROJECT_ROOT / "models"
    found = list(osnet.glob("osnet*")) if osnet.exists() else []
    if found:
        print(f"  {OK:7s} {found[0].name}")
    else:
        print(f"  {MISSING:7s} models/osnet_x1_0_*.pt")
        print("          ReID agirligi gerekiyor. Secenekler:")
        print("            - boxmot kuruluysa ilk calistirmada otomatik iner")
        print("            - torchreid model zoo'sundan elle indirilebilir")
        print("            - .env icindeki OSNET_MODEL_PATH degerini guncelleyin")


def verify() -> bool:
    """Kurulum sonrasi gercek import denemesi ve GPU kontrolu."""
    print("\n[7/7] Dogrulama")
    everything_ok = True

    for import_name, label in (
        ("numpy", "numpy"),
        ("cv2", "opencv"),
        ("dotenv", "python-dotenv"),
        ("torch", "torch"),
        ("ultralytics", "ultralytics"),
    ):
        try:
            module = __import__(import_name)
            version = getattr(module, "__version__", "?")
            print(f"  {OK:7s} import {label:16s} {version}")
        except Exception as exc:
            print(f"  {FAIL:7s} import {label:16s} {exc}")
            everything_ok = False

    try:
        import torch

        if torch.cuda.is_available():
            print(f"  {OK:7s} CUDA kullanilabilir  {torch.cuda.get_device_name(0)}")
        else:
            print(f"  {MISSING:7s} CUDA yok            sistem CPU uzerinde calisacak")
            print(f"          GPU bekliyorsaniz: {PYTORCH_HELP}")
    except Exception:
        pass

    reid_ready = any(is_importable(name) for name in ("torchreid", "boxmot"))
    if reid_ready:
        print(f"  {OK:7s} ReID arka ucu hazir")
    else:
        print(f"  {MISSING:7s} ReID arka ucu yok    reid.py calismaz")
        everything_ok = False

    return everything_ok


# =====================================================================
#  GIRIS NOKTASI
# =====================================================================


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Eksik kutuphaneleri tespit edip yalnizca onlari kurar."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Kurulum yapma, sadece durumu raporla"
    )
    parser.add_argument(
        "--cuda",
        default="auto",
        help="PyTorch surumu: auto | cpu | cu118 | cu121 | cu124 | cu126",
    )
    parser.add_argument(
        "--break-system-packages",
        action="store_true",
        help="PEP 668 korumasini asarak sistem Python'una kur (riskli)",
    )
    parser.add_argument(
        "--reid",
        default="boxmot",
        choices=("boxmot", "torchreid", "none"),
        help="ReID arka ucu (varsayilan: boxmot)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    print("=" * 70)
    print("  Unutulan Esya Tespit Sistemi - Kurulum")
    print("=" * 70)
    print(f"  Python : {platform.python_version()} ({sys.executable})")
    print(f"  Sistem : {platform.system()} {platform.machine()}")

    if sys.version_info < MIN_PYTHON:
        print(f"\n{FAIL} Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]}+ gerekiyor.")
        return 1
    if not is_importable("pip"):
        print(f"\n{FAIL} pip bulunamadi. Once pip kurun.")
        return 1

    if in_virtualenv():
        print("  Ortam : sanal ortam (venv)")
    elif is_externally_managed():
        print("  Ortam : sistem Python'u (PEP 668 korumali)")
        if args.break_system_packages:
            EXTRA_PIP_ARGS.append("--break-system-packages")
            print(f"  {FAIL} --break-system-packages verildi, koruma asiliyor.")
        elif not args.dry_run:
            print_venv_help()
            return 1
    else:
        print("  Ortam : sistem Python'u")

    cuda_version = detect_gpu()
    if cuda_version is None:
        print("  GPU    : bulunamadi (nvidia-smi yok)")
    else:
        print(f"  GPU    : NVIDIA, surucu CUDA {cuda_version or 'bilinmiyor'}")

    if args.dry_run:
        print("\n  ** DENEME MODU: hicbir sey kurulmayacak **")

    success = True

    # 1) Cekirdek paketler
    success &= install_group("[1/7] Cekirdek paketler", CORE_PACKAGES, args.dry_run)

    # 2) PyTorch - ultralytics'ten ONCE
    index_args, description = torch_index_args(args.cuda, cuda_version)
    success &= install_group(
        "[2/7] PyTorch",
        TORCH_PACKAGES,
        args.dry_run,
        extra_args=index_args,
        note=f"{description}. Ultralytics'ten once kurulur ki GPU surumu korunsun.",
    )

    # 3) YOLO + BoT-SORT
    success &= install_group("[3/7] YOLO ve takip", YOLO_PACKAGES, args.dry_run)

    # 3b) ReID arka ucu
    if args.reid == "none":
        print("\n[4/7] ReID arka ucu\n  -> --reid none verildi, atlaniyor.")
    else:
        package = REID_BACKENDS[args.reid]
        already = any(is_importable(name) for name in ("torchreid", "boxmot"))
        print("\n[4/7] ReID arka ucu (OSNet)")
        if already:
            found = "torchreid" if is_importable("torchreid") else "boxmot"
            print(f"  {OK:7s} {found:22s} zaten kurulu, atlaniyor.")
        elif args.dry_run:
            print(f"  {MISSING:7s} {args.reid:22s} kurulacakti")
        else:
            print(f"  {MISSING:7s} {args.reid:22s} {package.purpose}")
            if not pip_install([package.pip_name]):
                print(f"  {FAIL} {args.reid} kurulamadi.")
                print("       Alternatif: python install.py --reid torchreid")
                print("       veya .env icinde REID_BACKEND=torchscript kullanin.")
                success = False

    ensure_directories(args.dry_run)
    check_weights()

    if args.dry_run:
        print("\n" + "=" * 70)
        print("  Deneme modu tamamlandi. Gercek kurulum: python install.py")
        print("=" * 70)
        return 0

    verified = verify()

    print("\n" + "=" * 70)
    if success and verified:
        print("  Kurulum tamam. Calistirmak icin:  python main.py")
    else:
        print("  Kurulum eksik tamamlandi. Yukaridaki [HATA] satirlarina bakin.")
    print("=" * 70)
    return 0 if (success and verified) else 1


if __name__ == "__main__":
    sys.exit(main())
