import tempfile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.feature import graycomatrix, graycoprops
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

IMG_SIZE = (128, 128)
LEVELS = 32  
DISTANCES = [1, 2, 3]
ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SKIP_DIRS = {"mask", "masks", "__macosx"}
IGNORE_DIRS = {"train", "test", "valid", "val", "validation", "images", "image",
               "data", "dataset", "__macosx"}


def load_gray(source, bbox=None) -> np.ndarray:
    """Buka gambar -> (crop bbox bila ada) -> grayscale uint8 berukuran IMG_SIZE."""
    img = Image.open(source)
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(img.width, x2), min(img.height, y2)
        if x2 - x1 >= 4 and y2 - y1 >= 4:
            img = img.crop((x1, y1, x2, y2))
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        bg.alpha_composite(img)
        img = bg
    img = img.convert("L").resize(IMG_SIZE)
    return np.array(img, dtype=np.uint8)


def glcm_features(gray: np.ndarray) -> np.ndarray:
    """6 properti x 3 jarak x 4 sudut = 72 fitur."""
    quantized = (gray // (256 // LEVELS)).astype(np.uint8)
    glcm = graycomatrix(quantized, distances=DISTANCES, angles=ANGLES,
                        levels=LEVELS, symmetric=True, normed=True)
    return np.concatenate([graycoprops(glcm, p).flatten() for p in PROPS])


def feature_summary(feats: np.ndarray) -> dict:
    """Rata-rata tiap properti GLCM (untuk ditampilkan sebagai detail)."""
    per_prop = len(DISTANCES) * len(ANGLES)
    return {p: float(feats[i * per_prop:(i + 1) * per_prop].mean())
            for i, p in enumerate(PROPS)}


def parse_annotation(text: str):
    """Format A: 'namafile kelas [subset] x1 y1 x2 y2' (logo dicrop)
    Format B: 'namafile kelas' (foto utuh). Pemisah spasi/tab/koma."""
    rows = []
    for line in text.splitlines():
        tok = line.replace(",", " ").split()
        if len(tok) < 2 or Path(tok[0]).suffix.lower() not in IMG_EXT:
            continue
        bbox = None
        if len(tok) >= 6:
            try:
                bbox = tuple(int(float(v)) for v in tok[-4:])
            except ValueError:
                bbox = None
        rows.append((tok[0], tok[1], bbox))
    return rows


def find_label(path: Path, root: Path) -> str:
    for parent in path.relative_to(root).parents:
        name = parent.name
        if name and name.lower() not in IGNORE_DIRS:
            return name
    return ""


def detect_split(path: Path, root: Path) -> str:
    """Kenali pembagian bawaan dataset dari nama folder: train / val / test."""
    for part in path.relative_to(root).parts[:-1]:
        low = part.lower()
        if low == "train":
            return "train"
        if low in ("val", "valid", "validation"):
            return "val"
        if low == "test":
            return "test"
    return ""


def build_dataset(zip_path, annotation_text=None, max_per_class=300, on_progress=None,
                  classes=None, split_caps=None, keep_images=True):
    """Ekstrak ZIP lalu hitung fitur GLCM.
    Mengembalikan X, y, groups, splits, images, t_glcm
      images = gambar abu-abu 128x128 uint8 (input deep learning), None jika keep_images=False
      t_glcm = rata-rata waktu ekstraksi GLCM per gambar (detik), dipakai untuk membandingkan waktu

    splits = 'train' / 'val' / 'test' (dari nama folder) atau '' bila tidak ada.
    split_caps = {'train': N, 'val': N, 'test': M} -> batas gambar per kelas PER split
                 (dipakai untuk mode pembagian bawaan); jika None, batas per kelas = max_per_class.
    """
    import random
    import time

    X, y, groups, splits, images = [], [], [], [], []
    t_glcm_total = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(tmp)
        root = Path(tmp)
        files = [p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT
                 and "__macosx" not in str(p).lower()
                 and not ({x.lower() for x in p.relative_to(root).parts} & SKIP_DIRS)]

        samples = []  # (path, label, bbox, group, split)
        if annotation_text:
            by_name = {p.name.lower(): p for p in files}
            for fname, lab, bbox in parse_annotation(annotation_text):
                p = by_name.get(fname.lower())
                if p is not None:
                    samples.append((p, lab, bbox, p.name, ""))
        else:
            for p in files:
                lab = find_label(p, root)
                if lab:
                    samples.append((p, lab, None, str(p.relative_to(root)),
                                    detect_split(p, root)))

        if classes:  
            wanted = {c.lower() for c in classes}
            samples = [s for s in samples if s[1].lower() in wanted]

        samples.sort(key=lambda s: str(s[0]))
        random.Random(42).shuffle(samples)

        count, limited = {}, []
        for item in samples:
            if split_caps:
                key, cap = (item[1], item[4]), split_caps.get(item[4], max_per_class)
            else:
                key, cap = item[1], max_per_class
            count[key] = count.get(key, 0) + 1
            if count[key] <= cap:
                limited.append(item)

        for i, (p, lab, bbox, grp, spl) in enumerate(limited):
            try:
                gray = load_gray(p, bbox)
                t0 = time.perf_counter()
                feats = glcm_features(gray)
                t_glcm_total += time.perf_counter() - t0
                X.append(feats)
                if keep_images:
                    images.append(gray)
                y.append(lab)
                groups.append(grp)
                splits.append(spl)
            except Exception:
                pass  # skip gambar rusak
            if on_progress:
                on_progress(i + 1, len(limited))
    t_glcm = t_glcm_total / max(1, len(X))
    return (np.array(X), np.array(y), np.array(groups), np.array(splits),
            np.array(images, dtype=np.uint8) if keep_images else None, t_glcm)


def build_model(name: str, proba: bool = True):
    """Machine learning klasik pada fitur GLCM: 'svm' atau 'rf'.
    proba=False mempercepat SVM (dipakai saat cross-validation)."""
    if name == "svm":
        clf = SVC(kernel="rbf", C=10, gamma="scale", probability=proba)
    elif name == "rf":
        clf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)
    else:
        raise ValueError(f"Algoritma ML tidak dikenal: {name} (pakai 'svm' atau 'rf')")
    return make_pipeline(StandardScaler(), clf)


def check_chest_xray(source, max_chroma=0.04, max_colored_frac=0.10, min_tint_pc1=0.995):
    """Pemeriksaan awal: rontgen dada berupa citra abu-abu, atau abu-abu yang diberi satu warna
    (rontgen kebiruan/kehijauan/sepia). Foto berwarna biasa (orang, benda, pemandangan, logo) ditolak.
    Mengembalikan (ok: bool, alasan: str)."""
    if hasattr(source, "seek"):
        source.seek(0)
    img = Image.open(source).convert("RGB")
    img.thumbnail((256, 256))
    if hasattr(source, "seek"):
        source.seek(0)
    arr = np.asarray(img, dtype=np.int16)
    chroma = (arr.max(axis=2) - arr.min(axis=2)) / 255.0  
    mean_chroma = float(chroma.mean())
    colored_frac = float((chroma > 0.08).mean())
    if mean_chroma < max_chroma and colored_frac < max_colored_frac:
        return True, ""  # abu-abu
    pix = arr.reshape(-1, 3).astype(np.float64)
    eig = np.linalg.eigvalsh(np.cov((pix - pix.mean(axis=0)).T))
    pc1 = float(eig[-1] / max(eig.sum(), 1e-9))
    if pc1 >= min_tint_pc1:
        return True, ""  
    return False, ("Gambar terdeteksi berwarna seperti foto biasa. "
                   "Rontgen dada pada dataset berupa citra abu-abu (grayscale).")
