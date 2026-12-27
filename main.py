"""
GG-Scan Local OCR Backend (FastAPI + OpenCV + EasyOCR + RapidFuzz)
Versi 2.0 — Smart Resize/CLAHE + Tilt-Aware Row Alignment + Fuzzy Row Parser
"""

import math
import re
import time
from typing import Dict, Any, List, Optional, Tuple

import cv2
import numpy as np
import easyocr
from rapidfuzz import fuzz
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

# ==============================================================================
# 1. INISIALISASI FASTAPI & CORS
# ==============================================================================
app = FastAPI(
    title="GG-Scan OCR Backend",
    description="Pipeline OpenCV + EasyOCR + Tilt-Aware Row Alignment & RapidFuzz untuk Label Gizi BPOM",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

print("[GG-Scan] Memuat model EasyOCR (id, en)...")
ocr_reader = easyocr.Reader(["id", "en"], gpu=False)
print("[GG-Scan] Model EasyOCR siap digunakan.")


# ==============================================================================
# 2. KAMUS 27 HIDDEN INGREDIENTS (Untuk Fuzzy Matching RapidFuzz)
# ==============================================================================
HIDDEN_KEYWORDS: List[str] = [
    "sukrosa", "sucrose", "dekstrosa", "dextrose", "maltodekstrin", "maltodextrin",
    "sirup jagung tinggi fruktosa", "high fructose corn syrup", "hfcs",
    "sirup glukosa", "glukosa", "glucose", "fruktosa", "fructose",
    "maltosa", "maltose", "laktosa", "lactose", "gula invert", "invert sugar",
    "karamel", "caramel", "sari tebu evaporasi", "evaporated cane juice",
    "aspartam", "aspartame", "asesulfam-k", "acesulfame", "sukralosa", "sucralose",
    "sakarin", "saccharin", "siklamat", "cyclamate", "stevia", "glikosida steviol",
    "sorbitol", "mononatrium glutamat", "monosodium glutamate", "msg",
    "dinatrium inosinat", "dinatrium guanilat", "natrium benzoat", "sodium benzoate",
    "natrium bikarbonat", "sodium bicarbonate", "natrium klorida", "sodium chloride",
    "natrium nitrit", "natrium nitrat", "trinatrium sitrat", "trisodium citrate",
    "natrium metabisulfit", "sodium metabisulfite"
]


# ==============================================================================
# 3. PIPELINE PREPROCESSING OPENCV (SMART RESIZE + CLAHE + UNSHARP MASK)
# ==============================================================================
def preprocess_label_image(img_bgr: np.ndarray, use_preprocessing: bool = True) -> np.ndarray:
    """
    Optimasi citra untuk EasyOCR (CRNN):
    - Upscale hingga ~1500px (maks 3x) untuk gambar kecil agar 'g' tidak terbaca '9'
    - Downscale >1800px untuk foto HP resolusi sangat tinggi agar CPU tetap cepat
    - Grayscale + CLAHE lembut + Unsharp Mask (tanpa binary thresholding keras)
    """
    h, w = img_bgr.shape[:2]
    max_dim = max(h, w)

    if max_dim < 1500:
        scale = min(3.0, 1500.0 / max_dim)
        img_bgr = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    elif max_dim > 1800:
        scale = 1800.0 / max_dim
        img_bgr = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    if not use_preprocessing:
        return img_bgr

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # CLAHE lembut untuk meratakan pencahayaan & meredam glare tanpa merusak tepi huruf
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Unsharp Mask untuk mempertegas tepi huruf kecil ('g', '%', angka desimal)
    gaussian = cv2.GaussianBlur(enhanced, (0, 0), 2.0)
    sharpened = cv2.addWeighted(enhanced, 1.5, gaussian, -0.5, 0)
    return sharpened


# ==============================================================================
# 4. TILT-AWARE ROW RECONSTRUCTION (PENGELOMPOKAN BARIS TABEL VIA BOUNDING BOX)
# ==============================================================================
def reconstruct_rows_from_ocr(ocr_results: List[Any]) -> List[str]:
    """
    Mengelompokkan hasil EasyOCR menjadi baris tabel yang sejajar meskipun label miring:
    1. Estimasi sudut kemiringan median teks dari bounding box lebar.
    2. Proyeksikan koordinat pusat tiap kata ke sumbu (u, v) yang tegak lurus teks.
    3. Gabungkan token dengan jarak vertikal (v) berdekatan, lalu urutkan kiri -> kanan (u).
    """
    if not ocr_results:
        return []

    items = []
    angles = []

    for bbox, text, conf in ocr_results:
        clean_t = str(text).strip()
        if not clean_t:
            continue
        pts = np.array(bbox, dtype=np.float32)
        cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
        w = float(np.linalg.norm(pts[1] - pts[0]))
        h = float(np.linalg.norm(pts[3] - pts[0]))

        # Ambil sudut dari kotak kata yang cukup lebar agar stabil
        if w > max(h * 1.5, 25.0):
            dx = float(pts[1][0] - pts[0][0])
            dy = float(pts[1][1] - pts[0][1])
            ang = math.atan2(dy, dx)
            if abs(ang) < math.radians(25):
                angles.append(ang)

        items.append({"text": clean_t, "cx": cx, "cy": cy, "h": max(h, 8.0)})

    if not items:
        return []

    median_angle = float(np.median(angles)) if angles else 0.0
    cos_a = math.cos(-median_angle)
    sin_a = math.sin(-median_angle)

    for it in items:
        it["u"] = it["cx"] * cos_a - it["cy"] * sin_a
        it["v"] = it["cx"] * sin_a + it["cy"] * cos_a

    median_h = float(np.median([it["h"] for it in items]))
    row_tol = max(median_h * 0.58, 10.0)

    items.sort(key=lambda x: x["v"])

    rows: List[List[Dict[str, Any]]] = []
    for it in items:
        placed = False
        if rows:
            last_row = rows[-1]
            avg_v = sum(x["v"] for x in last_row) / len(last_row)
            if abs(it["v"] - avg_v) <= row_tol:
                last_row.append(it)
                placed = True
        if not placed:
            rows.append([it])

    reconstructed_lines: List[str] = []
    for r in rows:
        r.sort(key=lambda x: x["u"])
        reconstructed_lines.append(" ".join(x["text"] for x in r))

    return reconstructed_lines


# ==============================================================================
# 5. PARSER BERBASIS BARIS + FUZZY MATCHING + PENANGANAN TYPO OCR (g -> 9)
# ==============================================================================
def clean_number_str(raw: str) -> Optional[float]:
    if not raw:
        return None
    s = raw.strip().replace(",", ".")
    s = re.sub(r"[oO]", "0", s)
    s = re.sub(r"[lI|]", "1", s)
    m = re.search(r"\d+(?:\.\d+)?", s)
    return float(m.group(0)) if m else None


def row_matches_keywords(
    row_lower: str,
    keywords: List[str],
    exclude: Optional[List[str]] = None,
    fuzzy_threshold: int = 84,
) -> bool:
    if exclude:
        for ex in exclude:
            if ex in row_lower:
                return False

    for kw in keywords:
        if kw in row_lower:
            return True

    # Fuzzy fallback per kata/frasa agar tahan typo seperti 'Lernak Jenuh', 'Natriurn'
    alpha_only = re.sub(r"[^a-z\s]", " ", row_lower)
    alpha_only = re.sub(r"\s+", " ", alpha_only).strip()
    if len(alpha_only) >= 3:
        for kw in keywords:
            if len(kw) >= 4 and fuzz.partial_ratio(kw, alpha_only) >= fuzzy_threshold:
                return True
    return False


def strip_percentages(text: str) -> str:
    """Buang nilai % AKG (termasuk typo '% -> $/*') agar tidak tertukar dengan gram/mg."""
    return re.sub(r"\b\d+(?:[.,]\d+)?\s*(?:%|\$|\*)\b", " ", text)


def fix_gram_9_typo(num_str: str, allow_large_strip: bool = True) -> float:
    """
    Menangani typo klasik OCR pada label kecil ketika satuan 'g' terbaca '9':
    - '09' -> 0.0
    - '3.59' -> 3.5 (label BPOM pakai 1 angka di belakang koma)
    - '79' (tanpa satuan 'g') -> 7.0 jika melebihi batas wajar per sajian
    """
    s = num_str.replace(",", ".")
    if s == "09":
        return 0.0
    if re.fullmatch(r"\d+\.\d9", s):
        return float(s[:-1])
    val = float(s)
    if allow_large_strip and s.endswith("9") and len(s) >= 2 and "." not in s and val >= 50:
        return float(s[:-1])
    return val


def extract_gram_value(text: str, allow_large_strip: bool = True) -> Optional[float]:
    cleaned = strip_percentages(text.lower())

    # Prioritas 1: angka yang jelas diikuti satuan gram (ambil yang pertama = per sajian)
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:g|gr|gram)\b", cleaned)
    if m:
        return clean_number_str(m.group(1))

    # Prioritas 2: angka tanpa satuan (antisipasi 'g' hilang atau terbaca '9')
    # Hindari angka diikuti kkal/kcal/kj/mg/ml
    for m2 in re.finditer(r"\b(\d+(?:[.,]\d+)?)\b(?!\s*(?:kkal|kcal|kj|mg|ml|%|persen))", cleaned):
        tok = m2.group(1)
        return fix_gram_9_typo(tok, allow_large_strip=allow_large_strip)
    return None


def extract_mg_or_salt_value(text: str) -> Optional[float]:
    cleaned = strip_percentages(text.lower())

    # Prioritas 1: Natrium dalam mg
    m_mg = re.search(r"(\d+(?:[.,]\d+)?)\s*mg\b", cleaned)
    if m_mg:
        return clean_number_str(m_mg.group(1))

    # Prioritas 2: Garam dalam gram -> konversi x400 ke mg Natrium
    m_g = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:g|gr|gram)\b", cleaned)
    if m_g and ("garam" in cleaned or "salt" in cleaned):
        val = clean_number_str(m_g.group(1))
        if val is not None:
            return round(val * 400)

    # Prioritas 3: angka berdiri sendiri di baris Natrium
    m_raw = re.search(r"\b(\d+(?:[.,]\d+)?)\b", cleaned)
    if m_raw:
        return clean_number_str(m_raw.group(1))
    return None


def parse_nutrition_rows(rows: List[str], full_raw_text: str) -> Dict[str, Any]:
    """
    Ekstraksi gizi berbasis baris hasil reconstruct_rows_from_ocr.
    """
    normalized_full = re.sub(r"\s+", " ", full_raw_text).strip()
    lower_full = normalized_full.lower()

    serving_size: Optional[float] = None
    unit = "g"
    servings_per_pack: Optional[float] = None
    energy: Optional[float] = None
    total_fat: Optional[float] = None
    sat_fat: Optional[float] = None
    sugar: Optional[float] = None
    sodium: Optional[float] = None

    # Cek satuan minuman secara global sebagai fallback awal
    if re.search(r"\b\d+(?:[.,]\d+)?\s*m[l1]\b", lower_full):
        unit = "mL"

    n = len(rows)
    for i, row in enumerate(rows):
        rl = row.lower()
        # Gabungkan dengan baris berikutnya untuk kasus nilai yang turun ke baris bawah (mis. 03_mieinstan)
        row_plus_next = (row + " " + rows[i + 1]).lower() if i + 1 < n else rl

        # 1. Takaran Saji & Satuan
        if serving_size is None and row_matches_keywords(
            rl, ["takaran saji", "serving size"], exclude=["energi", "persen", "akg"]
        ):
            m_serv = re.search(
                r"(\d+(?:[.,]\d+)?)\s*(ml|m[l1]|g|gr|gram)\b", row_plus_next
            )
            if m_serv:
                serving_size = clean_number_str(m_serv.group(1))
                u_raw = m_serv.group(2).lower()
                unit = "mL" if u_raw.startswith("m") else "g"
            else:
                # Antisipasi 'Takaran Saji 209' (20 g -> 209)
                m_num = re.search(r"\b(\d+(?:[.,]\d+)?)\b", rl)
                if m_num:
                    tok = m_num.group(1)
                    val = clean_number_str(tok)
                    if val is not None:
                        if tok.endswith("9") and len(tok) >= 3 and (int(val) // 10) % 5 == 0:
                            val = float(int(val) // 10)
                        serving_size = val

        # 2. Jumlah Sajian per Kemasan
        if servings_per_pack is None and row_matches_keywords(
            rl,
            [
                "sajian per kemasan",
                "servings per container",
                "serving per pack",
                "serving per package",
                "servings per pack",
                "jumlah sajian",
            ],
        ):
            m_pack = re.search(r"(\d+(?:[.,]\d+)?)", rl)
            if m_pack:
                servings_per_pack = clean_number_str(m_pack.group(1))

        # 3. Energi Total (prioritaskan kkal/kcal agar tidak mengambil kJ)
        if energy is None and row_matches_keywords(
            rl,
            ["energi total", "total energy", "total calories", "energi", "energy"],
            exclude=["dari lemak", "from fat", "from sat", "kebutuhan", "2150", "2000", "akg"],
        ):
            m_kcal = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:kkal|kcal|kal|cal)\b", row_plus_next)
            if m_kcal:
                energy = clean_number_str(m_kcal.group(1))
            else:
                m_e = re.search(r"\b(\d+(?:[.,]\d+)?)\b(?!\s*kj)", rl)
                if m_e:
                    energy = clean_number_str(m_e.group(1))

        # 4. Lemak Jenuh (cek sebelum Lemak Total)
        if sat_fat is None and row_matches_keywords(
            rl,
            ["lemak jenuh", "saturated fat", "saturated", "saturés"],
            exclude=["energi", "calories", "from sat"],
        ):
            val = extract_gram_value(rl, allow_large_strip=True)
            if val is not None:
                sat_fat = val

        # 5. Lemak Total
        if total_fat is None and row_matches_keywords(
            rl,
            ["lemak total", "total fat", "fat, total", "lipides"],
            exclude=["energi", "calories", "jenuh", "saturated", "trans"],
        ):
            val = extract_gram_value(rl, allow_large_strip=True)
            if val is not None:
                total_fat = val

        # 6. Gula Total
        if sugar is None and row_matches_keywords(
            rl,
            ["gula total", "total sugar", "gula", "sugars", "sugar", "sucres"],
            exclude=["energi", "karbohidrat", "laktosa", "sukrosa"],
        ):
            val = extract_gram_value(rl, allow_large_strip=True)
            if val is not None:
                sugar = val

        # 7. Natrium / Garam
        if sodium is None and row_matches_keywords(
            rl,
            ["garam (natrium)", "natrium", "sodium", "salt (sodium)", "garam"],
            exclude=["komposisi", "ingredients"],
        ):
            val = extract_mg_or_salt_value(rl)
            if val is not None:
                sodium = val

    # 8. Ekstrak Daftar Komposisi + Fuzzy Matching (RapidFuzz) untuk 27 Hidden Ingredients
    ingredients_text = ""
    m_comp = re.search(r"(?:komposisi|ingredients)\s*[:\-]?\s*(.+)$", normalized_full, flags=re.IGNORECASE)
    if m_comp:
        ingredients_text = m_comp.group(1).strip()
    else:
        found_fuzzy = []
        tokens = re.split(r"[,.;()]+", lower_full)
        for token in tokens:
            token = token.strip()
            if len(token) < 4:
                continue
            for kw in HIDDEN_KEYWORDS:
                if fuzz.partial_ratio(kw, token) >= 88 and kw not in found_fuzzy:
                    found_fuzzy.append(kw.title())
        if found_fuzzy:
            ingredients_text = ", ".join(found_fuzzy)

    return {
        "productName": "Produk Hasil Pindai OCR",
        "category": "minuman" if unit == "mL" else "makanan",
        "unit": unit,
        "servingSize": serving_size,
        "servingsPerPack": servings_per_pack,
        "energyPerServing": round(energy) if energy is not None else None,
        "sugarPerServing": round(sugar, 1) if sugar is not None else None,
        "sodiumPerServing": round(sodium) if sodium is not None else None,
        "fatPerServing": round(total_fat, 1) if total_fat is not None else None,
        "satFatPerServing": round(sat_fat, 1) if sat_fat is not None else None,
        "ingredientsText": ingredients_text,
    }


# ==============================================================================
# 6. ENDPOINTS REST API
# ==============================================================================
@app.get("/")
def serve_frontend():
    return FileResponse("prototipe_aplikasi_gg_scan_clean_med_tech.html")


@app.get("/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "engine": "EasyOCR (id+en) + OpenCV v2 (Row-Aligned)",
        "ready": True,
    }


@app.post("/api/scan-label")
async def scan_label(
    file: UploadFile = File(...),
    use_preprocessing: bool = Form(True),
) -> Dict[str, Any]:
    start_time = time.perf_counter()

    try:
        contents = await file.read()
        np_arr = np.frombuffer(contents, np.uint8)
        img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise HTTPException(status_code=400, detail="File gambar tidak valid atau rusak.")

        processed_img = preprocess_label_image(img_bgr, use_preprocessing=use_preprocessing)

        # EasyOCR dengan detail=1 untuk memperoleh bounding box & confidence
        ocr_results = ocr_reader.readtext(processed_img, detail=1, paragraph=False)

        confidences = [float(res[2]) for res in ocr_results]
        avg_conf = round((sum(confidences) / len(confidences)) * 100, 1) if confidences else 0.0

        # Rekonstruksi baris tabel berdasarkan sudut & posisi bounding box
        aligned_rows = reconstruct_rows_from_ocr(ocr_results)
        raw_text = "\n".join(aligned_rows)

        parsed_data = parse_nutrition_rows(aligned_rows, raw_text)
        elapsed_ms = round((time.perf_counter() - start_time) * 1000)

        parsed_data["ocrMeta"] = {
            "engine": "FastAPI + EasyOCR v2",
            "preprocessing": use_preprocessing,
            "processingTimeMs": elapsed_ms,
            "avgConfidence": avg_conf,
            "rawText": raw_text,
        }
        return parsed_data

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gagal memproses OCR: {str(e)}")