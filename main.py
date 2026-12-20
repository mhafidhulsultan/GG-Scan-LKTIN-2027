"""
GG-Scan Local OCR Backend (FastAPI + OpenCV + EasyOCR + RapidFuzz)
------------------------------------------------------------------
Cara menjalankan di terminal (Python 3.9+):
1. Install library:
   pip install fastapi uvicorn python-multipart opencv-python-headless numpy easyocr rapidfuzz
2. Jalankan server lokal:
   uvicorn main:app --reload --host 0.0.0.0 --port 8000
3. Cek status di browser:
   http://localhost:8000/health
"""

import re
import time
from typing import Dict, Any, List, Optional

import cv2
import numpy as np
import easyocr
from rapidfuzz import fuzz
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# ==============================================================================
# 1. INISIALISASI FASTAPI & CORS (Agar bisa diakses langsung dari file HTML)
# ==============================================================================
app = FastAPI(
    title="GG-Scan OCR Backend",
    description="Pipeline OpenCV + EasyOCR + Regex/RapidFuzz untuk Label Informasi Nilai Gizi BPOM",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Izinkan akses dari localhost / file:// HTML lokal
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Muat model EasyOCR (Bahasa Indonesia + Inggris) satu kali saat server menyala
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
# 3. PIPELINE PREPROCESSING OPENCV (CLAHE + ADAPTIVE THRESHOLDING)
# ==============================================================================
def preprocess_label_image(img_bgr: np.ndarray, use_preprocessing: bool = True) -> np.ndarray:
    """
    Meningkatkan keterbacaan tabel Informasi Nilai Gizi pada kemasan mengkilap/melengkung:
    - Upscale 1.5x jika resolusi kecil
    - Grayscale
    - CLAHE (Contrast Limited Adaptive Histogram Equalization) untuk meredam glare
    - Denoising ringan + Adaptive Thresholding
    """
    h, w = img_bgr.shape[:2]
    if max(h, w) < 1000:
        scale = 1.5
        img_bgr = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    if not use_preprocessing:
        return img_bgr

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # CLAHE untuk meratakan pencahayaan pada plastik mengkilap
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Denoising ringan sebelum thresholding
    blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)

    # Adaptive Gaussian Thresholding agar teks hitam/putih kontras
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 10
    )
    return thresh


# ==============================================================================
# 4. REGEX PARSER & NORMALISASI SATUAN LABEL INDONESIA
# ==============================================================================
def clean_number_str(raw: str) -> Optional[float]:
    """Memperbaiki typo OCR umum pada angka (O->0, l/I->1, koma->titik)."""
    if not raw:
        return None
    s = raw.strip().replace(",", ".")
    s = re.sub(r"[oO]", "0", s)
    s = re.sub(r"[lI|]", "1", s)
    m = re.search(r"\d+(?:\.\d+)?", s)
    return float(m.group(0)) if m else None


def extract_first_match(text: str, patterns: List[str]) -> Optional[float]:
    """Mencari angka pertama yang cocok dari daftar pola regex."""
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            val = clean_number_str(m.group(1))
            if val is not None:
                return val
    return None


def parse_nutrition_text(raw_text: str) -> Dict[str, Any]:
    """
    Mengekstrak parameter Informasi Nilai Gizi dan Daftar Komposisi dari teks mentah OCR.
    """
    normalized = re.sub(r"\s+", " ", raw_text).strip()
    lower_text = normalized.lower()

    # 1. Deteksi Takaran Saji & Satuan (mL untuk Minuman, g untuk Makanan Padat)
    serving_size = None
    unit = "g"
    m_serving = re.search(
        r"(?:takaran\s*saji|serving\s*size)[^\d]{0,15}(\d+(?:[.,]\d+)?)\s*(ml|m[l1]|g|gr|gram)",
        lower_text,
        flags=re.IGNORECASE,
    )
    if m_serving:
        serving_size = clean_number_str(m_serving.group(1))
        unit_raw = m_serving.group(2).lower()
        unit = "mL" if "m" in unit_raw and "gr" not in unit_raw else "g"
    else:
        # Fallback deteksi satuan dari keseluruhan teks
        if re.search(r"\b\d+\s*ml\b", lower_text):
            unit = "mL"

    # 2. Jumlah Sajian per Kemasan
    servings_per_pack = extract_first_match(
        lower_text,
        [
            r"(?:sajian\s*per\s*kemasan|servings?\s*per\s*container)[^\d]{0,12}(\d+(?:[.,]\d+)?)",
            r"(\d+(?:[.,]\d+)?)\s*sajian\s*per\s*kemasan",
        ],
    )

    # 3. Energi Total (kkal)
    energy = extract_first_match(
        lower_text,
        [
            r"(?:energi\s*total|total\s*energy|energi)[^\d]{0,15}(\d+(?:[.,]\d+)?)\s*(?:kkal|kcal)",
            r"(?:energi\s*total|energi)[^\d]{0,10}(\d+(?:[.,]\d+)?)",
        ],
    )

    # 4. Gula (g)
    sugar = extract_first_match(
        lower_text,
        [
            r"(?:gula\s*total|total\s*sugars?|gula|sugars?)[^\d]{0,12}(\d+(?:[.,]\d+)?)\s*g",
            r"(?:gula|sugar)[^\d]{0,8}(\d+(?:[.,]\d+)?)",
        ],
    )

    # 5. Lemak Total & Lemak Jenuh (g)
    total_fat = extract_first_match(
        lower_text,
        [r"(?:lemak\s*total|total\s*fat)[^\d]{0,12}(\d+(?:[.,]\d+)?)\s*g"],
    )
    sat_fat = extract_first_match(
        lower_text,
        [r"(?:lemak\s*jenuh|saturated\s*fat)[^\d]{0,12}(\d+(?:[.,]\d+)?)\s*g"],
    )

    # 6. Natrium (mg) atau Konversi Otomatis dari Garam (g) x 400
    sodium = extract_first_match(
        lower_text,
        [
            r"(?:garam\s*\(natrium\)|natrium|sodium)[^\d]{0,15}(\d+(?:[.,]\d+)?)\s*mg",
            r"(?:natrium|sodium)[^\d]{0,10}(\d+(?:[.,]\d+)?)",
        ],
    )
    if sodium is None:
        salt_g = extract_first_match(
            lower_text,
            [r"(?:garam|salt)[^\d]{0,12}(\d+(?:[.,]\d+)?)\s*g\b"],
        )
        if salt_g is not None:
            sodium = round(salt_g * 400)

    # 7. Ekstrak Daftar Komposisi + Fuzzy Matching (RapidFuzz) untuk typo OCR
    ingredients_text = ""
    m_comp = re.search(r"(?:komposisi|ingredients)\s*[:\-]?\s*(.+)$", normalized, flags=re.IGNORECASE)
    if m_comp:
        ingredients_text = m_comp.group(1).strip()
    else:
        # Jika kata 'komposisi' tidak terbaca, cek kecocokan fuzzy terhadap 27 hidden ingredients
        found_fuzzy = []
        tokens = re.split(r"[,.;()]+", lower_text)
        for token in tokens:
            token = token.strip()
            if len(token) < 3:
                continue
            for kw in HIDDEN_KEYWORDS:
                if fuzz.partial_ratio(kw, token) >= 85 and kw not in found_fuzzy:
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
# 5. ENDPOINTS REST API
# ==============================================================================
@app.get("/health")
def health_check() -> Dict[str, Any]:
    """Endpoint ping untuk mengecek status koneksi dari frontend GG-Scan."""
    return {
        "status": "ok",
        "engine": "EasyOCR (id+en) + OpenCV",
        "ready": True,
    }


@app.post("/api/scan-label")
async def scan_label(
    file: UploadFile = File(...),
    use_preprocessing: bool = Form(True),
) -> Dict[str, Any]:
    """
    Menerima foto label kemasan, menjalankan preprocessing OpenCV (opsional),
    membaca teks dengan EasyOCR, lalu mem-parsing angka gizi ke format JSON.
    """
    start_time = time.perf_counter()

    try:
        contents = await file.read()
        np_arr = np.frombuffer(contents, np.uint8)
        img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise HTTPException(status_code=400, detail="File gambar tidak valid atau rusak.")

        processed_img = preprocess_label_image(img_bgr, use_preprocessing=use_preprocessing)

        # Jalankan EasyOCR: detail=1 mengembalikan [(bbox, text, confidence), ...]
        ocr_results = ocr_reader.readtext(processed_img, detail=1, paragraph=False)

        raw_lines = [res[1] for res in ocr_results]
        confidences = [float(res[2]) for res in ocr_results]
        raw_text = "\n".join(raw_lines)
        avg_conf = round((sum(confidences) / len(confidences)) * 100, 1) if confidences else 0.0

        parsed_data = parse_nutrition_text(raw_text)
        elapsed_ms = round((time.perf_counter() - start_time) * 1000)

        parsed_data["ocrMeta"] = {
            "engine": "FastAPI + EasyOCR",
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