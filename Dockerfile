FROM python:3.11-slim

# Dependency sistem untuk OpenCV & PyTorch CPU
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgomp1 libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Install PyTorch versi CPU (ringan) + library backend GG-Scan
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir fastapi uvicorn python-multipart opencv-python-headless numpy easyocr rapidfuzz

# Buat user non-root (standar keamanan Hugging Face Spaces)
RUN useradd -m -u 1000 user && mkdir -p /app && chown -R user:user /app
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

WORKDIR /app

# Unduh model EasyOCR (id + en) saat build agar startup server cepat
RUN python -c "import easyocr; easyocr.Reader(['id', 'en'], gpu=False)"

# Salin file aplikasi ke container
COPY --chown=user main.py prototipe_aplikasi_gg_scan_clean_med_tech.html ./

EXPOSE 7860

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]