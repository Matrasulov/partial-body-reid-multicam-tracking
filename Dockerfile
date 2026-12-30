FROM python:3.11-slim-bookworm

# curl: download_weights.sh. libgl1 and libglib2.0-0: OpenCV.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt constraints.txt ./
# cpu, or a CUDA build such as cu126 (see compose.gpu.yaml)
ARG TORCH_BUILD=cpu
RUN pip install --no-cache-dir -c constraints.txt torch torchvision \
      --index-url "https://download.pytorch.org/whl/${TORCH_BUILD}" \
 && pip install --no-cache-dir -c constraints.txt -r requirements.txt

COPY . .
# Videos, weights and results are mounted here, never stored in the image.
# Any user ID may run the image, so /app is writable (Ultralytics can download
# extra weights there) and USER gives PyTorch a name to look up.
RUN mkdir -p data weights outputs && chmod a+w . data weights outputs

ENV USER=app HOME=/tmp YOLO_CONFIG_DIR=/tmp PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
USER 1000:1000
ENTRYPOINT ["python", "inference_multiview.py"]
