# Phase 0 spike image: Intel Arc (xe) GPU userspace + PyTorch XPU + OpenVINO.
# The host only provides the kernel driver and /dev/dri; everything else lives here.
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

# Intel compute runtime (OpenCL for OpenVINO, Level Zero for PyTorch XPU).
RUN apt-get update \
 && apt-get install -y --no-install-recommends software-properties-common gpg-agent ca-certificates \
 && add-apt-repository -y ppa:kobuk-team/intel-graphics \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
      libze-intel-gpu1 libze1 intel-opencl-icd clinfo pciutils \
      python3 python3-venv \
      libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

# Unpinned until the first green run on the B70; env_check.json records the exact versions.
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/xpu
RUN pip install torch torchvision --index-url ${TORCH_INDEX_URL}

COPY requirements.txt /tmp/requirements.txt
# RTMLib and Ultralytics request other wheels that also own cv2. Resolve their
# dependencies, then install the plan with only the pinned headless contrib wheel.
RUN <<'BUILD'
set -e
pip install --dry-run --report /tmp/plan.json -r /tmp/requirements.txt
python - <<'PYTHON' > /tmp/wheels.txt
import json

exclude = {"opencv-python", "opencv-python-headless", "opencv-contrib-python"}
for item in json.load(open("/tmp/plan.json"))["install"]:
    package = item["metadata"]
    if package["name"] not in exclude:
        print(package["name"] + "==" + package["version"])
PYTHON
pip install --no-deps -r /tmp/wheels.txt
python -c 'import cv2; assert hasattr(cv2, "aruco")'
BUILD

# Model weights and caches live in /work/models (a volume), so they survive container restarts
# and the app can run as a non-root user without a home directory.
ENV TORCH_HOME=/work/models/torch \
    YOLO_CONFIG_DIR=/work/models/ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /work
COPY *.py /work/
COPY keypoints /work/keypoints
COPY third_party /work/third_party

CMD ["python", "env_check.py", "--out", "/work/out/env_check.json"]
