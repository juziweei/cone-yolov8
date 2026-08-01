FROM ros:humble-perception-jammy

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Etc/UTC
ENV LANG=C.UTF-8
ENV LC_ALL=C.UTF-8
ENV PYTHONUNBUFFERED=1
ENV HTTP_PROXY=
ENV HTTPS_PROXY=
ENV ALL_PROXY=
ENV NO_PROXY=localhost,127.0.0.1
ENV http_proxy=
ENV https_proxy=
ENV all_proxy=
ENV no_proxy=localhost,127.0.0.1

# Docker buildx usually injects TARGETARCH automatically.
ARG TARGETARCH

# Use get-pip because some environments cannot reliably reach Ubuntu apt mirrors.
RUN curl -fsSL https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py && \
    python3 /tmp/get-pip.py && \
    rm -f /tmp/get-pip.py && \
    python3 -m pip install --no-cache-dir --upgrade pip && \
    python3 -m pip install --no-cache-dir "setuptools<80" wheel

WORKDIR /workspace

COPY requirements.txt /tmp/requirements.txt
RUN python3 -m pip install --no-cache-dir --upgrade pip && \
    if [ "$TARGETARCH" = "arm64" ]; then \
      python3 -m pip install --no-cache-dir "numpy<2" "matplotlib<3.8" pyyaml && \
      python3 -m pip install --no-cache-dir --no-deps ultralytics==8.4.7 && \
      echo "[note] arm64 build: torch not installed by this image. Install Jetson-compatible torch manually if needed."; \
    else \
      python3 -m pip install --no-cache-dir --no-deps ultralytics==8.4.7 && \
      python3 -m pip install --no-cache-dir "numpy<2" "matplotlib<3.8" pyyaml && \
      python3 -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2; \
    fi

COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
