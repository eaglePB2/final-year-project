FROM pytorch/pytorch:2.0.1-cuda11.7-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace


COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN mim install mmengine "mmcv>=2.0.0,<2.2.0"
RUN pip install "mmdet>=3.0.0"

# Create a command prompt to start training
CMD ["/bin/bash"]