# Usage:
#   docker build -t gc-softmax .
#   docker run --rm -it --gpus all --ipc=host -v $(pwd):/workspace -w /workspace gc-softmax bash
ARG BASE_IMAGE=pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime
FROM ${BASE_IMAGE}
WORKDIR /workspace
COPY requirements.txt /tmp/requirements.txt
# torch/torchvision come with the base image
RUN grep -v -E '^torch' /tmp/requirements.txt > /tmp/req.txt && pip install --no-cache-dir -r /tmp/req.txt
