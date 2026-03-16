FROM nvcr.io/nvidia/pytorch:25.10-py3

ENV PATH=/opt/conda/bin:$PATH

RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# RUN python3 -m pip install --upgrade pip

# # Nightly cu128 wheels provide CUDA 12.8 support
#RUN python3 -m pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128

COPY requirements.txt /app/requirements.txt
RUN python3 -m pip install -r /app/requirements.txt

COPY app /app/app

EXPOSE 7860

CMD ["python3", "-m", "app.main"]
