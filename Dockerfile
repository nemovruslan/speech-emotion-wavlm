# Inference image: ONNX Runtime on CPU, no PyTorch.
FROM python:3.10-slim
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir onnxruntime numpy scipy soundfile
WORKDIR /app
COPY src/ser/__init__.py src/ser/data.py src/ser/predict.py ser/
COPY artifacts/emotion_int8.onnx artifacts/labels.json artifacts/
ENTRYPOINT ["python", "-m", "ser.predict"]
