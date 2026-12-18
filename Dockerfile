FROM python:3.11-slim

WORKDIR /app
RUN pip install --no-cache-dir onnxruntime==1.20.1 numpy==1.26.4 scikit-learn==1.5.2 pillow fastapi uvicorn psutil

COPY runtime.py bench.py serve.py /app/

ENV MODEL_DIR=/models
CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8000"]
