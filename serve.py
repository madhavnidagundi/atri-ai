import io
import os
import time

import numpy as np
from fastapi import FastAPI, Request, HTTPException
from PIL import Image

from runtime import load_variant, preprocess, CLASSES

VARIANT = os.environ.get("VARIANT", "V5")
model = load_variant(VARIANT)
app = FastAPI()


@app.get("/health")
def health():
    return {"status": "ok", "variant": VARIANT}


@app.post("/predict")
async def predict(request: Request):
    data = await request.body()
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
        img = np.array(img)
    except Exception:
        raise HTTPException(status_code=400, detail="send a png image")

    if img.shape != (32, 32, 3):
        raise HTTPException(status_code=400, detail="image must be 32x32")

    x = preprocess(img)
    start = time.perf_counter()
    p = model.proba(x)
    latency = (time.perf_counter() - start) * 1000

    class_id = int(np.argmax(p))
    return {
        "variant": VARIANT,
        "class_id": class_id,
        "class_name": CLASSES[class_id],
        "confidence": float(p[class_id]),
        "latency_ms": latency,
    }
