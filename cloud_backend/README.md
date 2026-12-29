# Cloud Backend

## Overview

This directory contains the FastAPI backend used by both:

- the public web UI served from `GET /`
- the phase-two WeChat mini-program integration

Exposed routes:

- `GET /`
- `GET /api/health`
- `POST /api/analyze`
- `POST /api/extract`
- `POST /api/embed`

The current public-web path is:

1. browser uploads an image as `image_base64 + filename`
2. backend decodes the image and runs analyze / extract / embed
3. browser renders the result directly from the JSON payload

The phase-two mini-program path is still supported:

1. mini-program uploads the original image to WeChat cloud storage
2. mini-program resolves a temporary HTTPS URL
3. mini-program calls the container API with `temp_url + filename`
4. backend downloads the image, runs analysis or extraction, and returns JSON

## Local Run

```powershell
cd <workspace-root>
python -m uvicorn cloud_backend.app.main:app --host 127.0.0.1 --port 8090
```

Useful local URLs:

- `http://127.0.0.1:8090/`
- `http://127.0.0.1:8090/api/health`

## Runtime Environment Variables

- `STEGO_PRESENCE_CHECKPOINT`
- `STEGO_FAMILY_CHECKPOINT`
- `STEGO_DEVICE`
- `STEGO_PRESENCE_THRESHOLD`
- `STEGO_FAMILY_THRESHOLD`
- `STEGO_MIN_JOINT_CONFIDENCE`
- `STEGO_MAX_UPLOAD_BYTES`
- `STEGO_MAX_IMAGE_PIXELS`
- `STEGO_ALLOW_LEGACY_EXTRACT`
- `STEGO_REQUIRE_PROTOCOL_FOR_STEGO_LABEL`
- `STEGO_DCT_QUANTIZATION_STEP`
- `STEGO_DCT_REPETITION`

Public-release defaults now prefer:

- `STEGO_DCT_QUANTIZATION_STEP=40.0`
- `STEGO_DCT_REPETITION=7`

The extraction service still tries additional DCT fallback presets so older samples and edge cases remain recoverable when protocol validation succeeds.

## Behavior Notes

- `analyze` is protocol-first for public mini-program samples and still returns model probabilities plus gate reasons.
- `extract` always attempts protocol validation even if the model predicts `cover`.
- text is only returned when payload header validation and CRC validation both pass.
- `embed` always returns a `PNG` image payload.
- DCT embed requests may fall back to a safer preset if the requested one does not self-validate.
- the web UI is served from `webapp/` through FastAPI static file routing.
