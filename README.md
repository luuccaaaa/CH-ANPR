# YOLOv11 Swiss License Plate Detection

![GUI preview](https://i.imgur.com/0ZqOxk5.jpeg)

Real-time license plate detection and OCR for RTSP/RTMP streams, built around YOLOv11 and fast-plate-ocr. The pipeline is optimized for low latency on Apple Silicon (MPS), CUDA GPUs, or CPU-only machines.

## Highlights
- Multithreaded pipeline that decouples frame ingest, detection, and OCR for consistent throughput.
- Works with RTSP/RTMP sources, local files, or webcam streams via OpenCV/GStreamer.
- Automatic device selection with CUDA, Apple MPS, and CPU fallbacks.
- CLI runner (`rtsp.py`) and Tkinter GUI (`rtsp_gui.py`) with live preview.
- Deduplicated results, Swiss plate validation, and crops plus JSON summaries under `output/rtsp`.

## Requirements
- Python 3.11+
- FFmpeg (for generating RTSP/RTMP streams or reading diverse media)
- Optional: MediaMTX if you want a local RTSP server for looping video
- Optional: Tk support (`python-tk`) for the GUI

## Setup
```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

Install Tk bindings if your Python build does not include them (macOS: `brew install python-tk@3.11`, Ubuntu/Debian: `sudo apt-get install python3-tk`).

## Model Weights
Detector weights are not bundled. Download one of the fine-tuned models from Hugging Face and drop it into `detector_weights/`:

```bash
python scripts/download_weights.py --filename license-plate-finetune-v1x.pt
```

Use `--filename license-plate-finetune-v1m.pt` (or any other variant) to download a different detector, and add `--force` if you need to re-fetch an existing file.

You can swap variants by changing `Config.DETECTOR_WEIGHTS` in `rtsp.py`.

## Run the CLI
```bash
python rtsp.py --stream rtsp://camera/stream
```

Helpful flags:
- `--stream sample.mp4` — run against a local file instead of RTSP/RTMP
- `--debug` — log detection/decision details

Other tuning (frame stride, output directory, OCR providers, device override, etc.) is exposed via the `Config` class inside `rtsp.py`.

## Run the GUI
```bash
python rtsp_gui.py --stream rtsp://camera/stream
```

The GUI uses the same pipeline but still requires a stream (URL or file path) passed via `--stream`. Add `--debug` if you want verbose console output.

## Local RTSP Test Loop (optional)
MediaMTX config is provided via `mediamtx.yml`. After installing MediaMTX:

```bash
mediamtx mediamtx.yml &
ffmpeg -re -stream_loop -1 -i sample.mp4 -c copy -f rtsp rtsp://127.0.0.1:8554/plates
python rtsp.py --stream rtsp://127.0.0.1:8554/plates
```

## Configuration
Most runtime parameters live in the `Config` class inside `rtsp.py` (confidence thresholds, frame stride, OCR providers, tracking settings, output paths, etc.). Edit the class or override values in your own wrapper before importing `process_stream`.

## License
This project is released under the MIT License. See `LICENSE` for details.
