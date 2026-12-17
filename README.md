# RVC v2 Real-time — App Đổi Giọng Tiếng Việt Chơi Game & Voice Chat

Ứng dụng desktop Windows đổi giọng nói thời gian thực từ model giọng bạn đã clone sẵn (`.pth` + `.index`), tối ưu riêng cho **6 thanh điệu & phụ âm cuối tiếng Việt**, chạy mượt trên laptop cá nhân (RTX 3050 4GB VRAM) song song với game, Discord và Zalo.

- **Độ trễ mục tiêu:** ~120–200 ms (`GPU Inference < 50% Block Size`).
- **Mức ăn VRAM:** 1.5–2.5 GB (FP16 / ONNX Runtime).
- **Tối ưu tiếng Việt:** WASAPI + lọc ồn quạt/phím (RNNoise) + Silero VAD có hangover bảo vệ âm cuối (`-p, -t, -c, -ch`) + `FCPE`/`RMVPE` + `index_rate` & `protect` + ghép sóng mượt **SOLA**.

## Tiến độ dự án
Xem chi tiết tại [CHECKLIST_APP_REALTIME.md](./CHECKLIST_APP_REALTIME.md).

## Cấu trúc dự án
```text
├── core/                # Lõi xử lý âm thanh, suy luận AI & học giọng
│   ├── config.py        # Cấu hình YAML & preset tiếng Việt
│   ├── preprocess.py    # Tầng 1: Lọc ồn quạt/phím (RNNoise) + Silero VAD/RMS
│   ├── sliding_window.py# Tầng 2: Bộ đệm cửa sổ trượt 0-drift
│   ├── content_encoder.py / pitch.py / faiss_index.py / rvc_synthesizer.py / rvc_engine.py
│   ├── sola.py          # Tầng 4: Ghép sóng đồng pha SOLA
│   └── trainer_preprocess.py / trainer.py  # Clone / Fine-tune giọng mới (.pth + .index) trên 4 GB VRAM
├── app/                 # Giao diện 2 Tab (Real-time + Clone Giọng) & Audio I/O
│   ├── devices.py       # Quét thiết bị WASAPI/ASIO & phát hiện VB-Cable
│   ├── audio_io.py      # Thu Mic WASAPI + Lock-free Ring Buffer -> xuất VB-Cable / Monitor
│   ├── ui.py            # Tab 1: Đổi giọng Real-time + HUD trễ; Tab 2: Clone / Học Giọng Mới
│   └── main.py          # Entry point (`python -m app.main`)
├── assets/
│   ├── weights/         # ContentVec, FCPE, RMVPE weights
│   └── models/          # Chép model giọng đã clone (.pth + .index) vào đây
├── configs/
│   └── default_vi.yaml  # Cấu hình mặc định tối ưu tiếng Việt
├── scripts/
│   └── download_weights.py
└── tests/
    ├── check_env.py     # Kiểm tra GPU, CUDA, ONNX, WASAPI & Virtual Mic
    └── test_loopback.py # Test Tầng 1 (WASAPI + Denoise + VAD loopback)
```

## Khởi chạy nhanh
- **Cách 1 (1-click):** Nhấp đúp file `run.bat`.
- **Cách 2 (Terminal):**
```powershell
# 1. Kích hoạt môi trường ảo Python 3.10
.\.venv\Scripts\Activate.ps1

# 2. Mở App ViTone-VC (Phím tắt trong game: F9 bật/tắt đổi giọng, F10 mute mic)
python -m app.main

# 3. (Tùy chọn) Kiểm tra phần cứng, CUDA, ONNX và thiết bị WASAPI
python tests/check_env.py
```

## Cài đặt Mic ảo (Để đẩy giọng sang Discord / Zalo / Game)
Cài **VB-Cable** (miễn phí tại https://vb-audio.com/Cable/) với quyền Admin rồi khởi động lại máy, sau đó chạy `python tests/check_env.py` để xác nhận `CABLE Input` hiện trong danh sách WASAPI.
