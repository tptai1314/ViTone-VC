# Checklist Xây Dựng App: RVC v2 Real-time Tối Ưu Tiếng Việt

> **Mục tiêu:** App desktop Windows đổi giọng nói thời gian thực từ model giọng bạn đã clone sẵn (`.pth` + `.index`), tối ưu cho chơi game & voice chat (Discord, Zalo, in-game mic) trên laptop cá nhân (RTX 3050 4GB VRAM):
> - **Độ trễ tổng:** ~120–200 ms (`GPU Inference < 50% Block Size`).
> - **Mức ăn VRAM:** 1.5–2.5 GB (chừa GPU cho game).
> - **Chất lượng tiếng Việt:** Giữ chuẩn 6 thanh điệu ($F_0$), không gãy dấu hỏi/ngã, không nuốt phụ âm cuối đóng (`-p, -t, -c, -ch`) và phụ âm vô thanh (`s, x, th, ph, t, k`).

```mermaid
flowchart LR
    M["Mic (WASAPI/ASIO)"] --> L1["Tầng 1 (CPU): RNNoise + Silero VAD/RMS"]
    L1 -- "Lock-free Ring Buffer" --> L2["Tầng 2: Sliding Window (1.0–1.2s)"]
    L2 --> L3["Tầng 3 (GPU FP16/ONNX): ContentVec + FCPE/RMVPE + FAISS + NSF-HiFiGAN"]
    L3 --> L4["Tầng 4: Cắt Chunk + SOLA Crossfade"]
    L4 --> V["Virtual Mic (VB-Cable -> Discord / Zalo / Game)"]
```

---

## Giai đoạn 0: Thiết Lập Môi Trường & Khung Dự Án

### 0.1. Cài đặt hệ thống (Windows)
- [x] Kiểm tra GPU NVIDIA, cập nhật NVIDIA Driver + CUDA Toolkit + cuDNN tương thích. *(RTX 3050 Laptop 4GB VRAM, Driver 566.07, CUDA 12.4/12.7, FP16 OK)*
- [ ] Cài đặt thiết bị Mic ảo: **VB-Cable** hoặc **VoiceMeeter** để định tuyến âm thanh đầu ra sang Discord/Zalo/Game. *(Cài thủ công với quyền Admin rồi khởi động lại máy)*
- [x] Kiểm tra driver âm thanh hỗ trợ **WASAPI** (hoặc **ASIO**). *(Đã nhận 4 thiết bị Windows WASAPI 48 kHz, low-latency 3.0 ms)*
- [x] Tạo môi trường ảo Python 3.10 (`.venv`) và cài các thư viện cốt lõi (`torch==2.5.1+cu124`, `onnxruntime-gpu`, `faiss-cpu`, `torchfcpe`, `silero-vad`, `sounddevice`, `customtkinter`).

### 0.2. Tải weights & Cấu trúc thư mục App
- [x] Khởi tạo Git repo + `.gitignore` (bỏ qua `.pth`, `.index`, `.onnx`, `.engine`, `*.wav`, `__pycache__`).
- [x] Tải các trọng số nền vào `assets/weights/`:
  - [x] `ContentVec` 768-dim (`assets/weights/contentvec-best`).
  - [x] Pitch Extractor weights: `rmvpe.pt` & `torchfcpe` (FCPE tích hợp sẵn).
  - [ ] Chép 1–2 file model giọng đã clone (`.pth` + `.index`) vào `assets/models/` để test Tầng 3.
- [x] Dựng khung thư mục gọn (`core/`: `config.py`, `preprocess.py`, `rvc_engine.py`, `sola.py`; `app/`: `devices.py`, `audio_io.py`, `ui.py`, `main.py`; `configs/`, `scripts/`, `tests/`).

---

## Giai đoạn 1: Tầng 1 — Thu Âm Độ Trễ Thấp & Lọc Nhiễu (CPU)

> **Tiêu chí hoàn thành:** Nói vào mic thật → nghe/thu ở mic ảo hoặc tai nghe sạch tiếng quạt/phím cơ, im lặng trả về đúng 0 (không đẩy GPU), độ trễ Driver I/O tối thiểu (~10–25 ms).

### 1.1. Audio I/O chuẩn WASAPI / ASIO (`app/devices.py`, `app/audio_io.py`)
- [x] Quét & lọc thiết bị theo Host API **WASAPI / ASIO**, tự nhận diện `VB-Cable` / `VoiceMeeter`.
- [x] Xây dựng luồng thu/phát song công (`InputStream` + `OutputStream`) đồng bộ sample rate **48 kHz** giữa Mic thật, pipeline nội bộ và Mic ảo (`app/audio_io.py`).
- [x] Hỗ trợ kênh **Monitor Output** (tùy chọn bật/tắt nghe thử trực tiếp giọng mình qua tai nghe).
- [x] Viết script loopback test (`tests/test_loopback.py`) đo độ trễ baseline của Driver I/O + kiểm tra trực tiếp Denoise & VAD (`tests/test_layer1.py` đã PASS).

### 1.2. Khử nhiễu nền real-time (`core/preprocess.py`)
- [x] Tích hợp **RNNoise** gọi trực tiếp C-library (`pyrnnoise.rnnoise`) theo khung cuốn chiếu 10 ms (**0.51 ms/khung**, triệt nhiễu nền tới **65.5 dB**).
- [x] Cho phép bật/tắt nhanh Denoise trong cấu hình (`denoise_backend: "rnnoise" | "none"`).
- [x] Đảm bảo thời gian xử lý CPU mỗi block `< 5 ms` (critical-path worker chỉ **1.39 ms/block** nhờ xử lý cuốn chiếu 10 ms).

### 1.3. Cổng nhận diện giọng nói (`core/preprocess.py`)
- [x] Tích hợp **Silero VAD (ONNX CPU)** kết hợp ngưỡng **RMS (dBFS)**.
- [x] Cài đặt `vad_hangover_ms` (~200 ms) để **không cắt cụt phụ âm cuối đóng tiếng Việt** (`-p, -t, -c, -ch`) và phần ngân của thanh điệu.
- [x] Khi im lặng: bỏ qua bước đẩy lên GPU, xuất mảng `0` (kèm fade-out 8 ms tránh tiếng bụp).

### 1.4. Đa luồng không khóa (`app/audio_io.py`)
- [x] Triển khai **Lock-free SPSC Ring Buffer** tách biệt Audio I/O Callback Thread (CPU) và AI Inference Worker Thread (GPU).
- [x] Xử lý an toàn lỗi `underrun` / `overrun` không làm treo luồng âm thanh.

---

## Giai đoạn 2: Tầng 2 — Bộ Đệm Cửa Sổ Trượt (Sliding Window)

> **Tiêu chí hoàn thành:** Cấp đúng khung 1.0–1.2 giây ở mỗi chu kỳ `block_size`, không lệch mẫu (`sample drift = 0`) khi chạy liên tục > 30 phút.

- [x] Xây dựng Circular Sliding Window (`core/sliding_window.py`, re-export ở `core/rvc_engine.py`) quản lý 3 vùng:
  - [x] `Past Context` (~0.8–1.0 s): giữ liền mạch ngữ điệu và thanh điệu câu.
  - [x] `Current Chunk` (`block_size`, 80–160 ms; mặc định 128 ms).
  - [x] `Right Padding` (~20–40 ms): chống méo sóng biên phải.
- [x] Đồng bộ resampler độ trễ thấp (`soxr`) giữa **16 kHz** (ContentVec stride 320 / $F_0$ hop 160) và **40 kHz / 48 kHz** (NSF-HiFiGAN, `corr = 0.9994`).
- [x] Viết unit test kiểm tra không lệch mẫu sau 10.000 chu kỳ (`tests/test_layer2.py` — `max_drift = 0.0000` mẫu @ 48 kHz, tốc độ **0.046 ms/chu kỳ**).

---

## Giai đoạn 3: Tầng 3 — Lõi Suy Luận AI Tối Ưu Tiếng Việt (GPU)

> **Tiêu chí hoàn thành:** Chạy full pipeline 1 khung 1.2s ở FP16/ONNX trong `< 50% Block Size` (`< 60 ms` cho block 128 ms), VRAM ổn định **1.5–2.5 GB**.

- [x] **Content Encoder (`ContentVec` 768-dim — `core/content_encoder.py`):** nạp ở **FP16** (`safetensors` + `torch.inference_mode()`), chặn `NaN`/`Inf`, tốc độ **7.4 ms/block**.
- [x] **Pitch Extractor ($F_0$ — `core/pitch.py`):**
  - [x] Tích hợp **FCPE** (mặc định khi chơi game, **4.0 ms**) và **RMVPE** (`strict=True` trên `rmvpe.pt`, **23.4 ms**), hỗ trợ chuyển nóng không gián đoạn.
  - [x] Hỗ trợ dịch cao độ (`Pitch Shift`, VD: Nam → Nữ `+10` đến `+12` semitones).
- [x] **FAISS Index & 2 tham số vàng cho tiếng Việt (`core/faiss_index.py`):**
  - [x] `index_rate`: mặc định `0.0–0.2` cho model ngoại ngữ; `0.4–0.6` cho model giọng Việt.
  - [x] `protect`: mặc định `0.33–0.50` bảo vệ phụ âm vô thanh (`s, x, th, ph, t, k`) và hơi thở (`~4–5 ms`).
- [x] **Vocoder (`NSF-HiFiGAN` — `core/rvc_synthesizer.py`):** chuẩn kiến trúc RVC v2 `SynthesizerTrnMs768NSFsid` hỗ trợ tự động 40 kHz / 48 kHz + **Formant Shift giữ nguyên nhịp nói** (**33.7 ms**).
- [x] **Tối ưu suy luận & VRAM (`core/rvc_engine.py`, `tests/test_layer3.py`):**
  - [x] GPU Warm-up khi nạp model (`warmup()`).
  - [x] Hỗ trợ xuất & chạy **ONNX Runtime (`CUDAExecutionProvider`) FP16** (xuất trong 2.6 s, tổng GPU **46.45 ms**; PyTorch FP16 FCPE **45.14 ms** < 36% block 128 ms).
  - [x] Kiểm tra không rò rỉ VRAM (`VRAM = 330–500 MB`, `delta = +0.0 MB` — nhẹ hơn rất nhiều so với giới hạn 2.5 GB!).

---

## Giai đoạn 4: Tầng 4 — Ghép Sóng Không Giật Bằng SOLA (`core/sola.py`)

> **Tiêu chí hoàn thành:** Nói câu dài/ngân nguyên âm hoàn toàn mượt, không có tiếng nổ "tách tách" ở biên mỗi chunk.

- [x] Cắt đúng đoạn `Current Chunk` + rìa dư (`crossfade_len + search_len` = 38 + 10 ms) nối trực tiếp từ `SlidingWindowBuffer.extract_output_chunk()`.
- [x] Triển khai **SOLA** (`core/sola.py`): tính tương quan chéo chuẩn hóa (Normalized Cross-Correlation bằng FFT + năng lượng `cumsum`) trong biên độ ~10 ms rồi trộn mượt Raised-Cosine (**1.52 ms/block**).
- [x] Kiểm thử bằng sóng sin lệch pha ngẫu nhiên, sóng biến thiên cao độ (tone glide) và tích hợp Tầng 2 + Tầng 4 ở cả 48 kHz & 40 kHz (`tests/test_layer4.py`: giảm bước nhảy biên từ **1.9800 → 0.0288**, `corr = 0.99999`).

---

## Giai đoạn 5: Tầng 5 — Kiểm Chuẩn Độ Trễ, Giao Diện App & Test Gaming (`app/ui.py`)

> **Tiêu chí hoàn thành:** App đóng gói dùng được hàng ngày, chạy song song game nặng + Discord/Zalo không giật tiếng.

- [x] **Latency Profiler HUD (`app/ui.py`):** Hiển thị thời gian từng tầng (`Denoise`, `VAD`, `ContentVec`, `F0`, `FAISS`, `Vocoder`, `SOLA`, `Total E2E`, `VRAM MB`, `UR/OR`) kèm đèn cảnh báo xanh/vàng/đỏ theo công thức:
  $$\text{Tổng độ trễ} \approx \text{Block Size} + \text{GPU Inference} + \text{SOLA Crossfade} + \text{Driver I/O}$$
- [x] **Giao diện gọn nhẹ (`CustomTkinter` — `app/ui.py`, `app/main.py`):**
  - [x] Chọn Input Mic (WASAPI), Virtual Mic (`CABLE Input`), Monitor Output, nút Start/Stop + VU Meter + đèn VAD.
  - [x] Chọn file `.pth` + `.index` đã clone sẵn (nạp nền không treo UI), checkbox ONNX FP16, thanh trượt `Pitch Shift`, `Formant Shift`, `index_rate`, `protect`, `Block Size` (96/128/160 ms), chuyển nóng `FCPE`/`RMVPE`, bật/tắt Denoise & ngưỡng `VAD/RMS`.
  - [x] Lưu/nạp tự động cấu hình (`configs/user_settings.json`) + Preset tiếng Việt 1-click (*Gaming FCPE*, *Rõ dấu RMVPE*, *Nam → Nữ*, *Model Ngoại*).
  - [x] **Global Hotkeys** trong game: `F9` (Bật/Tắt đổi giọng — Passthrough), `F10` (Mute Mic).
- [ ] **Test thực chiến Laptop Gaming (RTX 3050 4GB):** *(User tự test sau khi cài VB-Cable & chép `.pth` vào `assets/models/`)*
  - [ ] Test với Discord & Zalo (tắt Noise Suppression trùng lặp nếu đã bật Denoise trong app).
  - [ ] Test chạy song song game nặng 30–60 phút (khóa FPS chừa 15–20% GPU, `underrun = 0`).
  - [ ] Test đọc các câu tiếng Việt nhiều dấu hỏi/ngã & phụ âm cuối (`-p, -t, -c, -ch`, `s, x, th, ph`).
- [x] Tạo `run.bat` 1-click khởi chạy.

---

## Bảng Tham Số Mặc Định Cho Tiếng Việt

| Tham số | Gaming (Ưu tiên trễ thấp) | Voice Chat (Ưu tiên chất lượng) | Lý do với tiếng Việt |
| :--- | :--- | :--- | :--- |
| **Host API** | WASAPI / ASIO | WASAPI / ASIO | Cắt 50–60 ms so với MME/DirectSound |
| **Denoise** | RNNoise | RNNoise | Ngăn quạt laptop/phím cơ làm vỡ $F_0$ |
| **VAD Hangover** | 180–200 ms | 220–250 ms | Tránh cắt cụt phụ âm cuối `-p, -t, -c, -ch` |
| **Past Context** | 0.8 s | 1.0 s | Giữ liền mạch ngữ điệu cả câu |
| **Block Size** | 96 – 128 ms | 128 – 160 ms | Đảm bảo `GPU Inference < 50% Block Size` |
| **Pitch ($F_0$)** | **FCPE** (~5–10 ms) | **RMVPE** (~15–25 ms) | Tránh tuyệt đối PM & Harvest |
| **`index_rate`** | `0.0–0.2` (ngoại) / `0.4–0.5` (Việt) | `0.5–0.6` (model Việt) | Tránh kéo phát âm Việt sang âm vị ngoại |
| **`protect`** | `0.33 – 0.45` | `0.35 – 0.50` | Bảo vệ phụ âm vô thanh (`s, x, th, ph, t, k`) |
| **SOLA Crossfade** | 35–40 ms (search 10 ms) | 40 ms (search 10 ms) | Triệt tiêu tiếng "tách tách" |
| **Runtime** | ONNX Runtime / TRT (FP16) | ONNX Runtime / TRT (FP16) | VRAM 1.5–2.5 GB, mượt trên RTX 3050 4GB |
