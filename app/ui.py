"""Layer 5: Lightweight CustomTkinter Desktop GUI (Real-time Voice Changer + 1-Click Voice Cloning Tab)."""

from __future__ import annotations

import gc
import json
import threading
from pathlib import Path
from tkinter import filedialog
from typing import Any

import customtkinter as ctk
import numpy as np
import torch

from app.audio_io import WasapiAudioEngine
from app.devices import AudioDeviceInfo, list_low_latency_devices
from core.config import AppConfig
from core.preprocess import PreprocessResult
from core.rvc_engine import RVCEngine
from core.trainer import TrainConfig, train_rvc_voice

USER_SETTINGS_PATH = Path("configs/user_settings.json")


class ViToneApp(ctk.CTk):
    """Main desktop window for ViTone-VC (Real-time Vietnamese Voice Changer + Voice Trainer)."""

    def __init__(self, config_path: str | Path = "configs/default_vi.yaml") -> None:
        super().__init__()

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.title("ViTone-VC — RVC v2 Real-time & Clone Giọng Tiếng Việt")
        self.geometry("1000x800")
        self.minsize(920, 720)

        self.config_path = Path(config_path)
        self.cfg = AppConfig.from_yaml(self.config_path)

        # Real-time state
        self._input_devices: list[AudioDeviceInfo] = []
        self._output_devices: list[AudioDeviceInfo] = []
        self._audio_engine: WasapiAudioEngine | None = None
        self._rvc_engine: RVCEngine | None = None
        self._rvc_lock = threading.Lock()
        self._loading_model = False
        self._passthrough = False
        self._muted = False
        self._hotkeys_registered = False

        # Voice cloning / training state
        self._train_audio_files: list[str] = []
        self._training = False
        self._train_stop_event = threading.Event()

        self._build_ui()
        self._refresh_devices()
        self._refresh_model_lists()
        self._load_user_settings()
        self._register_hotkeys()

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(120, self._update_hud_loop)

    # =========================================================================
    # UI Construction
    # =========================================================================

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # --- Top Header & Action Bar ---
        header = ctk.CTkFrame(self, corner_radius=10)
        header.grid(row=0, column=0, padx=14, pady=(12, 6), sticky="ew")
        header.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            header,
            text="ViTone-VC  •  RVC v2 Tiếng Việt",
            font=ctk.CTkFont(size=18, weight="bold"),
        ).grid(row=0, column=0, padx=14, pady=10, sticky="w")

        self.status_lbl = ctk.CTkLabel(
            header,
            text="Trạng thái: Chưa chạy (Chọn thiết bị & nhấn Bắt đầu)",
            font=ctk.CTkFont(size=12),
            text_color="#94a3b8",
        )
        self.status_lbl.grid(row=0, column=1, padx=10, pady=10, sticky="w")

        btn_box = ctk.CTkFrame(header, fg_color="transparent")
        btn_box.grid(row=0, column=2, padx=10, pady=8, sticky="e")

        self.passthrough_btn = ctk.CTkButton(
            btn_box,
            text="Đổi giọng: BẬT (F9)",
            width=145,
            fg_color="#2563eb",
            hover_color="#1d4ed8",
            command=self._toggle_passthrough,
        )
        self.passthrough_btn.pack(side="left", padx=4)

        self.mute_btn = ctk.CTkButton(
            btn_box,
            text="Mic: BẬT (F10)",
            width=115,
            fg_color="#334155",
            hover_color="#475569",
            command=self._toggle_mute,
        )
        self.mute_btn.pack(side="left", padx=4)

        self.start_btn = ctk.CTkButton(
            btn_box,
            text="Bắt đầu",
            width=110,
            fg_color="#16a34a",
            hover_color="#15803d",
            font=ctk.CTkFont(weight="bold"),
            command=self._toggle_start_stop,
        )
        self.start_btn.pack(side="left", padx=(6, 0))

        # --- Center Tabview: Tab 1 (Real-time) + Tab 2 (Clone / Train Voice) ---
        self.tabs = ctk.CTkTabview(self, corner_radius=10)
        self.tabs.grid(row=1, column=0, padx=14, pady=4, sticky="nsew")
        tab_rt = self.tabs.add("Đổi giọng Real-time")
        tab_clone = self.tabs.add("Clone / Học Giọng Mới")

        self._build_realtime_tab(tab_rt)
        self._build_clone_tab(tab_clone)

        # --- Bottom Panel: Real-time Latency Profiler HUD ---
        hud = ctk.CTkFrame(self, corner_radius=10, fg_color="#0f172a")
        hud.grid(row=2, column=0, padx=14, pady=(6, 12), sticky="ew")
        hud.grid_columnconfigure(1, weight=1)

        self.health_dot = ctk.CTkLabel(
            hud,
            text="● IDLE",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#64748b",
            width=110,
        )
        self.health_dot.grid(row=0, column=0, rowspan=2, padx=(14, 8), pady=10, sticky="w")

        self.hud_main_lbl = ctk.CTkLabel(
            hud,
            text="Est. E2E: -- ms  |  GPU Inference: -- ms  |  VRAM: -- MB  |  UR/OR: 0/0",
            font=ctk.CTkFont(family="Consolas", size=13, weight="bold"),
            text_color="#e2e8f0",
        )
        self.hud_main_lbl.grid(row=0, column=1, padx=8, pady=(10, 2), sticky="w")

        self.hud_detail_lbl = ctk.CTkLabel(
            hud,
            text="Breakdown -> Denoise: -- | VAD: -- | ContentVec: -- | F0: -- | FAISS: -- | Vocoder: -- | SOLA: -- | Skip GPU: 0%",
            font=ctk.CTkFont(family="Consolas", size=11),
            text_color="#94a3b8",
        )
        self.hud_detail_lbl.grid(row=1, column=1, padx=8, pady=(0, 10), sticky="w")

    def _build_realtime_tab(self, parent: ctk.CTkFrame) -> None:
        parent.grid_columnconfigure(0, weight=1)
        parent.grid_columnconfigure(1, weight=1)
        parent.grid_rowconfigure(0, weight=1)

        # Left column: Audio Devices & Layer 1/2/4
        left = ctk.CTkFrame(parent, corner_radius=10)
        left.grid(row=0, column=0, padx=(4, 6), pady=4, sticky="nsew")
        left.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(left, text="1. Thiết bị Âm thanh (WASAPI / ASIO)", font=ctk.CTkFont(size=14, weight="bold")).grid(
            row=0, column=0, columnspan=2, padx=12, pady=(10, 6), sticky="w"
        )

        ctk.CTkLabel(left, text="Mic đầu vào:").grid(row=1, column=0, padx=12, pady=4, sticky="w")
        self.in_dev_var = ctk.StringVar(value="")
        self.in_dev_menu = ctk.CTkOptionMenu(left, variable=self.in_dev_var, values=["(Đang quét...)"])
        self.in_dev_menu.grid(row=1, column=1, padx=12, pady=4, sticky="ew")

        ctk.CTkLabel(left, text="Đầu ra (VB-Cable):").grid(row=2, column=0, padx=12, pady=4, sticky="w")
        self.out_dev_var = ctk.StringVar(value="")
        self.out_dev_menu = ctk.CTkOptionMenu(left, variable=self.out_dev_var, values=["(Đang quét...)"])
        self.out_dev_menu.grid(row=2, column=1, padx=12, pady=4, sticky="ew")

        ctk.CTkLabel(left, text="Nghe thử (Monitor):").grid(row=3, column=0, padx=12, pady=4, sticky="w")
        self.mon_dev_var = ctk.StringVar(value="")
        self.mon_dev_menu = ctk.CTkOptionMenu(left, variable=self.mon_dev_var, values=["(Đang quét...)"])
        self.mon_dev_menu.grid(row=3, column=1, padx=12, pady=4, sticky="ew")

        dev_opts = ctk.CTkFrame(left, fg_color="transparent")
        dev_opts.grid(row=4, column=0, columnspan=2, padx=12, pady=(4, 8), sticky="ew")
        self.monitor_var = ctk.BooleanVar(value=self.cfg.audio.enable_monitor)
        ctk.CTkSwitch(dev_opts, text="Bật Monitor tai nghe", variable=self.monitor_var).pack(side="left")
        ctk.CTkButton(dev_opts, text="Làm mới thiết bị", width=120, command=self._refresh_devices).pack(side="right")

        vu_frame = ctk.CTkFrame(left, fg_color="#0f172a", corner_radius=8)
        vu_frame.grid(row=5, column=0, columnspan=2, padx=12, pady=(2, 10), sticky="ew")
        vu_frame.grid_columnconfigure(0, weight=1)

        self.vad_badge = ctk.CTkLabel(
            vu_frame,
            text="● SILENCE   (-120.0 dBFS)",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#64748b",
        )
        self.vad_badge.grid(row=0, column=0, padx=10, pady=(6, 2), sticky="w")

        self.vu_bar = ctk.CTkProgressBar(vu_frame, height=10)
        self.vu_bar.set(0.0)
        self.vu_bar.grid(row=1, column=0, padx=10, pady=(2, 8), sticky="ew")

        ctk.CTkLabel(left, text="2. Lọc nhiễu, VAD & Độ trễ (Tầng 1–2–4)", font=ctk.CTkFont(size=14, weight="bold")).grid(
            row=6, column=0, columnspan=2, padx=12, pady=(4, 6), sticky="w"
        )

        tog_row = ctk.CTkFrame(left, fg_color="transparent")
        tog_row.grid(row=7, column=0, columnspan=2, padx=12, pady=4, sticky="ew")
        self.denoise_var = ctk.BooleanVar(value=(self.cfg.layer1_preprocess.denoise_backend.lower() == "rnnoise"))
        ctk.CTkSwitch(tog_row, text="Lọc quạt/phím (RNNoise)", variable=self.denoise_var, command=self._sync_live_params).pack(
            side="left", padx=(0, 12)
        )
        self.vad_var = ctk.BooleanVar(value=self.cfg.layer1_preprocess.vad_enabled)
        ctk.CTkSwitch(tog_row, text="Silero VAD", variable=self.vad_var, command=self._sync_live_params).pack(side="left")

        tog_row2 = ctk.CTkFrame(left, fg_color="transparent")
        tog_row2.grid(row=8, column=0, columnspan=2, padx=12, pady=4, sticky="ew")
        self.sola_var = ctk.BooleanVar(value=self.cfg.layer4_sola.enabled)
        ctk.CTkSwitch(tog_row2, text="Ghép sóng SOLA", variable=self.sola_var, command=self._sync_live_params).pack(
            side="left", padx=(0, 14)
        )
        ctk.CTkLabel(tog_row2, text="Block Size:").pack(side="left", padx=(6, 4))
        self.block_var = ctk.StringVar(value=str(self.cfg.layer2_window.block_size_ms))
        ctk.CTkSegmentedButton(tog_row2, values=["96", "128", "160"], variable=self.block_var).pack(side="left")
        ctk.CTkLabel(tog_row2, text="ms").pack(side="left", padx=(4, 0))

        self.rms_slider, self.rms_val_lbl = self._add_slider_row(
            left, 9, "Ngưỡng RMS (dB):", -65.0, -20.0, self.cfg.layer1_preprocess.rms_threshold_db, "{:.0f} dB"
        )
        self.vad_slider, self.vad_val_lbl = self._add_slider_row(
            left, 10, "Ngưỡng VAD:", 0.10, 0.90, self.cfg.layer1_preprocess.vad_threshold, "{:.2f}"
        )

        # Right column: Voice Model & Vietnamese Tuning
        right = ctk.CTkFrame(parent, corner_radius=10)
        right.grid(row=0, column=1, padx=(6, 4), pady=4, sticky="nsew")
        right.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(right, text="3. Model Giọng Clone (.pth / .index)", font=ctk.CTkFont(size=14, weight="bold")).grid(
            row=0, column=0, columnspan=3, padx=12, pady=(10, 6), sticky="w"
        )

        ctk.CTkLabel(right, text="Model (.pth):").grid(row=1, column=0, padx=12, pady=4, sticky="w")
        self.pth_var = ctk.StringVar(value="")
        self.pth_menu = ctk.CTkOptionMenu(right, variable=self.pth_var, values=["(Chưa có file .pth)"])
        self.pth_menu.grid(row=1, column=1, padx=4, pady=4, sticky="ew")
        ctk.CTkButton(right, text="Chọn...", width=70, command=self._browse_pth).grid(row=1, column=2, padx=(4, 12), pady=4)

        ctk.CTkLabel(right, text="Index (.index):").grid(row=2, column=0, padx=12, pady=4, sticky="w")
        self.idx_var = ctk.StringVar(value="(Không dùng)")
        self.idx_menu = ctk.CTkOptionMenu(right, variable=self.idx_var, values=["(Không dùng)"])
        self.idx_menu.grid(row=2, column=1, padx=4, pady=4, sticky="ew")
        ctk.CTkButton(right, text="Chọn...", width=70, command=self._browse_index).grid(row=2, column=2, padx=(4, 12), pady=4)

        load_row = ctk.CTkFrame(right, fg_color="transparent")
        load_row.grid(row=3, column=0, columnspan=3, padx=12, pady=(4, 8), sticky="ew")
        self.onnx_var = ctk.BooleanVar(value=(self.cfg.layer3_inference.backend.lower() == "onnx"))
        ctk.CTkSwitch(load_row, text="ONNX FP16", variable=self.onnx_var).pack(side="left")
        self.load_btn = ctk.CTkButton(
            load_row,
            text="Nạp Model Giọng",
            width=145,
            fg_color="#0284c7",
            hover_color="#0369a1",
            command=self._load_selected_model_async,
        )
        self.load_btn.pack(side="right")
        ctk.CTkButton(load_row, text="Quét thư mục", width=105, fg_color="#334155", command=self._refresh_model_lists).pack(
            side="right", padx=6
        )

        ctk.CTkLabel(right, text="4. Tinh chỉnh Tiếng Việt (Cập nhật trực tiếp)", font=ctk.CTkFont(size=14, weight="bold")).grid(
            row=4, column=0, columnspan=3, padx=12, pady=(4, 6), sticky="w"
        )

        preset_row = ctk.CTkFrame(right, fg_color="transparent")
        preset_row.grid(row=5, column=0, columnspan=3, padx=12, pady=(0, 8), sticky="ew")
        ctk.CTkButton(preset_row, text="Gaming (FCPE)", width=102, height=28, command=lambda: self._apply_preset("gaming")).pack(
            side="left", padx=(0, 4)
        )
        ctk.CTkButton(preset_row, text="Rõ dấu (RMVPE)", width=112, height=28, command=lambda: self._apply_preset("chat")).pack(
            side="left", padx=4
        )
        ctk.CTkButton(preset_row, text="Nam → Nữ (+11)", width=112, height=28, command=lambda: self._apply_preset("m2f")).pack(
            side="left", padx=4
        )
        ctk.CTkButton(preset_row, text="Model Ngoại", width=95, height=28, command=lambda: self._apply_preset("foreign")).pack(
            side="left", padx=4
        )

        f0_row = ctk.CTkFrame(right, fg_color="transparent")
        f0_row.grid(row=6, column=0, columnspan=3, padx=12, pady=4, sticky="ew")
        ctk.CTkLabel(f0_row, text="Bộ bắt cao độ (F0):").pack(side="left", padx=(0, 8))
        self.f0_var = ctk.StringVar(value=self.cfg.layer3_inference.f0_method.upper())
        ctk.CTkSegmentedButton(
            f0_row,
            values=["FCPE", "RMVPE"],
            variable=self.f0_var,
            command=self._on_f0_changed,
        ).pack(side="left")

        self.pitch_slider, self.pitch_val_lbl = self._add_slider_row(
            right, 7, "Pitch Shift (st):", -12.0, 16.0, self.cfg.layer3_inference.pitch_shift, "{:+.1f} st"
        )
        self.formant_slider, self.formant_val_lbl = self._add_slider_row(
            right, 8, "Formant Shift:", -3.0, 3.0, self.cfg.layer3_inference.formant_shift, "{:+.2f}"
        )
        self.index_slider, self.index_val_lbl = self._add_slider_row(
            right, 9, "index_rate:", 0.0, 1.0, self.cfg.layer3_inference.index_rate, "{:.2f}"
        )
        self.protect_slider, self.protect_val_lbl = self._add_slider_row(
            right, 10, "protect (phụ âm):", 0.0, 0.5, self.cfg.layer3_inference.protect, "{:.2f}"
        )

    def _build_clone_tab(self, parent: ctk.CTkFrame) -> None:
        """Tab 2: 1-Click Voice Cloning / Fine-tuning from user audio files -> saves `.pth` & `.index`."""
        parent.grid_columnconfigure(0, weight=1)
        parent.grid_columnconfigure(1, weight=1)
        parent.grid_rowconfigure(0, weight=1)

        # Left: Input audio selection & training parameters
        cfg_box = ctk.CTkFrame(parent, corner_radius=10)
        cfg_box.grid(row=0, column=0, padx=(4, 6), pady=4, sticky="nsew")
        cfg_box.grid_columnconfigure(1, weight=1)
        cfg_box.grid_rowconfigure(2, weight=1)

        ctk.CTkLabel(
            cfg_box,
            text="1. Chọn File Giọng Mẫu (Khuyên dùng 3–15 phút sạch)",
            font=ctk.CTkFont(size=14, weight="bold"),
        ).grid(row=0, column=0, columnspan=2, padx=12, pady=(10, 6), sticky="w")

        file_btns = ctk.CTkFrame(cfg_box, fg_color="transparent")
        file_btns.grid(row=1, column=0, columnspan=2, padx=12, pady=4, sticky="ew")
        ctk.CTkButton(file_btns, text="+ Thêm file audio (.wav/.mp3/.m4a)", command=self._add_train_files).pack(
            side="left"
        )
        ctk.CTkButton(file_btns, text="Xóa danh sách", width=110, fg_color="#475569", command=self._clear_train_files).pack(
            side="right"
        )

        self.train_files_box = ctk.CTkTextbox(cfg_box, height=130, font=ctk.CTkFont(family="Consolas", size=11))
        self.train_files_box.grid(row=2, column=0, columnspan=2, padx=12, pady=6, sticky="nsew")
        self.train_files_box.insert("1.0", "(Chưa chọn file audio nào. Bấm '+ Thêm file audio' ở trên.)\n")
        self.train_files_box.configure(state="disabled")

        ctk.CTkLabel(cfg_box, text="2. Thiết lập Học Giọng (An toàn cho RTX 3050 4GB)", font=ctk.CTkFont(size=14, weight="bold")).grid(
            row=3, column=0, columnspan=2, padx=12, pady=(8, 6), sticky="w"
        )

        ctk.CTkLabel(cfg_box, text="Tên giọng lưu:").grid(row=4, column=0, padx=12, pady=5, sticky="w")
        self.train_name_entry = ctk.CTkEntry(cfg_box, placeholder_text="vd: giong_nu_vn")
        self.train_name_entry.insert(0, "giong_clone_1")
        self.train_name_entry.grid(row=4, column=1, padx=12, pady=5, sticky="ew")

        sr_row = ctk.CTkFrame(cfg_box, fg_color="transparent")
        sr_row.grid(row=5, column=0, columnspan=2, padx=12, pady=5, sticky="ew")
        ctk.CTkLabel(sr_row, text="Sample Rate:").pack(side="left", padx=(0, 8))
        self.train_sr_var = ctk.StringVar(value="40k")
        ctk.CTkSegmentedButton(sr_row, values=["40k", "48k"], variable=self.train_sr_var).pack(side="left")
        ctk.CTkLabel(sr_row, text="Batch:").pack(side="left", padx=(16, 6))
        self.train_bs_var = ctk.StringVar(value="2")
        ctk.CTkSegmentedButton(sr_row, values=["2", "4"], variable=self.train_bs_var).pack(side="left")

        ep_row = ctk.CTkFrame(cfg_box, fg_color="transparent")
        ep_row.grid(row=6, column=0, columnspan=2, padx=12, pady=5, sticky="ew")
        ctk.CTkLabel(ep_row, text="Số Epochs:").pack(side="left", padx=(0, 8))
        self.train_ep_lbl = ctk.CTkLabel(ep_row, text="80", width=36)
        self.train_ep_lbl.pack(side="right")
        self.train_ep_slider = ctk.CTkSlider(
            ep_row,
            from_=20,
            to=250,
            number_of_steps=23,
            command=lambda v: self.train_ep_lbl.configure(text=f"{int(round(v))}"),
        )
        self.train_ep_slider.set(80)
        self.train_ep_slider.pack(side="left", fill="x", expand=True, padx=6)

        self.train_denoise_var = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(
            cfg_box,
            text="Tự lọc nhiễu nền (RNNoise) trước khi học (tắt nếu thu studio sạch)",
            variable=self.train_denoise_var,
        ).grid(row=7, column=0, columnspan=2, padx=12, pady=(6, 12), sticky="w")

        # Right: Live Progress, Logs & Start/Stop Training
        prog_box = ctk.CTkFrame(parent, corner_radius=10)
        prog_box.grid(row=0, column=1, padx=(6, 4), pady=4, sticky="nsew")
        prog_box.grid_columnconfigure(0, weight=1)
        prog_box.grid_rowconfigure(3, weight=1)

        ctk.CTkLabel(prog_box, text="3. Tiến trình Huấn Luyện & Lưu Model", font=ctk.CTkFont(size=14, weight="bold")).grid(
            row=0, column=0, padx=12, pady=(10, 6), sticky="w"
        )

        act_row = ctk.CTkFrame(prog_box, fg_color="transparent")
        act_row.grid(row=1, column=0, padx=12, pady=4, sticky="ew")
        self.train_start_btn = ctk.CTkButton(
            act_row,
            text="Bắt đầu Học Giọng",
            fg_color="#16a34a",
            hover_color="#15803d",
            font=ctk.CTkFont(weight="bold"),
            command=self._start_training_async,
        )
        self.train_start_btn.pack(side="left", fill="x", expand=True, padx=(0, 6))

        self.train_stop_btn = ctk.CTkButton(
            act_row,
            text="Dừng",
            width=90,
            fg_color="#dc2626",
            hover_color="#b91c1c",
            state="disabled",
            command=self._request_stop_training,
        )
        self.train_stop_btn.pack(side="right")

        self.train_prog_bar = ctk.CTkProgressBar(prog_box, height=14)
        self.train_prog_bar.set(0.0)
        self.train_prog_bar.grid(row=2, column=0, padx=12, pady=(8, 6), sticky="ew")

        self.train_log_box = ctk.CTkTextbox(prog_box, font=ctk.CTkFont(family="Consolas", size=11))
        self.train_log_box.grid(row=3, column=0, padx=12, pady=(4, 12), sticky="nsew")
        self.train_log_box.insert(
            "1.0",
            "Hướng dẫn nhanh:\n"
            "1. Chọn 1 hoặc nhiều file giọng sạch (không nhạc nền, không lẫn 2 người).\n"
            "2. Đặt tên giọng -> bấm 'Bắt đầu Học Giọng'.\n"
            "3. App sẽ tự cắt đoạn bằng Silero VAD, trích ContentVec + RMVPE,\n"
            "   fine-tune RVC v2 và tự lưu file .pth + .index vào assets/models/.\n"
            "4. Học xong quay lại Tab 1 chọn model vừa tạo và nói real-time ngay!\n",
        )
        self.train_log_box.configure(state="disabled")

    def _add_slider_row(
        self,
        parent: ctk.CTkFrame,
        row: int,
        label: str,
        vmin: float,
        vmax: float,
        init_val: float,
        fmt: str,
    ) -> tuple[ctk.CTkSlider, ctk.CTkLabel]:
        ctk.CTkLabel(parent, text=label).grid(row=row, column=0, padx=12, pady=5, sticky="w")
        val_lbl = ctk.CTkLabel(parent, text=fmt.format(init_val), width=64, anchor="e")
        val_lbl.grid(row=row, column=2 if parent.grid_size()[0] >= 3 else 1, padx=(4, 12), pady=5, sticky="e")

        def _on_move(v: float) -> None:
            val_lbl.configure(text=fmt.format(v))
            self._sync_live_params()

        slider = ctk.CTkSlider(parent, from_=vmin, to=vmax, command=_on_move)
        slider.set(init_val)
        if parent.grid_size()[0] >= 3:
            slider.grid(row=row, column=1, padx=6, pady=5, sticky="ew")
        else:
            slider.grid(row=row, column=1, padx=(6, 80), pady=5, sticky="ew")
        return slider, val_lbl

    # =========================================================================
    # Voice Cloning / Training Handlers (Tab 2)
    # =========================================================================

    def _add_train_files(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Chọn file âm thanh giọng mẫu",
            filetypes=[("Audio files", "*.wav *.mp3 *.flac *.ogg *.m4a *.aac"), ("All files", "*.*")],
        )
        if not paths:
            return
        for p in paths:
            if p not in self._train_audio_files:
                self._train_audio_files.append(p)
        self._render_train_files()

    def _clear_train_files(self) -> None:
        self._train_audio_files.clear()
        self._render_train_files()

    def _render_train_files(self) -> None:
        self.train_files_box.configure(state="normal")
        self.train_files_box.delete("1.0", "end")
        if not self._train_audio_files:
            self.train_files_box.insert("1.0", "(Chưa chọn file audio nào. Bấm '+ Thêm file audio' ở trên.)\n")
        else:
            for i, p in enumerate(self._train_audio_files, 1):
                self.train_files_box.insert("end", f"{i}. {Path(p).name}  ({p})\n")
        self.train_files_box.configure(state="disabled")

    def _append_train_log(self, msg: str) -> None:
        def _do() -> None:
            self.train_log_box.configure(state="normal")
            self.train_log_box.insert("end", msg + "\n")
            self.train_log_box.see("end")
            self.train_log_box.configure(state="disabled")

        self.after(0, _do)

    def _start_training_async(self) -> None:
        if self._training:
            return
        if not self._train_audio_files:
            self._append_train_log("[LỖI] Bạn chưa chọn file audio giọng mẫu nào!")
            return
        voice_name = self.train_name_entry.get().strip() or "giong_clone_1"
        sr = 48000 if self.train_sr_var.get() == "48k" else 40000
        epochs = int(round(self.train_ep_slider.get()))
        batch_size = int(self.train_bs_var.get())
        use_denoise = bool(self.train_denoise_var.get())

        # Stop live audio & release inference GPU memory so full 4 GB VRAM is available for fine-tuning
        self._stop_audio()
        with self._rvc_lock:
            self._rvc_engine = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self._training = True
        self._train_stop_event.clear()
        self.train_start_btn.configure(state="disabled", text="Đang học giọng...")
        self.train_stop_btn.configure(state="normal")
        self.train_prog_bar.set(0.0)
        self.train_log_box.configure(state="normal")
        self.train_log_box.delete("1.0", "end")
        self.train_log_box.configure(state="disabled")
        self._set_status(f"Đang học giọng '{voice_name}' ({epochs} epochs, {sr // 1000}k)...", "#38bdf8")

        tcfg = TrainConfig(
            voice_name=voice_name,
            audio_paths=list(self._train_audio_files),
            sample_rate=sr,
            epochs=epochs,
            batch_size=batch_size,
            use_denoise=use_denoise,
        )

        def _on_progress(_stage: str, pct: float, msg: str) -> None:
            self.after(0, lambda p=pct: self.train_prog_bar.set(max(0.0, min(1.0, p))))
            self._append_train_log(msg)

        def _worker() -> None:
            try:
                res = train_rvc_voice(tcfg, on_progress=_on_progress, stop_event=self._train_stop_event)

                def _on_done() -> None:
                    self._refresh_model_lists()
                    self.pth_var.set(str(res.pth_path))
                    self.idx_var.set(str(res.index_path))
                    self.index_slider.set(0.50)
                    self.index_val_lbl.configure(text="0.50")
                    self._set_status(
                        f"Học xong '{res.pth_path.name}'! Qua Tab 1 bấm 'Nạp Model Giọng' để dùng ngay.",
                        "#4ade80",
                    )

                self.after(0, _on_done)
            except InterruptedError as exc:
                self._append_train_log(f"[ĐÃ DỪNG] {exc}")
                self._set_status("Đã dừng huấn luyện theo yêu cầu", "#f59e0b")
            except Exception as exc:
                self._append_train_log(f"[LỖI] {exc}")
                self._set_status(f"Lỗi học giọng: {exc}", "#f87171")
            finally:
                self._training = False
                self.after(
                    0,
                    lambda: (
                        self.train_start_btn.configure(state="normal", text="Bắt đầu Học Giọng"),
                        self.train_stop_btn.configure(state="disabled"),
                    ),
                )

        threading.Thread(target=_worker, name="ViTone-Trainer", daemon=True).start()

    def _request_stop_training(self) -> None:
        if self._training:
            self._train_stop_event.set()
            self._append_train_log("Đang yêu cầu dừng an toàn sau bước hiện tại...")

    # =========================================================================
    # Device & Model Discovery (Tab 1)
    # =========================================================================

    @staticmethod
    def _fmt_dev(dev: AudioDeviceInfo) -> str:
        tag = "[VIRTUAL] " if dev.is_virtual else ""
        return f"[{dev.index}] {tag}{dev.name}"

    @staticmethod
    def _parse_dev_index(label: str) -> int | None:
        if label.startswith("[") and "]" in label:
            try:
                return int(label[1 : label.index("]")])
            except ValueError:
                return None
        return None

    def _refresh_devices(self) -> None:
        devices = list_low_latency_devices(self.cfg.audio.preferred_host_apis)
        self._input_devices = [d for d in devices if d.max_input_channels > 0]
        self._output_devices = [d for d in devices if d.max_output_channels > 0]

        in_labels = [self._fmt_dev(d) for d in self._input_devices] or ["(Không thấy Mic WASAPI)"]
        out_labels = [self._fmt_dev(d) for d in self._output_devices] or ["(Không thấy Output WASAPI)"]

        self.in_dev_menu.configure(values=in_labels)
        self.out_dev_menu.configure(values=out_labels)
        self.mon_dev_menu.configure(values=out_labels)

        if self.in_dev_var.get() not in in_labels:
            self.in_dev_var.set(in_labels[0])

        if self.out_dev_var.get() not in out_labels:
            virtual_outs = [self._fmt_dev(d) for d in self._output_devices if d.is_virtual]
            self.out_dev_var.set(virtual_outs[0] if virtual_outs else out_labels[0])

        if self.mon_dev_var.get() not in out_labels:
            non_virtual = [self._fmt_dev(d) for d in self._output_devices if not d.is_virtual]
            self.mon_dev_var.set(non_virtual[0] if non_virtual else out_labels[0])

    def _refresh_model_lists(self) -> None:
        models_dir = Path("assets/models")
        models_dir.mkdir(parents=True, exist_ok=True)
        pths = sorted(str(p) for p in models_dir.glob("*.pth"))
        idxs = ["(Không dùng)"] + sorted(str(p) for p in models_dir.glob("*.index"))

        self.pth_menu.configure(values=pths or ["(Chưa có file .pth trong assets/models)"])
        self.idx_menu.configure(values=idxs)

        if pths and not Path(self.pth_var.get()).exists():
            self.pth_var.set(pths[0])
        elif not pths and not self.pth_var.get():
            self.pth_var.set("(Chưa có file .pth trong assets/models)")

        if self.idx_var.get() not in idxs and self.idx_var.get() != "(Không dùng)":
            self.idx_var.set("(Không dùng)")

    def _browse_pth(self) -> None:
        path = filedialog.askopenfilename(
            title="Chọn model RVC v2 (.pth)",
            initialdir="assets/models",
            filetypes=[("RVC v2 Model", "*.pth *.onnx"), ("All files", "*.*")],
        )
        if path:
            cur = list(self.pth_menu.cget("values"))
            if path not in cur:
                cur = [c for c in cur if not c.startswith("(Chưa có")]
                cur.insert(0, path)
                self.pth_menu.configure(values=cur)
            self.pth_var.set(path)

    def _browse_index(self) -> None:
        path = filedialog.askopenfilename(
            title="Chọn FAISS index (.index)",
            initialdir="assets/models",
            filetypes=[("FAISS Index", "*.index"), ("All files", "*.*")],
        )
        if path:
            cur = list(self.idx_menu.cget("values"))
            if path not in cur:
                cur.append(path)
                self.idx_menu.configure(values=cur)
            self.idx_var.set(path)

    # =========================================================================
    # Real-time Engine Control, Presets & Hotkeys
    # =========================================================================

    def _apply_preset(self, kind: str) -> None:
        if kind == "gaming":
            self.f0_var.set("FCPE")
            self.block_var.set("128")
            self.denoise_var.set(True)
            self.protect_slider.set(0.35)
            self.protect_val_lbl.configure(text="0.35")
            self._set_status("Đã áp Preset: Gaming Low-Latency (FCPE, 128 ms)")
        elif kind == "chat":
            self.f0_var.set("RMVPE")
            self.block_var.set("160")
            self.denoise_var.set(True)
            self.protect_slider.set(0.42)
            self.protect_val_lbl.configure(text="0.42")
            self._set_status("Đã áp Preset: Voice Chat Rõ Dấu (RMVPE, 160 ms)")
        elif kind == "m2f":
            self.pitch_slider.set(11.0)
            self.pitch_val_lbl.configure(text="+11.0 st")
            self.formant_slider.set(0.5)
            self.formant_val_lbl.configure(text="+0.50")
            self._set_status("Đã áp Preset: Nam → Nữ (+11 semitones, Formant +0.5)")
        elif kind == "foreign":
            self.index_slider.set(0.10)
            self.index_val_lbl.configure(text="0.10")
            self.protect_slider.set(0.45)
            self.protect_val_lbl.configure(text="0.45")
            self._set_status("Đã áp Preset: Model Ngoại Ngữ (index_rate=0.10, protect=0.45)")
        self._on_f0_changed(self.f0_var.get())
        self._sync_live_params()

    def _on_f0_changed(self, value: str) -> None:
        method = value.lower()
        if self._rvc_engine is not None and method in ("fcpe", "rmvpe"):
            threading.Thread(target=self._rvc_engine.set_f0_method, args=(method,), daemon=True).start()

    def _sync_live_params(self) -> None:
        self.cfg.layer1_preprocess.denoise_backend = "rnnoise" if self.denoise_var.get() else "none"
        self.cfg.layer1_preprocess.vad_enabled = bool(self.vad_var.get())
        self.cfg.layer1_preprocess.rms_threshold_db = float(self.rms_slider.get())
        self.cfg.layer1_preprocess.vad_threshold = float(self.vad_slider.get())
        self.cfg.layer4_sola.enabled = bool(self.sola_var.get())

        if self._rvc_engine is not None:
            self._rvc_engine.sola.enabled = bool(self.sola_var.get())
            self._rvc_engine.update_params(
                pitch_shift=float(self.pitch_slider.get()),
                formant_shift=float(self.formant_slider.get()),
                index_rate=float(self.index_slider.get()),
                protect=float(self.protect_slider.get()),
            )

    def _set_status(self, text: str, color: str = "#94a3b8") -> None:
        self.after(0, lambda: self.status_lbl.configure(text=f"Trạng thái: {text}", text_color=color))

    def _load_selected_model_async(self) -> None:
        if self._loading_model or self._training:
            return
        pth = self.pth_var.get()
        if not pth or not Path(pth).exists():
            self._set_status("Chưa chọn file .pth hợp lệ (chép vào assets/models/ hoặc học ở Tab 2)", "#f59e0b")
            return

        idx = self.idx_var.get()
        idx_path = idx if (idx and idx != "(Không dùng)" and Path(idx).exists()) else None
        use_onnx = bool(self.onnx_var.get())

        self._loading_model = True
        self.load_btn.configure(state="disabled", text="Đang nạp...")
        self._set_status(f"Đang nạp {Path(pth).name} & warm-up GPU...", "#38bdf8")

        def _worker() -> None:
            try:
                self.cfg.layer2_window.block_size_ms = int(self.block_var.get())
                self.cfg.layer3_inference.f0_method = self.f0_var.get().lower()
                with self._rvc_lock:
                    if self._rvc_engine is None:
                        self._rvc_engine = RVCEngine(self.cfg, init_dummy_if_no_model=False)
                    sr = self._rvc_engine.load_voice_model(pth, idx_path, use_onnx=use_onnx)
                    self._sync_live_params()
                backend = "ONNX FP16" if use_onnx else "PyTorch FP16"
                self._set_status(f"Đã nạp {Path(pth).name} ({sr // 1000}kHz, {backend})", "#4ade80")
            except Exception as exc:
                self._set_status(f"Lỗi nạp model: {exc}", "#f87171")
            finally:
                self._loading_model = False
                self.after(0, lambda: self.load_btn.configure(state="normal", text="Nạp Model Giọng"))

        threading.Thread(target=_worker, daemon=True).start()

    def _block_callback(self, pre: PreprocessResult) -> tuple[np.ndarray, float]:
        if self._muted:
            return np.zeros_like(pre.audio), 0.0
        if self._passthrough or self._rvc_engine is None or not self._rvc_engine.is_ready:
            return pre.audio, 0.0
        return self._rvc_engine.process_block(pre)

    def _toggle_start_stop(self) -> None:
        if self._training:
            self._set_status("Đang huấn luyện giọng — hãy chờ xong hoặc bấm Dừng ở Tab 2", "#f59e0b")
            return
        if self._audio_engine is not None and self._audio_engine.is_running:
            self._stop_audio()
        else:
            self._start_audio()

    def _start_audio(self) -> None:
        self._save_user_settings()
        self.cfg.audio.input_device = self._parse_dev_index(self.in_dev_var.get())
        self.cfg.audio.output_device = self._parse_dev_index(self.out_dev_var.get())
        self.cfg.audio.monitor_device = self._parse_dev_index(self.mon_dev_var.get())
        self.cfg.audio.enable_monitor = bool(self.monitor_var.get())
        self.cfg.layer2_window.block_size_ms = int(self.block_var.get())
        self._sync_live_params()

        if self._rvc_engine is not None and self._rvc_engine.window.block_size_ms != self.cfg.layer2_window.block_size_ms:
            from core.sliding_window import SlidingWindowBuffer
            from core.sola import SolaCrossfader

            self._rvc_engine.window = SlidingWindowBuffer(
                io_sample_rate=self.cfg.audio.sample_rate,
                past_context_ms=self.cfg.layer2_window.past_context_ms,
                block_size_ms=self.cfg.layer2_window.block_size_ms,
                right_padding_ms=self.cfg.layer2_window.right_padding_ms,
            )
            self._rvc_engine.sola = SolaCrossfader(
                sample_rate=self.cfg.audio.sample_rate,
                block_size_ms=self.cfg.layer2_window.block_size_ms,
                crossfade_ms=self.cfg.layer4_sola.extra_ms,
                search_ms=self.cfg.layer4_sola.search_ms,
                enabled=bool(self.sola_var.get()),
            )

        try:
            self._audio_engine = WasapiAudioEngine(
                self.cfg,
                block_processor=self._block_callback,
                prefer_virtual_output=True,
            )
            stats = self._audio_engine.start()
            self.start_btn.configure(text="Dừng", fg_color="#dc2626", hover_color="#b91c1c")
            mode_note = (
                "RVC Active"
                if (self._rvc_engine is not None and self._rvc_engine.is_ready)
                else "Passthrough (chưa nạp .pth)"
            )
            self._set_status(f"Đang chạy [{mode_note}] -> {stats.output_device}", "#4ade80")
        except Exception as exc:
            self._set_status(f"Lỗi mở âm thanh WASAPI: {exc}", "#f87171")
            self._audio_engine = None

    def _stop_audio(self) -> None:
        if self._audio_engine is not None:
            self._audio_engine.close()
            self._audio_engine = None
        self.start_btn.configure(text="Bắt đầu", fg_color="#16a34a", hover_color="#15803d")
        self.health_dot.configure(text="● IDLE", text_color="#64748b")
        self.vu_bar.set(0.0)
        self._set_status("Đã dừng luồng âm thanh")

    def _toggle_passthrough(self) -> None:
        self._passthrough = not self._passthrough
        if self._passthrough:
            self.passthrough_btn.configure(text="Đổi giọng: TẮT (F9)", fg_color="#475569", hover_color="#334155")
        else:
            self.passthrough_btn.configure(text="Đổi giọng: BẬT (F9)", fg_color="#2563eb", hover_color="#1d4ed8")

    def _toggle_mute(self) -> None:
        self._muted = not self._muted
        if self._muted:
            self.mute_btn.configure(text="Mic: MUTE (F10)", fg_color="#b91c1c", hover_color="#991b1b")
        else:
            self.mute_btn.configure(text="Mic: BẬT (F10)", fg_color="#334155", hover_color="#475569")

    def _register_hotkeys(self) -> None:
        try:
            import keyboard

            keyboard.add_hotkey("f9", lambda: self.after(0, self._toggle_passthrough))
            keyboard.add_hotkey("f10", lambda: self.after(0, self._toggle_mute))
            self._hotkeys_registered = True
        except Exception:
            self._hotkeys_registered = False

    # =========================================================================
    # Real-time HUD Polling
    # =========================================================================

    def _update_hud_loop(self) -> None:
        if self._audio_engine is not None and self._audio_engine.is_running:
            s = self._audio_engine.get_stats()
            norm_vu = float(np.clip((s.rms_db + 65.0) / 60.0, 0.0, 1.0))
            self.vu_bar.set(0.0 if self._muted else norm_vu)

            if self._muted:
                self.vad_badge.configure(text="● MUTED", text_color="#f87171")
            elif s.is_speech:
                self.vad_badge.configure(
                    text=f"● SPEECH    ({s.rms_db:5.1f} dBFS | VAD {s.vad_prob:.2f})",
                    text_color="#4ade80",
                )
            else:
                self.vad_badge.configure(
                    text=f"● SILENCE   ({s.rms_db:5.1f} dBFS | VAD {s.vad_prob:.2f})",
                    text_color="#64748b",
                )

            block_ms = (s.block_size / max(1, s.sample_rate)) * 1000.0
            sola_ms = float(self.cfg.layer4_sola.extra_ms) if self.sola_var.get() else 0.0
            skip_pct = (s.skipped_gpu_blocks / max(1, s.blocks_processed)) * 100.0

            if self._rvc_engine is not None and self._rvc_engine.is_ready and not self._passthrough:
                m = self._rvc_engine.get_metrics()
                gpu_ms = m.total_gpu_ms
                est_e2e = block_ms + gpu_ms + sola_ms + s.input_hw_latency_ms + s.output_hw_latency_ms
                self.hud_main_lbl.configure(
                    text=(
                        f"Est. E2E: {est_e2e:5.1f} ms  |  GPU: {gpu_ms:4.1f} ms ({m.f0_method.upper()}/{m.backend})  |  "
                        f"VRAM: {m.vram_reserved_mb:4.0f} MB  |  UR/OR: {s.out_underruns}/{s.in_overruns}"
                    )
                )
                self.hud_detail_lbl.configure(
                    text=(
                        f"Denoise:{s.denoise_ms:4.1f} | VAD:{s.vad_ms:4.1f} | CV:{m.content_ms:4.1f} | "
                        f"F0:{m.f0_ms:4.1f} | FAISS:{m.faiss_ms:4.1f} | Voc:{m.vocoder_ms:4.1f} | "
                        f"SOLA:{m.sola_ms:4.1f} ms  |  Skip GPU:{skip_pct:4.0f}%"
                    )
                )
            else:
                gpu_ms = 0.0
                est_e2e = block_ms + s.total_worker_ms + s.input_hw_latency_ms + s.output_hw_latency_ms
                self.hud_main_lbl.configure(
                    text=(
                        f"Est. E2E: {est_e2e:5.1f} ms  |  Mode: PASSTHROUGH (Layer 1)  |  "
                        f"Worker: {s.total_worker_ms:4.1f} ms  |  UR/OR: {s.out_underruns}/{s.in_overruns}"
                    )
                )
                self.hud_detail_lbl.configure(
                    text=(
                        f"Denoise:{s.denoise_ms:4.1f} ms | VAD:{s.vad_ms:4.1f} ms | "
                        f"HW I/O:{s.input_hw_latency_ms + s.output_hw_latency_ms:4.1f} ms | Skip:{skip_pct:4.0f}%"
                    )
                )

            if gpu_ms >= 0.85 * block_ms or s.out_underruns > 5:
                self.health_dot.configure(text="● OVERLOAD", text_color="#f87171")
            elif gpu_ms >= 0.50 * block_ms:
                self.health_dot.configure(text="● TIGHT", text_color="#facc15")
            else:
                self.health_dot.configure(text="● SMOOTH", text_color="#4ade80")

        self.after(120, self._update_hud_loop)

    # =========================================================================
    # Settings Persistence & Cleanup
    # =========================================================================

    def _save_user_settings(self) -> None:
        data: dict[str, Any] = {
            "in_dev": self.in_dev_var.get(),
            "out_dev": self.out_dev_var.get(),
            "mon_dev": self.mon_dev_var.get(),
            "monitor": bool(self.monitor_var.get()),
            "pth": self.pth_var.get(),
            "index": self.idx_var.get(),
            "onnx": bool(self.onnx_var.get()),
            "f0": self.f0_var.get(),
            "block_ms": self.block_var.get(),
            "denoise": bool(self.denoise_var.get()),
            "vad": bool(self.vad_var.get()),
            "sola": bool(self.sola_var.get()),
            "pitch_shift": float(self.pitch_slider.get()),
            "formant_shift": float(self.formant_slider.get()),
            "index_rate": float(self.index_slider.get()),
            "protect": float(self.protect_slider.get()),
            "rms_db": float(self.rms_slider.get()),
            "vad_thr": float(self.vad_slider.get()),
        }
        USER_SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        USER_SETTINGS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def _load_user_settings(self) -> None:
        if not USER_SETTINGS_PATH.exists():
            return
        try:
            data = json.loads(USER_SETTINGS_PATH.read_text(encoding="utf-8"))
        except Exception:
            return

        for key, var, menu in (
            ("in_dev", self.in_dev_var, self.in_dev_menu),
            ("out_dev", self.out_dev_var, self.out_dev_menu),
            ("mon_dev", self.mon_dev_var, self.mon_dev_menu),
        ):
            val = data.get(key)
            if val and val in list(menu.cget("values")):
                var.set(val)

        if data.get("pth") and Path(data["pth"]).exists():
            self.pth_var.set(data["pth"])
        if data.get("index") and (data["index"] == "(Không dùng)" or Path(data["index"]).exists()):
            self.idx_var.set(data["index"])

        for key, var in (
            ("monitor", self.monitor_var),
            ("onnx", self.onnx_var),
            ("denoise", self.denoise_var),
            ("vad", self.vad_var),
            ("sola", self.sola_var),
        ):
            if key in data:
                var.set(bool(data[key]))

        if data.get("f0") in ("FCPE", "RMVPE"):
            self.f0_var.set(data["f0"])
        if str(data.get("block_ms", "")) in ("96", "128", "160"):
            self.block_var.set(str(data["block_ms"]))

        for key, slider, lbl, fmt in (
            ("pitch_shift", self.pitch_slider, self.pitch_val_lbl, "{:+.1f} st"),
            ("formant_shift", self.formant_slider, self.formant_val_lbl, "{:+.2f}"),
            ("index_rate", self.index_slider, self.index_val_lbl, "{:.2f}"),
            ("protect", self.protect_slider, self.protect_val_lbl, "{:.2f}"),
            ("rms_db", self.rms_slider, self.rms_val_lbl, "{:.0f} dB"),
            ("vad_thr", self.vad_slider, self.vad_val_lbl, "{:.2f}"),
        ):
            if key in data:
                v = float(data[key])
                slider.set(v)
                lbl.configure(text=fmt.format(v))

    def _on_close(self) -> None:
        self._train_stop_event.set()
        self._save_user_settings()
        self._stop_audio()
        if self._hotkeys_registered:
            try:
                import keyboard

                keyboard.unhook_all_hotkeys()
            except Exception:
                pass
        self.destroy()


def launch_gui(config_path: str | Path = "configs/default_vi.yaml") -> None:
    app = ViToneApp(config_path=config_path)
    app.mainloop()
