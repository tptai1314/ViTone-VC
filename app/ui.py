"""Layer 5: Clean, Beginner-Friendly Desktop GUI for ViTone-VC (Voice Cards + Instant Preview + Cloning Tab)."""

from __future__ import annotations

import contextlib
import ctypes
import gc
import json
import queue
import shutil
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog
from typing import Any, Callable, Iterator

import customtkinter as ctk
import numpy as np
import sounddevice as sd
import soundfile as sf
import torch

from app.audio_io import WasapiAudioEngine, resolve_low_latency_device
from app.devices import AudioDeviceInfo, list_low_latency_devices
from core.config import AppConfig
from core.preprocess import PreprocessResult
from core.rvc_engine import RVCEngine
from core.trainer import TrainConfig, train_rvc_voice

ROOT_DIR = Path(__file__).resolve().parents[1]
USER_SETTINGS_PATH = ROOT_DIR / "configs" / "user_settings.json"
MODELS_DIR = ROOT_DIR / "assets" / "models"
BUILTIN_PREVIEW_WAV = ROOT_DIR / "assets" / "samples" / "preview_vi.wav"
USER_PREVIEW_WAV = ROOT_DIR / "assets" / "samples" / "my_voice_preview.wav"


@contextlib.contextmanager
def _windows_com_scope() -> Iterator[None]:
    """Initialize Windows COM (MTA) on worker threads so PortAudio WASAPI never fails with WdmSyncIoctl."""
    initialized = False
    if sys.platform == "win32":
        try:
            hr = ctypes.windll.ole32.CoInitializeEx(None, 0)
            initialized = hr in (0, 1)  # S_OK or S_FALSE
        except Exception:
            pass
    try:
        yield
    finally:
        if initialized:
            try:
                ctypes.windll.ole32.CoUninitialize()
            except Exception:
                pass


@dataclass(frozen=True)
class VoiceEntry:
    """Clean representation of a voice model (hides file paths & .pth/.index extensions)."""

    voice_id: str         # Stem name, e.g. 'Nu_NgotNgao_Yangyang'
    display_name: str     # Friendly name shown on UI card
    subtitle: str         # Short style tag
    pth_path: Path
    index_path: Path | None
    is_foreign_model: bool


# Friendly labels for bundled sample voices
_KNOWN_VOICES: dict[str, tuple[str, str, bool]] = {
    "Nu_NgotNgao_Yangyang": ("Nữ Ngọt Ngào", "Êm dịu • Dễ nghe", True),
    "Nu_DeThuong_Anon": ("Nữ Dễ Thương", "Sáng • Nhí nhảnh", True),
    "Nu_NheNhang_Tomori": ("Nữ Nhẹ Nhàng", "Mềm mại • Trong trẻo", True),
    "Nu_NgotThanh_Shimeng": ("Nữ Thanh Thoát", "Ngọt nhẹ • Dịu dàng", True),
}


def discover_voices() -> list[VoiceEntry]:
    """Scan `assets/models/` and return friendly VoiceEntry objects with auto-matched `.index`."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    entries: list[VoiceEntry] = []
    for pth in sorted(MODELS_DIR.glob("*.pth")):
        stem = pth.stem
        idx = pth.with_suffix(".index")
        idx_path = idx if idx.exists() else None
        if stem in _KNOWN_VOICES:
            disp, sub, is_foreign = _KNOWN_VOICES[stem]
        else:
            disp = stem.replace("_", " ").replace("-", " ").strip().title()
            sub = "Giọng tự học (VN)" if idx_path else "Giọng tùy chỉnh"
            is_foreign = False
        entries.append(
            VoiceEntry(
                voice_id=stem,
                display_name=disp,
                subtitle=sub,
                pth_path=pth,
                index_path=idx_path,
                is_foreign_model=is_foreign,
            )
        )
    # Put bundled voices in pleasant order first, then user-cloned voices
    order = list(_KNOWN_VOICES.keys())
    entries.sort(key=lambda e: (order.index(e.voice_id) if e.voice_id in order else 999, e.display_name.lower()))
    return entries


class ViToneApp(ctk.CTk):
    """Clean, intuitive desktop UI for ViTone-VC."""

    def __init__(self, config_path: str | Path = "configs/default_vi.yaml") -> None:
        super().__init__()

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.title("ViTone-VC — Đổi Giọng Tiếng Việt Real-time")
        self.geometry("920x720")
        self.minsize(860, 660)

        self.config_path = Path(config_path)
        self.cfg = AppConfig.from_yaml(self.config_path)

        # Voices & Audio state
        self._voices: list[VoiceEntry] = []
        self._voice_buttons: dict[str, ctk.CTkButton] = {}
        self._selected_voice_id: str | None = None
        self._loaded_voice_id: str | None = None

        self._input_devices: list[AudioDeviceInfo] = []
        self._output_devices: list[AudioDeviceInfo] = []
        self._audio_engine: WasapiAudioEngine | None = None
        self._rvc_engine: RVCEngine | None = None
        self._rvc_lock = threading.Lock()
        self._ui_queue: queue.SimpleQueue[Callable[[], None]] = queue.SimpleQueue()
        self._loading_model = False
        self._pending_load_entry: VoiceEntry | None = None
        self._pending_on_ready: Callable[[], None] | None = None
        self._preview_busy = False
        self._recording_preview = False

        self._passthrough = False
        self._muted = False
        self._hotkeys_registered = False
        self._advanced_visible = False

        # Cloning / Training state
        self._train_audio_files: list[str] = []
        self._training = False
        self._train_stop_event = threading.Event()

        self._build_ui()
        self._refresh_devices()
        self._refresh_voice_cards()
        self._load_user_settings()
        self._register_hotkeys()

        # Auto-select first voice visually if none saved
        if self._selected_voice_id is None and self._voices:
            self._select_voice(self._voices[0].voice_id, auto_load=False)

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(50, self._update_hud_loop)

    # =========================================================================
    # UI Layout
    # =========================================================================

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # --- Compact Header ---
        header = ctk.CTkFrame(self, corner_radius=10)
        header.grid(row=0, column=0, padx=14, pady=(12, 6), sticky="ew")
        header.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            header,
            text="ViTone-VC",
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color="#38bdf8",
        ).grid(row=0, column=0, padx=(16, 8), pady=10, sticky="w")

        self.status_lbl = ctk.CTkLabel(
            header,
            text="Chọn một giọng bên dưới rồi bấm 'Nghe thử' hoặc 'Bắt đầu đổi giọng'",
            font=ctk.CTkFont(size=12),
            text_color="#cbd5e1",
        )
        self.status_lbl.grid(row=0, column=1, padx=8, pady=10, sticky="w")

        self.health_dot = ctk.CTkLabel(
            header,
            text="● Sẵn sàng",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#64748b",
        )
        self.health_dot.grid(row=0, column=2, padx=16, pady=10, sticky="e")

        # --- 2 Clean Tabs ---
        self.tabs = ctk.CTkTabview(self, corner_radius=10)
        self.tabs.grid(row=1, column=0, padx=14, pady=(2, 12), sticky="nsew")
        tab_rt = self.tabs.add("  Đổi Giọng  ")
        tab_clone = self.tabs.add("  Học Giọng Mới  ")

        self._build_realtime_tab(tab_rt)
        self._build_clone_tab(tab_clone)

    def _build_realtime_tab(self, parent: ctk.CTkFrame) -> None:
        parent.grid_columnconfigure(0, weight=1)
        parent.grid_rowconfigure(0, weight=0)
        parent.grid_rowconfigure(1, weight=0)
        parent.grid_rowconfigure(2, weight=0)
        parent.grid_rowconfigure(3, weight=1)

        # === SECTION 1: Voice Cards & Instant Preview ===
        voice_sec = ctk.CTkFrame(parent, corner_radius=10)
        voice_sec.grid(row=0, column=0, padx=6, pady=(6, 8), sticky="ew")
        voice_sec.grid_columnconfigure(0, weight=1)

        v_top = ctk.CTkFrame(voice_sec, fg_color="transparent")
        v_top.grid(row=0, column=0, padx=12, pady=(10, 6), sticky="ew")
        ctk.CTkLabel(
            v_top,
            text="1. Chọn giọng bạn muốn đổi",
            font=ctk.CTkFont(size=15, weight="bold"),
        ).pack(side="left")

        ctk.CTkButton(
            v_top,
            text="+ Thêm giọng (.pth)",
            width=130,
            height=28,
            fg_color="#334155",
            hover_color="#475569",
            command=self._import_voice_file,
        ).pack(side="right")

        # Cards container (clean horizontal wrap / grid)
        self.voice_cards_frame = ctk.CTkScrollableFrame(voice_sec, height=92, orientation="horizontal", fg_color="#0f172a")
        self.voice_cards_frame.grid(row=1, column=0, padx=12, pady=(0, 8), sticky="ew")

        # Preview bar right under voice cards
        prev_bar = ctk.CTkFrame(voice_sec, fg_color="transparent")
        prev_bar.grid(row=2, column=0, padx=12, pady=(0, 10), sticky="ew")

        self.preview_btn = ctk.CTkButton(
            prev_bar,
            text="🔊 Nghe thử giọng này",
            width=185,
            height=34,
            fg_color="#0284c7",
            hover_color="#0369a1",
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self._play_voice_preview_async,
        )
        self.preview_btn.pack(side="left", padx=(0, 8))

        self.rec_preview_btn = ctk.CTkButton(
            prev_bar,
            text="🎙 Thu 4s giọng tôi để thử",
            width=185,
            height=34,
            fg_color="#334155",
            hover_color="#475569",
            command=self._record_user_preview_async,
        )
        self.rec_preview_btn.pack(side="left", padx=(0, 12))

        ctk.CTkLabel(prev_bar, text="Nguồn nghe thử:", text_color="#94a3b8").pack(side="left", padx=(4, 6))
        self.preview_src_var = ctk.StringVar(value="Câu mẫu tiếng Việt")
        self.preview_src_seg = ctk.CTkSegmentedButton(
            prev_bar,
            values=["Câu mẫu tiếng Việt", "Giọng tôi thu"],
            variable=self.preview_src_var,
        )
        self.preview_src_seg.pack(side="left")

        # === SECTION 2: Simple Voice Tuning (Left) + Mic & Output (Right) ===
        mid = ctk.CTkFrame(parent, fg_color="transparent")
        mid.grid(row=1, column=0, padx=6, pady=4, sticky="ew")
        mid.grid_columnconfigure(0, weight=1)
        mid.grid_columnconfigure(1, weight=1)

        # Left: Simple Voice Controls
        tune = ctk.CTkFrame(mid, corner_radius=10)
        tune.grid(row=0, column=0, padx=(0, 6), sticky="nsew")
        tune.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(tune, text="2. Chỉnh nhanh độ cao & chất giọng", font=ctk.CTkFont(size=15, weight="bold")).grid(
            row=0, column=0, columnspan=3, padx=12, pady=(10, 6), sticky="w"
        )

        # Pitch slider
        ctk.CTkLabel(tune, text="Độ cao giọng:").grid(row=1, column=0, padx=12, pady=4, sticky="w")
        self.pitch_val_lbl = ctk.CTkLabel(tune, text="+11.0", width=52, anchor="e", font=ctk.CTkFont(weight="bold"))
        self.pitch_val_lbl.grid(row=1, column=2, padx=(4, 12), pady=4, sticky="e")
        self.pitch_slider = ctk.CTkSlider(
            tune,
            from_=-12.0,
            to=16.0,
            command=self._on_pitch_slide,
        )
        self.pitch_slider.set(11.0)
        self.pitch_slider.grid(row=1, column=1, padx=4, pady=4, sticky="ew")

        # Quick pitch buttons
        p_btns = ctk.CTkFrame(tune, fg_color="transparent")
        p_btns.grid(row=2, column=0, columnspan=3, padx=12, pady=(2, 8), sticky="ew")
        ctk.CTkButton(p_btns, text="Giọng gốc (0)", height=26, width=98, fg_color="#334155", command=lambda: self._set_pitch(0.0)).pack(
            side="left", padx=(0, 6)
        )
        ctk.CTkButton(p_btns, text="Nam → Nữ (+11)", height=26, width=116, fg_color="#2563eb", command=lambda: self._set_pitch(11.0)).pack(
            side="left", padx=(0, 6)
        )
        ctk.CTkButton(p_btns, text="Nữ cao (+4)", height=26, width=94, fg_color="#334155", command=lambda: self._set_pitch(4.0)).pack(
            side="left"
        )

        # Formant slider (explained in plain Vietnamese)
        ctk.CTkLabel(tune, text="Độ mảnh / ấm:").grid(row=3, column=0, padx=12, pady=4, sticky="w")
        self.formant_val_lbl = ctk.CTkLabel(tune, text="+0.40", width=52, anchor="e")
        self.formant_val_lbl.grid(row=3, column=2, padx=(4, 12), pady=4, sticky="e")
        self.formant_slider = ctk.CTkSlider(
            tune,
            from_=-2.5,
            to=2.5,
            command=self._on_formant_slide,
        )
        self.formant_slider.set(0.4)
        self.formant_slider.grid(row=3, column=1, padx=4, pady=4, sticky="ew")

        # Simple mode switcher
        mode_row = ctk.CTkFrame(tune, fg_color="transparent")
        mode_row.grid(row=4, column=0, columnspan=3, padx=12, pady=(8, 12), sticky="ew")
        ctk.CTkLabel(mode_row, text="Chế độ:").pack(side="left", padx=(0, 8))
        self.mode_var = ctk.StringVar(value="Chơi game (Nhanh)")
        ctk.CTkSegmentedButton(
            mode_row,
            values=["Chơi game (Nhanh)", "Nói chuyện (Rõ dấu)"],
            variable=self.mode_var,
            command=self._on_mode_changed,
        ).pack(side="left", fill="x", expand=True)

        # Right: Mic & Output Devices
        dev = ctk.CTkFrame(mid, corner_radius=10)
        dev.grid(row=0, column=1, padx=(6, 0), sticky="nsew")
        dev.grid_columnconfigure(1, weight=1)

        d_top = ctk.CTkFrame(dev, fg_color="transparent")
        d_top.grid(row=0, column=0, columnspan=2, padx=12, pady=(10, 6), sticky="ew")
        ctk.CTkLabel(d_top, text="3. Mic & Đầu ra (Discord / Loa)", font=ctk.CTkFont(size=15, weight="bold")).pack(
            side="left"
        )
        ctk.CTkButton(d_top, text="Làm mới", width=72, height=26, fg_color="#334155", command=self._refresh_devices).pack(
            side="right"
        )

        ctk.CTkLabel(dev, text="Mic của bạn:").grid(row=1, column=0, padx=12, pady=4, sticky="w")
        self.in_dev_var = ctk.StringVar(value="")
        self.in_dev_menu = ctk.CTkOptionMenu(dev, variable=self.in_dev_var, values=["(Đang quét...)"])
        self.in_dev_menu.grid(row=1, column=1, padx=12, pady=4, sticky="ew")

        ctk.CTkLabel(dev, text="Phát giọng ra:").grid(row=2, column=0, padx=12, pady=4, sticky="w")
        self.out_dev_var = ctk.StringVar(value="")
        self.out_dev_menu = ctk.CTkOptionMenu(dev, variable=self.out_dev_var, values=["(Đang quét...)"])
        self.out_dev_menu.grid(row=2, column=1, padx=12, pady=4, sticky="ew")

        self.monitor_var = ctk.BooleanVar(value=False)
        ctk.CTkSwitch(
            dev,
            text="Nghe thử giọng mình qua tai nghe (khi phát ra VB-Cable)",
            variable=self.monitor_var,
        ).grid(row=3, column=0, columnspan=2, padx=12, pady=(6, 6), sticky="w")

        # Clean VU Meter
        vu_box = ctk.CTkFrame(dev, fg_color="#0f172a", corner_radius=8)
        vu_box.grid(row=4, column=0, columnspan=2, padx=12, pady=(2, 12), sticky="ew")
        vu_box.grid_columnconfigure(0, weight=1)
        self.vad_badge = ctk.CTkLabel(
            vu_box,
            text="● IM LẶNG",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#64748b",
        )
        self.vad_badge.grid(row=0, column=0, padx=10, pady=(5, 2), sticky="w")
        self.vu_bar = ctk.CTkProgressBar(vu_box, height=10)
        self.vu_bar.set(0.0)
        self.vu_bar.grid(row=1, column=0, padx=10, pady=(0, 8), sticky="ew")

        # === SECTION 3: Primary Action Bar ===
        act = ctk.CTkFrame(parent, corner_radius=10)
        act.grid(row=2, column=0, padx=6, pady=(6, 4), sticky="ew")
        act.grid_columnconfigure(0, weight=1)

        self.start_btn = ctk.CTkButton(
            act,
            text="▶  BẮT ĐẦU ĐỔI GIỌNG",
            height=44,
            fg_color="#16a34a",
            hover_color="#15803d",
            font=ctk.CTkFont(size=15, weight="bold"),
            command=self._toggle_start_stop,
        )
        self.start_btn.grid(row=0, column=0, padx=(12, 8), pady=10, sticky="ew")

        self.passthrough_btn = ctk.CTkButton(
            act,
            text="Đổi giọng: BẬT (F9)",
            width=165,
            height=44,
            fg_color="#2563eb",
            hover_color="#1d4ed8",
            command=self._toggle_passthrough,
        )
        self.passthrough_btn.grid(row=0, column=1, padx=4, pady=10)

        self.mute_btn = ctk.CTkButton(
            act,
            text="Mic: BẬT (F10)",
            width=135,
            height=44,
            fg_color="#334155",
            hover_color="#475569",
            command=self._toggle_mute,
        )
        self.mute_btn.grid(row=0, column=2, padx=(4, 12), pady=10)

        # === SECTION 4: Collapsible Advanced Settings & Latency HUD ===
        adv_wrap = ctk.CTkFrame(parent, fg_color="transparent")
        adv_wrap.grid(row=3, column=0, padx=6, pady=(2, 4), sticky="nsew")
        adv_wrap.grid_columnconfigure(0, weight=1)

        self.adv_toggle_btn = ctk.CTkButton(
            adv_wrap,
            text="⚙  Cài đặt nâng cao & Thông số độ trễ  ▼",
            height=28,
            fg_color="#1e293b",
            hover_color="#334155",
            text_color="#94a3b8",
            anchor="w",
            command=self._toggle_advanced,
        )
        self.adv_toggle_btn.grid(row=0, column=0, sticky="ew")

        self.adv_panel = ctk.CTkFrame(adv_wrap, corner_radius=10, fg_color="#0f172a")
        self.adv_panel.grid_columnconfigure(1, weight=1)
        self.adv_panel.grid_columnconfigure(3, weight=1)

        # Row 0: switches
        sw_row = ctk.CTkFrame(self.adv_panel, fg_color="transparent")
        sw_row.grid(row=0, column=0, columnspan=4, padx=12, pady=(8, 4), sticky="ew")
        self.denoise_var = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(sw_row, text="Lọc quạt (RNNoise)", variable=self.denoise_var, command=self._sync_live_params).pack(
            side="left", padx=(0, 12)
        )
        self.vad_var = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(sw_row, text="Ngắt im lặng (VAD)", variable=self.vad_var, command=self._sync_live_params).pack(
            side="left", padx=(0, 12)
        )
        self.sola_var = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(sw_row, text="Ghép mượt SOLA", variable=self.sola_var, command=self._sync_live_params).pack(
            side="left", padx=(0, 12)
        )
        self.onnx_var = ctk.BooleanVar(value=False)
        ctk.CTkSwitch(sw_row, text="ONNX FP16", variable=self.onnx_var).pack(side="left", padx=(0, 12))

        ctk.CTkLabel(sw_row, text="Block:").pack(side="left", padx=(6, 4))
        self.block_var = ctk.StringVar(value=str(self.cfg.layer2_window.block_size_ms))
        ctk.CTkSegmentedButton(sw_row, values=["96", "128", "160"], variable=self.block_var).pack(side="left")

        # Row 1: index_rate & protect
        ctk.CTkLabel(self.adv_panel, text="index_rate (độ giống âm sắc):").grid(row=1, column=0, padx=12, pady=3, sticky="w")
        self.index_val_lbl = ctk.CTkLabel(self.adv_panel, text="0.10", width=40)
        self.index_slider = ctk.CTkSlider(
            self.adv_panel,
            from_=0.0,
            to=1.0,
            command=lambda v: (self.index_val_lbl.configure(text=f"{v:.2f}"), self._sync_live_params()),
        )
        self.index_slider.set(0.10)
        self.index_slider.grid(row=1, column=1, padx=4, pady=3, sticky="ew")
        self.index_val_lbl.grid(row=1, column=1, padx=(0, 4), sticky="e")

        ctk.CTkLabel(self.adv_panel, text="protect (bảo vệ phụ âm):").grid(row=1, column=2, padx=12, pady=3, sticky="w")
        self.protect_val_lbl = ctk.CTkLabel(self.adv_panel, text="0.45", width=40)
        self.protect_slider = ctk.CTkSlider(
            self.adv_panel,
            from_=0.0,
            to=0.5,
            command=lambda v: (self.protect_val_lbl.configure(text=f"{v:.2f}"), self._sync_live_params()),
        )
        self.protect_slider.set(0.45)
        self.protect_slider.grid(row=1, column=3, padx=4, pady=3, sticky="ew")
        self.protect_val_lbl.grid(row=1, column=3, padx=(0, 4), sticky="e")

        # Row 2: RMS threshold & Monitor output picker
        ctk.CTkLabel(self.adv_panel, text="Ngưỡng âm lượng (dB):").grid(row=2, column=0, padx=12, pady=3, sticky="w")
        self.rms_val_lbl = ctk.CTkLabel(self.adv_panel, text="-48 dB", width=50)
        self.rms_slider = ctk.CTkSlider(
            self.adv_panel,
            from_=-65.0,
            to=-20.0,
            command=lambda v: (self.rms_val_lbl.configure(text=f"{v:.0f} dB"), self._sync_live_params()),
        )
        self.rms_slider.set(self.cfg.layer1_preprocess.rms_threshold_db)
        self.rms_slider.grid(row=2, column=1, padx=4, pady=3, sticky="ew")
        self.rms_val_lbl.grid(row=2, column=1, padx=(0, 4), sticky="e")

        ctk.CTkLabel(self.adv_panel, text="Tai nghe Monitor:").grid(row=2, column=2, padx=12, pady=3, sticky="w")
        self.mon_dev_var = ctk.StringVar(value="")
        self.mon_dev_menu = ctk.CTkOptionMenu(self.adv_panel, variable=self.mon_dev_var, values=["(Đang quét...)"])
        self.mon_dev_menu.grid(row=2, column=3, padx=12, pady=3, sticky="ew")

        # Hidden F0 var synchronized with Chế độ
        self.f0_var = ctk.StringVar(value="FCPE")
        self.vad_slider = ctk.CTkSlider(self.adv_panel, from_=0.1, to=0.9)
        self.vad_slider.set(self.cfg.layer1_preprocess.vad_threshold)

        # Row 3: Latency HUD text
        self.hud_main_lbl = ctk.CTkLabel(
            self.adv_panel,
            text="Độ trễ ước tính: -- ms  |  GPU: -- ms  |  VRAM: -- MB  |  UR/OR: 0/0",
            font=ctk.CTkFont(family="Consolas", size=12, weight="bold"),
            text_color="#e2e8f0",
        )
        self.hud_main_lbl.grid(row=3, column=0, columnspan=4, padx=12, pady=(6, 2), sticky="w")

        self.hud_detail_lbl = ctk.CTkLabel(
            self.adv_panel,
            text="Chi tiết -> Denoise: -- | VAD: -- | ContentVec: -- | F0: -- | FAISS: -- | Vocoder: -- | SOLA: --",
            font=ctk.CTkFont(family="Consolas", size=11),
            text_color="#94a3b8",
        )
        self.hud_detail_lbl.grid(row=4, column=0, columnspan=4, padx=12, pady=(0, 8), sticky="w")

    def _build_clone_tab(self, parent: ctk.CTkFrame) -> None:
        """Tab 2: Clean 1-Click Voice Cloning from user audio files."""
        parent.grid_columnconfigure(0, weight=1)
        parent.grid_columnconfigure(1, weight=1)
        parent.grid_rowconfigure(0, weight=1)

        cfg_box = ctk.CTkFrame(parent, corner_radius=10)
        cfg_box.grid(row=0, column=0, padx=(4, 6), pady=6, sticky="nsew")
        cfg_box.grid_columnconfigure(1, weight=1)
        cfg_box.grid_rowconfigure(2, weight=1)

        ctk.CTkLabel(
            cfg_box,
            text="1. Chọn file giọng mẫu (3–15 phút sạch, không nhạc nền)",
            font=ctk.CTkFont(size=14, weight="bold"),
        ).grid(row=0, column=0, columnspan=2, padx=12, pady=(10, 6), sticky="w")

        file_btns = ctk.CTkFrame(cfg_box, fg_color="transparent")
        file_btns.grid(row=1, column=0, columnspan=2, padx=12, pady=4, sticky="ew")
        ctk.CTkButton(file_btns, text="+ Thêm file audio (.wav/.mp3/.m4a)", command=self._add_train_files).pack(
            side="left"
        )
        ctk.CTkButton(file_btns, text="Xóa hết", width=90, fg_color="#475569", command=self._clear_train_files).pack(
            side="right"
        )

        self.train_files_box = ctk.CTkTextbox(cfg_box, height=130, font=ctk.CTkFont(family="Consolas", size=11))
        self.train_files_box.grid(row=2, column=0, columnspan=2, padx=12, pady=6, sticky="nsew")
        self.train_files_box.insert("1.0", "(Chưa chọn file audio nào.)\n")
        self.train_files_box.configure(state="disabled")

        ctk.CTkLabel(cfg_box, text="2. Đặt tên & cấu hình học", font=ctk.CTkFont(size=14, weight="bold")).grid(
            row=3, column=0, columnspan=2, padx=12, pady=(8, 6), sticky="w"
        )

        ctk.CTkLabel(cfg_box, text="Tên giọng mới:").grid(row=4, column=0, padx=12, pady=5, sticky="w")
        self.train_name_entry = ctk.CTkEntry(cfg_box, placeholder_text="vd: Nu_Viet_Ngot")
        self.train_name_entry.insert(0, "Giong_Cua_Toi")
        self.train_name_entry.grid(row=4, column=1, padx=12, pady=5, sticky="ew")

        sr_row = ctk.CTkFrame(cfg_box, fg_color="transparent")
        sr_row.grid(row=5, column=0, columnspan=2, padx=12, pady=5, sticky="ew")
        ctk.CTkLabel(sr_row, text="Chất lượng:").pack(side="left", padx=(0, 8))
        self.train_sr_var = ctk.StringVar(value="40k")
        ctk.CTkSegmentedButton(sr_row, values=["40k", "48k"], variable=self.train_sr_var).pack(side="left")
        ctk.CTkLabel(sr_row, text="Batch:").pack(side="left", padx=(16, 6))
        self.train_bs_var = ctk.StringVar(value="2")
        ctk.CTkSegmentedButton(sr_row, values=["2", "4"], variable=self.train_bs_var).pack(side="left")

        ep_row = ctk.CTkFrame(cfg_box, fg_color="transparent")
        ep_row.grid(row=6, column=0, columnspan=2, padx=12, pady=5, sticky="ew")
        ctk.CTkLabel(ep_row, text="Số vòng học (Epochs):").pack(side="left", padx=(0, 8))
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
            text="Tự lọc nhiễu nền trước khi học",
            variable=self.train_denoise_var,
        ).grid(row=7, column=0, columnspan=2, padx=12, pady=(6, 12), sticky="w")

        # Right: Progress & Logs
        prog_box = ctk.CTkFrame(parent, corner_radius=10)
        prog_box.grid(row=0, column=1, padx=(6, 4), pady=6, sticky="nsew")
        prog_box.grid_columnconfigure(0, weight=1)
        prog_box.grid_rowconfigure(3, weight=1)

        ctk.CTkLabel(prog_box, text="3. Tiến trình học giọng", font=ctk.CTkFont(size=14, weight="bold")).grid(
            row=0, column=0, padx=12, pady=(10, 6), sticky="w"
        )

        act_row = ctk.CTkFrame(prog_box, fg_color="transparent")
        act_row.grid(row=1, column=0, padx=12, pady=4, sticky="ew")
        self.train_start_btn = ctk.CTkButton(
            act_row,
            text="Bắt đầu Học Giọng",
            height=36,
            fg_color="#16a34a",
            hover_color="#15803d",
            font=ctk.CTkFont(weight="bold"),
            command=self._start_training_async,
        )
        self.train_start_btn.pack(side="left", fill="x", expand=True, padx=(0, 6))

        self.train_stop_btn = ctk.CTkButton(
            act_row,
            text="Dừng",
            width=85,
            height=36,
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
            "Cách học giọng mới chỉ 3 bước:\n"
            "1. Chọn file ghi âm giọng sạch (không nhạc, không tạp âm).\n"
            "2. Đặt tên giọng -> bấm 'Bắt đầu Học Giọng'.\n"
            "3. Học xong giọng mới sẽ tự xuất hiện thành 1 thẻ ở Tab 'Đổi Giọng'\n"
            "   để bạn bấm Nghe thử và dùng chơi game ngay!\n",
        )
        self.train_log_box.configure(state="disabled")

    # =========================================================================
    # Voice Cards & Instant Preview (Clean, Zero Paths!)
    # =========================================================================

    def _refresh_voice_cards(self) -> None:
        for widget in self.voice_cards_frame.winfo_children():
            widget.destroy()
        self._voice_buttons.clear()
        self._voices = discover_voices()

        if not self._voices:
            ctk.CTkLabel(
                self.voice_cards_frame,
                text="Chưa có giọng nào. Bấm '+ Thêm giọng' hoặc sang Tab 'Học Giọng Mới' để tạo!",
                text_color="#94a3b8",
            ).pack(padx=12, pady=24)
            return

        for idx, v in enumerate(self._voices):
            btn = ctk.CTkButton(
                self.voice_cards_frame,
                text=f"{v.display_name}\n{v.subtitle}",
                width=185,
                height=68,
                corner_radius=10,
                fg_color="#1e293b",
                hover_color="#334155",
                border_width=2,
                border_color="#334155",
                font=ctk.CTkFont(size=13, weight="bold"),
                command=lambda vid=v.voice_id: self._select_voice(vid, auto_load=True),
            )
            btn.grid(row=0, column=idx, padx=6, pady=8)
            self._voice_buttons[v.voice_id] = btn

        if self._selected_voice_id in self._voice_buttons:
            self._highlight_selected_card()

    def _highlight_selected_card(self) -> None:
        for vid, btn in self._voice_buttons.items():
            if vid == self._selected_voice_id:
                btn.configure(fg_color="#1d4ed8", border_color="#60a5fa")
            else:
                btn.configure(fg_color="#1e293b", border_color="#334155")

    def _get_selected_voice(self) -> VoiceEntry | None:
        for v in self._voices:
            if v.voice_id == self._selected_voice_id:
                return v
        return None

    def _select_voice(self, voice_id: str, auto_load: bool = True) -> None:
        entry = next((v for v in self._voices if v.voice_id == voice_id), None)
        if entry is None:
            return
        self._selected_voice_id = voice_id
        self._highlight_selected_card()

        # Smart Vietnamese index_rate default: low for foreign models, medium for Vietnamese cloned models
        smart_index = 0.10 if entry.is_foreign_model else 0.50
        self.index_slider.set(smart_index)
        self.index_val_lbl.configure(text=f"{smart_index:.2f}")
        self._sync_live_params()

        if auto_load:
            self._ensure_voice_loaded_async(entry)

    def _post_ui(self, fn: Callable[[], None]) -> None:
        """Thread-safe dispatch to the Tkinter main thread (never calls Tk from worker threads)."""
        self._ui_queue.put(fn)

    def _ensure_voice_loaded_async(self, entry: VoiceEntry, on_ready: Callable[[], None] | None = None) -> None:
        if self._training:
            self._set_status("Đang học giọng mới — vui lòng chờ xong", "#f59e0b")
            return

        if self._loading_model:
            self._pending_load_entry = entry
            if on_ready is not None:
                self._pending_on_ready = on_ready
                self._set_status(f"Đang nạp giọng '{entry.display_name}', sẽ tự phát thử ngay khi xong...", "#38bdf8")
            return

        if self._rvc_engine is not None and self._rvc_engine.is_ready and self._loaded_voice_id == entry.voice_id:
            if on_ready is not None:
                on_ready()
            return

        # Snapshot ALL Tk values on the main thread before starting worker thread
        block_ms = int(self.block_var.get())
        f0_method = self.f0_var.get().lower()
        use_onnx = bool(self.onnx_var.get())
        pitch_shift = float(self.pitch_slider.get())
        formant_shift = float(self.formant_slider.get())
        index_rate = float(self.index_slider.get())
        protect = float(self.protect_slider.get())
        sola_enabled = bool(self.sola_var.get())

        self._loading_model = True
        self._pending_load_entry = None
        self._pending_on_ready = None
        self._set_status(f"Đang chuẩn bị giọng '{entry.display_name}'...", "#38bdf8")

        def _worker() -> None:
            loaded_ok = False
            try:
                self.cfg.layer2_window.block_size_ms = block_ms
                self.cfg.layer3_inference.f0_method = f0_method
                with self._rvc_lock:
                    if self._rvc_engine is None:
                        self._rvc_engine = RVCEngine(self.cfg, init_dummy_if_no_model=False)
                    self._rvc_engine.load_voice_model(entry.pth_path, entry.index_path, use_onnx=use_onnx)
                    self._rvc_engine.sola.enabled = sola_enabled
                    self._rvc_engine.update_params(
                        pitch_shift=pitch_shift,
                        formant_shift=formant_shift,
                        index_rate=index_rate,
                        protect=protect,
                    )
                    self._loaded_voice_id = entry.voice_id
                loaded_ok = True
                self._set_status(f"Đã sẵn sàng giọng: {entry.display_name}", "#4ade80")
            except Exception as exc:
                self._set_status(f"Không nạp được giọng '{entry.display_name}': {exc}", "#f87171")
            finally:
                def _after_load() -> None:
                    self._loading_model = False
                    pend_entry = self._pending_load_entry
                    pend_cb = self._pending_on_ready
                    self._pending_load_entry = None
                    self._pending_on_ready = None

                    if pend_entry is not None and pend_entry.voice_id != self._loaded_voice_id:
                        self._ensure_voice_loaded_async(pend_entry, on_ready=pend_cb or on_ready)
                    elif loaded_ok:
                        cb = pend_cb or on_ready
                        if cb is not None:
                            cb()

                self._post_ui(_after_load)

        threading.Thread(target=_worker, daemon=True).start()

    def _import_voice_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Chọn file giọng RVC v2 (.pth) để thêm vào danh sách",
            filetypes=[("RVC v2 Voice", "*.pth"), ("All files", "*.*")],
        )
        if not path:
            return
        src_pth = Path(path)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        dst_pth = MODELS_DIR / src_pth.name
        if src_pth.resolve() != dst_pth.resolve():
            shutil.copy2(src_pth, dst_pth)
        src_idx = src_pth.with_suffix(".index")
        if src_idx.exists():
            dst_idx = dst_pth.with_suffix(".index")
            if src_idx.resolve() != dst_idx.resolve():
                shutil.copy2(src_idx, dst_idx)
        self._refresh_voice_cards()
        self._select_voice(dst_pth.stem, auto_load=True)

    def _play_voice_preview_async(self) -> None:
        """Convert & play a clean Vietnamese sample in the currently selected voice."""
        if self._preview_busy:
            sd.stop()
            self._preview_busy = False
            self.preview_btn.configure(text="🔊 Nghe thử giọng này")
            self._set_status("Đã dừng nghe thử")
            return

        entry = self._get_selected_voice()
        if entry is None:
            self._set_status("Hãy chọn một giọng ở trên trước khi nghe thử!", "#f59e0b")
            return

        use_user_sample = self.preview_src_var.get() == "Giọng tôi thu"
        sample_path = USER_PREVIEW_WAV if use_user_sample else BUILTIN_PREVIEW_WAV
        if not sample_path.exists():
            if use_user_sample:
                self._set_status("Bạn chưa thu mẫu! Hãy bấm '🎙 Thu 4s giọng tôi để thử' trước.", "#f59e0b")
            else:
                self._set_status("Thiếu file câu mẫu tiếng Việt (assets/samples/preview_vi.wav).", "#f87171")
            return

        def _do_preview() -> None:
            # Snapshot Tk state on the main thread before spawning worker
            self._sync_live_params()
            mon_dev_idx = self._parse_dev_index(self.mon_dev_var.get())
            preferred_apis = tuple(self.cfg.audio.preferred_host_apis)

            self._preview_busy = True
            self.preview_btn.configure(text="⏹ Dừng nghe thử")
            self._set_status(f"Đang chuyển đổi câu mẫu sang '{entry.display_name}'...", "#38bdf8")

            def _worker() -> None:
                with _windows_com_scope():
                    try:
                        wav, sr = sf.read(str(sample_path), dtype="float32", always_2d=False)
                        if wav.ndim > 1:
                            wav = wav.mean(axis=1)
                        with self._rvc_lock:
                            assert self._rvc_engine is not None
                            converted = self._rvc_engine.convert_offline(wav, src_sr=sr, out_sr=48000)

                        stereo = np.column_stack((converted, converted)).astype(np.float32, copy=False)
                        self._set_status(f"🔊 Đang phát thử giọng '{entry.display_name}'...", "#4ade80")
                        sd.stop()

                        # Try selected speaker/monitor device first, fallback cleanly to Windows default mixer
                        played = False
                        try:
                            out_dev = resolve_low_latency_device(
                                mon_dev_idx,
                                is_input=False,
                                preferred_host_apis=preferred_apis,
                                prefer_virtual_output=False,
                            )
                            play_sr = int(out_dev.default_samplerate) or 48000
                            play_audio = stereo
                            if play_sr != 48000:
                                import soxr

                                mono_rs = soxr.resample(converted, 48000, play_sr, quality="HQ").astype(np.float32)
                                play_audio = np.column_stack((mono_rs, mono_rs))
                            sd.play(play_audio, samplerate=play_sr, device=out_dev.index, blocking=True)
                            played = True
                        except Exception:
                            pass

                        if not played:
                            sd.play(stereo, samplerate=48000, device=None, blocking=True)

                        if self._preview_busy:
                            self._set_status(f"Nghe thử xong '{entry.display_name}'. Bấm 'Bắt đầu đổi giọng' để dùng ngay!")
                    except Exception as exc:
                        self._set_status(f"Lỗi nghe thử: {exc}", "#f87171")
                    finally:
                        self._preview_busy = False
                        self._post_ui(lambda: self.preview_btn.configure(text="🔊 Nghe thử giọng này"))

            threading.Thread(target=_worker, daemon=True).start()

        # Auto-load the selected voice first if not yet loaded, then immediately play preview!
        self._ensure_voice_loaded_async(entry, on_ready=_do_preview)

    def _record_user_preview_async(self) -> None:
        """Record 4 seconds of the user's own voice for personalized auditioning."""
        if self._recording_preview or self._training:
            return
        was_running = self._audio_engine is not None and self._audio_engine.is_running
        if was_running:
            self._stop_audio()

        self._recording_preview = True
        self.rec_preview_btn.configure(state="disabled", text="🎙 Chuẩn bị thu...")
        in_dev_idx = self._parse_dev_index(self.in_dev_var.get())
        preferred_apis = tuple(self.cfg.audio.preferred_host_apis)

        def _worker() -> None:
            with _windows_com_scope():
                try:
                    in_dev = resolve_low_latency_device(
                        in_dev_idx,
                        is_input=True,
                        preferred_host_apis=preferred_apis,
                    )
                    dur = 4.0
                    sr = int(in_dev.default_samplerate) or 48000
                    self._set_status("🎙 Hãy nói 1 câu tiếng Việt trong 4 giây...", "#38bdf8")

                    rec = None
                    last_err: Exception | None = None
                    # Try WASAPI selected mic (1ch -> 2ch), then fallback to default Windows mic
                    attempts = [
                        (in_dev.index, sr, 1),
                        (in_dev.index, sr, min(2, max(1, in_dev.max_input_channels))),
                        (None, 48000, 1),
                        (None, 44100, 1),
                    ]
                    for dev_arg, sr_arg, ch_arg in attempts:
                        try:
                            rec = sd.rec(int(sr_arg * dur), samplerate=sr_arg, channels=ch_arg, dtype="float32", device=dev_arg)
                            sr = sr_arg
                            last_err = None
                            break
                        except Exception as e:
                            last_err = e

                    if rec is None:
                        raise RuntimeError(f"Khong the mo mic thu am ({last_err})")

                    for sec_left in (4, 3, 2, 1):
                        self._post_ui(lambda s=sec_left: self.rec_preview_btn.configure(text=f"🎙 Đang thu... {s}s"))
                        time.sleep(1.0)
                    sd.wait()

                    mono = rec[:, 0] if rec.ndim > 1 else rec.reshape(-1)
                    USER_PREVIEW_WAV.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(str(USER_PREVIEW_WAV), mono.astype(np.float32, copy=False), sr)
                    self._post_ui(lambda: self.preview_src_var.set("Giọng tôi thu"))
                    self._set_status("Đã thu xong 4s giọng bạn! Bấm '🔊 Nghe thử giọng này' để nghe thử.", "#4ade80")
                except Exception as exc:
                    self._set_status(f"Lỗi thu mẫu: {exc}", "#f87171")
                finally:
                    self._recording_preview = False
                    self._post_ui(lambda: self.rec_preview_btn.configure(state="normal", text="🎙 Thu 4s giọng tôi để thử"))

        threading.Thread(target=_worker, daemon=True).start()

    # =========================================================================
    # Simple Controls & Collapsible Advanced Panel
    # =========================================================================

    def _on_pitch_slide(self, v: float) -> None:
        self.pitch_val_lbl.configure(text=f"{v:+.1f}")
        self._sync_live_params()

    def _set_pitch(self, val: float) -> None:
        self.pitch_slider.set(val)
        self.pitch_val_lbl.configure(text=f"{val:+.1f}")
        self._sync_live_params()

    def _on_formant_slide(self, v: float) -> None:
        self.formant_val_lbl.configure(text=f"{v:+.2f}")
        self._sync_live_params()

    def _on_mode_changed(self, value: str) -> None:
        if "Rõ dấu" in value:
            self.f0_var.set("RMVPE")
            self.block_var.set("160")
            self.protect_slider.set(0.42)
            self.protect_val_lbl.configure(text="0.42")
            method = "rmvpe"
        else:
            self.f0_var.set("FCPE")
            self.block_var.set("128")
            self.protect_slider.set(0.40)
            self.protect_val_lbl.configure(text="0.40")
            method = "fcpe"

        if self._rvc_engine is not None:
            threading.Thread(target=self._rvc_engine.set_f0_method, args=(method,), daemon=True).start()
        self._sync_live_params()

    def _toggle_advanced(self) -> None:
        self._advanced_visible = not self._advanced_visible
        if self._advanced_visible:
            self.adv_panel.grid(row=1, column=0, pady=(4, 0), sticky="ew")
            self.adv_toggle_btn.configure(text="⚙  Ẩn cài đặt nâng cao & Thông số độ trễ  ▲")
            self.geometry("920x860")
        else:
            self.adv_panel.grid_forget()
            self.adv_toggle_btn.configure(text="⚙  Cài đặt nâng cao & Thông số độ trễ  ▼")
            self.geometry("920x720")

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

    def _set_status(self, text: str, color: str = "#cbd5e1") -> None:
        self._post_ui(lambda: self.status_lbl.configure(text=text, text_color=color))

    # =========================================================================
    # Real-time Audio Start / Stop & Hotkeys
    # =========================================================================

    @staticmethod
    def _fmt_dev(dev: AudioDeviceInfo) -> str:
        tag = "[Mic Ảo] " if dev.is_virtual else ""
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

        in_labels = [self._fmt_dev(d) for d in self._input_devices] or ["(Không thấy Mic)"]
        out_labels = [self._fmt_dev(d) for d in self._output_devices] or ["(Không thấy Đầu ra)"]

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

    def _block_callback(self, pre: PreprocessResult) -> tuple[np.ndarray, float]:
        if self._muted:
            return np.zeros_like(pre.audio), 0.0
        if self._passthrough or self._rvc_engine is None or not self._rvc_engine.is_ready:
            return pre.audio, 0.0
        return self._rvc_engine.process_block(pre)

    def _toggle_start_stop(self) -> None:
        if self._training:
            self._set_status("Đang học giọng mới — hãy chờ xong hoặc dừng ở Tab 2", "#f59e0b")
            return
        if self._audio_engine is not None and self._audio_engine.is_running:
            self._stop_audio()
            return

        # Automatically load selected voice first if not loaded yet, then start streaming!
        entry = self._get_selected_voice()
        if entry is not None and (self._rvc_engine is None or self._loaded_voice_id != entry.voice_id):
            self._ensure_voice_loaded_async(entry, on_ready=self._start_audio)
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
            self._audio_engine.start()
            self.start_btn.configure(text="⏹  DỪNG ĐỔI GIỌNG", fg_color="#dc2626", hover_color="#b91c1c")
            entry = self._get_selected_voice()
            vname = entry.display_name if entry else "Giọng gốc"
            self._set_status(f"Đang đổi giọng real-time -> {vname}", "#4ade80")
        except Exception as exc:
            self._set_status(f"Không mở được thiết bị âm thanh: {exc}", "#f87171")
            self._audio_engine = None

    def _stop_audio(self) -> None:
        if self._audio_engine is not None:
            self._audio_engine.close()
            self._audio_engine = None
        self.start_btn.configure(text="▶  BẮT ĐẦU ĐỔI GIỌNG", fg_color="#16a34a", hover_color="#15803d")
        self.health_dot.configure(text="● Sẵn sàng", text_color="#64748b")
        self.vu_bar.set(0.0)
        self.vad_badge.configure(text="● IM LẶNG", text_color="#64748b")
        self._set_status("Đã dừng đổi giọng")

    def _toggle_passthrough(self) -> None:
        self._passthrough = not self._passthrough
        if self._passthrough:
            self.passthrough_btn.configure(text="Đổi giọng: TẮT (F9)", fg_color="#475569", hover_color="#334155")
        else:
            self.passthrough_btn.configure(text="Đổi giọng: BẬT (F9)", fg_color="#2563eb", hover_color="#1d4ed8")

    def _toggle_mute(self) -> None:
        self._muted = not self._muted
        if self._muted:
            self.mute_btn.configure(text="Mic: TẮT (F10)", fg_color="#b91c1c", hover_color="#991b1b")
        else:
            self.mute_btn.configure(text="Mic: BẬT (F10)", fg_color="#334155", hover_color="#475569")

    def _register_hotkeys(self) -> None:
        try:
            import keyboard

            keyboard.add_hotkey("f9", lambda: self._post_ui(self._toggle_passthrough))
            keyboard.add_hotkey("f10", lambda: self._post_ui(self._toggle_mute))
            self._hotkeys_registered = True
        except Exception:
            self._hotkeys_registered = False

    # =========================================================================
    # Tab 2: Voice Cloning Handlers
    # =========================================================================

    def _add_train_files(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Chọn file âm thanh giọng mẫu",
            filetypes=[("Audio files", "*.wav *.mp3 *.flac *.ogg *.m4a *.aac"), ("All files", "*.*")],
        )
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
            self.train_files_box.insert("1.0", "(Chưa chọn file audio nào.)\n")
        else:
            for i, p in enumerate(self._train_audio_files, 1):
                self.train_files_box.insert("end", f"{i}. {Path(p).name}\n")
        self.train_files_box.configure(state="disabled")

    def _append_train_log(self, msg: str) -> None:
        def _do() -> None:
            self.train_log_box.configure(state="normal")
            self.train_log_box.insert("end", msg + "\n")
            self.train_log_box.see("end")
            self.train_log_box.configure(state="disabled")

        self._post_ui(_do)

    def _start_training_async(self) -> None:
        if self._training:
            return
        if not self._train_audio_files:
            self._append_train_log("[LỖI] Bạn chưa chọn file audio giọng mẫu nào!")
            return
        voice_name = self.train_name_entry.get().strip() or "Giong_Cua_Toi"
        sr = 48000 if self.train_sr_var.get() == "48k" else 40000
        epochs = int(round(self.train_ep_slider.get()))
        batch_size = int(self.train_bs_var.get())
        use_denoise = bool(self.train_denoise_var.get())

        self._stop_audio()
        with self._rvc_lock:
            self._rvc_engine = None
            self._loaded_voice_id = None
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
        self._set_status(f"Đang học giọng mới '{voice_name}' ({epochs} vòng)...", "#38bdf8")

        tcfg = TrainConfig(
            voice_name=voice_name,
            audio_paths=list(self._train_audio_files),
            sample_rate=sr,
            epochs=epochs,
            batch_size=batch_size,
            use_denoise=use_denoise,
        )

        def _on_progress(_stage: str, pct: float, msg: str) -> None:
            self._post_ui(lambda p=pct: self.train_prog_bar.set(max(0.0, min(1.0, p))))
            self._append_train_log(msg)

        def _worker() -> None:
            try:
                res = train_rvc_voice(tcfg, on_progress=_on_progress, stop_event=self._train_stop_event)

                def _on_done() -> None:
                    self._refresh_voice_cards()
                    self._select_voice(res.pth_path.stem, auto_load=False)
                    self._set_status(
                        f"Học xong! Giọng '{res.pth_path.stem}' đã có mặt ở Tab 'Đổi Giọng' để bạn nghe thử.",
                        "#4ade80",
                    )

                self._post_ui(_on_done)
            except InterruptedError as exc:
                self._append_train_log(f"[ĐÃ DỪNG] {exc}")
                self._set_status("Đã dừng học giọng", "#f59e0b")
            except Exception as exc:
                self._append_train_log(f"[LỖI] {exc}")
                self._set_status(f"Lỗi học giọng: {exc}", "#f87171")
            finally:
                self._training = False
                self._post_ui(
                    lambda: (
                        self.train_start_btn.configure(state="normal", text="Bắt đầu Học Giọng"),
                        self.train_stop_btn.configure(state="disabled"),
                    ),
                )

        threading.Thread(target=_worker, name="ViTone-Trainer", daemon=True).start()

    def _request_stop_training(self) -> None:
        if self._training:
            self._train_stop_event.set()
            self._append_train_log("Đang dừng an toàn...")

    # =========================================================================
    # HUD Loop & Settings Persistence
    # =========================================================================

    def _update_hud_loop(self) -> None:
        # Drain all thread-safe UI callbacks posted by background workers
        while True:
            try:
                fn = self._ui_queue.get_nowait()
            except queue.Empty:
                break
            try:
                fn()
            except Exception:
                pass

        if self._audio_engine is not None and self._audio_engine.is_running:
            s = self._audio_engine.get_stats()
            norm_vu = float(np.clip((s.rms_db + 65.0) / 60.0, 0.0, 1.0))
            self.vu_bar.set(0.0 if self._muted else norm_vu)

            if self._muted:
                self.vad_badge.configure(text="● ĐANG TẮT MIC", text_color="#f87171")
            elif s.is_speech:
                self.vad_badge.configure(text=f"● ĐANG NÓI  ({s.rms_db:5.1f} dB)", text_color="#4ade80")
            else:
                self.vad_badge.configure(text=f"● IM LẶNG   ({s.rms_db:5.1f} dB)", text_color="#64748b")

            block_ms = (s.block_size / max(1, s.sample_rate)) * 1000.0
            sola_ms = float(self.cfg.layer4_sola.extra_ms) if self.sola_var.get() else 0.0

            if self._rvc_engine is not None and self._rvc_engine.is_ready and not self._passthrough:
                m = self._rvc_engine.get_metrics()
                gpu_ms = m.total_gpu_ms
                est_e2e = block_ms + gpu_ms + sola_ms + s.input_hw_latency_ms + s.output_hw_latency_ms
                self.hud_main_lbl.configure(
                    text=(
                        f"Độ trễ ước tính: {est_e2e:5.1f} ms  |  GPU: {gpu_ms:4.1f} ms ({m.f0_method.upper()})  |  "
                        f"VRAM: {m.vram_reserved_mb:4.0f} MB  |  UR/OR: {s.out_underruns}/{s.in_overruns}"
                    )
                )
                self.hud_detail_lbl.configure(
                    text=(
                        f"Denoise:{s.denoise_ms:4.1f} | VAD:{s.vad_ms:4.1f} | CV:{m.content_ms:4.1f} | "
                        f"F0:{m.f0_ms:4.1f} | FAISS:{m.faiss_ms:4.1f} | Voc:{m.vocoder_ms:4.1f} | SOLA:{m.sola_ms:4.1f} ms"
                    )
                )
            else:
                gpu_ms = 0.0
                est_e2e = block_ms + s.total_worker_ms + s.input_hw_latency_ms + s.output_hw_latency_ms
                self.hud_main_lbl.configure(
                    text=f"Độ trễ ước tính: {est_e2e:5.1f} ms  |  Chế độ: Giọng gốc (Lọc ồn)  |  UR/OR: {s.out_underruns}/{s.in_overruns}"
                )

            if gpu_ms >= 0.85 * block_ms or s.out_underruns > 5:
                self.health_dot.configure(text="● Quá tải GPU", text_color="#f87171")
            elif gpu_ms >= 0.50 * block_ms:
                self.health_dot.configure(text="● Hơi nặng", text_color="#facc15")
            else:
                self.health_dot.configure(text=f"● Mượt (~{int(est_e2e)}ms)", text_color="#4ade80")

        self.after(50, self._update_hud_loop)

    def _save_user_settings(self) -> None:
        data: dict[str, Any] = {
            "voice_id": self._selected_voice_id,
            "in_dev": self.in_dev_var.get(),
            "out_dev": self.out_dev_var.get(),
            "mon_dev": self.mon_dev_var.get(),
            "monitor": bool(self.monitor_var.get()),
            "mode": self.mode_var.get(),
            "onnx": bool(self.onnx_var.get()),
            "block_ms": self.block_var.get(),
            "denoise": bool(self.denoise_var.get()),
            "vad": bool(self.vad_var.get()),
            "sola": bool(self.sola_var.get()),
            "pitch_shift": float(self.pitch_slider.get()),
            "formant_shift": float(self.formant_slider.get()),
            "index_rate": float(self.index_slider.get()),
            "protect": float(self.protect_slider.get()),
            "rms_db": float(self.rms_slider.get()),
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

        if data.get("voice_id") in self._voice_buttons:
            self._selected_voice_id = data["voice_id"]
            self._highlight_selected_card()

        for key, var in (
            ("monitor", self.monitor_var),
            ("onnx", self.onnx_var),
            ("denoise", self.denoise_var),
            ("vad", self.vad_var),
            ("sola", self.sola_var),
        ):
            if key in data:
                var.set(bool(data[key]))

        if data.get("mode") in ("Chơi game (Nhanh)", "Nói chuyện (Rõ dấu)"):
            self.mode_var.set(data["mode"])
            self.f0_var.set("RMVPE" if "Rõ dấu" in data["mode"] else "FCPE")
        if str(data.get("block_ms", "")) in ("96", "128", "160"):
            self.block_var.set(str(data["block_ms"]))

        for key, slider, lbl, fmt in (
            ("pitch_shift", self.pitch_slider, self.pitch_val_lbl, "{:+.1f}"),
            ("formant_shift", self.formant_slider, self.formant_val_lbl, "{:+.2f}"),
            ("index_rate", self.index_slider, self.index_val_lbl, "{:.2f}"),
            ("protect", self.protect_slider, self.protect_val_lbl, "{:.2f}"),
            ("rms_db", self.rms_slider, self.rms_val_lbl, "{:.0f} dB"),
        ):
            if key in data:
                v = float(data[key])
                slider.set(v)
                lbl.configure(text=fmt.format(v))

    def _on_close(self) -> None:
        self._train_stop_event.set()
        sd.stop()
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
