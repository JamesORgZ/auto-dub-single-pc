# v22: cap EVERY CPU thread pool (OpenBLAS/MKL/OpenMP), not just
# torch's - funasr's numpy feature extraction pins all cores during
# ASR (taskbar showed CPU 100% / GPU 47%), and that sustained
# all-core load is what trips James's PC power. Must be set before
# numpy/torch import. Skipped when DUB_SERVER_TOKEN is present:
# that marks the VPS service, which needs all 12 vCores.
import os as _os

if not _os.environ.get("DUB_SERVER_TOKEN"):
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        _os.environ.setdefault(_v, "4")
del _os

import asyncio
import gc
import hashlib
import importlib.util
import io
import json
import os
import re
import site
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import numpy as np
import soundfile as sf
import torch
import torchaudio

# v20: cap CPU threads. On James's PC the combined CPU+GPU load has
# tripped the power (Kernel-Power 41, no BugCheck) three times; the
# heavy math runs on the GPU anyway, so 4 CPU threads lose little
# speed and cut the CPU power draw of every model in this process.
try:
    if torch.cuda.is_available():
        torch.set_num_threads(4)
        torch.set_num_interop_threads(2)
except Exception:
    pass

if not hasattr(torchaudio, "list_audio_backends"):
    torchaudio.list_audio_backends = lambda: ["soundfile"]

import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response


# ======================== WINDOWS CUDA/CUDNN DLL PATH FIX ========================
def register_nvidia_dll_paths() -> None:
    """Windows တွင် PyTorch ၏ nvidia/cublas & cudnn DLL များကို faster-whisper/funasr ရှာတွေ့စေရန်"""
    if sys.platform != "win32":
        return
    try:
        candidates: list[Path] = []
        for sp in site.getsitepackages():
            nv_dir = Path(sp) / "nvidia"
            if nv_dir.exists():
                for sub in ("cublas", "cudnn", "cuda_runtime", "cufft"):
                    bin_dir = nv_dir / sub / "bin"
                    if bin_dir.exists():
                        candidates.append(bin_dir)
        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        if torch_lib.exists():
            candidates.append(torch_lib)

        cur_path = os.environ.get("PATH", "")
        added: list[str] = []
        for d in candidates:
            d_str = str(d)
            if d_str not in cur_path:
                added.append(d_str)
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(d_str)
                except Exception:
                    pass
        if added:
            os.environ["PATH"] = os.pathsep.join(added) + os.pathsep + cur_path
    except Exception:
        pass


register_nvidia_dll_paths()

try:
    from voxcpm import VoxCPM
except Exception as _vox_err:  # v9: CPU-only VPS build serves no TTS
    VoxCPM = None  # type: ignore[assignment]
    print(f"[VoxCPM Warn] voxcpm import skipped (TTS unavailable here): {_vox_err}")

try:
    from visual_speaker import VisualActiveSpeakerDirector
except Exception as _vis_err:
    VisualActiveSpeakerDirector = None  # type: ignore[assignment]
    print(f"[Visual Director Warn] visual_speaker.py import skipped: {_vis_err}")

# ======================== SERVER CONFIG ========================
HOST = "0.0.0.0"
PORT = int(os.environ.get("DUB_SERVER_PORT", "8000"))

BASE_DIR = Path(__file__).resolve().parent
LOCAL_MODEL_DIR = BASE_DIR / "VoxCPM2"
MODEL_PATH = os.environ.get(
    "VOXCPM_MODEL_PATH",
    str(LOCAL_MODEL_DIR) if LOCAL_MODEL_DIR.exists() else "openbmb/VoxCPM2",
)

LORA_DIR = BASE_DIR / "burmese_lora"
AUTO_DETECT_WEBUI_CHECKPOINTS = True

# HuggingFace Token for Pyannote Community-1
DEFAULT_HF_TOKEN = ""
HF_TOKEN_FILE = BASE_DIR / "hf_token.txt"
PYANNOTE_MODEL_ID = "pyannote/speaker-diarization-community-1"

# MiniCPM-o 4.5 Config (Pre-quantized 4-bit BNB NF4 for Windows + RTX 3060 12GB)
LOCAL_MINICPM_DIR = BASE_DIR / "MiniCPM-o-4_5-BNB-Int4"
MINICPM_MODEL_ID = os.environ.get(
    "MINICPM_MODEL_PATH",
    str(LOCAL_MINICPM_DIR) if LOCAL_MINICPM_DIR.exists() else "ericleigh007/MiniCPM-o-4_5-BNB-Int4",
)
MINICPM_FALLBACK_ID = "openbmb/MiniCPM-o-4_5"
MINICPM_WINDOW_SEC = 26.0
MINICPM_FPS = 1.0

# 1. VoxCPM2 Burmese Calibration Settings
DEFAULT_CFG_VALUE = 1.65
DEFAULT_TIMESTEPS = 15
VOXCPM_USE_NORMALIZE = False
DEFAULT_USE_STYLE_HINT_WITH_LORA = False
VOXCPM_MAX_CLAUSE_CHARS = 48
ENABLE_RETRY_BADCASE = True
TARGET_SPEECH_DBFS = -15.0
MAX_GAIN_BOOST = 12.0

# 2. Local ASR Settings (MiniCPM Direct Omni ASR / Paraformer-ZH / Faster-Whisper)
ENABLE_LOCAL_ASR = True
LOCAL_WHISPER_DIR = BASE_DIR / "whisper_model"
WHISPER_MODEL_CANDIDATES = (
    [str(LOCAL_WHISPER_DIR)]
    if (LOCAL_WHISPER_DIR / "model.bin").exists()
    else []
) + ["large-v3-turbo", "medium", "small"]
ASR_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WHISPER_COMPUTE_TYPE = "int8_float16" if torch.cuda.is_available() else "int8"

PAUSE_SPLIT_SEC = 0.32
MAX_LINE_SEC = 4.20
MAX_LINE_CHARS = 26
MIN_ORPHAN_CHARS = 4
ORPHAN_MERGE_GAP = 0.35
ENABLE_ORPHAN_MERGE = False
ENABLE_SAFE_SAME_SPEAKER_MERGE = True
SAFE_SAME_SPEAKER_MERGE_GAP = 0.42
SAFE_SAME_SPEAKER_MAX_SEC = 4.60
SAFE_SAME_SPEAKER_MAX_CHARS = 28
ENABLE_PYANNOTE_SPEAKER_SPLIT = True
INTERNAL_PAUSE_SPLIT_SEC = 0.72
SENTENCE_END_PAUSE_SPLIT_SEC = 0.32

# Omni Slot Extraction (Pyannote/VAD -> MiniCPM-o 4.5 Direct ASR)
OMNI_SLOT_SAME_SPK_MERGE_GAP = 0.55
OMNI_SLOT_MAX_DUR_SEC = 5.20
OMNI_SLOT_MIN_DUR_SEC = 0.28
OMNI_GHOST_ENERGY_MIN_RMS = 0.011

# 3. Local AI Diarization + Pitch Gender Lock + Clean Ref Purity + Emotion
ENABLE_LOCAL_AI_ANALYZER = True
ANALYZER_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SPEAKER_SIMILARITY_THRESHOLD = 0.44
TURN_MAX_GAP_SEC = 0.85
TURN_CHANGE_SIM_THRESHOLD = 0.36
SMALL_CLUSTER_MERGE_THRESHOLD = 0.34
FEMALE_F0_THRESHOLD_HZ = 172.0
STRONG_MALE_F0_MAX_HZ = 148.0
STRONG_FEMALE_F0_MIN_HZ = 205.0
VISUAL_OVERRIDE_MALE_MAX_HZ = 158.0
VISUAL_OVERRIDE_FEMALE_MIN_HZ = 188.0

# Strict Voice-Ref Gender-Pitch Verification Gates (prevents male voice hijacking female ref & vice versa)
REF_FEMALE_MIN_MED_F0_HZ = 185.0
REF_FEMALE_MIN_P25_F0_HZ = 168.0
REF_FEMALE_MAX_MALE_FRAME_RATIO = 0.12
REF_MALE_MAX_MED_F0_HZ = 158.0
REF_MALE_MAX_P75_F0_HZ = 178.0
REF_MALE_MAX_FEMALE_FRAME_RATIO = 0.12


def _clear_cuda_vram() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass


def _normalize_hf_token(raw_tok: str) -> str:
    tok = (raw_tok or "").strip()
    if tok.startswith("Hf_") or tok.startswith("HF_"):
        tok = "hf_" + tok[3:]
    return tok


def _resolve_hf_token(override_token: str = "") -> str:
    tok = _normalize_hf_token(override_token)
    if tok:
        return tok
    env_tok = _normalize_hf_token(
        os.environ.get("HF_TOKEN", "") or os.environ.get("HUGGINGFACE_TOKEN", "")
    )
    if env_tok:
        return env_tok
    if HF_TOKEN_FILE.exists():
        try:
            file_tok = _normalize_hf_token(HF_TOKEN_FILE.read_text(encoding="utf-8"))
            if file_tok:
                return file_tok
        except Exception:
            pass
    return _normalize_hf_token(DEFAULT_HF_TOKEN)


# ======================== LORA CHECKPOINT AUTO-DISCOVERY ========================
def _has_lora_weights(folder: Path) -> bool:
    if not folder.exists() or not folder.is_dir():
        return False
    for fname in ("lora_weights.safetensors", "lora_weights.ckpt", "adapter_model.safetensors"):
        if (folder / fname).exists():
            return True
    return any(folder.glob("*.safetensors")) or any(folder.glob("*.ckpt"))


def find_burmese_lora_path() -> Optional[Path]:
    env_lora = os.environ.get("VOXCPM_LORA_PATH", "").strip()
    if env_lora:
        p = Path(env_lora)
        if _has_lora_weights(p) or p.is_file():
            return p

    # v29: a hand-written pin wins over all auto-detection (same
    # pattern as hf_token.txt). One line: the checkpoint folder path.
    pin_file = BASE_DIR / "lora_path.txt"
    try:
        if pin_file.exists():
            pinned = pin_file.read_text(encoding="utf-8").strip().strip('"')
            if pinned:
                p = Path(pinned)
                if _has_lora_weights(p) or p.is_file():
                    return p
    except Exception:
        pass

    # v29: deterministic checkpoint pick - the HIGHEST training step
    # under burmese_lora (covers burmese_lora/checkpoints/step_* and
    # burmese_lora/<run>/checkpoints/step_*). The old mtime sort tied
    # across the duplicate checkpoint trees and picked arbitrarily,
    # which could hand VoxCPM a folder it then failed to load.
    if AUTO_DETECT_WEBUI_CHECKPOINTS and LORA_DIR.exists():
        step_dirs: list[tuple[int, Path]] = []
        latest_dirs: list[Path] = []
        for d in LORA_DIR.rglob("*"):
            if not d.is_dir() or not _has_lora_weights(d):
                continue
            if d.name == "latest":
                latest_dirs.append(d)
            elif d.name.startswith("step"):
                m = re.search(r"(\d+)$", d.name)
                if m:
                    step_dirs.append((int(m.group(1)), d))
        if step_dirs:
            step_dirs.sort(key=lambda x: x[0], reverse=True)
            return step_dirs[0][1]
        if latest_dirs:
            return latest_dirs[0]

    if _has_lora_weights(LORA_DIR):
        return LORA_DIR
    if _has_lora_weights(LORA_DIR / "latest"):
        return LORA_DIR / "latest"

    if AUTO_DETECT_WEBUI_CHECKPOINTS:
        candidates: list[tuple[float, Path]] = []
        for root_name in ("burmese_lora", "lora", "checkpoints", "lora_checkpoints", "output_lora"):
            root = BASE_DIR / root_name
            if not root.exists():
                continue
            for w_file in root.rglob("lora_weights.*"):
                ckpt_dir = w_file.parent
                try:
                    mtime = w_file.stat().st_mtime
                    bonus = 10.0 if ckpt_dir.name == "latest" else 0.0
                    candidates.append((mtime + bonus, ckpt_dir))
                except Exception:
                    pass
        if candidates:
            candidates.sort(key=lambda x: x[0], reverse=True)
            return candidates[0][1]

    return None


# ======================== WINDOWS CMD SAFETY ========================
def disable_windows_quick_edit() -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-10)
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            ENABLE_QUICK_EDIT_MODE = 0x0040
            ENABLE_EXTENDED_FLAGS = 0x0080
            new_mode = (mode.value & ~ENABLE_QUICK_EDIT_MODE) | ENABLE_EXTENDED_FLAGS
            kernel32.SetConsoleMode(handle, new_mode)
    except Exception:
        pass


# ======================== TEXT CHUNKING FOR VOXCPM2 ========================
def _split_text_short_clauses(text: str, max_chars: int = VOXCPM_MAX_CLAUSE_CHARS) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    parts = re.split(r"(?<=[။！？!?])\s*|(?<=\.\.\.)\s*|(?<=၊)\s*", cleaned)
    chunks: list[str] = []
    buf = ""
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if len(buf) + len(p) <= max_chars:
            buf = f"{buf} {p}".strip() if buf else p
        else:
            if buf:
                chunks.append(buf)
            if len(p) > max_chars and " " in p:
                words = p.split(" ")
                w_buf = ""
                for w in words:
                    if len(w_buf) + len(w) + 1 <= max_chars:
                        w_buf = f"{w_buf} {w}".strip() if w_buf else w
                    else:
                        if w_buf:
                            chunks.append(w_buf)
                        w_buf = w
                buf = w_buf
            else:
                buf = p
    if buf:
        chunks.append(buf)
    return chunks


# ======================== AUDIO POST-PROCESSING & MONOLOGUE EFFECT ========================
def _apply_inner_monologue_reverb(wav: np.ndarray, sr: int) -> np.ndarray:
    """စိတ်ထဲက တွေးတဲ့အသံ (Inner Monologue) အတွက် သဘာဝကျတဲ့ Echo/Reverb ပါးပါးလေး ထည့်ပေးခြင်း"""
    if wav.size < int(0.1 * sr):
        return wav
    taps = [(0.045, 0.24), (0.095, 0.16), (0.155, 0.10), (0.220, 0.06)]
    tail_len = int(0.28 * sr)
    out = np.zeros(wav.size + tail_len, dtype=np.float32)
    out[: wav.size] += wav * 0.88
    for delay_sec, gain in taps:
        d = int(delay_sec * sr)
        out[d : d + wav.size] += wav * gain

    kernel = np.array([0.2, 0.6, 0.2], dtype=np.float32)
    smooth = np.convolve(out, kernel, mode="same")
    out = 0.78 * out + 0.22 * smooth

    peak = float(np.max(np.abs(out)))
    if peak > 0.94:
        out = out * (0.94 / peak)
    return out.astype(np.float32)


def _postprocess_speech(wav: np.ndarray, sr: int) -> np.ndarray:
    arr = np.asarray(wav, dtype=np.float32).squeeze()
    if arr.size == 0:
        return arr
    if arr.ndim > 1:
        arr = np.mean(arr, axis=0 if arr.shape[0] <= 2 else 1)

    arr = arr - float(np.mean(arr))

    peak_raw = float(np.max(np.abs(arr)))
    if peak_raw > 1e-4:
        trim_thresh = max(0.006, peak_raw * 0.02)
        non_silent = np.flatnonzero(np.abs(arr) > trim_thresh)
        if non_silent.size > 0:
            pad = int(0.03 * sr)
            start_idx = max(0, int(non_silent[0]) - pad)
            end_idx = min(arr.size, int(non_silent[-1]) + 1 + pad)
            arr = arr[start_idx:end_idx]

    peak_now = float(np.max(np.abs(arr)))
    if peak_now > 1e-4:
        gate = max(0.008, peak_now * 0.06)
        active = arr[np.abs(arr) > gate]
        if active.size < int(0.04 * sr):
            active = arr
        rms = float(np.sqrt(np.mean(active * active))) + 1e-8
        target_rms = 10.0 ** (TARGET_SPEECH_DBFS / 20.0)
        gain = min(target_rms / rms, MAX_GAIN_BOOST)
        arr = arr * gain

        knee = 0.75
        ceiling = 0.95
        span = ceiling - knee
        abs_arr = np.abs(arr)
        over = abs_arr > knee
        if np.any(over):
            arr[over] = np.sign(arr[over]) * (
                knee + span * np.tanh((abs_arr[over] - knee) / span)
            )

    fade_len = min(int(0.005 * sr), arr.size // 4)
    if fade_len > 1:
        ramp = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        arr[:fade_len] *= ramp
        arr[-fade_len:] *= ramp[::-1]

    return arr.astype(np.float32)


def _resample_mono_16k(audio: np.ndarray, src_sr: int) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1)
    if src_sr == 16000 or arr.size == 0:
        return arr.astype(np.float32)
    target_len = max(1, int(round(arr.size * 16000.0 / float(src_sr))))
    t = torch.from_numpy(arr).view(1, 1, -1)
    out = F.interpolate(t, size=target_len, mode="linear", align_corners=False)
    return out.view(-1).numpy().astype(np.float32)


# ======================== PITCH (F0), SNR & VOICE-REF PURITY ========================
def _estimate_pitch_detailed_hz_cpu(
    seg_16k: np.ndarray, sr: int = 16000
) -> dict[str, Any]:
    """
    Accurate FFT-accelerated YIN (CMNDF) pitch analyzer without Hanning window-taper octave bias.
    Returns median F0, IQR, p25/p75 percentiles, voiced frame count, and male/female frame ratios.
    """
    empty = {
        "med_f0": None,
        "iqr_hz": 999.0,
        "p25_hz": None,
        "p75_hz": None,
        "n_voiced": 0,
        "male_frame_ratio": 0.0,
        "female_frame_ratio": 0.0,
    }
    if seg_16k.size < int(0.12 * sr):
        return empty

    frame_len = int(0.045 * sr)  # 45ms window (holds 3+ cycles down to 70Hz)
    hop = int(0.015 * sr)
    if seg_16k.size < frame_len:
        return empty
    n_frames = 1 + (seg_16k.size - frame_len) // hop
    if n_frames <= 0:
        return empty

    min_lag = max(2, int(sr / 390.0))
    max_lag = min(frame_len // 2, int(sr / 70.0))
    w_len = frame_len - max_lag
    if w_len < min_lag:
        return empty

    n_fft = 1
    while n_fft < frame_len * 2:
        n_fft *= 2

    f0_vals: list[float] = []
    step = max(1, n_frames // 160)
    taus = np.arange(1, max_lag + 1, dtype=np.float64)

    for fi in range(0, n_frames, step):
        frame = seg_16k[fi * hop : fi * hop + frame_len].astype(np.float32)
        frame = frame - float(np.mean(frame))
        rms = float(np.sqrt(np.mean(frame * frame)))
        if rms < 0.012:
            continue

        x0 = frame[:w_len]
        sq = frame * frame
        csq = np.concatenate(([0.0], np.cumsum(sq, dtype=np.float64)))
        e1 = csq[w_len]
        e2 = csq[w_len : w_len + max_lag + 1] - csq[: max_lag + 1]

        fx = np.fft.rfft(frame, n=n_fft)
        fx0 = np.fft.rfft(x0, n=n_fft)
        corr = np.fft.irfft(fx * np.conj(fx0), n=n_fft)[: max_lag + 1]

        d = np.maximum(0.0, e1 + e2 - 2.0 * corr)
        d[0] = 0.0
        cmndf = np.ones(max_lag + 1, dtype=np.float64)
        running_sum = np.cumsum(d[1:])
        valid = running_sum > 1e-10
        cmndf[1:][valid] = d[1:][valid] * taus[valid] / running_sum[valid]

        # First local minimum below YIN threshold (0.15)
        tau = -1
        for t_i in range(min_lag, max_lag):
            if cmndf[t_i] < 0.15:
                while t_i + 1 < max_lag and cmndf[t_i + 1] < cmndf[t_i]:
                    t_i += 1
                tau = t_i
                break

        if tau == -1:
            sub = cmndf[min_lag : max_lag + 1]
            best_i = int(np.argmin(sub))
            if float(sub[best_i]) < 0.25:
                tau = min_lag + best_i

        if tau > 0:
            if min_lag < tau < max_lag:
                y0, y1, y2 = cmndf[tau - 1], cmndf[tau], cmndf[tau + 1]
                denom = 2.0 * (2.0 * y1 - y2 - y0)
                tau_exact = tau + (y0 - y2) / denom if abs(denom) > 1e-10 else float(tau)
            else:
                tau_exact = float(tau)
            if tau_exact > 0.0:
                f0 = float(sr) / tau_exact
                if 72.0 <= f0 <= 385.0:
                    f0_vals.append(f0)

    if len(f0_vals) < 2:
        empty["n_voiced"] = len(f0_vals)
        return empty

    arr = np.asarray(f0_vals, dtype=np.float32)
    med = float(np.median(arr))
    p25 = float(np.percentile(arr, 25))
    p75 = float(np.percentile(arr, 75))
    return {
        "med_f0": med,
        "iqr_hz": float(p75 - p25),
        "p25_hz": p25,
        "p75_hz": p75,
        "n_voiced": int(arr.size),
        "male_frame_ratio": float(np.mean(arr < 160.0)),
        "female_frame_ratio": float(np.mean(arr > 195.0)),
    }



def _estimate_pitch_detailed_hz_gpu(
    seg_16k: np.ndarray, sr: int = 16000
) -> dict[str, Any]:
    """v12: torch/CUDA version of the YIN pitch analyzer below - the
    identical CMNDF algorithm and thresholds, but every frame's FFT
    runs in one batched GPU call instead of a per-frame numpy loop.
    The tau search and aggregation are the original logic verbatim."""
    empty = {
        "med_f0": None,
        "iqr_hz": 999.0,
        "p25_hz": None,
        "p75_hz": None,
        "n_voiced": 0,
        "male_frame_ratio": 0.0,
        "female_frame_ratio": 0.0,
    }
    if seg_16k.size < int(0.12 * sr):
        return empty

    frame_len = int(0.045 * sr)
    hop = int(0.015 * sr)
    if seg_16k.size < frame_len:
        return empty
    n_frames = 1 + (seg_16k.size - frame_len) // hop
    if n_frames <= 0:
        return empty

    min_lag = max(2, int(sr / 390.0))
    max_lag = min(frame_len // 2, int(sr / 70.0))
    w_len = frame_len - max_lag
    if w_len < min_lag:
        return empty

    n_fft = 1
    while n_fft < frame_len * 2:
        n_fft *= 2

    step = max(1, n_frames // 160)
    starts = np.arange(0, n_frames, step)
    fidx = starts[:, None] * hop + np.arange(frame_len)[None, :]
    frames_np = seg_16k[fidx].astype(np.float32)

    dev = torch.device("cuda")
    frames = torch.from_numpy(frames_np).to(dev)
    frames = frames - frames.mean(dim=1, keepdim=True)
    rms = torch.sqrt(torch.mean(frames * frames, dim=1))
    frames = frames[rms >= 0.012]
    if frames.shape[0] == 0:
        return empty

    x0 = frames[:, :w_len]
    sq = (frames * frames).double()
    csq = torch.cat(
        [
            torch.zeros((frames.shape[0], 1), dtype=torch.float64, device=dev),
            torch.cumsum(sq, dim=1),
        ],
        dim=1,
    )
    e1 = csq[:, w_len]
    e2 = csq[:, w_len : w_len + max_lag + 1] - csq[:, : max_lag + 1]

    fx = torch.fft.rfft(frames, n=n_fft)
    fx0 = torch.fft.rfft(x0, n=n_fft)
    corr = torch.fft.irfft(fx * torch.conj(fx0), n=n_fft)[:, : max_lag + 1].double()

    d = torch.clamp(e1[:, None] + e2 - 2.0 * corr, min=0.0)
    d[:, 0] = 0.0
    taus_t = torch.arange(1, max_lag + 1, dtype=torch.float64, device=dev)
    running_sum = torch.cumsum(d[:, 1:], dim=1)
    cmndf = torch.ones_like(d)
    cmndf[:, 1:] = torch.where(
        running_sum > 1e-10,
        d[:, 1:] * taus_t / torch.clamp(running_sum, min=1e-300),
        torch.ones_like(running_sum),
    )
    cm = cmndf.cpu().numpy()

    f0_vals: list[float] = []
    for row in cm:
        tau = -1
        for t_i in range(min_lag, max_lag):
            if row[t_i] < 0.15:
                while t_i + 1 < max_lag and row[t_i + 1] < row[t_i]:
                    t_i += 1
                tau = t_i
                break

        if tau == -1:
            sub = row[min_lag : max_lag + 1]
            best_i = int(np.argmin(sub))
            if float(sub[best_i]) < 0.25:
                tau = min_lag + best_i

        if tau > 0:
            if min_lag < tau < max_lag:
                y0, y1, y2 = row[tau - 1], row[tau], row[tau + 1]
                denom = 2.0 * (2.0 * y1 - y2 - y0)
                tau_exact = tau + (y0 - y2) / denom if abs(denom) > 1e-10 else float(tau)
            else:
                tau_exact = float(tau)
            if tau_exact > 0.0:
                f0 = float(sr) / tau_exact
                if 72.0 <= f0 <= 385.0:
                    f0_vals.append(f0)

    if len(f0_vals) < 2:
        empty["n_voiced"] = len(f0_vals)
        return empty

    arr = np.asarray(f0_vals, dtype=np.float32)
    med = float(np.median(arr))
    p25 = float(np.percentile(arr, 25))
    p75 = float(np.percentile(arr, 75))
    return {
        "med_f0": med,
        "iqr_hz": float(p75 - p25),
        "p25_hz": p25,
        "p75_hz": p75,
        "n_voiced": int(arr.size),
        "male_frame_ratio": float(np.mean(arr < 160.0)),
        "female_frame_ratio": float(np.mean(arr > 195.0)),
    }


def _estimate_pitch_detailed_hz(
    seg_16k: np.ndarray, sr: int = 16000
) -> dict[str, Any]:
    """v12 dispatcher: GPU YIN when CUDA is available, the original
    numpy implementation otherwise (and on any GPU error)."""
    if torch.cuda.is_available():
        try:
            return _estimate_pitch_detailed_hz_gpu(seg_16k, sr)
        except Exception:
            pass
    return _estimate_pitch_detailed_hz_cpu(seg_16k, sr)


def _estimate_pitch_stats_hz(seg_16k: np.ndarray, sr: int = 16000) -> tuple[Optional[float], float]:
    """Returns (median_f0_hz, f0_iqr_hz). Low IQR means clean, single-speaker voiced audio."""
    info = _estimate_pitch_detailed_hz(seg_16k, sr)
    return info["med_f0"], info["iqr_hz"]


def _estimate_pitch_f0_hz(seg_16k: np.ndarray, sr: int = 16000) -> Optional[float]:
    return _estimate_pitch_detailed_hz(seg_16k, sr)["med_f0"]


def _measure_active_db(seg_16k: np.ndarray, sr: int = 16000) -> float:
    if seg_16k.size == 0:
        return -60.0
    peak = float(np.max(np.abs(seg_16k)))
    if peak < 1e-5:
        return -60.0
    gate = max(0.006, peak * 0.12)
    active = seg_16k[np.abs(seg_16k) > gate]
    if active.size < int(0.03 * sr):
        active = seg_16k
    rms = float(np.sqrt(np.mean(active * active))) + 1e-8
    return 20.0 * float(np.log10(rms))


def _measure_segment_snr_db(seg_16k: np.ndarray, sr: int = 16000) -> float:
    """Estimates speech-to-noise-floor ratio inside the vocal clip (higher = cleaner ref)."""
    frame_len = int(0.025 * sr)
    hop = int(0.0125 * sr)
    if seg_16k.size < frame_len * 4:
        return 0.0
    n_f = 1 + (seg_16k.size - frame_len) // hop
    idx = np.arange(frame_len)[None, :] + (np.arange(n_f) * hop)[:, None]
    frames = seg_16k[idx]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    speech_lvl = float(np.percentile(rms, 85))
    noise_lvl = float(np.percentile(rms, 15)) + 1e-5
    if speech_lvl < 0.010:
        return 0.0
    return float(20.0 * np.log10(speech_lvl / noise_lvl))


def _compute_single_speaker_ref_info(
    s_sec: float,
    e_sec: float,
    chosen_spk: Optional[str],
    pyannote_turns: Optional[list[tuple[float, float, str]]],
    clip_16k: np.ndarray,
    is_inner_monologue: bool = False,
    expected_gender: Optional[str] = None,
    cluster_med_f0: Optional[float] = None,
    force_reject_ref: bool = False,
) -> dict:
    """
    Voice Reference ယူတဲ့အခါ အခြားဇာတ်ကောင်အသံ (Overlap/Cross-talk)၊
    ဆူညံသံ/BGM နဲ့ Gender မကိုက်တဲ့အသံ (Female Ref ထဲ Male အသံဝင်တာမျိုး)
    လုံးဝမပါအောင် စစ်ဆေးပြီး အသန့်ဆုံးအပိုင်းကို တွက်ပေးခြင်း။
    """
    margin = 0.14
    has_overlap = False
    clean_s = s_sec
    clean_e = e_sec

    if pyannote_turns and chosen_spk is not None:
        other_intervals: list[tuple[float, float]] = []
        for ts, te, spk in pyannote_turns:
            if spk == chosen_spk:
                continue
            ov = min(e_sec + margin, te) - max(s_sec - margin, ts)
            if ov > 0.04:
                has_overlap = True
                other_intervals.append((ts - margin, te + margin))

        if other_intervals:
            other_intervals.sort()
            free_spans: list[tuple[float, float]] = []
            cur = s_sec
            for os_t, oe_t in other_intervals:
                if os_t > cur:
                    free_spans.append((cur, min(e_sec, os_t)))
                cur = max(cur, oe_t)
            if cur < e_sec:
                free_spans.append((cur, e_sec))

            if free_spans:
                best_span = max(free_spans, key=lambda x: x[1] - x[0])
                clean_s, clean_e = best_span[0], best_span[1]
            else:
                clean_s, clean_e = s_sec, s_sec

    clean_dur = max(0.0, clean_e - clean_s)

    # Measure pitch & SNR on the EXACT trimmed clean sub-span that will be cut for _pure.wav!
    if clip_16k.size > 0 and clean_dur >= 0.15:
        rel_i0 = max(0, int(round((clean_s - s_sec) * 16000)))
        rel_i1 = min(clip_16k.size, int(round((clean_e - s_sec) * 16000)))
        clean_clip = clip_16k[rel_i0:rel_i1] if rel_i1 > rel_i0 else clip_16k
    else:
        clean_clip = clip_16k

    pinfo = _estimate_pitch_detailed_hz(clean_clip, 16000)
    med_f0 = pinfo["med_f0"]
    f0_iqr = pinfo["iqr_hz"]
    p25 = pinfo["p25_hz"]
    p75 = pinfo["p75_hz"]
    n_voiced = pinfo["n_voiced"]
    male_ratio = pinfo["male_frame_ratio"]
    female_ratio = pinfo["female_frame_ratio"]
    snr_db = _measure_segment_snr_db(clean_clip, 16000)

    # Strict acoustic gender verification for Voice Reference candidates
    gender_mismatch = False
    eg = (expected_gender or "").strip().lower()
    if med_f0 is not None and p25 is not None and p75 is not None:
        if eg == "female":
            if (
                med_f0 < REF_FEMALE_MIN_MED_F0_HZ
                or p25 < REF_FEMALE_MIN_P25_F0_HZ
                or male_ratio > REF_FEMALE_MAX_MALE_FRAME_RATIO
            ):
                gender_mismatch = True
        elif eg == "male":
            if (
                med_f0 > REF_MALE_MAX_MED_F0_HZ
                or p75 > REF_MALE_MAX_P75_F0_HZ
                or female_ratio > REF_MALE_MAX_FEMALE_FRAME_RATIO
            ):
                gender_mismatch = True

    # Purity score (0.0 .. 1.0): strictly reject gender mismatches, rescued lines, overlaps, echo, low SNR
    if (
        force_reject_ref
        or gender_mismatch
        or clean_dur < 0.75
        or med_f0 is None
        or n_voiced < 6
        or is_inner_monologue
    ):
        purity = 0.0
    else:
        overlap_factor = 0.25 if has_overlap else 1.0
        if has_overlap and clean_dur >= 2.0:
            overlap_factor = 0.65

        # Semitone-normalized IQR so female & male pitch dynamics are scored equally fairly!
        iqr_st = 12.0 * float(np.log2(max(float(p75), 1.0) / max(float(p25), 1.0)))
        pitch_stability = max(0.0, min(1.0, 1.0 - max(0.0, iqr_st - 2.8) / 6.0))
        snr_score = max(0.0, min(1.0, (snr_db - 6.0) / 16.0))
        dur_score = min(1.0, clean_dur / 3.0)

        # Penalize clips whose pitch deviates strongly from the speaker's cluster median F0
        cluster_consistency = 1.0
        if cluster_med_f0 is not None and cluster_med_f0 > 50.0:
            diff_st = abs(12.0 * float(np.log2(med_f0 / float(cluster_med_f0))))
            if diff_st > 3.5:
                cluster_consistency = max(0.2, 1.0 - (diff_st - 3.5) / 5.0)

        purity = round(
            overlap_factor
            * cluster_consistency
            * (0.45 * pitch_stability + 0.35 * snr_score + 0.20 * dur_score),
            3,
        )

    return {
        "has_overlap": bool(has_overlap),
        "clean_ref_start": round(clean_s, 3),
        "clean_ref_end": round(clean_e, 3),
        "ref_purity_score": float(purity),
        "ref_gender_mismatch": bool(gender_mismatch),
        "f0_iqr_hz": round(f0_iqr, 1) if f0_iqr < 900 else None,
        "snr_db": round(snr_db, 1),
    }


def _cosine_sim(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> Optional[float]:
    if a is None or b is None:
        return None
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return None
    return float(np.dot(a, b) / (na * nb))


# ======================== SEGMENT CLEANUP & ORPHAN MERGER ========================
def _clean_char_count(txt: str) -> int:
    return len(re.sub(r"[，。！？、；：,\.!?\s…\"“”‘’]+", "", txt))


_PUNCT_ONLY_RE = re.compile(r"^[，。！？、；：,\.!\?\s…\"“”‘’]+$")
_TOKEN_UNIT_RE = re.compile(
    r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?|[，。！？、；：,\.!\?…\"“”‘’\s]+|."
)
_SENT_END_CHARS = ("。", "！", "？", "!", "?", "…")
_CLAUSE_END_CHARS = ("。", "！", "？", "!", "?", "…", "，", "、", "；", ",")


def _lookup_turn_speaker(
    t_start: float,
    t_end: float,
    pyannote_turns: Optional[list[tuple[float, float, str]]],
    max_nearest_gap: float = 0.25,
) -> Optional[str]:
    if not pyannote_turns:
        return None
    best_spk: Optional[str] = None
    best_ov = 0.0
    for ts, te, spk in pyannote_turns:
        if te <= t_start:
            continue
        if ts >= t_end:
            continue
        ov = min(t_end, te) - max(t_start, ts)
        if ov > best_ov:
            best_ov = ov
            best_spk = spk
    if best_spk is not None:
        return best_spk

    mid = 0.5 * (t_start + t_end)
    nearest_spk: Optional[str] = None
    nearest_dist = max_nearest_gap
    for ts, te, spk in pyannote_turns:
        d = 0.0 if (ts <= mid <= te) else min(abs(mid - ts), abs(mid - te))
        if d < nearest_dist:
            nearest_dist = d
            nearest_spk = spk
    return nearest_spk


def _tokenize_text_with_punct(text: str) -> list[dict[str, Any]]:
    """Splits Chinese/English mixed text into FunASR-aligned word/char units with attached punctuation."""
    raw_pieces = _TOKEN_UNIT_RE.findall(text)
    units: list[dict[str, Any]] = []
    leading_punct = ""
    for piece in raw_pieces:
        if _PUNCT_ONLY_RE.match(piece):
            if units:
                units[-1]["punct"] += piece
            else:
                leading_punct += piece
        else:
            units.append({"lead": leading_punct, "tok": piece, "punct": ""})
            leading_punct = ""
    if leading_punct and units:
        units[-1]["punct"] += leading_punct
    return units


def _merge_safe_same_speaker_clauses(
    segments: list[dict],
    pyannote_turns: Optional[list[tuple[float, float, str]]] = None,
) -> list[dict]:
    """
    Merges consecutive ASR fragments ONLY when Pyannote strictly confirms BOTH fragments have
    the EXACT SAME non-None speaker ID, gap <= SAFE_SAME_SPEAKER_MERGE_GAP, and the first
    fragment is an incomplete clause (no terminal 。！？!?). NEVER merges different or unknown speakers!
    """
    if len(segments) <= 1 or not ENABLE_SAFE_SAME_SPEAKER_MERGE or not pyannote_turns:
        out = [dict(s) for s in segments]
        for idx, item in enumerate(out, start=1):
            item["index"] = idx
        return out

    merged: list[dict] = [dict(segments[0])]
    healed = 0
    for seg in segments[1:]:
        prev = merged[-1]
        cur = dict(seg)

        prev_spk = _lookup_turn_speaker(prev["start_sec"], prev["end_sec"], pyannote_turns, max_nearest_gap=0.15)
        cur_spk = _lookup_turn_speaker(cur["start_sec"], cur["end_sec"], pyannote_turns, max_nearest_gap=0.15)
        gap = float(cur["start_sec"]) - float(prev["end_sec"])
        prev_txt = str(prev.get("text", "")).strip()
        cur_txt = str(cur.get("text", "")).strip()
        comb_chars = _clean_char_count(prev_txt) + _clean_char_count(cur_txt)
        comb_dur = float(cur["end_sec"]) - float(prev["start_sec"])

        strictly_same_spk = (prev_spk is not None and cur_spk is not None and prev_spk == cur_spk)
        prev_incomplete = bool(prev_txt) and not prev_txt.endswith(("。", "！", "？", "!", "?"))

        if (
            strictly_same_spk
            and prev_incomplete
            and 0.0 <= gap <= SAFE_SAME_SPEAKER_MERGE_GAP
            and comb_chars <= SAFE_SAME_SPEAKER_MAX_CHARS
            and comb_dur <= SAFE_SAME_SPEAKER_MAX_SEC
        ):
            if prev_txt[-1] in ("，", "、", "；", ",", "…"):
                prev["text"] = (prev_txt + cur_txt).strip()
            else:
                prev["text"] = (prev_txt + ("，" if gap >= 0.12 else "") + cur_txt).strip()
            prev["end_sec"] = round(max(float(prev["end_sec"]), float(cur["end_sec"])), 3)
            healed += 1
        else:
            merged.append(cur)

    for idx, item in enumerate(merged, start=1):
        item["index"] = idx
    if healed > 0:
        print(f"  [Same-Speaker ASR Heal] Rejoined {healed} incomplete same-speaker clause(s) safely!")
    return merged


def _merge_orphan_segments(
    segments: list[dict],
    pyannote_turns: Optional[list[tuple[float, float, str]]] = None,
) -> list[dict]:
    if len(segments) <= 1 or not ENABLE_ORPHAN_MERGE:
        return _merge_safe_same_speaker_clauses(segments, pyannote_turns=pyannote_turns)

    merged: list[dict] = []
    i = 0
    while i < len(segments):
        cur = dict(segments[i])
        cur_chars = _clean_char_count(cur["text"])
        cur_dur = cur["end_sec"] - cur["start_sec"]
        is_orphan = cur_chars <= MIN_ORPHAN_CHARS or cur_dur < 0.55

        if is_orphan:
            cur_spk = _lookup_turn_speaker(cur["start_sec"], cur["end_sec"], pyannote_turns)
            prev_spk = (
                _lookup_turn_speaker(merged[-1]["start_sec"], merged[-1]["end_sec"], pyannote_turns)
                if merged
                else None
            )
            nxt_spk = (
                _lookup_turn_speaker(
                    segments[i + 1]["start_sec"], segments[i + 1]["end_sec"], pyannote_turns
                )
                if i + 1 < len(segments)
                else None
            )

            same_spk_prev = (cur_spk is None or prev_spk is None or cur_spk == prev_spk)
            same_spk_next = (cur_spk is None or nxt_spk is None or cur_spk == nxt_spk)

            gap_prev = (cur["start_sec"] - merged[-1]["end_sec"]) if merged else 999.0
            gap_next = (
                (segments[i + 1]["start_sec"] - cur["end_sec"])
                if i + 1 < len(segments)
                else 999.0
            )

            can_merge_prev = (
                bool(merged)
                and same_spk_prev
                and gap_prev <= ORPHAN_MERGE_GAP
                and (_clean_char_count(merged[-1]["text"]) + cur_chars) <= 28
                and (cur["end_sec"] - merged[-1]["start_sec"]) <= MAX_LINE_SEC
                and not merged[-1]["text"].rstrip().endswith(("。", "！", "？", "!", "?"))
            )
            can_merge_next = (
                (i + 1 < len(segments))
                and same_spk_next
                and gap_next <= ORPHAN_MERGE_GAP
                and (_clean_char_count(segments[i + 1]["text"]) + cur_chars) <= 28
                and (segments[i + 1]["end_sec"] - cur["start_sec"]) <= MAX_LINE_SEC
                and not cur["text"].rstrip().endswith(("。", "！", "？", "!", "?"))
            )

            if can_merge_prev and (not can_merge_next or gap_prev <= gap_next):
                merged[-1]["text"] = (merged[-1]["text"] + cur["text"]).strip()
                merged[-1]["end_sec"] = round(max(merged[-1]["end_sec"], cur["end_sec"]), 3)
                i += 1
                continue
            elif can_merge_next:
                nxt = dict(segments[i + 1])
                nxt["text"] = (cur["text"] + nxt["text"]).strip()
                nxt["start_sec"] = round(min(cur["start_sec"], nxt["start_sec"]), 3)
                segments[i + 1] = nxt
                i += 1
                continue

        merged.append(cur)
        i += 1

    for idx, item in enumerate(merged, start=1):
        item["index"] = idx
    return merged


# ======================== ENERGY VAD & SLOT SPLITTER FOR DIRECT MINICPM ASR ========================
def _split_long_span_at_valleys(
    mono_16k: np.ndarray, s_sec: float, e_sec: float, max_dur: float = OMNI_SLOT_MAX_DUR_SEC
) -> list[tuple[float, float]]:
    """Splits a long single-speaker turn (>5.2s) at its quietest internal pause valleys."""
    if (e_sec - s_sec) <= max_dur:
        return [(round(s_sec, 3), round(e_sec, 3))]

    sr = 16000
    out: list[tuple[float, float]] = []
    cur = s_sec
    while (e_sec - cur) > max_dur:
        # Search for quietest 40ms frame between cur+1.8s and cur+max_dur
        search_s = cur + 1.8
        search_e = min(e_sec - 0.5, cur + max_dur)
        if search_e <= search_s:
            break
        i0 = max(0, int(round(search_s * sr)))
        i1 = min(mono_16k.size, int(round(search_e * sr)))
        win = mono_16k[i0:i1]
        f_len = int(0.05 * sr)
        n_f = win.size // f_len
        if n_f < 2:
            split_t = cur + max_dur
        else:
            frames = win[: n_f * f_len].reshape(n_f, f_len)
            rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
            best_f = int(np.argmin(rms))
            split_t = search_s + (best_f + 0.5) * 0.05
        out.append((round(cur, 3), round(split_t, 3)))
        cur = split_t
    if (e_sec - cur) >= OMNI_SLOT_MIN_DUR_SEC:
        out.append((round(cur, 3), round(e_sec, 3)))
    elif out:
        out[-1] = (out[-1][0], round(e_sec, 3))
    return out


def _energy_vad_slots(mono_16k: np.ndarray, sr: int = 16000) -> list[tuple[float, float, str]]:
    """Fallback speech slot detector if Pyannote is unavailable."""
    frame_sec = 0.03
    f_len = int(frame_sec * sr)
    n_f = mono_16k.size // f_len
    if n_f <= 0:
        return []
    frames = mono_16k[: n_f * f_len].reshape(n_f, f_len)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    peak = float(np.percentile(rms, 98))
    thresh = max(OMNI_GHOST_ENERGY_MIN_RMS, peak * 0.14)
    active = rms >= thresh

    raw_spans: list[tuple[float, float]] = []
    in_s, start_f, sil_cnt = False, 0, 0
    max_sil_frames = int(0.38 / frame_sec)
    for i, a in enumerate(active):
        if a:
            if not in_s:
                start_f = i
                in_s = True
            sil_cnt = 0
        else:
            if in_s:
                sil_cnt += 1
                if sil_cnt >= max_sil_frames:
                    s_t = max(0.0, start_f * frame_sec - 0.06)
                    e_t = min(mono_16k.size / float(sr), (i - sil_cnt + 1) * frame_sec + 0.08)
                    if (e_t - s_t) >= OMNI_SLOT_MIN_DUR_SEC:
                        raw_spans.append((s_t, e_t))
                    in_s = False
    if in_s:
        s_t = max(0.0, start_f * frame_sec - 0.06)
        e_t = mono_16k.size / float(sr)
        if (e_t - s_t) >= OMNI_SLOT_MIN_DUR_SEC:
            raw_spans.append((s_t, e_t))

    slots: list[tuple[float, float, str]] = []
    for s_t, e_t in raw_spans:
        for ss, ee in _split_long_span_at_valleys(mono_16k, s_t, e_t):
            slots.append((ss, ee, "SPK_0"))
    return slots


def _build_omni_slots_from_pyannote_turns(
    mono_16k: np.ndarray,
    turns: list[tuple[float, float, str]],
) -> list[dict]:
    """
    Converts raw Pyannote turns into clean, ghost-filtered subtitle slots:
    - Merges same-speaker turns separated by short pauses (< 0.55s) so lines like
      "小鱼儿... 要不我还是回我家吧" stay intact!
    - Drops ultra-short low-energy ghost blips (footsteps/clicks).
    - Splits long monologues (> 5.2s) cleanly at silence valleys.
    """
    sr = 16000
    total_dur = mono_16k.size / float(sr)
    if not turns:
        turns = _energy_vad_slots(mono_16k, sr)

    sorted_turns = sorted(turns, key=lambda x: (x[0], x[1]))

    # 1. Merge adjacent turns from the SAME speaker if gap is tiny and combined length <= 5.2s
    merged: list[list[Any]] = []
    for ts, te, spk in sorted_turns:
        ts = max(0.0, float(ts))
        te = min(total_dur, float(te))
        if te - ts < 0.12:
            continue
        if (
            merged
            and merged[-1][2] == spk
            and (ts - merged[-1][1]) <= OMNI_SLOT_SAME_SPK_MERGE_GAP
            and (te - merged[-1][0]) <= OMNI_SLOT_MAX_DUR_SEC
        ):
            merged[-1][1] = max(merged[-1][1], te)
        else:
            merged.append([ts, te, spk])

    # 2. Split overly long turns at internal valleys & drop low-energy ghost noise
    slots: list[dict] = []
    for ts, te, spk in merged:
        for ss, ee in _split_long_span_at_valleys(mono_16k, ts, te):
            dur = ee - ss
            if dur < OMNI_SLOT_MIN_DUR_SEC:
                continue
            i0 = max(0, int(round(ss * sr)))
            i1 = min(mono_16k.size, int(round(ee * sr)))
            clip = mono_16k[i0:i1]
            if clip.size == 0:
                continue
            rms = float(np.sqrt(np.mean(clip * clip)) + 1e-9)
            if dur < 0.45 and rms < OMNI_GHOST_ENERGY_MIN_RMS * 1.4:
                continue
            if rms < OMNI_GHOST_ENERGY_MIN_RMS:
                continue
            slots.append(
                {
                    "index": len(slots) + 1,
                    "start_sec": round(ss, 3),
                    "end_sec": round(ee, 3),
                    "pyannote_spk": str(spk),
                    "text": "",
                }
            )

    slots.sort(key=lambda x: x["start_sec"])
    for idx, sl in enumerate(slots, start=1):
        sl["index"] = idx
    return slots


# ======================== VOXCPM2 VRAM MANAGER ========================
class VoxCPMManager:
    """RTX 3060 (12GB VRAM) အတွက် VoxCPM2 ကို လိုအပ်သလို Unload/Reload လုပ်ပေးမည့် Manager"""

    def __init__(self, model_path: str, lora_path: Optional[Path]) -> None:
        self.model_path = model_path
        self.lora_path = lora_path
        self.model: Any = None
        self.sample_rate: int = 48000

    def ensure_loaded(self) -> Any:
        if self.model is not None:
            return self.model

        load_kwargs: dict[str, Any] = {
            "load_denoiser": False,
            "optimize": False,
        }
        if self.lora_path is not None:
            load_kwargs["lora_weights_path"] = str(self.lora_path)
            # v30: hand VoxCPM the checkpoint's OWN lora_config.json.
            # Without a config it guesses defaults (r=8, lm+dit only);
            # a rank/target mismatch then makes the weight copy throw
            # and the whole LoRA silently falls back to the base model
            # (James's step_0006000 run, 2026-12-02).
            try:
                try:
                    from voxcpm.model.voxcpm2 import LoRAConfig as _LC
                except Exception:
                    from voxcpm.model.voxcpm import LoRAConfig as _LC
                _cfg_file = Path(self.lora_path) / "lora_config.json"
                if _cfg_file.exists():
                    _raw = json.loads(_cfg_file.read_text(encoding="utf-8"))
                    if isinstance(_raw, dict) and isinstance(_raw.get("lora_config"), dict):
                        _raw = _raw["lora_config"]
                    _fields = set(getattr(_LC, "model_fields", None) or getattr(_LC, "__fields__", {}))
                    _kw = {k: v for k, v in _raw.items() if k in _fields}
                    if _kw:
                        load_kwargs["lora_config"] = _LC(**_kw)
                        print(f"  [LoRA] Using checkpoint lora_config.json: {_kw}")
            except Exception as _cfg_err:
                print(f"  [LoRA] lora_config.json read failed ({_cfg_err}); VoxCPM default config will be used")

        try:
            self.model = VoxCPM.from_pretrained(self.model_path, **load_kwargs)
        except Exception as lora_err:
            if "lora_weights_path" in load_kwargs:
                print("=" * 62)
                print(f"  [LoRA] LOAD FAILED: {lora_err}")
                print(f"  [LoRA] path was: {load_kwargs.get('lora_weights_path')}")
                print("  [LoRA] TTS will run WITHOUT the Burmese LoRA (lora=No).")
                print("=" * 62)
                load_kwargs.pop("lora_weights_path", None)
                self.lora_path = None
                self.model = VoxCPM.from_pretrained(self.model_path, **load_kwargs)
            else:
                raise

        if self.lora_path is not None:
            print(f"  [LoRA] OK - Burmese LoRA loaded from: {self.lora_path}")
        self.sample_rate = int(getattr(getattr(self.model, "tts_model", None), "sample_rate", 48000))
        return self.model

    def unload(self) -> None:
        if self.model is not None:
            print("  [VRAM] Unloading VoxCPM2 to free GPU memory...")
            self.model = None
            _clear_cuda_vram()


# ======================== PRIMARY ASR: FUNASR PARAFORMER-ZH ========================
class LocalParaformerTranscriber:
    def __init__(self) -> None:
        self.loaded = False
        self.available = False
        self.model: Any = None
        self.device_used = ""
        self.error_msg = ""

    def unload(self) -> None:
        if self.model is not None:
            self.model = None
            self.loaded = False
            self.available = False
            _clear_cuda_vram()

    def ensure_loaded(self) -> bool:
        if self.loaded:
            return self.available
        self.loaded = True
        if not ENABLE_LOCAL_ASR:
            self.error_msg = "Disabled by config."
            return False

        try:
            from funasr import AutoModel
        except Exception as e:
            self.error_msg = f"funasr မသွင်းရသေးပါ ({e})။ 'pip install -U funasr modelscope' သွင်းပါ။"
            print(f"[Paraformer Warn] {self.error_msg}")
            return False

        attempts = [(ASR_DEVICE, "ms"), (ASR_DEVICE, "hf")]
        if ASR_DEVICE != "cpu":
            attempts.append(("cpu", "ms"))

        for dev, hub in attempts:
            try:
                print(
                    f"  [Paraformer-ZH] Loading paraformer-zh + fsmn-vad + ct-punc (hub={hub}, device={dev})..."
                )
                self.model = AutoModel(
                    model="paraformer-zh",
                    vad_model="fsmn-vad",
                    punc_model="ct-punc",
                    hub=hub,
                    device=dev,
                    disable_update=True,
                )
                self.device_used = dev
                self.available = True
                print(f"[Paraformer-ZH Ready] Loaded on {dev.upper()}!\n")
                return True
            except Exception as e:
                self.error_msg = str(e)
                print(f"  [Paraformer-ZH] Load failed ({hub}/{dev}): {e}")
                _clear_cuda_vram()
        return False

    def _split_long_sentence_with_timestamps(
        self, text: str, s_sec: float, e_sec: float, ts_list: list[list[int]]
    ) -> list[dict]:
        clean_txt = re.sub(r"^[，。！？、；：,\.!?\s]+", "", text).strip()
        if not clean_txt:
            return []

        dur = max(0.25, e_sec - s_sec)
        if _clean_char_count(clean_txt) <= MAX_LINE_CHARS and dur <= MAX_LINE_SEC:
            return [{"start_sec": round(s_sec, 3), "end_sec": round(e_sec, 3), "text": clean_txt}]

        parts = [p.strip() for p in re.split(r"(?<=[。！？!?，、；,])", clean_txt) if p.strip()]
        if len(parts) <= 1:
            return [{"start_sec": round(s_sec, 3), "end_sec": round(e_sec, 3), "text": clean_txt}]

        grouped: list[str] = []
        buf = ""
        for p in parts:
            if buf and (_clean_char_count(buf) + _clean_char_count(p) > MAX_LINE_CHARS):
                grouped.append(buf)
                buf = p
            else:
                buf += p
        if buf:
            grouped.append(buf)

        if len(grouped) <= 1:
            return [{"start_sec": round(s_sec, 3), "end_sec": round(e_sec, 3), "text": clean_txt}]

        total_clean = sum(max(1, _clean_char_count(g)) for g in grouped)
        out: list[dict] = []
        char_cursor = 0
        has_exact_ts = isinstance(ts_list, list) and len(ts_list) >= max(1, total_clean - 2)

        for g in grouped:
            g_cnt = max(1, _clean_char_count(g))
            if has_exact_ts:
                i0 = min(len(ts_list) - 1, char_cursor)
                i1 = min(len(ts_list) - 1, max(i0, char_cursor + g_cnt - 1))
                g_s = max(s_sec, float(ts_list[i0][0]) / 1000.0)
                g_e = max(g_s + 0.25, min(e_sec, float(ts_list[i1][1]) / 1000.0))
            else:
                ratio0 = char_cursor / float(total_clean)
                ratio1 = (char_cursor + g_cnt) / float(total_clean)
                g_s = s_sec + dur * ratio0
                g_e = max(g_s + 0.25, s_sec + dur * ratio1)
            char_cursor += g_cnt
            out.append(
                {
                    "start_sec": round(max(0.0, g_s), 3),
                    "end_sec": round(max(g_s + 0.25, g_e), 3),
                    "text": g.strip(),
                }
            )
        return out

    def _split_sentence_by_speaker_and_pauses(
        self,
        text: str,
        s_sec: float,
        e_sec: float,
        ts_list: list[list[int]],
        pyannote_turns: Optional[list[tuple[float, float, str]]] = None,
    ) -> tuple[list[dict], int]:
        """
        Splits a single Paraformer sentence whenever:
          1) Pyannote Community-1 detects a speaker change mid-sentence (two people talking back-to-back),
          2) Sentence-ending punctuation is followed by a pause >= SENTENCE_END_PAUSE_SPLIT_SEC, or
          3) Any internal silence gap >= INTERNAL_PAUSE_SPLIT_SEC occurs between consecutive tokens.
        Then delegates each sub-segment to _split_long_sentence_with_timestamps for max-length safety.
        """
        clean_txt = re.sub(r"^[，。！？、；：,\.!\?\s]+", "", text).strip()
        if not clean_txt:
            return [], 0

        units = _tokenize_text_with_punct(clean_txt)
        n_u = len(units)
        if n_u <= 1:
            return self._split_long_sentence_with_timestamps(clean_txt, s_sec, e_sec, ts_list), 0

        dur = max(0.25, e_sec - s_sec)
        has_ts = isinstance(ts_list, list) and len(ts_list) > 0
        u_starts: list[float] = []
        u_ends: list[float] = []
        u_ts_idx: list[int] = []

        for idx in range(n_u):
            if has_ts:
                if len(ts_list) == n_u:
                    ti = idx
                else:
                    ti = min(len(ts_list) - 1, int(round(idx * (len(ts_list) - 1) / float(max(1, n_u - 1)))))
                t0 = max(s_sec, float(ts_list[ti][0]) / 1000.0)
                t1 = min(e_sec, max(t0 + 0.03, float(ts_list[ti][1]) / 1000.0))
                u_ts_idx.append(ti)
            else:
                t0 = s_sec + dur * (idx / float(n_u))
                t1 = s_sec + dur * ((idx + 1) / float(n_u))
                u_ts_idx.append(idx)
            u_starts.append(t0)
            u_ends.append(t1)

        # Assign Pyannote speaker to each token unit & smooth 1-token jitter
        spks: list[Optional[str]] = [
            _lookup_turn_speaker(u_starts[k], u_ends[k], pyannote_turns)
            for k in range(n_u)
        ]
        # Fill None gaps from nearest assigned token inside the same sentence
        for k in range(1, n_u):
            if spks[k] is None and spks[k - 1] is not None:
                spks[k] = spks[k - 1]
        for k in range(n_u - 2, -1, -1):
            if spks[k] is None and spks[k + 1] is not None:
                spks[k] = spks[k + 1]
        # Smooth isolated 1-token speaker blips (A, B, A -> A, A, A)
        for k in range(1, n_u - 1):
            if spks[k - 1] is not None and spks[k - 1] == spks[k + 1] and spks[k] != spks[k - 1]:
                spks[k] = spks[k - 1]

        def _ends_sent(u_i: int) -> bool:
            return units[u_i]["punct"].rstrip().endswith(_SENT_END_CHARS)

        def _ends_clause(u_i: int) -> bool:
            return units[u_i]["punct"].rstrip().endswith(_CLAUSE_END_CHARS)

        # Collect split indices (start token index of each new sub-segment)
        split_points: list[int] = [0]
        speaker_splits_here = 0
        k = 1
        while k < n_u:
            cur_start_i = split_points[-1]
            gap = u_starts[k] - u_ends[k - 1]

            # Rule 1: Pyannote speaker switch
            is_spk_switch = (
                pyannote_turns is not None
                and spks[k] is not None
                and spks[k - 1] is not None
                and spks[k] != spks[k - 1]
            )
            if is_spk_switch:
                # Measure length/duration of the incoming speaker run to ignore tiny noise blips
                run_end = k
                while run_end < n_u and spks[run_end] == spks[k]:
                    run_end += 1
                run_tokens = run_end - k
                run_dur = u_ends[run_end - 1] - u_starts[k]
                prev_tokens = k - cur_start_i

                if (
                    prev_tokens >= 1
                    and (run_tokens >= 2 or run_dur >= 0.25 or _ends_clause(k - 1) or gap >= 0.18)
                ):
                    split_k = k
                    # Snap ±1 token onto an adjacent clause/sentence punctuation boundary if present
                    if not _ends_clause(split_k - 1):
                        if (
                            split_k - 2 >= cur_start_i
                            and _ends_clause(split_k - 2)
                            and (u_ends[split_k - 1] - u_starts[split_k - 1]) <= 0.35
                        ):
                            split_k = split_k - 1
                        elif (
                            split_k + 1 < n_u
                            and _ends_clause(split_k)
                            and (u_ends[split_k] - u_starts[split_k]) <= 0.35
                        ):
                            split_k = split_k + 1

                    if split_k > cur_start_i and split_k < n_u:
                        split_points.append(split_k)
                        speaker_splits_here += 1
                        k = max(k + 1, split_k + 1)
                        continue

            # Rule 2: Sentence-ending punctuation + meaningful pause (even if same Pyannote ID)
            if has_ts and _ends_sent(k - 1) and gap >= SENTENCE_END_PAUSE_SPLIT_SEC:
                split_points.append(k)
                k += 1
                continue

            # Rule 3: Clear internal silence pause >= INTERNAL_PAUSE_SPLIT_SEC
            if has_ts and gap >= INTERNAL_PAUSE_SPLIT_SEC:
                split_points.append(k)
                k += 1
                continue

            k += 1

        if len(split_points) <= 1:
            return self._split_long_sentence_with_timestamps(clean_txt, s_sec, e_sec, ts_list), 0

        split_points.append(n_u)
        out: list[dict] = []
        for p_idx in range(len(split_points) - 1):
            a = split_points[p_idx]
            b = split_points[p_idx + 1]
            if a >= b:
                continue
            sub_txt = "".join(
                (units[j]["lead"] if j == a else "") + units[j]["tok"] + units[j]["punct"]
                for j in range(a, b)
            ).strip()
            sub_txt = re.sub(r"^[，。！？、；：,\.!\?\s]+", "", sub_txt).strip()
            if not sub_txt:
                continue
            sub_s = u_starts[a]
            sub_e = max(sub_s + 0.22, u_ends[b - 1])
            sub_ts = ts_list[u_ts_idx[a] : u_ts_idx[b - 1] + 1] if has_ts else []
            out.extend(self._split_long_sentence_with_timestamps(sub_txt, sub_s, sub_e, sub_ts))

        return out, speaker_splits_here

    def transcribe(
        self,
        wav_path: str,
        audio_dur_sec: float,
        pyannote_turns: Optional[list[tuple[float, float, str]]] = None,
    ) -> tuple[list[dict], dict]:
        if not self.ensure_loaded() or self.model is None:
            raise RuntimeError(self.error_msg or "Paraformer-ZH is unavailable.")

        res = self.model.generate(
            input=wav_path,
            batch_size_s=300,
            sentence_timestamp=True,
            disable_pbar=True,
        )

        raw_segments: list[dict] = []
        total_spk_splits = 0
        if isinstance(res, list) and res:
            item = res[0]
            sent_info = item.get("sentence_info")
            if isinstance(sent_info, list) and sent_info:
                for s in sent_info:
                    txt = str(s.get("text", "")).strip()
                    if not txt:
                        continue
                    s_sec = max(0.0, float(s.get("start", 0.0)) / 1000.0)
                    e_sec = max(s_sec + 0.25, float(s.get("end", s_sec * 1000.0 + 500.0)) / 1000.0)
                    ts_list = s.get("timestamp") or []
                    sub_segs, n_sp = self._split_sentence_by_speaker_and_pauses(
                        txt, s_sec, e_sec, ts_list, pyannote_turns=pyannote_turns
                    )
                    total_spk_splits += n_sp
                    raw_segments.extend(sub_segs)
            else:
                full_txt = str(item.get("text", "")).strip()
                ts_list = item.get("timestamp") or []
                if full_txt:
                    s_sec = float(ts_list[0][0]) / 1000.0 if ts_list else 0.0
                    e_sec = float(ts_list[-1][1]) / 1000.0 if ts_list else max(1.0, audio_dur_sec)
                    sub_segs, n_sp = self._split_sentence_by_speaker_and_pauses(
                        full_txt, s_sec, e_sec, ts_list, pyannote_turns=pyannote_turns
                    )
                    total_spk_splits += n_sp
                    raw_segments.extend(sub_segs)

        for idx, seg in enumerate(raw_segments, start=1):
            seg["index"] = idx

        cleaned = _merge_orphan_segments(raw_segments, pyannote_turns=pyannote_turns)
        if total_spk_splits > 0:
            print(
                f"  [Speaker-Turn Split] Split {total_spk_splits} merged multi-speaker lines via Pyannote!"
            )
        meta = {
            "model": "paraformer-zh",
            "device": self.device_used,
            "language": "zh",
            "duration_sec": round(audio_dur_sec, 2),
            "speaker_splits": total_spk_splits,
        }
        return cleaned, meta


# ======================== FALLBACK ASR: FASTER-WHISPER ========================
class LocalWhisperTranscriber:
    def __init__(self) -> None:
        self.loaded = False
        self.available = False
        self.model: Any = None
        self.model_name = ""
        self.device_used = ""
        self.error_msg = ""

    def unload(self) -> None:
        if self.model is not None:
            self.model = None
            self.loaded = False
            self.available = False
            _clear_cuda_vram()

    def _reset_to_cpu_fallback(self) -> bool:
        for m_name in WHISPER_MODEL_CANDIDATES:
            try:
                from faster_whisper import WhisperModel

                self.model = WhisperModel(m_name, device="cpu", compute_type="int8")
                self.model_name = m_name
                self.device_used = "cpu"
                self.available = True
                return True
            except Exception as e:
                self.error_msg = str(e)
        return False

    def ensure_loaded(self) -> bool:
        if self.loaded:
            return self.available
        self.loaded = True
        if not ENABLE_LOCAL_ASR:
            self.error_msg = "Disabled by config."
            return False

        try:
            from faster_whisper import WhisperModel
        except Exception as e:
            self.error_msg = f"faster-whisper not installed ({e})."
            return False

        attempts: list[tuple[str, str, str]] = []
        for m_name in WHISPER_MODEL_CANDIDATES:
            if ASR_DEVICE == "cuda":
                attempts.append((m_name, "cuda", WHISPER_COMPUTE_TYPE))
            attempts.append((m_name, "cpu", "int8"))

        for m_name, dev, ctype in attempts:
            try:
                print(f"  [Whisper] Loading '{m_name}' (device={dev}, compute={ctype})...")
                self.model = WhisperModel(m_name, device=dev, compute_type=ctype)
                self.model_name = m_name
                self.device_used = dev
                self.available = True
                print(f"[Whisper Ready] '{m_name}' loaded on {dev.upper()}!\n")
                return True
            except Exception as e:
                self.error_msg = str(e)
                _clear_cuda_vram()
        return False

    def _split_segments_word_level(
        self,
        segments_iter: Any,
        pyannote_turns: Optional[list[tuple[float, float, str]]] = None,
    ) -> list[dict]:
        out_segments: list[dict] = []
        for seg in segments_iter:
            words = getattr(seg, "words", None)
            if not words:
                txt = (seg.text or "").strip()
                if txt:
                    s_sec = round(max(0.0, float(seg.start)), 3)
                    e_sec = round(max(s_sec + 0.25, float(seg.end)), 3)
                    out_segments.append(
                        {"index": len(out_segments) + 1, "start_sec": s_sec, "end_sec": e_sec, "text": txt}
                    )
                continue

            cur_words: list[str] = []
            cur_start = 0.0
            cur_end = 0.0
            cur_spk: Optional[str] = None

            def flush_line() -> None:
                nonlocal cur_words, cur_start, cur_end, cur_spk
                if not cur_words:
                    return
                raw_txt = "".join(cur_words).strip()
                clean_txt = re.sub(r"^[，。！？、；：,\.!?\s]+", "", raw_txt).strip()
                if clean_txt:
                    s_sec = round(max(0.0, cur_start), 3)
                    e_sec = round(max(s_sec + 0.25, cur_end), 3)
                    out_segments.append(
                        {"index": len(out_segments) + 1, "start_sec": s_sec, "end_sec": e_sec, "text": clean_txt}
                    )
                cur_words = []
                cur_spk = None

            for w in words:
                w_txt = getattr(w, "word", "") or ""
                if not w_txt.strip():
                    continue
                w_s = float(getattr(w, "start", cur_end))
                w_e = max(w_s + 0.04, float(getattr(w, "end", w_s + 0.1)))
                w_spk = _lookup_turn_speaker(w_s, w_e, pyannote_turns)
                if cur_words:
                    gap = w_s - cur_end
                    cur_dur = cur_end - cur_start
                    cur_chars = _clean_char_count("".join(cur_words))
                    spk_changed = (
                        pyannote_turns is not None
                        and cur_spk is not None
                        and w_spk is not None
                        and w_spk != cur_spk
                        and cur_chars >= 2
                    )
                    if (
                        spk_changed
                        or (gap >= PAUSE_SPLIT_SEC and cur_chars >= 3)
                        or (cur_dur >= MAX_LINE_SEC and cur_chars >= 6)
                        or cur_chars >= MAX_LINE_CHARS
                    ):
                        flush_line()
                if not cur_words:
                    cur_start = w_s
                    cur_spk = w_spk
                elif cur_spk is None and w_spk is not None:
                    cur_spk = w_spk
                cur_words.append(w_txt)
                cur_end = w_e

                stripped = w_txt.strip()
                cur_dur_now = cur_end - cur_start
                cur_chars_now = _clean_char_count("".join(cur_words))
                if stripped and stripped[-1] in ("。", "！", "？", "!", "?", "…") and cur_chars_now >= 2:
                    flush_line()
                elif stripped and stripped[-1] in ("，", "、", "；", ",") and cur_dur_now >= 1.60 and cur_chars_now >= 8:
                    flush_line()
            flush_line()
        return _merge_orphan_segments(out_segments, pyannote_turns=pyannote_turns)

    def _run_transcribe_call(
        self,
        wav_path: str,
        language: str,
        beam_size: int,
        pyannote_turns: Optional[list[tuple[float, float, str]]] = None,
    ) -> tuple[list[dict], dict]:
        init_prompt = (
            "以下是中文短剧对话，请完整准确地转写每一句话，不要遗漏句尾语气词，并加上标点符号。"
            if language.lower().startswith("zh")
            else None
        )
        segments_iter, info = self.model.transcribe(
            wav_path,
            language=language or None,
            beam_size=max(1, int(beam_size)),
            word_timestamps=True,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 250, "speech_pad_ms": 130},
            condition_on_previous_text=False,
            initial_prompt=init_prompt,
        )
        out_segments = self._split_segments_word_level(
            segments_iter, pyannote_turns=pyannote_turns
        )
        meta = {
            "model": self.model_name,
            "device": self.device_used,
            "language": getattr(info, "language", language),
            "duration_sec": round(float(getattr(info, "duration", 0.0) or 0.0), 2),
        }
        return out_segments, meta

    def transcribe(
        self,
        wav_path: str,
        language: str = "zh",
        beam_size: int = 5,
        pyannote_turns: Optional[list[tuple[float, float, str]]] = None,
    ) -> tuple[list[dict], dict]:
        if not self.ensure_loaded() or self.model is None:
            raise RuntimeError(self.error_msg or "Faster-Whisper is unavailable.")
        try:
            return self._run_transcribe_call(
                wav_path, language, beam_size, pyannote_turns=pyannote_turns
            )
        except Exception:
            if self.device_used == "cuda":
                _clear_cuda_vram()
                if self._reset_to_cpu_fallback():
                    return self._run_transcribe_call(
                        wav_path, language, beam_size, pyannote_turns=pyannote_turns
                    )
            raise


# ======================== PRIMARY DIARIZER & TURN DETECTOR: PYANNOTE COMMUNITY-1 ========================
class LocalPyannoteDiarizer:
    """pyannote/speaker-diarization-community-1"""

    def __init__(self) -> None:
        self.pipeline: Any = None
        self.loaded_token = ""
        self.device_used = ""
        self.error_msg = ""
        self._turns_cache: dict[
            tuple[str, Optional[int], Optional[int]], list[tuple[float, float, str]]
        ] = {}

    def unload(self) -> None:
        if self.pipeline is not None:
            self.pipeline = None
            self.loaded_token = ""
            _clear_cuda_vram()

    def ensure_loaded(self, hf_token: str) -> bool:
        tok = _resolve_hf_token(hf_token)
        if not tok:
            self.error_msg = "Pyannote Community-1 အတွက် HuggingFace Token မထည့်ရသေးပါ။"
            return False

        if self.pipeline is not None and self.loaded_token == tok:
            return True

        try:
            from pyannote.audio import Pipeline
        except Exception as e:
            self.error_msg = f"pyannote.audio မသွင်းရသေးပါ ({e})။"
            print(f"[Pyannote Warn] {self.error_msg}")
            return False

        try:
            print(f"  [Pyannote] Loading {PYANNOTE_MODEL_ID}...")
            try:
                pipe = Pipeline.from_pretrained(PYANNOTE_MODEL_ID, token=tok)
            except TypeError:
                pipe = Pipeline.from_pretrained(PYANNOTE_MODEL_ID, use_auth_token=tok)

            if pipe is None:
                raise RuntimeError(f"HuggingFace repo license မနှိပ်ရသေးပါ ({PYANNOTE_MODEL_ID})။")

            dev = "cuda" if torch.cuda.is_available() else "cpu"
            pipe.to(torch.device(dev))
            self.pipeline = pipe
            self.loaded_token = tok
            self.device_used = dev
            self.error_msg = ""
            print(f"[Pyannote Ready] {PYANNOTE_MODEL_ID} loaded on {dev.upper()}!\n")
            return True
        except Exception as e:
            self.error_msg = str(e)
            print(f"[Pyannote Warn] Failed to load {PYANNOTE_MODEL_ID}: {e}")
            return False

    def _audio_fingerprint(self, mono_16k: np.ndarray) -> str:
        arr = np.ascontiguousarray(mono_16k, dtype=np.float32)
        h = hashlib.sha1()
        h.update(str(arr.size).encode("ascii"))
        # Sample stride 4 for ultra-fast (<5ms) yet unique audio fingerprinting
        h.update(arr[::4].tobytes())
        return h.hexdigest()

    def extract_turns(
        self,
        mono_16k: np.ndarray,
        hf_token: str,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
    ) -> Optional[list[tuple[float, float, str]]]:
        """Returns raw Pyannote speaker turns: [(start_sec, end_sec, speaker_label), ...]."""
        min_s = int(min_speakers) if (min_speakers and min_speakers > 0) else None
        max_s = int(max_speakers) if (max_speakers and max_speakers > 0) else None
        cache_key = (self._audio_fingerprint(mono_16k), min_s, max_s)
        cached = self._turns_cache.get(cache_key)
        if cached is not None:
            print(f"  [Pyannote Cache Hit] Reusing {len(cached)} speaker turns (0.00s)!")
            return list(cached)

        if not self.ensure_loaded(hf_token) or self.pipeline is None:
            return None
        try:
            waveform = torch.from_numpy(np.asarray(mono_16k, dtype=np.float32)).unsqueeze(0)
            audio_input = {"waveform": waveform, "sample_rate": 16000}
            pipe_kwargs: dict[str, Any] = {}
            if min_s is not None:
                pipe_kwargs["min_speakers"] = min_s
            if max_s is not None:
                pipe_kwargs["max_speakers"] = max_s

            output = self.pipeline(audio_input, **pipe_kwargs)
            annotation = getattr(output, "speaker_diarization", output)

            turns: list[tuple[float, float, str]] = []
            for turn, _, speaker in annotation.itertracks(yield_label=True):
                turns.append((float(turn.start), float(turn.end), str(speaker)))
            if turns:
                if len(self._turns_cache) >= 2:
                    self._turns_cache.clear()
                self._turns_cache[cache_key] = list(turns)
                return turns
            return None
        except Exception as e:
            self.error_msg = str(e)
            print(f"[Pyannote Runtime Warn] {e}")
            return None

    def diarize_segments(
        self,
        mono_16k: np.ndarray,
        segments: list[dict],
        hf_token: str,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
    ) -> tuple[Optional[list[int]], Optional[list[str]], Optional[list[tuple[float, float, str]]]]:
        """Returns (cluster_ids, raw_speaker_labels_per_seg, all_pyannote_turns)."""
        turns = self.extract_turns(
            mono_16k, hf_token, min_speakers=min_speakers, max_speakers=max_speakers
        )
        if not turns:
            return None, None, None

        spk_to_id: dict[str, int] = {}
        seg_cids: list[int] = []
        seg_spks: list[str] = []

        for seg in segments:
            s_sec = max(0.0, float(seg.get("start_sec", 0.0)))
            e_sec = max(s_sec + 0.1, float(seg.get("end_sec", s_sec + 1.0)))

            overlap_by_spk: dict[str, float] = {}
            for ts, te, spk in turns:
                ov = min(e_sec, te) - max(s_sec, ts)
                if ov > 0.0:
                    overlap_by_spk[spk] = overlap_by_spk.get(spk, 0.0) + ov

            chosen_spk: Optional[str] = None
            if overlap_by_spk:
                chosen_spk = max(overlap_by_spk, key=overlap_by_spk.get)
            else:
                mid = 0.5 * (s_sec + e_sec)
                best_dist = 999.0
                for ts, te, spk in turns:
                    d = 0.0 if (ts <= mid <= te) else min(abs(mid - ts), abs(mid - te))
                    if d < best_dist:
                        best_dist = d
                        chosen_spk = spk

            if chosen_spk is None:
                cid = seg_cids[-1] if seg_cids else 0
                chosen_spk = seg_spks[-1] if seg_spks else "SPK_0"
            else:
                if chosen_spk not in spk_to_id:
                    spk_to_id[chosen_spk] = len(spk_to_id)
                cid = spk_to_id[chosen_spk]
            seg_cids.append(cid)
            seg_spks.append(chosen_spk)

        return seg_cids, seg_spks, turns


# ======================== HYBRID OMNI ENGINE: MINICPM-O 4.5 (4-BIT BNB) ========================
class MiniCPMO45Reasoner:
    """
    RTX 3060 (12GB VRAM) အတွက် MiniCPM-o 4.5 (4-bit BNB NF4) Omni Engine:
    Mode 1 (Direct ASR + Director): Pyannote/VAD Timestamp Slot တွေကို ယူပြီး
        MiniCPM ကိုယ်တိုင် အသံနားထောင် + ဗီဒီယို/စာတန်းကြည့်ကာ တရုတ်စာတိုက်ရိုက်ဖမ်း + လူခွဲ + စိတ်ထဲကတွေးတာ ခွဲပေးခြင်း။
    Mode 2 (Post-ASR Director): Paraformer/Whisper စာသားတွေကို ဗီဒီယို+အသံကြည့်ပြီး ပြန်စစ်ပြင်ပေးခြင်း။
    """

    def __init__(self) -> None:
        self.model: Any = None
        self.tokenizer: Any = None
        self.processor: Any = None
        self.loaded_id: str = ""
        self.error_msg: str = ""

    def load(self) -> bool:
        if self.model is not None:
            return True

        try:
            from transformers import AutoModel, AutoProcessor, AutoTokenizer, BitsAndBytesConfig
        except Exception as e:
            self.error_msg = f"transformers မသွင်းရသေးပါ ({e})။"
            return False

        load_attempts = [
            ("bnb_prequant", MINICPM_MODEL_ID),
            ("bnb_onthefly", MINICPM_FALLBACK_ID),
        ]

        for mode, mid in load_attempts:
            try:
                print(f"  [MiniCPM-o 4.5] Loading {mid} (mode={mode}, init_tts=False)...")
                tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=True)
                # Verify we load the TRUE multimodal MiniCPMOProcessor (with image_processor).
                # HuggingFace AutoProcessor silently falls back to a plain Tokenizer when
                # preprocessor_config.json is missing (as in ericleigh007 4-bit repo), so we
                # explicitly verify hasattr(cand, "image_processor") and fetch from openbmb/MiniCPM-o-4_5!
                proc = None
                proc_sources = [mid] if mid == MINICPM_FALLBACK_ID else [mid, MINICPM_FALLBACK_ID]
                for proc_src in proc_sources:
                    try:
                        cand = AutoProcessor.from_pretrained(proc_src, trust_remote_code=True)
                        is_omni_proc = (
                            cand is not None
                            and (
                                hasattr(cand, "image_processor")
                                or "minicpmoprocessor" in type(cand).__name__.lower()
                            )
                        )
                        if is_omni_proc:
                            proc = cand
                            if getattr(proc, "tokenizer", None) is not None:
                                tok = proc.tokenizer
                            print(
                                f"  [MiniCPM-o 4.5] Multimodal Processor ready: "
                                f"{type(proc).__name__} (from {proc_src})"
                            )
                            break
                        else:
                            print(
                                f"  [MiniCPM-o 4.5] Skipping plain {type(cand).__name__} from {proc_src} "
                                "(missing preprocessor_config.json) -> trying official repo..."
                            )
                    except Exception as pe:
                        print(f"  [MiniCPM-o 4.5] Processor load skip ({proc_src}): {pe}")
                        proc = None

                common_kwargs: dict[str, Any] = {
                    "trust_remote_code": True,
                    "attn_implementation": "sdpa",
                    "init_vision": True,
                    "init_audio": True,
                    "init_tts": False,
                    "device_map": "auto",
                }
                if mode == "bnb_prequant":
                    mdl = AutoModel.from_pretrained(mid, **common_kwargs)
                else:
                    bnb_cfg = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.bfloat16,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_use_double_quant=True,
                        llm_int8_skip_modules=[
                            "lm_head",
                            "apm",
                            "vpm",
                            "tts",
                            "resampler",
                            "audio_projection_layer",
                            "audio_avg_pooler",
                        ],
                    )
                    mdl = AutoModel.from_pretrained(
                        mid,
                        quantization_config=bnb_cfg,
                        **common_kwargs,
                    )

                # Attach processor & point _name_or_path to official repo if preprocessor_config.json was missing
                if proc is not None:
                    try:
                        if hasattr(mdl, "prepare_processor"):
                            mdl.prepare_processor(processor=proc, tokenizer=tok)
                        else:
                            mdl.processor = proc
                    except Exception:
                        try:
                            mdl.processor = proc
                        except Exception:
                            pass
                if mid != MINICPM_FALLBACK_ID and hasattr(mdl, "config"):
                    try:
                        mdl.config._name_or_path = MINICPM_FALLBACK_ID
                    except Exception:
                        pass

                mdl.eval()
                self.model = mdl
                self.tokenizer = tok
                self.processor = proc
                self.loaded_id = mid
                self.error_msg = ""
                print(f"[MiniCPM-o 4.5 Ready] Loaded {mid} ({mode}) on GPU!\n")
                return True
            except Exception as e:
                self.error_msg = str(e)
                print(f"  [MiniCPM-o 4.5 Warn] Failed ({mode}/{mid}): {e}")
                _clear_cuda_vram()

        self.error_msg = (
            f"MiniCPM-o 4.5 Load မရပါ ({self.error_msg})။ "
            "3060 PC မှာ 'pip install -U bitsandbytes accelerate pillow opencv-python' သွင်းပေးပါ။"
        )
        return False

    def unload(self) -> None:
        if self.model is not None or self.tokenizer is not None or self.processor is not None:
            print("  [VRAM] Unloading MiniCPM-o 4.5 and clearing GPU cache...")
            self.model = None
            self.tokenizer = None
            self.processor = None
            self.loaded_id = ""
            _clear_cuda_vram()

    def _extract_window_frames_and_audio(
        self,
        video_path: Optional[str],
        mono_16k: np.ndarray,
        win_start: float,
        win_end: float,
    ) -> list[Any]:
        contents: list[Any] = []
        cap = None
        PIL_Image = None
        if video_path and Path(video_path).exists():
            try:
                import cv2
                from PIL import Image

                PIL_Image = Image
                cap = cv2.VideoCapture(video_path)
            except Exception as e:
                print(f"  [MiniCPM-o Video Warn] OpenCV/PIL unavailable ({e}) -> audio-only")
                cap = None

        t = win_start
        step = 1.0 / max(0.5, MINICPM_FPS)
        total_samples = mono_16k.size

        try:
            while t < win_end:
                t_next = min(win_end, t + step)
                if cap is not None and PIL_Image is not None:
                    import cv2

                    cap.set(cv2.CAP_PROP_POS_MSEC, (t + 0.5 * (t_next - t)) * 1000.0)
                    ok, bgr = cap.read()
                    if ok and bgr is not None:
                        h, w = bgr.shape[:2]
                        scale = min(1.0, 512.0 / float(max(h, w)))
                        if scale < 1.0:
                            bgr = cv2.resize(
                                bgr,
                                (max(32, int(w * scale)), max(32, int(h * scale))),
                                interpolation=cv2.INTER_AREA,
                            )
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        contents.append(PIL_Image.fromarray(rgb))

                s_i = min(total_samples, max(0, int(round(t * 16000))))
                e_i = min(total_samples, max(s_i + 160, int(round(t_next * 16000))))
                audio_chunk = mono_16k[s_i:e_i].astype(np.float32)
                if audio_chunk.size > 0:
                    contents.append(audio_chunk)

                t = t_next
        finally:
            if cap is not None:
                cap.release()

        return contents

    def _parse_json_array(self, raw_text: str) -> list[dict]:
        txt = (raw_text or "").strip()
        txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()
        m = re.search(r"\[.*\]", txt, flags=re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(0))
                if isinstance(parsed, list):
                    return parsed
            except Exception:
                pass
        # Resilient fallback: recover individual JSON objects if array was truncated or had trailing commas
        items: list[dict] = []
        for obj_m in re.finditer(r"\{[^{}]+\}", txt):
            try:
                obj = json.loads(obj_m.group(0))
                if isinstance(obj, dict) and "id" in obj:
                    items.append(obj)
            except Exception:
                continue
        return items

    def _run_window_chat(self, mm_contents: list[Any], max_new_tokens: int = 2048) -> str:
        msgs = [{"role": "user", "content": mm_contents}]
        chat_kwargs: dict[str, Any] = {
            "msgs": msgs,
            "tokenizer": self.tokenizer,
            "omni_mode": True,
            "use_tts_template": False,
            "enable_thinking": False,
            "do_sample": False,
            "max_new_tokens": max_new_tokens,
        }
        if self.processor is not None:
            chat_kwargs["processor"] = self.processor

        with torch.no_grad():
            try:
                raw_resp = self.model.chat(**chat_kwargs)
            except TypeError:
                chat_kwargs.pop("processor", None)
                try:
                    raw_resp = self.model.chat(**chat_kwargs)
                except TypeError:
                    raw_resp = self.model.chat(
                        msgs=msgs,
                        tokenizer=self.tokenizer,
                        omni_mode=True,
                        do_sample=False,
                        max_new_tokens=max_new_tokens,
                    )
        if isinstance(raw_resp, tuple):
            raw_resp = raw_resp[0]
        return str(raw_resp)

    def _group_windows(self, segments: list[dict]) -> list[list[int]]:
        windows: list[list[int]] = []
        cur_win: list[int] = []
        cur_start = float(segments[0].get("start_sec", 0.0))
        for i, seg in enumerate(segments):
            s_sec = float(seg.get("start_sec", 0.0))
            e_sec = float(seg.get("end_sec", s_sec + 1.0))
            if cur_win and ((e_sec - cur_start) > MINICPM_WINDOW_SEC or len(cur_win) >= 14):
                windows.append(cur_win)
                cur_win = [i]
                cur_start = s_sec
            else:
                cur_win.append(i)
        if cur_win:
            windows.append(cur_win)
        return windows

    def direct_asr_and_analyze_slots(
        self,
        mono_16k: np.ndarray,
        slots: list[dict],
        video_path: Optional[str] = None,
        language: str = "zh",
    ) -> Optional[list[dict]]:
        """
        DIRECT OMNI ASR MODE:
        MiniCPM-o 4.5 listens directly to the audio + reads video/hardsubs for each VAD/Pyannote slot,
        producing accurate transcription + speaker + gender + inner_monologue + noise/BGM filtering in ONE pass!
        """
        if not self.load() or self.model is None:
            return None
        if not slots:
            return []

        windows = self._group_windows(slots)
        results_by_idx: dict[int, dict] = {}
        known_cast_summary = "None yet (assign M1/M2 for males, F1/F2/F3 for females)."
        lang_label = "中文" if (language or "zh").lower().startswith("zh") else "原语言"

        for w_idx, slot_idxs in enumerate(windows):
            w_start = max(0.0, float(slots[slot_idxs[0]]["start_sec"]) - 0.5)
            w_end = float(slots[slot_idxs[-1]]["end_sec"]) + 0.5

            slot_payload = []
            for idx in slot_idxs:
                sl = slots[idx]
                rel_s = max(0.0, float(sl["start_sec"]) - w_start)
                rel_e = max(rel_s + 0.1, float(sl["end_sec"]) - w_start)
                slot_payload.append(
                    {
                        "id": idx,
                        "clip_t": f"{rel_s:.2f}s-{rel_e:.2f}s",
                        "audio_spk": str(sl.get("pyannote_spk", "SPK_0")),
                    }
                )

            prompt = (
                f"你是专业短剧听写与配音导演。上面是 {w_end - w_start:.1f} 秒的视频画面与对应音频（从 0.00s 开始计时）。\n"
                f"请同时听音频并对照画面底部硬字幕（如有），为下面每个时间槽 (clip_t) 完成准确{lang_label}听写与角色分析：\n"
                f"1. text: 逐字准确听写该时间槽内角色实际说出的{lang_label}台词（加标点）。"
                "注意：如果该时间槽只有脚步声、喘息、关门声、笑声、静音或背景歌曲演唱（非角色对白），请将 text 留空 \"\" 并将 is_noise_or_bgm 设为 true。\n"
                "2. speaker: 全剧一致的角色编号（男角 M1/M2/M3，女角 F1/F2/F3/F4），可参考 audio_spk 分组但以真实声音为准。\n"
                "3. gender: 依据实际发声者声线判断 'male' 或 'female'（即使镜头切到听众脸上，也必须按说话人声音判性别）。\n"
                "4. inner_monologue: 画面人物没有张嘴的心里独白/画外旁白设为 true，正常说话设为 false。\n"
                "5. emotion: 从 NEUTRAL, SAD, ANGRY, HAPPY, FEARFUL, SURPRISED, DISGUSTED 中选一个。\n"
                "6. is_noise_or_bgm: 脚步声/杂音/背景歌曲设为 true，正常台词设为 false。\n"
                f"已知角色参考: {known_cast_summary}\n"
                f"时间槽列表:\n{json.dumps(slot_payload, ensure_ascii=False)}\n"
                "只输出严格 JSON 数组，不要解释：\n"
                '[{"id":0,"text":"小鱼儿，要不我还是回我家吧。","speaker":"M1","gender":"male","inner_monologue":false,"is_noise_or_bgm":false,"emotion":"NEUTRAL"}]'
            )

            mm_contents = self._extract_window_frames_and_audio(video_path, mono_16k, w_start, w_end)
            mm_contents.append(prompt)

            print(
                f"  [MiniCPM-o 4.5 Direct ASR] Window {w_idx+1}/{len(windows)} "
                f"({w_start:.1f}s - {w_end:.1f}s | {len(slot_idxs)} slots)..."
            )
            try:
                raw_resp = self._run_window_chat(mm_contents, max_new_tokens=2048)
                parsed_items = self._parse_json_array(raw_resp)
                seen_speakers = set()
                for item in parsed_items:
                    if not isinstance(item, dict) or "id" not in item:
                        continue
                    try:
                        item_id = int(item["id"])
                    except Exception:
                        continue
                    spk = str(item.get("speaker", "")).strip().upper()
                    if spk:
                        seen_speakers.add(spk)
                    results_by_idx[item_id] = item
                if seen_speakers:
                    known_cast_summary = "Previously assigned IDs: " + ", ".join(sorted(seen_speakers))
            except Exception as e:
                import traceback
                tb_tail = " | ".join(traceback.format_exc().strip().splitlines()[-3:])
                print(f"  [MiniCPM-o Direct ASR Window Error] {e} ({tb_tail})")

            _clear_cuda_vram()

        if not results_by_idx:
            return None
        return [results_by_idx.get(i, {}) for i in range(len(slots))]

    def analyze_segments(
        self,
        mono_16k: np.ndarray,
        segments: list[dict],
        video_path: Optional[str] = None,
    ) -> Optional[list[dict]]:
        if not self.load() or self.model is None:
            return None
        n_segs = len(segments)
        if n_segs == 0:
            return []

        windows = self._group_windows(segments)
        results_by_idx: dict[int, dict] = {}
        known_cast_summary = "None yet (assign M1 for main male, F1/F2/F3/F4 for distinct female characters)."

        for w_idx, seg_idxs in enumerate(windows):
            w_start = max(0.0, float(segments[seg_idxs[0]].get("start_sec", 0.0)) - 0.5)
            w_end = float(segments[seg_idxs[-1]].get("end_sec", w_start + 1.0)) + 0.5

            lines_payload = []
            for idx in seg_idxs:
                s = segments[idx]
                rel_s = max(0.0, float(s.get("start_sec", 0.0)) - w_start)
                rel_e = max(rel_s + 0.1, float(s.get("end_sec", 0.0)) - w_start)
                lines_payload.append(
                    {
                        "id": idx,
                        "clip_t": f"{rel_s:.2f}s-{rel_e:.2f}s",
                        "zh": str(s.get("text", "")),
                    }
                )

            prompt = (
                "你是中文短剧配音导演。请同时听音频声音并看视频画面（包括画面底部硬字幕与角色嘴型），为下面每一句台词准确判断：\n"
                "1. speaker: 区分不同声音的角色编号（男主 M1，其他男角 M2/M3；不同女角用 F1/F2/F3/F4，切勿把男女声混淆）。\n"
                "2. gender: 根据真实说话人声线判断 'male' 或 'female'（注意：镜头切到听众反应画面时，仍以实际发声者性别为准）。\n"
                "3. inner_monologue: 角色心里独白/画外旁白（画面人物未张嘴）设为 true，正常说话设为 false。\n"
                "4. is_bgm_singing: 如果该时段只是背景歌曲演唱或脚步杂音而非角色台词，设为 true；正常台词设为 false。\n"
                "5. emotion: 从 NEUTRAL, SAD, ANGRY, HAPPY, FEARFUL, SURPRISED, DISGUSTED 中选一个。\n"
                "6. corrected_zh: 优先对照画面底部中文字幕和音频，修正ASR错别字/漏字/人名；若无误则保持原样。\n"
                f"已知角色参考: {known_cast_summary}\n"
                f"本段台词列表:\n{json.dumps(lines_payload, ensure_ascii=False)}\n"
                "只输出严格JSON数组，不要解释：\n"
                '[{"id":0,"speaker":"M1","gender":"male","inner_monologue":false,"is_bgm_singing":false,"emotion":"NEUTRAL","corrected_zh":"..."}]'
            )

            mm_contents = self._extract_window_frames_and_audio(video_path, mono_16k, w_start, w_end)
            mm_contents.append(prompt)

            print(
                f"  [MiniCPM-o 4.5] Window {w_idx+1}/{len(windows)} "
                f"({w_start:.1f}s - {w_end:.1f}s | {len(seg_idxs)} lines)..."
            )
            try:
                raw_resp = self._run_window_chat(mm_contents, max_new_tokens=1536)
                parsed_items = self._parse_json_array(raw_resp)
                seen_speakers = set()
                for item in parsed_items:
                    if not isinstance(item, dict) or "id" not in item:
                        continue
                    try:
                        item_id = int(item["id"])
                    except Exception:
                        continue
                    spk = str(item.get("speaker", "")).strip().upper()
                    if spk:
                        seen_speakers.add(spk)
                    results_by_idx[item_id] = item
                if seen_speakers:
                    known_cast_summary = "Previously assigned IDs: " + ", ".join(sorted(seen_speakers))
            except Exception as e:
                import traceback
                tb_tail = " | ".join(traceback.format_exc().strip().splitlines()[-3:])
                print(f"  [MiniCPM-o 4.5 Window Error] {e} ({tb_tail})")

            _clear_cuda_vram()

        if not results_by_idx:
            return None
        return [results_by_idx.get(idx, {}) for idx in range(n_segs)]


# ======================== TURN-FIRST CAM++ FALLBACK ========================
def _group_segments_into_turns(
    segments: list[dict],
    seg_embeddings: list[Optional[np.ndarray]],
    f0_list: list[Optional[float]],
    visual_cids: Optional[list[int]] = None,
) -> list[list[int]]:
    n = len(segments)
    if n == 0:
        return []
    turns: list[list[int]] = [[0]]

    def _turn_ref_emb(idxs: list[int]) -> Optional[np.ndarray]:
        vecs = [seg_embeddings[k] for k in idxs if seg_embeddings[k] is not None]
        if not vecs:
            return None
        normed = [v / (float(np.linalg.norm(v)) + 1e-8) for v in vecs]
        c = np.mean(normed, axis=0)
        return (c / (float(np.linalg.norm(c)) + 1e-8)).astype(np.float32)

    for i in range(1, n):
        cur_turn = turns[-1]
        prev_idx = cur_turn[-1]
        gap = float(segments[i].get("start_sec", 0.0)) - float(segments[prev_idx].get("end_sec", 0.0))

        split_turn = False
        if gap > TURN_MAX_GAP_SEC:
            split_turn = True
        else:
            t_emb = _turn_ref_emb(cur_turn)
            sim = _cosine_sim(t_emb, seg_embeddings[i])
            if sim is not None and sim < TURN_CHANGE_SIM_THRESHOLD:
                split_turn = True
            if not split_turn:
                prev_f0s = [f0_list[k] for k in cur_turn if f0_list[k] is not None]
                cur_f0 = f0_list[i]
                if prev_f0s and cur_f0 is not None:
                    med_prev_f0 = float(np.median(prev_f0s))
                    if (med_prev_f0 >= 185.0 and cur_f0 <= 135.0) or (
                        med_prev_f0 <= 135.0 and cur_f0 >= 185.0
                    ):
                        split_turn = True

        if split_turn:
            turns.append([i])
        else:
            cur_turn.append(i)
    return turns


def _cluster_turn_embeddings(
    turn_embeddings: list[Optional[np.ndarray]],
    turn_f0s: list[Optional[float]],
    sim_threshold: float = SPEAKER_SIMILARITY_THRESHOLD,
) -> list[int]:
    n_turns = len(turn_embeddings)
    valid_indices = [i for i, e in enumerate(turn_embeddings) if e is not None]
    if not valid_indices:
        return [0] * n_turns

    norm_vecs: dict[int, np.ndarray] = {}
    for i in valid_indices:
        v = turn_embeddings[i]
        assert v is not None
        norm = float(np.linalg.norm(v)) + 1e-8
        norm_vecs[i] = (v / norm).astype(np.float32)

    clusters: list[list[int]] = [[i] for i in valid_indices]

    def centroid(idxs: list[int]) -> np.ndarray:
        c = np.mean([norm_vecs[k] for k in idxs], axis=0)
        return c / (float(np.linalg.norm(c)) + 1e-8)

    def cluster_f0(idxs: list[int]) -> Optional[float]:
        fs = [turn_f0s[k] for k in idxs if turn_f0s[k] is not None]
        return float(np.median(fs)) if fs else None

    centroids = [centroid(c) for c in clusters]

    while len(clusters) > 1:
        mat = np.stack(centroids, axis=0)
        sim_mat = mat @ mat.T
        np.fill_diagonal(sim_mat, -2.0)
        for a in range(len(clusters)):
            fa = cluster_f0(clusters[a])
            if fa is None:
                continue
            for b in range(a + 1, len(clusters)):
                fb = cluster_f0(clusters[b])
                if fb is None:
                    continue
                if (fa >= 185.0 and fb <= 135.0) or (fa <= 135.0 and fb >= 185.0):
                    sim_mat[a, b] = -2.0
                    sim_mat[b, a] = -2.0

        flat_idx = int(np.argmax(sim_mat))
        ci, cj = divmod(flat_idx, len(clusters))
        if float(sim_mat[ci, cj]) < sim_threshold:
            break
        if ci > cj:
            ci, cj = cj, ci
        clusters[ci].extend(clusters[cj])
        del clusters[cj]
        centroids[ci] = centroid(clusters[ci])
        del centroids[cj]

    if len(clusters) > 1:
        merged_any = True
        while merged_any and len(clusters) > 1:
            merged_any = False
            for idx_s in range(len(clusters) - 1, -1, -1):
                if len(clusters[idx_s]) > 1:
                    continue
                c_small = centroids[idx_s]
                f_small = cluster_f0(clusters[idx_s])
                best_t = -1
                best_sim = -2.0
                for idx_t in range(len(clusters)):
                    if idx_t == idx_s or len(clusters[idx_t]) < 2:
                        continue
                    f_t = cluster_f0(clusters[idx_t])
                    if f_small is not None and f_t is not None:
                        if (f_small >= 185.0 and f_t <= 135.0) or (
                            f_small <= 135.0 and f_t >= 185.0
                        ):
                            continue
                    sim = float(np.dot(c_small, centroids[idx_t]))
                    if sim > best_sim:
                        best_sim = sim
                        best_t = idx_t
                if best_t != -1 and best_sim >= SMALL_CLUSTER_MERGE_THRESHOLD:
                    clusters[best_t].extend(clusters[idx_s])
                    del clusters[idx_s]
                    centroids[best_t] = centroid(clusters[best_t])
                    del centroids[idx_s]
                    merged_any = True
                    break

    labels = [-1] * n_turns
    for cid, members in enumerate(clusters):
        for m_idx in members:
            labels[m_idx] = cid

    for i in range(n_turns):
        if labels[i] == -1:
            labels[i] = labels[i - 1] if (i > 0 and labels[i - 1] != -1) else 0
    return labels


# ======================== SENSEVOICE EMOTION ========================
_SENSEVOICE_EMOTION_RE = re.compile(
    r"<\|(HAPPY|SAD|ANGRY|NEUTRAL|FEARFUL|DISGUSTED|SURPRISED|EMO_UNKNOWN)\|>"
)
_SENSEVOICE_EVENT_RE = re.compile(r"<\|(Laughter|Cry|Crying|Sigh|Cough|Sneeze|Applause)\|>")


def _build_short_emotion_cue(emotion: str, event: str, rel_db: float) -> str:
    is_shout = rel_db >= 3.2
    is_whisper = rel_db <= -4.8
    emo = emotion.upper() if emotion else "NEUTRAL"
    ev = event.lower() if event else ""

    if ev in ("cry", "crying"):
        return "crying, sobbing emotionally" if is_shout else "sad, crying softly"
    if ev == "laughter":
        return "sarcastic mocking laugh" if emo in ("ANGRY", "DISGUSTED") else "happy, laughing warmly"
    if emo == "ANGRY":
        return "furious, shouting angrily" if is_shout else "angry, sharp tone"
    if emo == "SAD":
        return "sad, tearful voice"
    if emo == "FEARFUL":
        return "panicked, fearful trembling voice"
    if emo == "SURPRISED":
        return "shocked, surprised"
    if emo == "DISGUSTED":
        return "cold, sarcastic tone"
    if emo == "HAPPY":
        return "happy, excited"
    if is_shout:
        return "shouting urgently"
    if is_whisper:
        return "whispering softly"
    return ""


class LocalVoiceAnalyzer:
    def __init__(self) -> None:
        self.loaded = False
        self.available = False
        self.error_msg = ""
        self.spk_model: Any = None
        self.emo_model: Any = None

    def unload(self) -> None:
        if self.spk_model is not None or self.emo_model is not None:
            self.spk_model = None
            self.emo_model = None
            self.loaded = False
            self.available = False
            _clear_cuda_vram()

    def _try_load_automodel(
        self, AutoModel: Any, candidates: list[tuple[str, str]], device: str
    ) -> Any:
        last_err = None
        for model_id, hub in candidates:
            try:
                print(f"  [Analyzer] Loading {model_id} (hub={hub}, device={device})...")
                return AutoModel(
                    model=model_id,
                    hub=hub,
                    device=device,
                    disable_update=True,
                )
            except Exception as e:
                last_err = e
        raise RuntimeError(f"Failed to load model candidates: {last_err}")

    def ensure_loaded(self, need_campplus: bool = True) -> bool:
        if self.loaded:
            if need_campplus and self.spk_model is None and self.available:
                self._load_campplus_only()
            return self.available
        self.loaded = True
        if not ENABLE_LOCAL_AI_ANALYZER:
            self.error_msg = "Disabled by config."
            return False

        try:
            from funasr import AutoModel
        except Exception as e:
            self.error_msg = f"FunASR not installed ({e})."
            print(f"[Analyzer Warn] {self.error_msg}")
            return False

        for dev in ([ANALYZER_DEVICE, "cpu"] if ANALYZER_DEVICE != "cpu" else ["cpu"]):
            try:
                self.emo_model = self._try_load_automodel(
                    AutoModel,
                    [("FunAudioLLM/SenseVoiceSmall", "hf"), ("iic/SenseVoiceSmall", "ms")],
                    device=dev,
                )
                if need_campplus:
                    self.spk_model = self._try_load_automodel(
                        AutoModel,
                        [
                            ("funasr/campplus", "hf"),
                            ("iic/speech_campplus_sv_zh-cn_16k-common", "ms"),
                        ],
                        device=dev,
                    )
                self.available = True
                print(
                    f"[Analyzer Ready] SenseVoice (+CAM++={self.spk_model is not None}) on {dev.upper()}!\n"
                )
                return True
            except Exception as e:
                self.error_msg = str(e)
                _clear_cuda_vram()
        return False

    def _load_campplus_only(self) -> None:
        try:
            from funasr import AutoModel

            self.spk_model = self._try_load_automodel(
                AutoModel,
                [
                    ("funasr/campplus", "hf"),
                    ("iic/speech_campplus_sv_zh-cn_16k-common", "ms"),
                ],
                device=ANALYZER_DEVICE,
            )
        except Exception as e:
            print(f"[CAM++ Warn] {e}")

    def extract_embedding(self, wav_path: str) -> Optional[np.ndarray]:
        if self.spk_model is None:
            return None
        try:
            res = self.spk_model.generate(input=wav_path, disable_pbar=True)
            if isinstance(res, list) and res:
                emb = res[0].get("spk_embedding")
                if emb is not None:
                    if hasattr(emb, "detach"):
                        emb = emb.detach().float().cpu().numpy()
                    return np.asarray(emb, dtype=np.float32).reshape(-1)
        except Exception as e:
            print(f"  [CAM++ Warn] {e}")
        return None

    def extract_emotion(self, wav_path: str) -> tuple[str, str]:
        if self.emo_model is None:
            return "NEUTRAL", ""
        try:
            res = self.emo_model.generate(
                input=wav_path,
                language="zh",
                use_itn=False,
                disable_pbar=True,
            )
            if isinstance(res, list) and res:
                raw_txt = str(res[0].get("text", ""))
                m_emo = _SENSEVOICE_EMOTION_RE.search(raw_txt)
                m_ev = _SENSEVOICE_EVENT_RE.search(raw_txt)
                return (m_emo.group(1) if m_emo else "NEUTRAL"), (m_ev.group(1) if m_ev else "")
        except Exception as e:
            print(f"  [SenseVoice Warn] {e}")
        return "NEUTRAL", ""



    def extract_emotions_batch(self, wav_paths: list[str]) -> list[tuple[str, str]]:
        """v12: SenseVoice emotion for many segments per generate()
        call (GPU-batched) instead of one call per segment - the
        per-call overhead was most of analyze's 20-45 min. Falls back
        to per-item calls for any chunk that fails or miscounts."""
        out: list[tuple[str, str]] = []
        if self.emo_model is None:
            return [("NEUTRAL", "")] * len(wav_paths)
        _ANALYZE_PROGRESS.update({"phase": "emotion", "done": 0, "total": len(wav_paths)})
        batch = 32
        for s in range(0, len(wav_paths), batch):
            chunk = wav_paths[s : s + batch]
            try:
                res = self.emo_model.generate(
                    input=chunk,
                    language="zh",
                    use_itn=False,
                    disable_pbar=True,
                )
                if not isinstance(res, list) or len(res) != len(chunk):
                    raise RuntimeError("batch result count mismatch")
                for item in res:
                    raw_txt = str(item.get("text", ""))
                    m_emo = _SENSEVOICE_EMOTION_RE.search(raw_txt)
                    m_ev = _SENSEVOICE_EVENT_RE.search(raw_txt)
                    out.append((
                        m_emo.group(1) if m_emo else "NEUTRAL",
                        m_ev.group(1) if m_ev else "",
                    ))
            except Exception as e:
                print(f"  [SenseVoice Batch Warn] {e} -> per-item fallback")
                for p in chunk:
                    out.append(self.extract_emotion(p))
            _ANALYZE_PROGRESS["done"] = int(_ANALYZE_PROGRESS.get("done") or 0) + len(chunk)
        return out

    def extract_embeddings_batch(self, wav_paths: list[str]) -> list[Optional[np.ndarray]]:
        """v12: CAM++ speaker embeddings batched like
        extract_emotions_batch, with the same per-item fallback."""
        out: list[Optional[np.ndarray]] = []
        if self.spk_model is None:
            return [None] * len(wav_paths)
        _ANALYZE_PROGRESS.update({"phase": "speaker", "done": 0, "total": len(wav_paths)})
        batch = 32
        for s in range(0, len(wav_paths), batch):
            chunk = wav_paths[s : s + batch]
            try:
                res = self.spk_model.generate(input=chunk, disable_pbar=True)
                if not isinstance(res, list) or len(res) != len(chunk):
                    raise RuntimeError("batch result count mismatch")
                for item in res:
                    emb = item.get("spk_embedding")
                    if emb is not None:
                        if hasattr(emb, "detach"):
                            emb = emb.detach().float().cpu().numpy()
                        out.append(np.asarray(emb, dtype=np.float32).reshape(-1))
                    else:
                        out.append(None)
            except Exception as e:
                print(f"  [CAM++ Batch Warn] {e} -> per-item fallback")
                for p in chunk:
                    out.append(self.extract_embedding(p))
            _ANALYZE_PROGRESS["done"] = int(_ANALYZE_PROGRESS.get("done") or 0) + len(chunk)
        return out


# ======================== BOOTSTRAP SERVER ========================
disable_windows_quick_edit()


def _has_module(mod_name: str) -> bool:
    try:
        return importlib.util.find_spec(mod_name) is not None
    except (ModuleNotFoundError, ValueError):
        return False


GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
DETECTED_LORA = find_burmese_lora_path()
HAS_FUNASR = _has_module("funasr")
HAS_PYANNOTE = _has_module("pyannote.audio")
HAS_TRANSFORMERS = _has_module("transformers")
HAS_BITSANDBYTES = _has_module("bitsandbytes")

print("==========================================================")
print(f"  Loading Hybrid Dubbing GPU Server on: {GPU_NAME}")
print(f"  Base Model Source       : {MODEL_PATH}")
print(f"  Burmese LoRA Weights    : {DETECTED_LORA if DETECTED_LORA else 'None'}")
print(f"  FunASR (Paraformer-ZH)  : {'Installed' if HAS_FUNASR else 'Not installed'}")
print(f"  Pyannote Community-1    : {'Installed' if HAS_PYANNOTE else 'Not installed'}")
print(f"  BitsAndBytes (4-bit)    : {'Installed' if HAS_BITSANDBYTES else 'Not installed'}")
print(f"  MiniCPM-o 4.5 (4-bit)   : {MINICPM_MODEL_ID} (Direct Omni ASR + On-Demand VRAM Swap)")
print("==========================================================")

VOXCPM_LAZY_LOAD = os.environ.get("VOXCPM_LAZY_LOAD", "1").strip().lower() in (
    "1", "true", "yes", "on"
)

_GEN_LOCK = threading.Lock()
_VOXCPM = VoxCPMManager(MODEL_PATH, DETECTED_LORA)
if not VOXCPM_LAZY_LOAD:
    _VOXCPM.ensure_loaded()
_PARAFORMER = LocalParaformerTranscriber()
_WHISPER = LocalWhisperTranscriber()
_PYANNOTE = LocalPyannoteDiarizer()
_ANALYZER = LocalVoiceAnalyzer()
_MINICPM = MiniCPMO45Reasoner()
_VISUAL_DIRECTOR = (
    VisualActiveSpeakerDirector() if VisualActiveSpeakerDirector is not None else None
)


def _free_vram_for_minicpm() -> None:
    _VOXCPM.unload()
    _PARAFORMER.unload()
    _WHISPER.unload()
    _PYANNOTE.unload()
    _ANALYZER.unload()
    _clear_cuda_vram()


if VOXCPM_LAZY_LOAD:
    print(
        f"[Ready] Single-PC Fast Boot (VoxCPM2 loads on-demand at TTS step) | "
        f"Listening on http://{HOST}:{PORT}\n"
    )
else:
    print(
        f"[Ready] VoxCPM2 Loaded! Sample Rate = {_VOXCPM.sample_rate} Hz | "
        f"Listening on http://{HOST}:{PORT}\n"
    )

app = FastAPI(title="VoxCPM2 + MiniCPM-o 4.5 Direct Omni ASR + Pyannote Community-1 GPU Server")

# v9 hybrid: optional shared-token auth. When DUB_SERVER_TOKEN is set
# (VPS deployment), every endpoint except /health requires the
# X-Dub-Token header. Unset (local PC) = no auth, exactly as before.
_SERVER_TOKEN = os.environ.get("DUB_SERVER_TOKEN", "").strip()


@app.middleware("http")
async def _token_auth(request, call_next):
    if _SERVER_TOKEN and request.url.path != "/health":
        if request.headers.get("x-dub-token") != _SERVER_TOKEN:
            return JSONResponse(status_code=401, content={"detail": "invalid or missing X-Dub-Token"})
    return await call_next(request)


# ======================== SYNC WORKERS ========================
def _transcribe_omni_minicpm_sync(
    vocals_bytes: bytes,
    video_bytes: Optional[bytes],
    language: str,
    hf_token: str,
    min_speakers: int = 0,
    max_speakers: int = 0,
) -> dict:
    """
    END-TO-END ONE-PASS OMNI PIPELINE:
    1) Pyannote Community-1 extracts exact speaker turns & overlap regions (or Energy VAD fallback)
    2) Free VRAM -> Load MiniCPM-o 4.5 (4-bit BNB)
    3) MiniCPM-o 4.5 directly transcribes audio + hardsubs, assigns M1/F1, detects inner monologue & drops noise/BGM
    4) Attaches strict single-speaker Voice-Ref purity & clean sub-span metadata (`has_overlap`, `clean_ref_start`, `clean_ref_end`, `ref_purity_score`)
    5) Immediately unloads MiniCPM-o 4.5 so RTX 3060 VRAM is 100% ready for VoxCPM2
    """
    with _GEN_LOCK:
        t0 = time.time()
        raw_audio, orig_sr = sf.read(
            io.BytesIO(vocals_bytes), dtype="float32", always_2d=True
        )
        mono_16k = _resample_mono_16k(raw_audio, orig_sr)
        audio_dur = mono_16k.size / 16000.0

        # Step 1: Extract exact speaker-aware timestamp slots via Pyannote Community-1
        _MINICPM.unload()
        pyannote_turns = _PYANNOTE.extract_turns(
            mono_16k,
            hf_token,
            min_speakers=min_speakers or None,
            max_speakers=max_speakers or None,
        )
        slots = _build_omni_slots_from_pyannote_turns(mono_16k, pyannote_turns or [])
        if not slots:
            return {
                "status": "ok",
                "model": "minicpm-o-4.5-omni-asr",
                "device": "cuda",
                "language": language,
                "duration_sec": round(audio_dur, 2),
                "elapsed_sec": round(time.time() - t0, 2),
                "num_speakers": 0,
                "segments": [],
            }

        # Step 2: Free ALL GPU models -> Run MiniCPM-o 4.5 Direct ASR + Speaker Director
        _free_vram_for_minicpm()

        with tempfile.TemporaryDirectory() as tmp:
            vpath_str: Optional[str] = None
            if video_bytes and len(video_bytes) > 1000:
                vp = Path(tmp) / "proxy.mp4"
                vp.write_bytes(video_bytes)
                vpath_str = str(vp)

            try:
                omni_items = _MINICPM.direct_asr_and_analyze_slots(
                    mono_16k, slots, video_path=vpath_str, language=language
                )
            finally:
                _MINICPM.unload()

        if not omni_items:
            raise RuntimeError(_MINICPM.error_msg or "MiniCPM-o 4.5 Direct ASR returned empty output.")

        # Step 3: Assemble verified segments with Pitch Lock & Single-Speaker Ref Purity
        spk_to_cid: dict[str, int] = {}
        gender_slots: dict[str, dict[str, int]] = {"female": {}, "male": {}}
        db_list: list[float] = []
        f0_list: list[Optional[float]] = []
        clips_list: list[np.ndarray] = []

        for sl in slots:
            s_i = min(mono_16k.size, int(round(sl["start_sec"] * 16000)))
            e_i = min(mono_16k.size, int(round(sl["end_sec"] * 16000)))
            clip = mono_16k[s_i:e_i]
            clips_list.append(clip)
            f0_list.append(_estimate_pitch_f0_hz(clip, 16000))
            db_list.append(_measure_active_db(clip, 16000))

        valid_dbs = [d for d in db_list if d > -55.0]
        global_db = float(np.median(valid_dbs)) if valid_dbs else -24.0

        final_segments: list[dict] = []
        dropped_noise = 0

        for i, sl in enumerate(slots):
            item = omni_items[i] if i < len(omni_items) else {}
            txt = str(item.get("text", "")).strip()
            is_noise = bool(item.get("is_noise_or_bgm", False))
            if is_noise or not txt or _clean_char_count(txt) == 0:
                dropped_noise += 1
                continue

            f0 = f0_list[i]
            g_model = str(item.get("gender", "")).strip().lower()
            g_raw = g_model
            if g_raw not in ("male", "female"):
                g_raw = "female" if (f0 is not None and f0 >= FEMALE_F0_THRESHOLD_HZ) else "male"

            # Acoustic F0 sanity lock prevents listener-reaction gender flips
            gender_flipped = False
            if f0 is not None and f0 <= STRONG_MALE_F0_MAX_HZ:
                if g_raw != "male":
                    gender_flipped = True
                g_raw = "male"
            elif f0 is not None and f0 >= STRONG_FEMALE_F0_MIN_HZ:
                if g_raw != "female":
                    gender_flipped = True
                g_raw = "female"

            spk_label = str(item.get("speaker", "")).strip().upper()
            if not spk_label or (g_raw == "male" and spk_label.startswith("F")) or (
                g_raw == "female" and spk_label.startswith("M")
            ):
                spk_label = "F1" if g_raw == "female" else "M1"

            if spk_label not in spk_to_cid:
                spk_to_cid[spk_label] = len(spk_to_cid)
            cid = spk_to_cid[spk_label]

            if spk_label not in gender_slots[g_raw]:
                gender_slots[g_raw][spk_label] = (len(gender_slots[g_raw]) % 5) + 1
            slot_num = gender_slots[g_raw][spk_label]

            med_f0 = f0 if f0 is not None else (210.0 if g_raw == "female" else 125.0)
            if g_raw == "female":
                vsize = "deep" if med_f0 < 192.0 else ("high" if med_f0 > 248.0 else "normal")
            else:
                vsize = "deep" if med_f0 < 118.0 else ("high" if med_f0 > 148.0 else "normal")

            emo = str(item.get("emotion", "NEUTRAL")).strip().upper() or "NEUTRAL"
            is_mono = bool(item.get("inner_monologue", False))
            rel_db = db_list[i] - global_db

            ref_info = _compute_single_speaker_ref_info(
                float(sl["start_sec"]),
                float(sl["end_sec"]),
                sl.get("pyannote_spk"),
                pyannote_turns,
                clips_list[i],
                is_inner_monologue=is_mono,
                expected_gender=g_raw,
                cluster_med_f0=med_f0,
                force_reject_ref=gender_flipped,
            )

            final_segments.append(
                {
                    "index": len(final_segments) + 1,
                    "start_sec": float(sl["start_sec"]),
                    "end_sec": float(sl["end_sec"]),
                    "text": txt,
                    "cluster_id": int(cid),
                    "speaker_label": spk_label,
                    "gender": g_raw,
                    "voice_size": vsize,
                    "speaker_slot": int(slot_num),
                    "median_f0_hz": round(med_f0, 1),
                    "line_f0_hz": round(f0, 1) if f0 is not None else None,
                    "emotion": emo,
                    "rel_db": round(rel_db, 2),
                    "acting_prompt": _build_short_emotion_cue(emo, "", rel_db),
                    "is_inner_monologue": is_mono,
                    "ai_cast_locked": True,
                    "used_minicpm": True,
                    "f0_gender_confident": True,
                    **ref_info,
                }
            )

        elapsed = time.time() - t0
        print(
            f"[MiniCPM Direct Omni ASR Done {elapsed:.2f}s] {len(final_segments)} clean lines "
            f"(dropped {dropped_noise} noise/BGM slots) | speakers={len(spk_to_cid)} | "
            f"monologues={sum(1 for x in final_segments if x['is_inner_monologue'])}"
        )
        return {
            "status": "ok",
            "model": "minicpm-o-4.5-omni-asr",
            "method": "Pyannote VAD + MiniCPM-o 4.5 Direct Omni ASR",
            "device": "cuda",
            "language": language,
            "duration_sec": round(audio_dur, 2),
            "elapsed_sec": round(elapsed, 2),
            "num_speakers": len(spk_to_cid),
            "segments": final_segments,
        }


def _transcribe_zh_sync(
    vocals_bytes: bytes,
    language: str,
    beam_size: int,
    asr_engine: str,
    video_bytes: Optional[bytes] = None,
    hf_token: str = "",
) -> dict:
    req_engine = (asr_engine or "paraformer").strip().lower()
    if req_engine in ("minicpm", "minicpm_o", "omni"):
        try:
            return _transcribe_omni_minicpm_sync(
                vocals_bytes, video_bytes, language, hf_token
            )
        except Exception as omni_err:
            print(f"  [MiniCPM Direct ASR Fallback -> Paraformer-ZH] {omni_err}")
            req_engine = "paraformer"

    with _GEN_LOCK:
        _MINICPM.unload()
        t0 = time.time()
        raw_audio, orig_sr = sf.read(
            io.BytesIO(vocals_bytes), dtype="float32", always_2d=True
        )
        mono_16k = _resample_mono_16k(raw_audio, orig_sr)
        audio_dur = mono_16k.size / 16000.0

        pyannote_turns: Optional[list[tuple[float, float, str]]] = None
        if ENABLE_PYANNOTE_SPEAKER_SPLIT:
            try:
                pyannote_turns = _PYANNOTE.extract_turns(mono_16k, hf_token)
            except Exception as py_err:
                print(f"  [ASR Speaker-Split Warn] Pyannote skipped ({py_err})")
                pyannote_turns = None

        with tempfile.TemporaryDirectory() as tmp:
            wav_16k = Path(tmp) / "input_16k.wav"
            sf.write(str(wav_16k), mono_16k, 16000, subtype="PCM_16")

            segments: list[dict] = []
            meta: dict[str, Any] = {}

            if req_engine == "paraformer" and language.lower().startswith("zh"):
                try:
                    segments, meta = _PARAFORMER.transcribe(
                        str(wav_16k), audio_dur, pyannote_turns=pyannote_turns
                    )
                except Exception as pf_err:
                    print(f"  [Paraformer Fallback -> Whisper] {pf_err}")
                    segments, meta = _WHISPER.transcribe(
                        str(wav_16k),
                        language=language,
                        beam_size=beam_size,
                        pyannote_turns=pyannote_turns,
                    )
            else:
                segments, meta = _WHISPER.transcribe(
                    str(wav_16k),
                    language=language,
                    beam_size=beam_size,
                    pyannote_turns=pyannote_turns,
                )

        _clear_cuda_vram()
        elapsed = time.time() - t0
        print(
            f"[ASR Done {elapsed:.2f}s] model={meta['model']} ({meta['device']}) "
            f"| {len(segments)} clean lines | audio={meta['duration_sec']}s"
        )
        return {
            "status": "ok",
            "model": meta["model"],
            "device": meta["device"],
            "language": meta["language"],
            "duration_sec": meta["duration_sec"],
            "elapsed_sec": round(elapsed, 2),
            "segments": segments,
        }


def _analyze_with_minicpm_sync(
    mono_16k: np.ndarray,
    segments: list[dict],
    video_bytes: Optional[bytes],
    f0_list: list[Optional[float]],
    db_list: list[float],
    seg_clips: list[np.ndarray],
    pyannote_turns: Optional[list[tuple[float, float, str]]] = None,
    pyannote_spks: Optional[list[str]] = None,
) -> Optional[dict]:
    t0 = time.time()
    _free_vram_for_minicpm()

    with tempfile.TemporaryDirectory() as tmp:
        vpath_str: Optional[str] = None
        if video_bytes and len(video_bytes) > 1000:
            vp = Path(tmp) / "proxy.mp4"
            vp.write_bytes(video_bytes)
            vpath_str = str(vp)

        try:
            raw_items = _MINICPM.analyze_segments(mono_16k, segments, video_path=vpath_str)
        finally:
            _MINICPM.unload()

    if not raw_items:
        return None

    spk_to_cid: dict[str, int] = {}
    gender_slots: dict[str, dict[str, int]] = {"female": {}, "male": {}}
    valid_dbs = [d for d in db_list if d > -55.0]
    global_db = float(np.median(valid_dbs)) if valid_dbs else -24.0

    analyzed_lines: list[dict] = []
    for i, seg in enumerate(segments):
        item = raw_items[i] if i < len(raw_items) else {}
        f0 = f0_list[i]

        g_raw = str(item.get("gender", "")).strip().lower()
        if g_raw not in ("male", "female"):
            g_raw = "female" if (f0 is not None and f0 >= FEMALE_F0_THRESHOLD_HZ) else "male"

        gender_flipped = False
        if f0 is not None and f0 <= STRONG_MALE_F0_MAX_HZ:
            if g_raw != "male":
                gender_flipped = True
            g_raw = "male"
        elif f0 is not None and f0 >= STRONG_FEMALE_F0_MIN_HZ:
            if g_raw != "female":
                gender_flipped = True
            g_raw = "female"

        spk_label = str(item.get("speaker", "")).strip().upper()
        if not spk_label or (g_raw == "male" and spk_label.startswith("F")) or (
            g_raw == "female" and spk_label.startswith("M")
        ):
            spk_label = "F1" if g_raw == "female" else "M1"

        if spk_label not in spk_to_cid:
            spk_to_cid[spk_label] = len(spk_to_cid)
        cid = spk_to_cid[spk_label]

        if spk_label not in gender_slots[g_raw]:
            gender_slots[g_raw][spk_label] = (len(gender_slots[g_raw]) % 5) + 1
        slot = gender_slots[g_raw][spk_label]

        med_f0 = f0 if f0 is not None else (210.0 if g_raw == "female" else 125.0)
        if g_raw == "female":
            vsize = "deep" if med_f0 < 192.0 else ("high" if med_f0 > 248.0 else "normal")
        else:
            vsize = "deep" if med_f0 < 118.0 else ("high" if med_f0 > 148.0 else "normal")

        emo = str(item.get("emotion", "NEUTRAL")).strip().upper() or "NEUTRAL"
        is_monologue = bool(item.get("inner_monologue", False))
        is_bgm_singing = bool(item.get("is_bgm_singing", False))
        corrected_zh = str(item.get("corrected_zh", "")).strip() or str(seg.get("text", ""))
        rel_db = db_list[i] - global_db
        acting_prompt = _build_short_emotion_cue(emo, "", rel_db)

        chosen_py_spk = pyannote_spks[i] if (pyannote_spks and i < len(pyannote_spks)) else None
        ref_info = _compute_single_speaker_ref_info(
            float(seg.get("start_sec", 0.0)),
            float(seg.get("end_sec", 0.0)),
            chosen_py_spk,
            pyannote_turns,
            seg_clips[i],
            is_inner_monologue=is_monologue,
            expected_gender=g_raw,
            cluster_med_f0=med_f0,
            force_reject_ref=gender_flipped,
        )

        analyzed_lines.append(
            {
                "index": i,
                "cluster_id": int(cid),
                "speaker_label": spk_label,
                "gender": g_raw,
                "voice_size": vsize,
                "speaker_slot": int(slot),
                "median_f0_hz": round(med_f0, 1),
                "line_f0_hz": round(f0, 1) if f0 is not None else None,
                "emotion": emo,
                "event": "",
                "rel_db": round(rel_db, 2),
                "acting_prompt": acting_prompt,
                "is_inner_monologue": is_monologue,
                "is_bgm_singing": is_bgm_singing,
                "corrected_text": corrected_zh,
                **ref_info,
            }
        )

    print(
        f"[MiniCPM-o 4.5 Done {time.time() - t0:.2f}s] "
        f"{len(segments)} lines -> {len(spk_to_cid)} speakers | "
        f"monologues={sum(1 for x in analyzed_lines if x['is_inner_monologue'])} | "
        f"bgm_singing={sum(1 for x in analyzed_lines if x['is_bgm_singing'])}"
    )
    return {
        "status": "ok",
        "method": "MiniCPM-o 4.5 (4-bit Omni Video+Audio+Hardsub Reasoning)",
        "num_speakers": len(spk_to_cid),
        "lines": analyzed_lines,
    }


# v14: live progress of the currently running analyze job; dub_all
# polls it so the user watches VPS work instead of a frozen window.
_ANALYZE_PROGRESS: dict = {"active": False, "phase": "", "done": 0, "total": 0}


def _analyze_vocals_sync(
    vocals_bytes: bytes,
    segments: list[dict],
    video_bytes: Optional[bytes] = None,
    diarizer_engine: str = "pyannote",
    hf_token: str = "",
    min_speakers: int = 0,
    max_speakers: int = 0,
) -> dict:
    with _GEN_LOCK:
        t0 = time.time()
        req_diarizer = (diarizer_engine or "pyannote").strip().lower()

        raw_audio, orig_sr = sf.read(
            io.BytesIO(vocals_bytes), dtype="float32", always_2d=True
        )
        mono_16k = _resample_mono_16k(raw_audio, orig_sr)
        total_len = mono_16k.size

        f0_list: list[Optional[float]] = []
        pitch_details: list[dict[str, Any]] = []
        db_list: list[float] = []
        durs: list[float] = []
        seg_clips: list[np.ndarray] = []
        _ANALYZE_PROGRESS.update(
            {"active": True, "phase": "pitch", "done": 0, "total": len(segments)}
        )
        for _seg_i, seg in enumerate(segments):
            _ANALYZE_PROGRESS["done"] = _seg_i + 1
            s_sec = max(0.0, float(seg.get("start_sec", 0.0)))
            e_sec = max(s_sec + 0.1, float(seg.get("end_sec", s_sec + 1.0)))
            durs.append(e_sec - s_sec)
            s_idx = min(total_len, int(round(s_sec * 16000)))
            e_idx = min(total_len, int(round(e_sec * 16000)))
            clip = mono_16k[s_idx:e_idx]
            seg_clips.append(clip)
            p_det = _estimate_pitch_detailed_hz(clip, 16000)
            pitch_details.append(p_det)
            f0_list.append(p_det["med_f0"])
            db_list.append(_measure_active_db(clip, 16000))

        _ANALYZE_PROGRESS.update({"phase": "diarize"})
        # Run lightweight Pyannote turn check first so overlap info is available for BOTH MiniCPM and Pyannote
        pyannote_cids, pyannote_spks, pyannote_turns = _PYANNOTE.diarize_segments(
            mono_16k,
            segments,
            hf_token,
            min_speakers=min_speakers or None,
            max_speakers=max_speakers or None,
        )

        # Path A: MiniCPM-o 4.5 Hybrid Omni Reasoning
        if req_diarizer in ("minicpm", "minicpm_o", "omni"):
            omni_res = _analyze_with_minicpm_sync(
                mono_16k,
                segments,
                video_bytes,
                f0_list,
                db_list,
                seg_clips,
                pyannote_turns=pyannote_turns,
                pyannote_spks=pyannote_spks,
            )
            if omni_res is not None:
                return omni_res
            print(f"  [MiniCPM-o Fallback -> Pyannote Community-1] {_MINICPM.error_msg}")
            req_diarizer = "pyannote"

        # Path B: Pyannote Community-1 (Audio-Pure Diarization + Per-Line Pitch Gender Lock)
        if req_diarizer != "pyannote":
            pyannote_cids = None
        elif pyannote_cids is None:
            print(f"  [Pyannote Fallback -> Turn-First CAM++] {_PYANNOTE.error_msg}")

        need_campplus = pyannote_cids is None
        ai_ok = _ANALYZER.ensure_loaded(need_campplus=need_campplus)

        seg_embeddings: list[Optional[np.ndarray]] = []
        emo_list: list[tuple[str, str]] = []

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # v12: write the segment clips first, then run SenseVoice
            # (+ CAM++ when needed) in GPU batches of 32 instead of
            # one generate() call per segment. Same inputs, same
            # outputs - just far fewer per-call overheads.
            seg_wav_paths: dict[int, str] = {}
            for idx, clip in enumerate(seg_clips):
                if ai_ok and clip.size >= int(0.30 * 16000):
                    c_save = clip[: int(12.0 * 16000)]
                    seg_wav = tmp_dir / f"seg_{idx:04d}.wav"
                    sf.write(str(seg_wav), c_save, 16000, subtype="PCM_16")
                    seg_wav_paths[idx] = str(seg_wav)
            emo_map: dict[int, tuple[str, str]] = {}
            emb_map: dict[int, Optional[np.ndarray]] = {}
            if seg_wav_paths:
                ordered_idx = sorted(seg_wav_paths)
                ordered_paths = [seg_wav_paths[k] for k in ordered_idx]
                emos = _ANALYZER.extract_emotions_batch(ordered_paths)
                emo_map = {k: emos[j] for j, k in enumerate(ordered_idx)}
                if need_campplus:
                    embs = _ANALYZER.extract_embeddings_batch(ordered_paths)
                    emb_map = {k: embs[j] for j, k in enumerate(ordered_idx)}
            for idx in range(len(seg_clips)):
                seg_embeddings.append(emb_map.get(idx) if need_campplus else None)
                emo_list.append(emo_map.get(idx, ("NEUTRAL", "")))

            visual_res = None
            if _VISUAL_DIRECTOR is not None and video_bytes and len(video_bytes) > 1000:
                try:
                    vpath = tmp_dir / "proxy.mp4"
                    vpath.write_bytes(video_bytes)
                    visual_res = _VISUAL_DIRECTOR.analyze_video_segments(
                        str(vpath), mono_16k, segments, seg_embeddings
                    )
                except Exception as vis_err:
                    print(f"  [Visual Director Warn] {vis_err}")
                    visual_res = None

            visual_cids: Optional[list[int]] = (
                visual_res["cluster_ids"] if visual_res is not None else None
            )
            visual_genders_raw: dict[int, Optional[str]] = (
                visual_res.get("cluster_genders", {}) if visual_res is not None else {}
            )

            visual_genders: dict[int, Optional[str]] = {}

            if pyannote_cids is not None:
                cluster_ids = list(pyannote_cids)
                method_used = "Pyannote Community-1 + PitchLock + SenseVoice"
                if visual_cids is not None:
                    vg_map: dict[int, list[str]] = {}
                    for k, cid in enumerate(cluster_ids):
                        vg = visual_genders_raw.get(visual_cids[k])
                        if vg in ("male", "female"):
                            vg_map.setdefault(cid, []).append(vg)
                    for cid, votes in vg_map.items():
                        visual_genders[cid] = (
                            "female" if votes.count("female") >= votes.count("male") else "male"
                        )
            else:
                turns = _group_segments_into_turns(
                    segments, seg_embeddings, f0_list, visual_cids=None
                )
                turn_embeddings: list[Optional[np.ndarray]] = []
                turn_f0s: list[Optional[float]] = []
                turn_v_genders: list[Optional[str]] = []

                for t_idx, seg_idxs in enumerate(turns):
                    t_f0_vals = [f0_list[k] for k in seg_idxs if f0_list[k] is not None]
                    turn_f0s.append(float(np.median(t_f0_vals)) if t_f0_vals else None)

                    vg_votes: list[str] = []
                    if visual_cids is not None:
                        for k in seg_idxs:
                            vg = visual_genders_raw.get(visual_cids[k])
                            if vg in ("male", "female"):
                                vg_votes.append(vg)
                    turn_v_genders.append(
                        ("female" if vg_votes.count("female") >= vg_votes.count("male") else "male")
                        if vg_votes
                        else None
                    )

                    if ai_ok and _ANALYZER.spk_model is not None:
                        cat_audio = (
                            np.concatenate(
                                [seg_clips[k] for k in seg_idxs if seg_clips[k].size > 0], axis=0
                            )
                            if any(seg_clips[k].size > 0 for k in seg_idxs)
                            else np.zeros(0, dtype=np.float32)
                        )
                        t_emb = None
                        if cat_audio.size >= int(0.35 * 16000):
                            t_wav = tmp_dir / f"turn_{t_idx:04d}.wav"
                            sf.write(str(t_wav), cat_audio[: int(12.0 * 16000)], 16000, subtype="PCM_16")
                            t_emb = _ANALYZER.extract_embedding(str(t_wav))
                        if t_emb is None:
                            valid_se = [seg_embeddings[k] for k in seg_idxs if seg_embeddings[k] is not None]
                            if valid_se:
                                t_emb = np.mean(valid_se, axis=0).astype(np.float32)
                        turn_embeddings.append(t_emb)
                    else:
                        turn_embeddings.append(None)

                if ai_ok and any(e is not None for e in turn_embeddings):
                    turn_cids = _cluster_turn_embeddings(
                        turn_embeddings, turn_f0s, SPEAKER_SIMILARITY_THRESHOLD
                    )
                    method_used = "Turn-First (CAM++ + PitchLock + SenseVoice)"
                else:
                    turn_cids = [
                        (1 if (tf0 is not None and tf0 >= FEMALE_F0_THRESHOLD_HZ) else 0)
                        for tf0 in turn_f0s
                    ]
                    method_used = "Turn-First (Pitch Fallback)"

                cluster_ids = [0] * len(segments)
                cluster_vg_votes: dict[int, list[str]] = {}
                for t_idx, seg_idxs in enumerate(turns):
                    cid = int(turn_cids[t_idx])
                    vg = turn_v_genders[t_idx]
                    if vg in ("male", "female"):
                        cluster_vg_votes.setdefault(cid, []).append(vg)
                    for k in seg_idxs:
                        cluster_ids[k] = cid
                for cid, votes in cluster_vg_votes.items():
                    visual_genders[cid] = (
                        "female" if votes.count("female") >= votes.count("male") else "male"
                    )

        cluster_members: dict[int, list[int]] = {}
        for i, cid in enumerate(cluster_ids):
            cluster_members.setdefault(cid, []).append(i)

        cluster_stats: list[tuple[int, float, float]] = []
        for cid, idxs in cluster_members.items():
            total_dur = sum(durs[i] for i in idxs)
            f0s = [f0_list[i] for i in idxs if f0_list[i] is not None]
            med_f0 = float(np.median(f0s)) if f0s else 185.0
            cluster_stats.append((cid, total_dur, med_f0))

        cluster_stats.sort(key=lambda x: x[1], reverse=True)

        gender_counters: dict[str, int] = {"female": 0, "male": 0}
        cluster_profile: dict[int, tuple[str, str, int, float]] = {}
        for cid, _tot_dur, med_f0 in cluster_stats:
            v_gender = visual_genders.get(cid)
            # Acoustic certainty first: never let listener-reaction camera face flip a <=158Hz male into female!
            if med_f0 >= VISUAL_OVERRIDE_FEMALE_MIN_HZ:
                is_female = True
            elif med_f0 <= VISUAL_OVERRIDE_MALE_MAX_HZ:
                is_female = False
            elif v_gender in ("male", "female"):
                is_female = v_gender == "female"
            else:
                is_female = med_f0 >= FEMALE_F0_THRESHOLD_HZ

            if is_female:
                gender = "female"
                vsize = "deep" if med_f0 < 192.0 else ("high" if med_f0 > 248.0 else "normal")
            else:
                gender = "male"
                vsize = "deep" if med_f0 < 118.0 else ("high" if med_f0 > 148.0 else "normal")

            slot = (gender_counters[gender] % 5) + 1
            gender_counters[gender] += 1
            cluster_profile[cid] = (gender, vsize, slot, med_f0)

        valid_dbs = [d for d in db_list if d > -55.0]
        global_db = float(np.median(valid_dbs)) if valid_dbs else -24.0
        cluster_base_db: dict[int, float] = {}
        for cid, idxs in cluster_members.items():
            cdbs = [db_list[i] for i in idxs if db_list[i] > -55.0]
            cluster_base_db[cid] = float(np.median(cdbs)) if len(cdbs) >= 2 else global_db

        pitch_rescued = 0
        ref_gender_blocked = 0
        analyzed_lines: list[dict] = []
        for i in range(len(segments)):
            cid = cluster_ids[i]
            gender, vsize, slot, med_f0 = cluster_profile[cid]
            line_f0 = f0_list[i]
            p_det = pitch_details[i]
            n_v = p_det["n_voiced"]
            p25 = p_det["p25_hz"]
            p75 = p_det["p75_hz"]
            line_was_rescued = False

            if line_f0 is not None and n_v >= 5 and p25 is not None and p75 is not None:
                if (
                    gender == "female"
                    and line_f0 <= STRONG_MALE_F0_MAX_HZ
                    and p75 <= 165.0
                ):
                    gender = "male"
                    slot = 1
                    vsize = "deep" if line_f0 < 118.0 else "normal"
                    pitch_rescued += 1
                    line_was_rescued = True
                elif (
                    gender == "male"
                    and line_f0 >= STRONG_FEMALE_F0_MIN_HZ
                    and p25 >= 182.0
                ):
                    gender = "female"
                    slot = 1
                    vsize = "high" if line_f0 > 248.0 else "normal"
                    pitch_rescued += 1
                    line_was_rescued = True

            emo, ev = emo_list[i]
            rel_db = db_list[i] - cluster_base_db.get(cid, global_db)
            acting_prompt = _build_short_emotion_cue(emo, ev, rel_db)

            chosen_py_spk = pyannote_spks[i] if (pyannote_spks and i < len(pyannote_spks)) else None
            ref_info = _compute_single_speaker_ref_info(
                float(segments[i].get("start_sec", 0.0)),
                float(segments[i].get("end_sec", 0.0)),
                chosen_py_spk,
                pyannote_turns,
                seg_clips[i],
                is_inner_monologue=False,
                expected_gender=gender,
                cluster_med_f0=med_f0,
                force_reject_ref=line_was_rescued,
            )
            if ref_info.get("ref_gender_mismatch"):
                ref_gender_blocked += 1

            analyzed_lines.append(
                {
                    "index": i,
                    "cluster_id": int(cid),
                    "speaker_label": f"{'M' if gender == 'male' else 'F'}{slot}",
                    "gender": gender,
                    "voice_size": vsize,
                    "speaker_slot": int(slot),
                    "median_f0_hz": round(med_f0, 1),
                    "line_f0_hz": round(line_f0, 1) if line_f0 is not None else None,
                    "emotion": emo,
                    "event": ev,
                    "rel_db": round(rel_db, 2),
                    "acting_prompt": acting_prompt,
                    "is_inner_monologue": False,
                    "is_bgm_singing": False,
                    **ref_info,
                }
            )

        _clear_cuda_vram()
        print(
            f"[Analyzed {len(segments)} lines -> {len(cluster_profile)} speakers "
            f"(pitch_rescued={pitch_rescued}, ref_gender_blocked={ref_gender_blocked}) "
            f"in {time.time() - t0:.2f}s] method={method_used}"
        )
        return {
            "status": "ok",
            "method": method_used,
            "num_speakers": len(cluster_profile),
            "lines": analyzed_lines,
        }


def _generate_single_clause_checked(
    tts_model: Any,
    sr: int,
    clause: str,
    hint: str,
    ref_path_str: Optional[str],
    cfg_value: float,
    inference_timesteps: int,
    base_seed: int,
    allow_style_hint: bool,
) -> np.ndarray:
    apply_hint = bool(hint) and (_VOXCPM.lora_path is None or allow_style_hint)
    prompt_text = f"({hint}){clause}" if apply_hint else clause

    n_chars = max(1, len(re.sub(r"\s+", "", clause)))
    max_sane_sec = max(2.4, n_chars * 0.24 + 1.4)

    best_arr: Optional[np.ndarray] = None
    best_dur = 999.0
    max_attempts = 3 if ENABLE_RETRY_BADCASE else 1

    for attempt in range(max_attempts):
        if base_seed >= 0:
            cur_seed = int(base_seed) + (attempt * 7919)
            torch.manual_seed(cur_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(cur_seed)

        gen_kwargs: dict[str, Any] = {
            "text": prompt_text,
            "reference_wav_path": ref_path_str,
            "cfg_value": float(cfg_value),
            "inference_timesteps": int(inference_timesteps),
            "normalize": VOXCPM_USE_NORMALIZE,
        }
        if ENABLE_RETRY_BADCASE:
            gen_kwargs["retry_badcase"] = True
            gen_kwargs["retry_badcase_max_times"] = 3
            gen_kwargs["retry_badcase_ratio_threshold"] = 3.2

        with torch.no_grad():
            try:
                wav = tts_model.generate(**gen_kwargs)
            except TypeError:
                gen_kwargs.pop("normalize", None)
                gen_kwargs.pop("retry_badcase", None)
                gen_kwargs.pop("retry_badcase_max_times", None)
                gen_kwargs.pop("retry_badcase_ratio_threshold", None)
                wav = tts_model.generate(**gen_kwargs)

        c_arr = _postprocess_speech(wav, sr)
        if c_arr.size == 0:
            continue

        dur = c_arr.size / float(sr)
        if dur < best_dur:
            best_dur = dur
            best_arr = c_arr

        if dur <= max_sane_sec:
            return c_arr

        print(
            f"  [Hallucination Guard] Retry {attempt+1}/{max_attempts}: "
            f"len={dur:.2f}s > limit={max_sane_sec:.2f}s | {clause[:30]}"
        )

    return best_arr if best_arr is not None else np.zeros(0, dtype=np.float32)


def _run_voxcpm_sync(
    clean_text: str,
    style_hint: str,
    cfg_value: float,
    inference_timesteps: int,
    seed: int,
    ref_bytes: Optional[bytes],
    allow_style_hint: bool,
    is_inner_monologue: bool = False,
) -> bytes:
    if VoxCPM is None:
        raise RuntimeError("VoxCPM is unavailable on this server (CPU-only VPS build).")
    hint = style_hint.strip() if style_hint else ""
    clauses = _split_text_short_clauses(clean_text, VOXCPM_MAX_CLAUSE_CHARS)
    if not clauses:
        clauses = [clean_text]

    with _GEN_LOCK:
        t0 = time.time()
        _MINICPM.unload()
        tts_model = _VOXCPM.ensure_loaded()
        sr = _VOXCPM.sample_rate

        with tempfile.TemporaryDirectory() as tmp:
            ref_path_str: Optional[str] = None
            if ref_bytes:
                try:
                    data, r_sr = sf.read(
                        io.BytesIO(ref_bytes), dtype="float32", always_2d=True
                    )
                    mono = np.mean(data, axis=1)
                    mono = mono - float(np.mean(mono))
                    # Trim edge silence cleanly so ref audio starts/ends crisp
                    pk = float(np.max(np.abs(mono)) + 1e-9)
                    if pk > 1e-4:
                        nz = np.flatnonzero(np.abs(mono) > max(0.006, pk * 0.03))
                        if nz.size > 0:
                            pad = int(0.025 * r_sr)
                            mono = mono[max(0, int(nz[0]) - pad) : min(mono.size, int(nz[-1]) + 1 + pad)]
                    max_ref_samples = int(10.0 * r_sr)
                    if mono.size > max_ref_samples:
                        mono = mono[:max_ref_samples]
                    if mono.size > int(0.5 * r_sr):
                        ref_wav_file = Path(tmp) / "ref_clean.wav"
                        sf.write(str(ref_wav_file), mono, r_sr, subtype="PCM_16")
                        ref_path_str = str(ref_wav_file)
                except Exception as e:
                    print(f"  [Warn] Invalid ref_audio skipped: {e}")

            clause_wavs: list[np.ndarray] = []
            pause_samples = np.zeros(int(0.07 * sr), dtype=np.float32)

            for ci, clause in enumerate(clauses):
                c_seed = (int(seed) + ci) if seed >= 0 else -1
                c_arr = _generate_single_clause_checked(
                    tts_model=tts_model,
                    sr=sr,
                    clause=clause,
                    hint=hint,
                    ref_path_str=ref_path_str,
                    cfg_value=cfg_value,
                    inference_timesteps=inference_timesteps,
                    base_seed=c_seed,
                    allow_style_hint=allow_style_hint,
                )
                if c_arr.size > 0:
                    clause_wavs.append(c_arr)
                    if ci + 1 < len(clauses):
                        clause_wavs.append(pause_samples)

        wav_arr = (
            np.concatenate(clause_wavs, axis=0)
            if clause_wavs
            else np.zeros(int(0.1 * sr), dtype=np.float32)
        )
        if is_inner_monologue and wav_arr.size > 0:
            wav_arr = _apply_inner_monologue_reverb(wav_arr, sr)

        buf = io.BytesIO()
        sf.write(buf, wav_arr, sr, format="WAV", subtype="PCM_16")
        wav_out = buf.getvalue()

        dur_s = wav_arr.size / float(sr) if sr > 0 else 0.0
        emo_tag = f"emo='{hint[:18]}'" if (allow_style_hint and hint) else "emo=OFF"
        mono_tag = " [MONO]" if is_inner_monologue else ""
        print(
            f"[Done {time.time() - t0:.2f}s | len={dur_s:.2f}s] "
            f"lora={'Yes' if _VOXCPM.lora_path else 'No'} ref={'Yes' if ref_path_str else 'No'} "
            f"{emo_tag}{mono_tag} | {clean_text[:40]}"
        )
        return wav_out


# ======================== API ENDPOINTS ========================
@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "gpu": GPU_NAME,
        "model": "VoxCPM2-BurmeseLoRA" if _VOXCPM.lora_path else "VoxCPM2-BurmeseTuned",
        "lora_loaded": _VOXCPM.lora_path is not None,
        "lora_path": str(_VOXCPM.lora_path) if _VOXCPM.lora_path else "",
        "sample_rate": _VOXCPM.sample_rate,
        "paraformer_available": HAS_FUNASR,
        "pyannote_installed": HAS_PYANNOTE,
        "bitsandbytes_installed": HAS_BITSANDBYTES,
        "minicpm_model": MINICPM_MODEL_ID,
        "minicpm_direct_asr": HAS_TRANSFORMERS and HAS_BITSANDBYTES,
        "transformers_installed": HAS_TRANSFORMERS,
        "hf_token_configured": bool(_resolve_hf_token()),
        "visual_speaker_director": _VISUAL_DIRECTOR is not None,
    }


@app.post("/free_vram")
async def free_vram() -> dict:
    """Single-PC Mode: Unload all cached GPU models so local Demucs CUDA gets 100% VRAM."""
    def _do_free() -> None:
        with _GEN_LOCK:
            _MINICPM.unload()
            _free_vram_for_minicpm()

    await asyncio.to_thread(_do_free)
    return {"status": "ok"}


@app.post("/transcribe_omni_minicpm")
async def transcribe_omni_minicpm(
    vocals_audio: UploadFile = File(...),
    video_file: Optional[UploadFile] = File(None),
    language: str = Form("zh"),
    hf_token: str = Form(""),
    min_speakers: int = Form(0),
    max_speakers: int = Form(0),
) -> JSONResponse:
    vocals_bytes = await vocals_audio.read()
    if len(vocals_bytes) < 500:
        raise HTTPException(status_code=400, detail="vocals_audio is empty or too small.")

    video_bytes: Optional[bytes] = None
    if video_file is not None:
        video_bytes = await video_file.read()

    try:
        result = await asyncio.to_thread(
            _transcribe_omni_minicpm_sync,
            vocals_bytes,
            video_bytes,
            language,
            hf_token,
            int(min_speakers),
            int(max_speakers),
        )
        return JSONResponse(content=result)
    except Exception as e:
        import traceback

        traceback.print_exc()
        print(f"[MiniCPM Direct ASR Error] {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/transcribe_zh")
async def transcribe_zh(
    vocals_audio: UploadFile = File(...),
    language: str = Form("zh"),
    beam_size: int = Form(5),
    asr_engine: str = Form("paraformer"),
    video_file: Optional[UploadFile] = File(None),
    hf_token: str = Form(""),
) -> JSONResponse:
    vocals_bytes = await vocals_audio.read()
    if len(vocals_bytes) < 500:
        raise HTTPException(status_code=400, detail="vocals_audio is empty or too small.")

    video_bytes: Optional[bytes] = None
    if video_file is not None:
        video_bytes = await video_file.read()

    try:
        result = await asyncio.to_thread(
            _transcribe_zh_sync,
            vocals_bytes,
            language,
            int(beam_size),
            asr_engine,
            video_bytes,
            hf_token,
        )
        return JSONResponse(content=result)
    except Exception as e:
        import traceback

        traceback.print_exc()
        print(f"[ASR Error] {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/analyze_vocals/progress")
async def analyze_vocals_progress() -> JSONResponse:
    p = dict(_ANALYZE_PROGRESS)
    total = int(p.get("total") or 0)
    p["pct"] = int(int(p.get("done") or 0) * 100 / total) if total else 0
    return JSONResponse(content={"status": "ok", **p})


@app.post("/analyze_vocals")
async def analyze_vocals(
    vocals_audio: UploadFile = File(...),
    segments_json: str = Form(...),
    video_file: Optional[UploadFile] = File(None),
    diarizer_engine: str = Form("pyannote"),
    hf_token: str = Form(""),
    min_speakers: int = Form(0),
    max_speakers: int = Form(0),
) -> JSONResponse:
    try:
        segments = json.loads(segments_json)
        if not isinstance(segments, list) or not segments:
            raise ValueError("segments_json must be a non-empty JSON array.")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid segments_json: {e}")

    vocals_bytes = await vocals_audio.read()
    if len(vocals_bytes) < 500:
        raise HTTPException(status_code=400, detail="vocals_audio is empty or too small.")

    video_bytes: Optional[bytes] = None
    if video_file is not None:
        video_bytes = await video_file.read()

    try:
        result = await asyncio.to_thread(
            _analyze_vocals_sync,
            vocals_bytes,
            segments,
            video_bytes,
            diarizer_engine,
            hf_token,
            int(min_speakers),
            int(max_speakers),
        )
        return JSONResponse(content=result)
    except Exception as e:
        import traceback

        traceback.print_exc()
        print(f"[Analyze Error] {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        _ANALYZE_PROGRESS["active"] = False


# v9 hybrid: vocal separation served by the CPU (VPS) server. dub_all
# uploads the extracted audio once; Demucs runs here so the PC never
# carries the Demucs CPU+GPU load. Stems are fetched via the result
# endpoint below.
_SEP_JOBS_DIR = BASE_DIR / "sep_jobs"


def _separate_vocals_sync(job_id: str, audio_bytes: bytes, filename: str) -> dict:
    import subprocess

    job_dir = _SEP_JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(filename or "input.wav").suffix or ".wav"
    src = job_dir / f"input{suffix}"
    src.write_bytes(audio_bytes)
    out_dir = job_dir / "out"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cmd = [
        sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs",
        "-d", device, "-o", str(out_dir), str(src),
    ]
    print(f"  [Separate] Demucs ({device}) job {job_id} ...")
    # v26: stream stderr and parse demucs's tqdm bar so the job state
    # carries a real progress % the client can show. Before, the run
    # was captured and discarded - the VPS side stayed a black box
    # for the whole 30-60 min separation.
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    tail = ""
    last_pct = -1
    while True:
        chunk = os.read(proc.stderr.fileno(), 4096)
        if not chunk:
            break
        tail = (tail + chunk.decode("utf-8", "ignore"))[-1600:]
        m = None
        for m in re.finditer(r"(\d{1,3})%\|", tail):
            pass
        if m:
            pct = int(m.group(1))
            if pct != last_pct:
                last_pct = pct
                st = _SEP_STATE.get(job_id)
                if st is not None:
                    st["pct"] = pct
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"demucs failed: {tail[-800:]}")
    stem_dir = out_dir / "htdemucs" / "input"
    vocals = stem_dir / "vocals.wav"
    no_vocals = stem_dir / "no_vocals.wav"
    if not vocals.exists() or not no_vocals.exists():
        raise FileNotFoundError(f"demucs outputs missing in {stem_dir}")
    print(f"  [Separate] job {job_id} done: vocals={vocals.stat().st_size} bg={no_vocals.stat().st_size}")
    return {"status": "ok", "id": job_id, "device": device}


@app.post("/separate_vocals")
async def separate_vocals(audio: UploadFile = File(...)) -> JSONResponse:
    data = await audio.read()
    if len(data) < 1000:
        raise HTTPException(status_code=400, detail="audio is empty or too small.")
    job_id = uuid.uuid4().hex
    try:
        result = await asyncio.to_thread(
            _separate_vocals_sync, job_id, data, audio.filename or "input.wav"
        )
        return JSONResponse(content=result)
    except Exception as e:
        print(f"[Separate Error] {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/separate_vocals/result/{job_id}/{stem}")
async def separate_vocals_result(job_id: str, stem: str):
    if not re.fullmatch(r"[0-9a-f]{32}", job_id or "") or stem not in ("vocals", "no_vocals"):
        raise HTTPException(status_code=404, detail="not found")
    p = _SEP_JOBS_DIR / job_id / "out" / "htdemucs" / "input" / f"{stem}.wav"
    if not p.exists():
        raise HTTPException(status_code=404, detail="not found")
    return FileResponse(str(p), media_type="audio/wav", filename=f"{stem}.wav")



# v11 hybrid: chunked, resumable separation upload. The v9 single POST
# of a ~1.4GB wav died when the SSH tunnel dropped mid-transfer (the
# request never even reached this server). Now the client sends 32MB
# parts (each retried on the client), the server assembles them, runs
# Demucs in a background thread, and the client polls /status and
# downloads the stems with HTTP Range resume.
_SEP_STATE: dict = {}


def _sep_job_dir(job_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", job_id or ""):
        raise HTTPException(status_code=404, detail="not found")
    return _SEP_JOBS_DIR / job_id


def _run_sep_job(job_id: str) -> None:
    st = dict(_SEP_STATE.get(job_id) or {})
    try:
        job_dir = _SEP_JOBS_DIR / job_id
        parts_dir = job_dir / "parts"
        suffix = st.get("suffix") or ".wav"
        src = job_dir / f"input{suffix}"
        n = int(st.get("num_parts") or 0)
        with open(src, "wb") as out:
            for i in range(n):
                out.write((parts_dir / f"{i:05d}.part").read_bytes())
        if st.get("file_size") and src.stat().st_size != int(st["file_size"]):
            raise RuntimeError("assembled size mismatch")
        result = _separate_vocals_sync(job_id, src.read_bytes(), src.name)
        st.update({"state": "done", "device": result.get("device")})
        print(f"  [Separate] chunked job {job_id} done (device={st['device']})")
    except Exception as e:
        st.update({"state": "error", "error": str(e)[:400]})
        print(f"  [Separate Error] chunked job {job_id}: {e}")
    _SEP_STATE[job_id] = st


@app.post("/separate_vocals/start")
async def separate_vocals_start(
    file_size: int = Form(...), num_parts: int = Form(...),
    filename: str = Form("input.wav"),
) -> JSONResponse:
    if file_size < 1000 or num_parts < 1 or num_parts > 10000:
        raise HTTPException(status_code=400, detail="bad start params")
    job_id = uuid.uuid4().hex
    (_SEP_JOBS_DIR / job_id / "parts").mkdir(parents=True, exist_ok=True)
    _SEP_STATE[job_id] = {
        "state": "uploading", "file_size": int(file_size),
        "num_parts": int(num_parts),
        "suffix": Path(filename or "input.wav").suffix or ".wav",
        "device": None, "error": "",
    }
    return JSONResponse(content={"status": "ok", "id": job_id})


@app.post("/separate_vocals/chunk/{job_id}")
async def separate_vocals_chunk(
    job_id: str, index: int = Form(...), part: UploadFile = File(...),
) -> JSONResponse:
    job_dir = _sep_job_dir(job_id)
    if job_id not in _SEP_STATE:
        raise HTTPException(status_code=404, detail="unknown job")
    data = await part.read()
    (job_dir / "parts" / f"{int(index):05d}.part").write_bytes(data)
    return JSONResponse(content={"status": "ok", "received": len(data)})


@app.post("/separate_vocals/run/{job_id}")
async def separate_vocals_run(job_id: str) -> JSONResponse:
    job_dir = _sep_job_dir(job_id)
    st = _SEP_STATE.get(job_id)
    if st is None:
        raise HTTPException(status_code=404, detail="unknown job")
    parts_dir = job_dir / "parts"
    missing = [
        i for i in range(int(st["num_parts"]))
        if not (parts_dir / f"{i:05d}.part").exists()
    ]
    if missing:
        raise HTTPException(status_code=400, detail=f"missing parts: {missing[:10]}")
    if st.get("state") not in ("running", "done"):
        st["state"] = "running"
        _SEP_STATE[job_id] = st
        asyncio.get_running_loop().run_in_executor(None, _run_sep_job, job_id)
    return JSONResponse(content={"status": "ok", "state": st.get("state")})


@app.get("/separate_vocals/status/{job_id}")
async def separate_vocals_status(job_id: str) -> JSONResponse:
    _sep_job_dir(job_id)
    st = _SEP_STATE.get(job_id)
    if st is None:
        raise HTTPException(status_code=404, detail="unknown job")
    out = {
        "status": "ok", "state": st.get("state"),
        "device": st.get("device"), "error": st.get("error") or "",
        "pct": st.get("pct"),
    }
    if st.get("state") == "done":
        stem_dir = _SEP_JOBS_DIR / job_id / "out" / "htdemucs" / "input"
        for stem in ("vocals", "no_vocals"):
            p = stem_dir / f"{stem}.wav"
            out[f"{stem}_size"] = p.stat().st_size if p.exists() else 0
    return JSONResponse(content=out)



# v15: job-based ASR for the VPS route. A 2.3h drama is a 255MB
# upload plus 30+ min of CPU Paraformer - the synchronous
# /transcribe_zh POST died on the client's 1800s timeout and every
# retry restarted from zero. Chunked upload + background job +
# polling removes the total-time limit entirely.
_ASR_JOBS_DIR = BASE_DIR / "asr_jobs"
_ASR_STATE: dict = {}


def _asr_job_dir(job_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", job_id or ""):
        raise HTTPException(status_code=404, detail="not found")
    return _ASR_JOBS_DIR / job_id


def _run_asr_job(job_id: str) -> None:
    st = dict(_ASR_STATE.get(job_id) or {})
    try:
        job_dir = _ASR_JOBS_DIR / job_id
        parts_dir = job_dir / "parts"
        src = job_dir / "vocals_16k.wav"
        n = int(st.get("num_parts") or 0)
        with open(src, "wb") as out:
            for i in range(n):
                out.write((parts_dir / f"{i:05d}.part").read_bytes())
        if st.get("file_size") and src.stat().st_size != int(st["file_size"]):
            raise RuntimeError("assembled size mismatch")
        result = _transcribe_zh_sync(
            src.read_bytes(),
            st.get("language") or "zh",
            int(st.get("beam_size") or 5),
            st.get("asr_engine") or "paraformer",
            None,
            st.get("hf_token") or "",
        )
        st.update({"state": "done", "result": result})
        print(f"  [ASR Job] {job_id} done")
    except Exception as e:
        st.update({"state": "error", "error": str(e)[:400]})
        print(f"  [ASR Job Error] {job_id}: {e}")
    _ASR_STATE[job_id] = st


@app.post("/transcribe_zh/start")
async def transcribe_zh_start(
    file_size: int = Form(...), num_parts: int = Form(...),
) -> JSONResponse:
    if file_size < 1000 or num_parts < 1 or num_parts > 10000:
        raise HTTPException(status_code=400, detail="bad start params")
    job_id = uuid.uuid4().hex
    (_ASR_JOBS_DIR / job_id / "parts").mkdir(parents=True, exist_ok=True)
    _ASR_STATE[job_id] = {
        "state": "uploading", "file_size": int(file_size),
        "num_parts": int(num_parts), "error": "",
    }
    return JSONResponse(content={"status": "ok", "id": job_id})


@app.post("/transcribe_zh/chunk/{job_id}")
async def transcribe_zh_chunk(
    job_id: str, index: int = Form(...), part: UploadFile = File(...),
) -> JSONResponse:
    job_dir = _asr_job_dir(job_id)
    if job_id not in _ASR_STATE:
        raise HTTPException(status_code=404, detail="unknown job")
    data = await part.read()
    (job_dir / "parts" / f"{int(index):05d}.part").write_bytes(data)
    return JSONResponse(content={"status": "ok", "received": len(data)})


@app.post("/transcribe_zh/run/{job_id}")
async def transcribe_zh_run(
    job_id: str,
    language: str = Form("zh"),
    beam_size: int = Form(5),
    asr_engine: str = Form("paraformer"),
    hf_token: str = Form(""),
) -> JSONResponse:
    job_dir = _asr_job_dir(job_id)
    st = _ASR_STATE.get(job_id)
    if st is None:
        raise HTTPException(status_code=404, detail="unknown job")
    parts_dir = job_dir / "parts"
    missing = [
        i for i in range(int(st["num_parts"]))
        if not (parts_dir / f"{i:05d}.part").exists()
    ]
    if missing:
        raise HTTPException(status_code=400, detail=f"missing parts: {missing[:10]}")
    if st.get("state") not in ("running", "done"):
        st.update({
            "state": "running", "language": language,
            "beam_size": int(beam_size), "asr_engine": asr_engine,
            "hf_token": hf_token,
        })
        _ASR_STATE[job_id] = st
        asyncio.get_running_loop().run_in_executor(None, _run_asr_job, job_id)
    return JSONResponse(content={"status": "ok", "state": st.get("state")})


@app.get("/transcribe_zh/status/{job_id}")
async def transcribe_zh_status(job_id: str) -> JSONResponse:
    _asr_job_dir(job_id)
    st = _ASR_STATE.get(job_id)
    if st is None:
        raise HTTPException(status_code=404, detail="unknown job")
    return JSONResponse(content={
        "status": "ok", "state": st.get("state"), "error": st.get("error") or "",
    })


@app.get("/transcribe_zh/result/{job_id}")
async def transcribe_zh_result(job_id: str) -> JSONResponse:
    _asr_job_dir(job_id)
    st = _ASR_STATE.get(job_id)
    if st is None or st.get("state") != "done":
        raise HTTPException(status_code=409, detail="not done")
    return JSONResponse(content=st.get("result") or {})


@app.post("/tts_voxcpm")
async def tts_voxcpm(
    text: str = Form(...),
    style_hint: str = Form(""),
    cfg_value: float = Form(DEFAULT_CFG_VALUE),
    inference_timesteps: int = Form(DEFAULT_TIMESTEPS),
    seed: int = Form(-1),
    use_style_hint: str = Form("false"),
    is_inner_monologue: str = Form("false"),
    ref_audio: Optional[UploadFile] = File(None),
) -> Response:
    clean_text = text.strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    ref_bytes: Optional[bytes] = None
    if ref_audio is not None:
        ref_bytes = await ref_audio.read()

    allow_hint = str(use_style_hint).strip().lower() in ("1", "true", "yes", "on")
    is_mono = str(is_inner_monologue).strip().lower() in ("1", "true", "yes", "on")

    try:
        wav_bytes = await asyncio.to_thread(
            _run_voxcpm_sync,
            clean_text,
            style_hint,
            cfg_value,
            inference_timesteps,
            seed,
            ref_bytes,
            allow_hint,
            is_mono,
        )
        return Response(content=wav_bytes, media_type="audio/wav")
    except Exception as e:
        print(f"[Server Error] {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
