import asyncio
import hashlib
import io
import json
import os

# v28: keep this process (and children it spawns, e.g. the local
# Demucs CLI) off the all-core CPU profile - heavy stages belong on
# the GPU. Set before numpy/torch load their thread pools.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import edge_tts
import numpy as np
import soundfile as sf
from playwright.async_api import async_playwright
from pydantic import BaseModel, Field

from auto_hardware import (
    HardwareProfile,
    detect_hardware_profile,
)

# ======================== PORTABLE PATHS ========================
BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "input_videos"
OUTPUT_DIR = BASE_DIR / "output"
CACHE_DIR = BASE_DIR / "cache"
VOICE_REFS_DIR = BASE_DIR / "voice_refs"
USER_DATA_DIR = BASE_DIR / "playwright_gemini_profile"
CONFIG_JSON_PATH = BASE_DIR / "dub_config.json"

# ======================== DEFAULT SETTINGS (AUTO-OVERRIDDEN BY app.py / dub_config.json) ========================
# ASR_ENGINE:
#   "minicpm"      -> Pyannote VAD + MiniCPM-o 4.5 Direct Omni ASR (အသံ + ဗီဒီယို + စာတန်း + လူခွဲ တစ်ခေါက်တည်း)
#   "paraformer"   -> Alibaba Paraformer-ZH + MiniCPM/Pyannote Director
#   "whisper"      -> Faster-Whisper
#   "gemini_video" -> Gemini Direct Video Upload
ASR_ENGINE: Literal["minicpm", "paraformer", "whisper", "gemini_video"] = "paraformer"
DIARIZER_ENGINE: Literal["minicpm", "pyannote", "campplus", "gemini"] = "pyannote"
HF_TOKEN = ""

WHISPER_LANGUAGE = "zh"
WHISPER_BEAM_SIZE = 5
GEMINI_TRANSLATE_CHUNK_SIZE = 55

# Gemini Timing-Fit & Auto-Shorten
ENABLE_GEMINI_TIMING_FIT = True
AUTO_SHORTEN_LONG_LINES_WITH_GEMINI = True
BURMESE_CHARS_PER_SEC_BUDGET = 13.5

# Same-Speaker Incomplete-Clause Merge (prevents choppy line-by-line SVO->SOV translations)
MERGE_SAME_SPEAKER_CLAUSES = True
SAME_SPEAKER_MERGE_MAX_GAP_SEC = 0.55
SAME_SPEAKER_MERGE_MAX_DUR_SEC = 5.40
SAME_SPEAKER_MERGE_MAX_ZH_CHARS = 32
CROSS_LINE_CONT_MAX_GAP_SEC = 1.15

# VoxCPM2 GPU Server Settings
MAIN_DUB_ENGINE: Literal["voxcpm", "edge"] = "voxcpm"
USE_GPU_SERVER = True
GPU_SERVER_URL = "http://127.0.0.1:8000"
CPU_SERVER_URL = ""  # v9 hybrid: VPS CPU server for ASR/analyze/Demucs ("" = all local)
CPU_SERVER_TOKEN = ""
CPU_SERVER_SSH = ""  # v13: SSH target for the auto-tunnel (e.g. "root@66.179.242.94"); "" = no auto-tunnel
ASR_ON_CPU_SERVER = False  # v16: ASR stays on the local GPU by default (James's choice 2026-12-02); "asr_on_cpu_server": true in dub_config.json sends ASR to the VPS job flow instead
DEMUCS_ON_CPU_SERVER = False  # v28: Demucs is ~10x faster on the local GPU (~5 min vs ~55 min for 1h of audio); "demucs_on_cpu_server": true sends it to the VPS instead
ANALYZE_ON_CPU_SERVER = False  # v28: analyze (pyannote/pitch/emotion) is GPU work locally (v12 batching); "analyze_on_cpu_server": true sends it to the VPS instead

VOXCPM_CFG_VALUE = 1.65
VOXCPM_STEPS = 15
VOXCPM_BASE_SPEED = 1.12

# Voice Locking & Pure Single-Speaker Ref Extraction
USE_VOICE_REFS_FOR_VOXCPM = False
VOICE_CAST_UI = True  # v40: browser UI for picking each character's voice before TTS
AUTO_EXTRACT_DRAMA_VOICE_REFS = False          # True = အခြားအသံလုံးဝမပါတဲ့ Pure Single-Speaker Ref ကိုသာ စစ်ယူသုံးမည် (မသန့်ရင် voice_refs/ ကို Fallback ယူမည်)
AUTO_REF_MIN_SEC = 2.2
AUTO_REF_MAX_SEC = 6.5
AUTO_REF_MIN_PURITY_SCORE = 0.50              # Purity score >= 0.50 & zero overlap ဖြစ်မှသာ Clone Ref အဖြစ် ယူမည်
AUTO_REF_NEIGHBOR_GUARD_SEC = 0.28            # တခြားဇာတ်ကောင်အသံနဲ့ အနည်းဆုံး 0.28s ကင်းဝေးရမည်
AUTO_REF_MIN_SNR_DB = 10.0                    # BGM/Noise မကျန်တဲ့ အသံကြည်လင်မှုအနိမ့်ဆုံး (dB)

ENABLE_EMOTION_ACTING = True
ENABLE_VOXCPM_EMOTION_HINT = False            # False = Burmese LoRA Hallucination/အသံပျက် မဖြစ်စေရန် ပိတ်ထားမည်

# Quality & Accuracy Guards
TIGHTEN_ASR_TIMESTAMPS_ON_VOCALS = True
FILTER_GHOST_NOISE_SEGMENTS = True            # True = ခြေသံ/တံခါးသံကို "嗯/啊" လို့ မှားဖမ်းမိတဲ့ အမှိုက်လိုင်းများ ဖျက်ထုတ်မည်
LOCAL_DIARIZER_OVERRIDE_GENDER = False
DEDUPLICATE_ADJACENT_LINES = True
ENABLE_VOXCPM_HALLUCINATION_GUARD = True
MAX_SUBTITLE_TAIL_HOLD_SEC = 0.65

# Subtitle & Gemini Web Options
EXPORT_NEON_HIGH_ASS = True
NEON_GLOW_COLOR = "&H00FFE600"
SUBTITLE_HIGH_MARGIN_V = 360

GEMINI_URL = "https://gemini.google.com/app"
GEMINI_WEB_PROMPT = (
    "Generate the Burmese dubbing SRT for this video strictly following your instructions."
)
MAX_WAIT_SECONDS = 600
AUTO_SELECT_PRO = False

SKIP_IF_ALL_OUTPUT_EXISTS = True
SKIP_VOCAL_REMOVE = False
MATCH_ORIGINAL_EXPRESSION = True
DEFAULT_MANUAL_GENDER: Literal["male", "female"] = "female"

# Timing & Anti-Cutoff Settings
DEFAULT_RATE_PCT = 14
MIN_RATE_PCT = -2
MAX_RATE_PCT = 34
AUTO_FIT_TTS_DURATION = True

MAX_TTS_SPEED = 1.85
HARD_FIT_MAX_SPEED = 2.08
NO_MID_SENTENCE_CUT = True
ENFORCE_GLOBAL_NON_OVERLAP = True
GAP_GUARD_SEC = 0.04
MAX_SPILLOVER_SEC = 0.35
TRIM_CLIP_EDGE_SILENCE = True

NORMALIZE_CLIP_LOUDNESS = True
TARGET_SPEECH_DBFS = -14.5
MAX_SPEECH_GAIN_BOOST = 14.0


def load_runtime_config() -> None:
    """app.py မှ သိမ်းထားသော dub_config.json Setting များကို အလိုအလျောက် ဖတ်ယူခြင်း"""
    global ASR_ENGINE, DIARIZER_ENGINE, HF_TOKEN, MAIN_DUB_ENGINE, USE_GPU_SERVER
    global GPU_SERVER_URL, VOXCPM_CFG_VALUE, VOXCPM_STEPS, VOXCPM_BASE_SPEED
    global CPU_SERVER_URL, CPU_SERVER_TOKEN, CPU_SERVER_SSH, ASR_ON_CPU_SERVER
    global DEMUCS_ON_CPU_SERVER, ANALYZE_ON_CPU_SERVER
    global USE_VOICE_REFS_FOR_VOXCPM, AUTO_EXTRACT_DRAMA_VOICE_REFS, ENABLE_EMOTION_ACTING, ENABLE_VOXCPM_EMOTION_HINT, VOICE_CAST_UI
    global ENABLE_GEMINI_TIMING_FIT, AUTO_SHORTEN_LONG_LINES_WITH_GEMINI
    global EXPORT_NEON_HIGH_ASS, AUTO_SELECT_PRO, SKIP_IF_ALL_OUTPUT_EXISTS
    global SKIP_VOCAL_REMOVE, NO_MID_SENTENCE_CUT, ENFORCE_GLOBAL_NON_OVERLAP
    global MAX_TTS_SPEED, MATCH_ORIGINAL_EXPRESSION
    global TIGHTEN_ASR_TIMESTAMPS_ON_VOCALS, LOCAL_DIARIZER_OVERRIDE_GENDER
    global DEDUPLICATE_ADJACENT_LINES, ENABLE_VOXCPM_HALLUCINATION_GUARD
    global MERGE_SAME_SPEAKER_CLAUSES

    if not CONFIG_JSON_PATH.exists():
        return
    try:
        cfg = json.loads(CONFIG_JSON_PATH.read_text(encoding="utf-8"))
        if not isinstance(cfg, dict):
            return
        ASR_ENGINE = cfg.get("asr_engine", ASR_ENGINE)
        DIARIZER_ENGINE = cfg.get("diarizer_engine", DIARIZER_ENGINE)
        HF_TOKEN = str(cfg.get("hf_token", HF_TOKEN)).strip()
        MAIN_DUB_ENGINE = cfg.get("main_dub_engine", MAIN_DUB_ENGINE)
        USE_GPU_SERVER = bool(cfg.get("use_gpu_server", USE_GPU_SERVER))
        GPU_SERVER_URL = str(cfg.get("gpu_server_url", GPU_SERVER_URL)).strip()
        CPU_SERVER_URL = str(cfg.get("cpu_server_url", CPU_SERVER_URL)).strip()
        CPU_SERVER_TOKEN = str(cfg.get("cpu_server_token", CPU_SERVER_TOKEN)).strip()
        CPU_SERVER_SSH = str(cfg.get("cpu_server_ssh", CPU_SERVER_SSH)).strip()
        ASR_ON_CPU_SERVER = bool(cfg.get("asr_on_cpu_server", ASR_ON_CPU_SERVER))
        DEMUCS_ON_CPU_SERVER = bool(cfg.get("demucs_on_cpu_server", DEMUCS_ON_CPU_SERVER))
        ANALYZE_ON_CPU_SERVER = bool(cfg.get("analyze_on_cpu_server", ANALYZE_ON_CPU_SERVER))
        VOXCPM_CFG_VALUE = float(cfg.get("voxcpm_cfg_value", VOXCPM_CFG_VALUE))
        VOXCPM_STEPS = int(cfg.get("voxcpm_steps", VOXCPM_STEPS))
        VOXCPM_BASE_SPEED = float(cfg.get("voxcpm_base_speed", VOXCPM_BASE_SPEED))
        MAX_TTS_SPEED = float(cfg.get("max_tts_speed", MAX_TTS_SPEED))
        USE_VOICE_REFS_FOR_VOXCPM = bool(cfg.get("use_voice_refs", USE_VOICE_REFS_FOR_VOXCPM))
        VOICE_CAST_UI = bool(cfg.get("voice_cast_ui", VOICE_CAST_UI))
        AUTO_EXTRACT_DRAMA_VOICE_REFS = bool(
            cfg.get("auto_extract_drama_voice_refs", AUTO_EXTRACT_DRAMA_VOICE_REFS)
        )
        ENABLE_EMOTION_ACTING = bool(cfg.get("enable_emotion_acting", ENABLE_EMOTION_ACTING))
        ENABLE_VOXCPM_EMOTION_HINT = bool(cfg.get("enable_voxcpm_emotion_hint", ENABLE_VOXCPM_EMOTION_HINT))
        ENABLE_GEMINI_TIMING_FIT = bool(cfg.get("enable_gemini_timing_fit", ENABLE_GEMINI_TIMING_FIT))
        AUTO_SHORTEN_LONG_LINES_WITH_GEMINI = bool(
            cfg.get("auto_shorten_long_lines", AUTO_SHORTEN_LONG_LINES_WITH_GEMINI)
        )
        EXPORT_NEON_HIGH_ASS = bool(cfg.get("export_neon_high_ass", EXPORT_NEON_HIGH_ASS))
        AUTO_SELECT_PRO = bool(cfg.get("auto_select_pro", AUTO_SELECT_PRO))
        SKIP_IF_ALL_OUTPUT_EXISTS = bool(cfg.get("skip_if_exists", SKIP_IF_ALL_OUTPUT_EXISTS))
        SKIP_VOCAL_REMOVE = bool(cfg.get("skip_vocal_remove", SKIP_VOCAL_REMOVE))
        NO_MID_SENTENCE_CUT = bool(cfg.get("no_mid_sentence_cut", NO_MID_SENTENCE_CUT))
        ENFORCE_GLOBAL_NON_OVERLAP = bool(cfg.get("enforce_non_overlap", ENFORCE_GLOBAL_NON_OVERLAP))
        MATCH_ORIGINAL_EXPRESSION = ENABLE_EMOTION_ACTING
        TIGHTEN_ASR_TIMESTAMPS_ON_VOCALS = bool(cfg.get("tighten_asr_timestamps", TIGHTEN_ASR_TIMESTAMPS_ON_VOCALS))
        LOCAL_DIARIZER_OVERRIDE_GENDER = bool(cfg.get("local_diarizer_override_gender", LOCAL_DIARIZER_OVERRIDE_GENDER))
        DEDUPLICATE_ADJACENT_LINES = bool(cfg.get("deduplicate_adjacent_lines", DEDUPLICATE_ADJACENT_LINES))
        ENABLE_VOXCPM_HALLUCINATION_GUARD = bool(cfg.get("enable_voxcpm_hallucination_guard", ENABLE_VOXCPM_HALLUCINATION_GUARD))
        MERGE_SAME_SPEAKER_CLAUSES = bool(cfg.get("merge_same_speaker_clauses", MERGE_SAME_SPEAKER_CLAUSES))
        print(
            f"[Config Loaded] ASR={ASR_ENGINE} | Diarizer={DIARIZER_ENGINE} | "
            f"TimingFit={ENABLE_GEMINI_TIMING_FIT} | AutoShorten={AUTO_SHORTEN_LONG_LINES_WITH_GEMINI} | "
            f"Emotion={ENABLE_EMOTION_ACTING} (Hint={ENABLE_VOXCPM_EMOTION_HINT}) | "
            f"PureAutoRef={AUTO_EXTRACT_DRAMA_VOICE_REFS} | NoCut={NO_MID_SENTENCE_CUT}"
        )
    except Exception as e:
        print(f"[Config Warn] Could not load dub_config.json: {e}")


VOICE_STYLE_MAP = {
    ("male", "deep"): ("my-MM-ThihaNeural", -2, "volume=-2dB,highpass=f=85"),
    ("male", "normal"): ("my-MM-ThihaNeural", 0, "volume=-2dB,highpass=f=85"),
    ("male", "high"): ("my-MM-ThihaNeural", 2, "volume=-2dB,highpass=f=95"),
    ("female", "deep"): ("my-MM-NilarNeural", -2, "volume=-2dB,highpass=f=90"),
    ("female", "normal"): ("my-MM-NilarNeural", 0, "volume=-2dB,highpass=f=90"),
    ("female", "high"): ("my-MM-NilarNeural", 2, "volume=-2dB,highpass=f=105"),
}

SLOT_PITCH_OFFSET = {1: 0, 2: -2, 3: 2, 4: -1, 5: 1}

SHORT_EMOTION_CUES: dict[str, str] = {
    "angry": "firm, sharp angry tone",
    "furious": "strong, intense angry tone",
    "shout": "loud, urgent emphatic voice",
    "crying": "soft, sad, tearful emotional tone",
    "sad": "sad, gentle sorrowful voice",
    "whisper": "quiet, hushed soft voice",
    "soft": "gentle, soft tender voice",
    "panicked": "urgent, anxious nervous tone",
    "fearful": "nervous, worried gentle voice",
    "surprised": "surprised, expressive tone",
    "mocking": "cold, dry sarcastic tone",
    "cold": "calm, cold stern tone",
    "cute": "sweet, cute, playful coquettish tone",
    "sweet": "warm, sweet, affectionate gentle tone",
    "happy": "warm, bright cheerful voice",
    "excited": "lively, energetic upbeat voice",
    "urgent": "urgent, firm clear voice",
    "normal": "",
}


# ======================== DATA MODEL ========================
class DialogueLine(BaseModel):
    start_sec: float = Field(default=0.0)
    end_sec: float = Field(default=1.5)
    chinese_text: str = Field(default="")
    gender: Literal["male", "female"] = Field(default="female")
    voice_size: Literal["deep", "normal", "high"] = Field(default="normal")
    rate_pct: int = Field(default=DEFAULT_RATE_PCT)
    speaker_slot: int = Field(default=1)
    emotion_tag: str = Field(default="")
    is_inner_monologue: bool = Field(default=False)
    ai_cast_locked: bool = Field(default=False)
    # Single-speaker Voice-Ref Purity metadata (from gpu_server.py)
    has_overlap: bool = Field(default=False)
    clean_ref_start: Optional[float] = Field(default=None)
    clean_ref_end: Optional[float] = Field(default=None)
    ref_purity_score: float = Field(default=0.0)
    ref_gender_mismatch: bool = Field(default=False)
    snr_db: float = Field(default=0.0)
    line_f0_hz: Optional[float] = Field(default=None)
    burmese_text: str = Field(...)


class DubbingScript(BaseModel):
    lines: list[DialogueLine]


@dataclass
class LineExpression:
    rel_db: float = 0.0
    pitch_delta: int = 0
    rate_delta: int = 0
    vol_gain: float = 1.0
    speed_mult: float = 1.0
    label: str = "normal"


# ======================== TAG & TEXT CLEANING ========================
LEADING_BRACKET_REGEX = re.compile(r"^\s*\[([^\]]+)\]\s*")
LEADING_PAREN_REGEX = re.compile(r"^\s*\(([^)]+)\)\s*")
ANY_BRACKET_TAG = re.compile(r"\[[^\]]*\]")
TIMELINE_REGEX = re.compile(
    r"(?P<start>\d{1,2}(?:[:.]\d{1,2}){1,3}(?:[.,]\d{1,4})?)\s*(?:-->|->|~|—|–|-)\s*(?P<end>\d{1,2}(?:[:.]\d{1,2}){1,3}(?:[.,]\d{1,4})?)"
)


def clamp_rate_pct(val: int) -> int:
    return max(MIN_RATE_PCT, min(MAX_RATE_PCT, int(val)))


def parse_speed_token(tok: str) -> Optional[int]:
    t = tok.strip().lower()
    if not t:
        return None
    m_pct = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\s*%", t)
    if m_pct:
        return clamp_rate_pct(int(round(float(m_pct.group(1)))))
    m_mul = re.fullmatch(r"(\d+\.\d+)\s*x?", t)
    if m_mul:
        return clamp_rate_pct(int(round((float(m_mul.group(1)) - 1.0) * 100)))
    m_int = re.fullmatch(r"([+-]?\d+)", t)
    if m_int:
        return clamp_rate_pct(int(m_int.group(1)))
    if t in ("slow", "နှေး"):
        return 5
    if t in ("fast", "quick", "urgent", "မြန်"):
        return 24
    return None


def is_skip_bgm_marker(text: str) -> bool:
    low = (text or "").strip().lower()
    return any(
        tok in low
        for tok in ("[skip_bgm]", "[skip]", "skip_bgm", "[bgm]", "[music]", "[singing]", "[noise]")
    )


def strip_all_tags(text: str) -> str:
    t = ANY_BRACKET_TAG.sub("", text)
    t = LEADING_PAREN_REGEX.sub("", t)
    return re.sub(r"\s+", " ", t).strip()


def clean_text_for_tts(text: str) -> str:
    if is_skip_bgm_marker(text):
        return ""
    t = strip_all_tags(text)
    t = re.sub(r"[*_#`~\"“”‘’()（）]", "", t)
    t = re.sub(r"…", "...", t)
    t = re.sub(r"—|–", "၊ ", t)
    t = re.sub(r"\.{4,}", "...", t)
    t = re.sub(r"\s+", " ", t).strip()
    if t and not t.endswith("...") and t[-1] not in ("။", "၊", "?", "!", "？", "！"):
        t += "။"
    return t


def burmese_spoken_char_len(text: str) -> int:
    clean = re.sub(r"[\s။၊,\.!\?…\-—–\"“”‘’()（）]+", "", strip_all_tags(text))
    return len(clean)


def normalize_emotion_key(raw_emo: str) -> str:
    low = raw_emo.strip().lower()
    if not low:
        return ""
    for k in SHORT_EMOTION_CUES:
        if k != "normal" and k in low:
            return k
    if any(w in low for w in ("ဒေါသ", "အော်", "စိတ်ဆိုး")):
        return "angry"
    if any(w in low for w in ("ငို", "ဝမ်းနည်း", "ဆွေး")):
        return "crying"
    if any(w in low for w in ("တိုးတိုး", "ခိုး")):
        return "whisper"
    if any(w in low for w in ("ကြောက်", "ထိတ်")):
        return "fearful"
    if any(w in low for w in ("အံ့ဩ", "လန့်")):
        return "surprised"
    if any(w in low for w in ("လှောင်", "မဲ့")):
        return "mocking"
    if any(w in low for w in ("ချွဲ", "နွဲ့", "ချစ်စရာ", "sajiao", "coquettish")):
        return "cute"
    if any(w in low for w in ("ပျော်", "ရယ်")):
        return "happy"
    return ""


def extract_voice_tag(
    text: str,
) -> tuple[
    Literal["male", "female"],
    Literal["deep", "normal", "high"],
    int,
    int,
    str,
    bool,
    str,
]:
    gender: Literal["male", "female"] = DEFAULT_MANUAL_GENDER
    voice_size: Literal["deep", "normal", "high"] = "normal"
    speaker_slot: int = 1
    rate_pct: int = DEFAULT_RATE_PCT
    emotion_tag: str = ""
    is_monologue: bool = False

    if is_skip_bgm_marker(text):
        return gender, voice_size, speaker_slot, rate_pct, emotion_tag, is_monologue, ""

    for _ in range(4):
        m = LEADING_BRACKET_REGEX.match(text)
        if m:
            raw_tag = m.group(1).strip()
            low_tag = raw_tag.lower()
            if any(k in low_tag for k in ("inner", "thought", "mono", "voiceover")):
                is_monologue = True
                text = text[m.end() :]
                continue

            m_compact = re.match(
                r"^([mf])\s*([1-9])(?:\s*[:,\s]\s*(.*))?$", raw_tag, re.IGNORECASE
            )
            if m_compact:
                gender = "male" if m_compact.group(1).lower() == "m" else "female"
                speaker_slot = ((int(m_compact.group(2)) - 1) % 5) + 1
                rest = (m_compact.group(3) or "").strip()
                for tok in re.split(r"[:,\s]+", rest):
                    tok_l = tok.strip().lower()
                    if tok_l in ("deep", "big", "boss", "old", "ကြီး"):
                        voice_size = "deep"
                    elif tok_l in ("high", "small", "child", "boy", "girl", "သေး"):
                        voice_size = "high"
                    elif tok_l in ("inner", "thought", "mono"):
                        is_monologue = True
                    elif tok_l:
                        parsed = parse_speed_token(tok_l)
                        if parsed is not None:
                            rate_pct = parsed
                text = text[m.end() :]
                continue

            tokens = [
                t.strip().lower()
                for t in re.split(r"[:,\s]+", raw_tag)
                if t.strip()
            ]
            if tokens and tokens[0] in ("male", "female", "m", "f", "ကျား", "မ"):
                gender = "male" if tokens[0] in ("male", "m", "ကျား") else "female"
                voice_assigned = False
                slot_assigned = False

                for tok in tokens[1:]:
                    if tok in ("deep", "big", "boss", "old", "ကြီး"):
                        voice_size = "deep"
                        voice_assigned = True
                    elif tok in ("high", "small", "child", "boy", "girl", "သေး"):
                        voice_size = "high"
                        voice_assigned = True
                    elif tok in ("inner", "thought", "mono"):
                        is_monologue = True
                    elif tok in ("normal", "lead", "friend", "ပုံမှန်"):
                        if not voice_assigned:
                            voice_size = "normal"
                            voice_assigned = True
                        else:
                            rate_pct = DEFAULT_RATE_PCT
                    elif not slot_assigned and re.fullmatch(r"[1-9]", tok):
                        speaker_slot = ((int(tok) - 1) % 5) + 1
                        slot_assigned = True
                    else:
                        parsed = parse_speed_token(tok)
                        if parsed is not None:
                            rate_pct = parsed

                text = text[m.end() :]
                continue

        m_emo = LEADING_PAREN_REGEX.match(text)
        if m_emo:
            emo_raw = m_emo.group(1).strip()
            if any(k in emo_raw.lower() for k in ("inner", "thought", "mono")):
                is_monologue = True
            else:
                emotion_tag = emo_raw
            text = text[m_emo.end() :]
            continue

        break

    return gender, voice_size, speaker_slot, rate_pct, emotion_tag, is_monologue, strip_all_tags(text)


def parse_timestamp_str(val) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    ts = str(val).strip()
    if re.fullmatch(r"\d+(\.\d+)?", ts):
        return float(ts)

    ms = 0.0
    if "," in ts:
        main_part, ms_part = ts.rsplit(",", 1)
        ms_digits = re.sub(r"\D", "", ms_part)
        if ms_digits:
            ms = float(f"0.{ms_digits}")
        parts = [int(p) for p in re.split(r"[:.]", main_part) if p.strip().isdigit()]
    elif ":" in ts:
        raw_parts = ts.split(":")
        if "." in raw_parts[-1]:
            sec_str, ms_part = raw_parts[-1].split(".", 1)
            ms_digits = re.sub(r"\D", "", ms_part)
            if ms_digits:
                ms = float(f"0.{ms_digits}")
            raw_parts[-1] = sec_str
        parts = [int(p) for p in raw_parts if p.strip().isdigit()]
    else:
        raw_parts = [p for p in ts.split(".") if p.strip().isdigit()]
        if len(raw_parts) >= 4:
            ms = float(f"0.{raw_parts[-1]}")
            parts = [int(p) for p in raw_parts[:-1]]
        else:
            parts = [int(p) for p in raw_parts]

    if len(parts) >= 3:
        return parts[-3] * 3600 + parts[-2] * 60 + parts[-1] + ms
    if len(parts) == 2:
        return parts[0] * 60 + parts[1] + ms
    if len(parts) == 1:
        return parts[0] + ms
    return 0.0


def parse_web_reply_to_lines(raw_text: str) -> list[DialogueLine]:
    text = re.sub(
        r"^```(?:srt|text|markdown|json)?\s*|\s*```$",
        "",
        raw_text.strip(),
        flags=re.IGNORECASE | re.MULTILINE,
    ).strip()
    if not text:
        raise ValueError("Empty reply from Gemini Web.")

    lines_out: list[DialogueLine] = []
    raw_lines = text.splitlines()
    i = 0
    while i < len(raw_lines):
        line_str = raw_lines[i].strip()
        m = TIMELINE_REGEX.search(line_str)
        if m:
            start_s = parse_timestamp_str(m.group("start"))
            end_s = parse_timestamp_str(m.group("end"))
            if end_s <= start_s:
                end_s = start_s + 1.5

            after = line_str[m.end() :].strip(" :|-")
            text_parts = [after] if after else []

            i += 1
            while i < len(raw_lines):
                nxt = raw_lines[i].strip()
                if not nxt:
                    i += 1
                    break
                if TIMELINE_REGEX.search(nxt):
                    break
                if (
                    re.match(r"^\d+(?:\s*\[.*\])?$", nxt)
                    and i + 1 < len(raw_lines)
                    and TIMELINE_REGEX.search(raw_lines[i + 1])
                ):
                    break
                text_parts.append(nxt)
                i += 1

            full_text = " ".join(p for p in text_parts if p).strip()
            if full_text and not is_skip_bgm_marker(full_text):
                gender, voice_size, speaker_slot, rate_pct, emotion_tag, is_mono, clean_text = (
                    extract_voice_tag(full_text)
                )
                if clean_text:
                    lines_out.append(
                        DialogueLine(
                            start_sec=start_s,
                            end_sec=end_s,
                            gender=gender,
                            voice_size=voice_size,
                            rate_pct=rate_pct,
                            speaker_slot=speaker_slot,
                            emotion_tag=emotion_tag,
                            is_inner_monologue=is_mono,
                            burmese_text=clean_text,
                        )
                    )
        else:
            i += 1

    if not lines_out:
        raise ValueError("Could not parse timeline dialogue from Gemini Web reply.")
    return sorted(lines_out, key=lambda x: x.start_sec)


def parse_translated_chunk_locked_to_asr(
    raw_reply: str, chunk_segments: list[dict]
) -> list[DialogueLine]:
    text = re.sub(
        r"^```(?:srt|text|markdown|json)?\s*|\s*```$",
        "",
        raw_reply.strip(),
        flags=re.IGNORECASE | re.MULTILINE,
    ).strip()

    seg_by_idx = {int(s["index"]): s for s in chunk_segments}
    translated_by_idx: dict[int, tuple[str, str, str, int, int, bool, str]] = {}
    skipped_bgm_idxs: set[int] = set()

    raw_lines = text.splitlines()
    i = 0
    while i < len(raw_lines):
        row = raw_lines[i].strip()

        m_time = TIMELINE_REGEX.search(row)
        if m_time:
            blk_idx: Optional[int] = None
            if i > 0:
                m_prev = re.match(r"^(\d+)", raw_lines[i - 1].strip())
                if m_prev:
                    blk_idx = int(m_prev.group(1))

            after = row[m_time.end() :].strip(" :|-")
            parts = [after] if after else []
            i += 1
            while i < len(raw_lines):
                nxt = raw_lines[i].strip()
                if not nxt:
                    i += 1
                    break
                if TIMELINE_REGEX.search(nxt):
                    break
                if (
                    re.match(r"^\d+(?:\s*\[.*\])?$", nxt)
                    and i + 1 < len(raw_lines)
                    and TIMELINE_REGEX.search(raw_lines[i + 1])
                ):
                    break
                parts.append(nxt)
                i += 1

            full_t = " ".join(p for p in parts if p).strip()
            if blk_idx in seg_by_idx:
                if is_skip_bgm_marker(full_t):
                    skipped_bgm_idxs.add(blk_idx)
                elif full_t:
                    g, vs, sl, rp, emo, is_m, clean_t = extract_voice_tag(full_t)
                    if clean_t:
                        translated_by_idx[blk_idx] = (g, vs, emo, sl, rp, is_m, clean_t)
            continue

        m_num = re.match(r"^(\d+)\s*[|.\):]\s*(.+)$", row)
        if m_num:
            cand_idx = int(m_num.group(1))
            if cand_idx in seg_by_idx and "-->" not in m_num.group(2):
                rhs = m_num.group(2).strip()
                if is_skip_bgm_marker(rhs):
                    skipped_bgm_idxs.add(cand_idx)
                else:
                    g, vs, sl, rp, emo, is_m, clean_t = extract_voice_tag(rhs)
                    if clean_t:
                        translated_by_idx[cand_idx] = (g, vs, emo, sl, rp, is_m, clean_t)
        i += 1

    if skipped_bgm_idxs:
        print(f"  -> [BGM/Noise Filter] Gemini skipped {len(skipped_bgm_idxs)} noise/song line(s).")

    def _merge_seg_metadata(
        seg: dict, g: str, vs: str, emo: str, sl: int, rp: int, is_m: bool, clean_t: str
    ) -> DialogueLine:
        ai_locked = bool(seg.get("ai_cast_locked", False))
        actually_used_minicpm = bool(seg.get("used_minicpm", False))
        final_g = g
        final_vs = vs
        final_sl = sl
        final_mono = is_m or bool(seg.get("is_inner_monologue", False))
        final_emo = emo

        if ai_locked:
            seg_g = seg.get("gender")
            seg_sl = seg.get("speaker_slot")
            seg_vs = seg.get("voice_size")

            if actually_used_minicpm:
                if seg_g in ("male", "female"):
                    final_g = seg_g
                if isinstance(seg_sl, int) and 1 <= seg_sl <= 5:
                    final_sl = int(seg_sl)
                if seg_vs in ("deep", "normal", "high"):
                    final_vs = seg_vs
            else:
                f0_conf = bool(seg.get("f0_gender_confident", False))
                if seg_g in ("male", "female") and (LOCAL_DIARIZER_OVERRIDE_GENDER or f0_conf):
                    final_g = seg_g
                if final_g == seg_g:
                    if isinstance(seg_sl, int) and 1 <= seg_sl <= 5:
                        final_sl = int(seg_sl)
                    if seg_vs in ("deep", "normal", "high"):
                        final_vs = seg_vs
                else:
                    final_vs = "normal"

            seg_emo = str(seg.get("emotion", "")).strip().lower()
            if not final_emo and seg_emo and seg_emo != "neutral":
                final_emo = seg_emo

        return DialogueLine(
            start_sec=float(seg["start_sec"]),
            end_sec=float(seg["end_sec"]),
            chinese_text=str(seg.get("text", "")),
            gender=final_g,  # type: ignore[arg-type]
            voice_size=final_vs,  # type: ignore[arg-type]
            rate_pct=rp,
            speaker_slot=final_sl,
            emotion_tag=final_emo,
            is_inner_monologue=final_mono,
            ai_cast_locked=ai_locked,
            has_overlap=bool(seg.get("has_overlap", False)),
            clean_ref_start=(
                float(seg["clean_ref_start"])
                if seg.get("clean_ref_start") is not None
                else None
            ),
            clean_ref_end=(
                float(seg["clean_ref_end"])
                if seg.get("clean_ref_end") is not None
                else None
            ),
            ref_purity_score=float(seg.get("ref_purity_score", 0.0) or 0.0),
            ref_gender_mismatch=bool(seg.get("ref_gender_mismatch", False)),
            snr_db=float(seg.get("snr_db", 0.0) or 0.0),
            line_f0_hz=(
                float(seg["line_f0_hz"]) if seg.get("line_f0_hz") is not None else None
            ),
            burmese_text=clean_t,
        )

    matched_total = len(translated_by_idx) + len(skipped_bgm_idxs)
    if matched_total >= max(1, int(len(chunk_segments) * 0.6)):
        locked_lines: list[DialogueLine] = []
        for seg in chunk_segments:
            idx = int(seg["index"])
            if idx in skipped_bgm_idxs or idx not in translated_by_idx:
                continue
            g, vs, emo, sl, rp, is_m, clean_t = translated_by_idx[idx]
            locked_lines.append(_merge_seg_metadata(seg, g, vs, emo, sl, rp, is_m, clean_t))
        return locked_lines

    parsed = parse_web_reply_to_lines(raw_reply)
    if len(parsed) == len(chunk_segments):
        merged_fallback: list[DialogueLine] = []
        for line, seg in zip(parsed, chunk_segments):
            merged_fallback.append(
                _merge_seg_metadata(
                    seg,
                    line.gender,
                    line.voice_size,
                    line.emotion_tag,
                    line.speaker_slot,
                    line.rate_pct,
                    line.is_inner_monologue,
                    line.burmese_text,
                )
            )
        return merged_fallback
    return parsed


# ======================== GPU SERVER CLIENT (NO PROXY) ========================
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

_CPU_ROUTE_CACHE: dict = {"url": None}


def _auth_headers_for(server_url: str) -> dict:
    """v9 hybrid: the VPS CPU server (when a token is configured there)
    requires an X-Dub-Token header; the local GPU server never does."""
    if CPU_SERVER_TOKEN and CPU_SERVER_URL and server_url.rstrip("/") == CPU_SERVER_URL.rstrip("/"):
        return {"X-Dub-Token": CPU_SERVER_TOKEN}
    return {}


_TUNNEL_PROC = None


def _ensure_tunnel() -> None:
    """v13: when cpu_server_url points at a local SSH-tunnel port and
    cpu_server_ssh is configured, start the tunnel ourselves if it is
    down. Key auth only (BatchMode) so no password prompt can appear;
    the ssh process is detached and keeps serving later runs, exactly
    like the old tunnel window - except nobody has to open it."""
    global _TUNNEL_PROC
    if not CPU_SERVER_SSH or not CPU_SERVER_URL:
        return
    m = re.match(r"https?://127\.0\.0\.1:(\d+)", CPU_SERVER_URL.strip())
    if not m:
        return
    if check_gpu_server_alive(CPU_SERVER_URL):
        return
    cmd = [
        "ssh", "-N",
        "-o", "BatchMode=yes",
        "-o", "ExitOnForwardFailure=yes",
        "-o", "ServerAliveInterval=15",
        "-o", "ServerAliveCountMax=4",
        "-L", f"{m.group(1)}:127.0.0.1:8000",
        CPU_SERVER_SSH,
    ]
    try:
        flags = 0
        if os.name == "nt":
            flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
        _TUNNEL_PROC = subprocess.Popen(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=flags,
        )
        print(f"  [Tunnel] SSH tunnel \u1021\u101c\u102d\u102f\u1021\u101c\u1031\u103b\u102c\u1000\u103a \u1016\u103d\u1004\u1037\u103a\u1014\u1031\u1015\u102b\u101e\u100a\u103a ({CPU_SERVER_SSH})...")
        import time as _time
        for _ in range(20):
            _time.sleep(1)
            if check_gpu_server_alive(CPU_SERVER_URL):
                print("  [Tunnel] Tunnel \u1010\u1000\u103a\u101c\u102c\u1015\u103c\u102e")
                return
        print("  [Tunnel Warn] Tunnel \u1019\u1010\u1000\u103a\u101c\u102c\u1015\u102b - SSH key login \u1005\u1005\u103a\u1015\u102b (\u101e\u102d\u102f\u1037) 3_open_vps_tunnel.bat \u1000\u102d\u102f \u101c\u1000\u103a\u1016\u103c\u1004\u1037\u103a \u1016\u103d\u1004\u1037\u103a\u1015\u102b")
    except Exception as e:
        print(f"  [Tunnel Warn] {e}")


def cpu_route_url() -> str:
    """v9 hybrid: ASR / analyze / Demucs go to the VPS CPU server when
    cpu_server_url is set in dub_config.json (MiniCPM stays local - it
    needs the GPU). If the CPU server is configured but unreachable,
    fall back to the local GPU server so a VPS outage never blocks a
    dub (the PC just carries the load for that run, as before)."""
    if not CPU_SERVER_URL:
        return GPU_SERVER_URL
    if _CPU_ROUTE_CACHE["url"] is None:
        _ensure_tunnel()
        if check_gpu_server_alive(CPU_SERVER_URL):
            print(f"  [CPU Server ON] {CPU_SERVER_URL} (VPS) -> analyze/Demucs \u1000\u102d\u102f VPS \u1019\u103e\u102c \u101c\u102f\u1015\u103a\u1019\u100a\u103a")
            _CPU_ROUTE_CACHE["url"] = CPU_SERVER_URL
        else:
            print(f"  [CPU Server OFF] {CPU_SERVER_URL} \u1006\u1000\u103a\u101e\u103d\u101a\u103a \u1019\u101b -> local GPU server \u1015\u1032 \u101e\u102f\u1036\u1038\u1019\u100a\u103a (PC load \u1010\u1000\u103a\u1014\u102d\u102f\u1004\u103a\u101e\u100a\u103a)")
            _CPU_ROUTE_CACHE["url"] = GPU_SERVER_URL
    elif _CPU_ROUTE_CACHE["url"] == CPU_SERVER_URL:
        # v18: the tunnel has died mid-run twice (10054 -> 10061) while
        # this cache still said ON. Re-probe on every later call and
        # respawn the tunnel if it dropped; if it stays down, use the
        # local server for this stage only - the next stage re-checks.
        if not check_gpu_server_alive(CPU_SERVER_URL):
            print("  [Tunnel] connection dropped - reopening...")
            _ensure_tunnel()
            if not check_gpu_server_alive(CPU_SERVER_URL):
                print("  [CPU Server OFF] tunnel down -> local GPU server for this stage")
                return GPU_SERVER_URL
    return _CPU_ROUTE_CACHE["url"]


_SEP_CHUNK_BYTES = 32 * 1024 * 1024


def _sep_post_form(server_url: str, path: str, fields: dict,
                   file_field: str = None, file_name: str = None,
                   file_bytes: bytes = None, timeout: int = 300) -> dict:
    boundary = f"----SepBoundary{uuid.uuid4().hex}"
    body = io.BytesIO()
    for k, v in (fields or {}).items():
        body.write(f"--{boundary}\r\n".encode("utf-8"))
        body.write(f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode("utf-8"))
        body.write(f"{v}\r\n".encode("utf-8"))
    if file_field:
        body.write(f"--{boundary}\r\n".encode("utf-8"))
        body.write(f'Content-Disposition: form-data; name="{file_field}"; filename="{file_name}"\r\n'.encode("utf-8"))
        body.write(b"Content-Type: application/octet-stream\r\n\r\n")
        body.write(file_bytes or b"")
        body.write(b"\r\n")
    body.write(f"--{boundary}--\r\n".encode("utf-8"))
    payload = body.getvalue()
    headers = {
        "Content-Type": f"multipart/form-data; boundary={boundary}",
        "Content-Length": str(len(payload)),
    }
    headers.update(_auth_headers_for(server_url))
    req = urllib.request.Request(
        server_url.rstrip("/") + path, data=payload, headers=headers, method="POST"
    )
    with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _sep_get_json(server_url: str, path: str, timeout: int = 60) -> dict:
    req = urllib.request.Request(
        server_url.rstrip("/") + path,
        headers=_auth_headers_for(server_url), method="GET",
    )
    with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _sep_download_resume(server_url: str, job_id: str, stem: str,
                         dest: Path, total: int) -> bool:
    """Download one stem with HTTP Range resume: if the tunnel drops
    mid-download, continue from the bytes already on disk instead of
    starting the ~1.4GB stem over."""
    import time as _time

    url = f"{server_url.rstrip('/')}/separate_vocals/result/{job_id}/{stem}"
    have = dest.stat().st_size if dest.exists() else 0
    if total and have > total:
        dest.unlink()
        have = 0
    attempts = 0
    while (not total) or have < total:
        attempts += 1
        if attempts > 80:
            return False
        headers = dict(_auth_headers_for(server_url))
        if have:
            headers["Range"] = f"bytes={have}-"
        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with _NO_PROXY_OPENER.open(req, timeout=300) as resp:
                mode = "ab" if (have and resp.status == 206) else "wb"
                if mode == "wb":
                    have = 0
                with open(dest, mode) as f:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        have += len(chunk)
        except Exception as e:
            print(f"    [CPU Server] {stem} download interrupted ({e}); resume from {have // (1024 * 1024)} MB...")
            # v27: 10061 means the tunnel process itself is gone -
            # respawn it instead of burning all 80 attempts against a
            # dead port while the finished stems sit on the VPS.
            if "10061" in str(e):
                _ensure_tunnel()
            _time.sleep(5)
    return dest.exists() and (not total or dest.stat().st_size == total)


def request_remote_separate(server_url: str, raw_audio: Path, out_vocals: Path, out_bgm: Path) -> bool:
    """v11 hybrid: chunked/resumable Demucs on the CPU (VPS) server.
    The v9 single 1.4GB POST died when the SSH tunnel dropped
    mid-transfer; now the audio goes up in 32MB parts (each retried),
    Demucs runs server-side in the background while this client polls,
    and the stems download with Range resume. Returns False on any
    failure so the caller falls back to local Demucs."""
    import time as _time

    try:
        size = raw_audio.stat().st_size
        num_parts = (size + _SEP_CHUNK_BYTES - 1) // _SEP_CHUNK_BYTES
        print(f"  -> [CPU Server] Demucs ကို VPS မှာ လုပ်နေပါသည် (chunked upload {size // (1024 * 1024)} MB, {num_parts} parts)...")
        start = _sep_post_form(
            server_url, "/separate_vocals/start",
            {"file_size": size, "num_parts": num_parts, "filename": "original_audio.wav"},
        )
        job_id = str(start.get("id") or "")
        if start.get("status") != "ok" or not job_id:
            print(f"  [CPU Server Warn] separate start failed: {start}")
            return False
        with open(raw_audio, "rb") as f:
            for i in range(num_parts):
                data = f.read(_SEP_CHUNK_BYTES)
                ok_part = False
                for attempt in range(4):
                    try:
                        r = _sep_post_form(
                            server_url, f"/separate_vocals/chunk/{job_id}",
                            {"index": i}, file_field="part",
                            file_name=f"part{i}", file_bytes=data, timeout=600,
                        )
                        if r.get("status") == "ok" and int(r.get("received") or 0) == len(data):
                            ok_part = True
                            break
                    except Exception as e:
                        print(f"    [CPU Server] part {i + 1}/{num_parts} attempt {attempt + 1} failed ({e}); retrying...")
                        _time.sleep(5)
                if not ok_part:
                    print(f"  [CPU Server Warn] upload part {i + 1} failed after retries -> local Demucs သုံးမည်")
                    return False
                if (i + 1) % 8 == 0 or i + 1 == num_parts:
                    print(f"    [CPU Server] uploaded {i + 1}/{num_parts} parts")
        _sep_post_form(server_url, f"/separate_vocals/run/{job_id}", {})
        print(f"  -> [CPU Server] Demucs running on VPS (job {job_id[:8]}); waiting...")
        deadline = _time.time() + 7200
        status: dict = {}
        _job_t0 = _time.time()
        _last_beat = 0.0
        _last_pct = None
        while _time.time() < deadline:
            try:
                status = _sep_get_json(server_url, f"/separate_vocals/status/{job_id}")
            except Exception:
                # v27: a dead tunnel fails every poll - try to respawn
                # it (health-checks first, so this is cheap when the
                # outage is on the VPS side instead).
                _ensure_tunnel()
                _time.sleep(20)
                continue
            state = status.get("state")
            if state == "done":
                break
            if state == "error":
                print(f"  [CPU Server Warn] VPS Demucs error: {status.get('error')}")
                return False
            # v25 heartbeat + v26: the server parses demucs's own
            # progress bar, so show the real % whenever it moves.
            _pct = status.get("pct")
            _now = _time.time()
            if (_pct is not None and _pct != _last_pct) or _now - _last_beat >= 60:
                _last_beat = _now
                _last_pct = _pct
                if _pct is not None:
                    print(f"    [CPU Server] Demucs on VPS... {_pct}% | {int(_now - _job_t0)}s elapsed")
                else:
                    print(f"    [CPU Server] Demucs on VPS... {int(_now - _job_t0)}s elapsed (state: {state})")
            _time.sleep(20)
        else:
            print("  [CPU Server Warn] VPS Demucs timeout -> local Demucs သုံးမည်")
            return False
        ok_v = _sep_download_resume(server_url, job_id, "vocals", out_vocals, int(status.get("vocals_size") or 0))
        ok_b = _sep_download_resume(server_url, job_id, "no_vocals", out_bgm, int(status.get("no_vocals_size") or 0))
        ok = bool(
            ok_v and ok_b
            and out_vocals.exists() and out_vocals.stat().st_size > 0
            and out_bgm.exists() and out_bgm.stat().st_size > 0
        )
        if ok:
            print(f"  -> [CPU Server OK] Demucs done on VPS (device={status.get('device')})")
        return ok
    except Exception as e:
        print(f"  [CPU Server Warn] remote Demucs failed ({e}) -> local Demucs သုံးမည်")
        return False


def check_gpu_server_alive(server_url: str) -> Optional[dict]:
    if not USE_GPU_SERVER or not server_url.strip():
        return None
    url = server_url.rstrip("/") + "/health"
    try:
        req = urllib.request.Request(url, method="GET")
        with _NO_PROXY_OPENER.open(req, timeout=3.0) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                if data.get("status") == "ok":
                    return data
    except Exception:
        pass
    return None


def request_gpu_server_free_vram(server_url: str) -> None:
    """Single-PC Mode: Demucs CUDA မRun ခင် GPU Server ထဲက Model VRAM တွေကို ရှင်းပေးခြင်း"""
    if not USE_GPU_SERVER or not server_url.strip():
        return
    url = server_url.rstrip("/") + "/free_vram"
    try:
        req = urllib.request.Request(url, data=b"", method="POST")
        with _NO_PROXY_OPENER.open(req, timeout=15.0) as resp:
            if resp.status == 200:
                print("  -> [Single-PC VRAM] Cleared GPU Server VRAM before Demucs CUDA.")
    except Exception:
        pass


def _ensure_vocals_16k(
    vocals_wav: Path, work_dir: Path, hw: HardwareProfile
) -> Path:
    vocals_16k = work_dir / "vocals_16k_mono.wav"
    if vocals_16k.exists() and vocals_16k.stat().st_size > 1000:
        return vocals_16k
    subprocess.run(
        [
            hw.ffmpeg_bin,
            "-y",
            "-i",
            str(vocals_wav),
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            str(vocals_16k),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    return vocals_16k


def _ensure_visual_proxy_video(
    video_path: Optional[Path], work_dir: Path, hw: HardwareProfile
) -> Optional[Path]:
    if video_path is None or not video_path.exists():
        return None
    proxy_mp4 = work_dir / "visual_proxy_480p_10fps.mp4"
    if proxy_mp4.exists() and proxy_mp4.stat().st_size > 1000:
        return proxy_mp4
    try:
        subprocess.run(
            [
                hw.ffmpeg_bin,
                "-y",
                "-threads",
                str(hw.ffmpeg_threads),
                "-i",
                str(video_path),
                "-an",
                "-vf",
                "scale=w=480:h=854:force_original_aspect_ratio=decrease,scale=trunc(iw/2)*2:trunc(ih/2)*2,fps=10",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "28",
                "-movflags",
                "+faststart",
                str(proxy_mp4),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        if proxy_mp4.exists() and proxy_mp4.stat().st_size > 1000:
            return proxy_mp4
    except Exception as e:
        print(f"  [Visual Proxy Warn] {e}")
    return None


class _ProgressReader(io.BytesIO):
    """v14: BytesIO that prints upload progress while urllib streams
    it - a 176-268MB POST to the VPS used to look completely frozen."""

    def __init__(self, data: bytes, label: str):
        super().__init__(data)
        import time as _time

        self._time = _time
        self._total = len(data)
        self._label = label
        self._sent = 0
        self._last_print = 0.0

    def read(self, n: int = -1) -> bytes:
        chunk = super().read(n)
        if chunk:
            self._sent += len(chunk)
            now = self._time.time()
            if now - self._last_print >= 2.0 or self._sent >= self._total:
                self._last_print = now
                pct = (self._sent * 100 // self._total) if self._total else 100
                print(f"    [{self._label} Upload] {self._sent // (1024 * 1024)}/{self._total // (1024 * 1024)} MB ({pct}%)")
        return chunk


def _start_remote_watcher(server_url: str, kind: str):
    """v14: while a long VPS request runs, print live progress so the
    dub window never sits silent: analyze polls the server's progress
    endpoint (phase + segments done/total), ASR prints elapsed time.
    Returns an Event the caller sets when the request finishes."""
    import threading
    import time as _time

    stop = threading.Event()
    if not (CPU_SERVER_URL and server_url.rstrip("/") == CPU_SERVER_URL.rstrip("/")):
        return stop

    def _run() -> None:
        t0 = _time.time()
        last = ""
        while not stop.wait(10):
            el = int(_time.time() - t0)
            line = ""
            if kind == "analyze":
                try:
                    p = _sep_get_json(server_url, "/analyze_vocals/progress", timeout=8)
                    if p.get("active"):
                        if p.get("phase") == "diarize":
                            # v24: diarize is one long pyannote call with
                            # no progress of its own; the done/total still
                            # hold the finished pitch numbers, and showing
                            # "100%" for 30 min reads as "stuck". Say so.
                            line = f"    [VPS Analyze] diarize - pyannote working on VPS (this step has no %) | {el}s"
                        else:
                            line = f"    [VPS Analyze] {p.get('phase')} {p.get('done')}/{p.get('total')} ({p.get('pct')}%) | {el}s"
                except Exception:
                    line = ""
            if not line:
                line = f"    [VPS {kind}] processing... {el}s elapsed"
            if line != last:
                print(line)
                last = line

    threading.Thread(target=_run, daemon=True).start()
    return stop


class _JobUnsupported(Exception):
    """Raised when the remote server has no v15 ASR job endpoints yet
    (404 on start) so the caller falls back to the synchronous POST."""


def _request_remote_asr_job(
    server_url: str,
    vocals_16k: Path,
    req_engine: str,
    language: str,
    beam_size: int,
) -> Optional[dict]:
    """v15: ASR on the VPS as a job - chunked upload (per-part retry),
    background transcription with NO total timeout, status polling,
    then the result JSON. Replaces the synchronous POST on the VPS
    route, whose 1800s client timeout killed every long-drama ASR."""
    import time as _time
    import urllib.error as _urlerr

    try:
        size = vocals_16k.stat().st_size
        num_parts = (size + _SEP_CHUNK_BYTES - 1) // _SEP_CHUNK_BYTES
        print(f"  -> [CPU Server] ASR job upload (chunked): {size // (1024 * 1024)} MB in {num_parts} parts...")
        try:
            start = _sep_post_form(
                server_url, "/transcribe_zh/start",
                {"file_size": size, "num_parts": num_parts},
            )
        except _urlerr.HTTPError as e:
            if e.code == 404:
                raise _JobUnsupported()
            raise
        job_id = str(start.get("id") or "")
        if start.get("status") != "ok" or not job_id:
            print(f"  [ASR Warn] job start failed: {start}")
            return None
        with open(vocals_16k, "rb") as f:
            for i in range(num_parts):
                data = f.read(_SEP_CHUNK_BYTES)
                ok_part = False
                for attempt in range(4):
                    try:
                        r = _sep_post_form(
                            server_url, f"/transcribe_zh/chunk/{job_id}",
                            {"index": i}, file_field="part",
                            file_name=f"part{i}", file_bytes=data, timeout=600,
                        )
                        if r.get("status") == "ok" and int(r.get("received") or 0) == len(data):
                            ok_part = True
                            break
                    except Exception as e:
                        print(f"    [ASR Upload] part {i + 1}/{num_parts} attempt {attempt + 1} failed ({e}); retrying...")
                        _time.sleep(5)
                if not ok_part:
                    print(f"  [ASR Warn] upload part {i + 1} failed after retries")
                    return None
                print(f"    [ASR Upload] {i + 1}/{num_parts} parts ({(i + 1) * 100 // num_parts}%)")
        _sep_post_form(
            server_url, f"/transcribe_zh/run/{job_id}",
            {
                "language": language, "beam_size": beam_size,
                "asr_engine": req_engine, "hf_token": HF_TOKEN,
            },
        )
        print(f"  -> [CPU Server] ASR running on VPS (job {job_id[:8]}); waiting...")
        t0 = _time.time()
        deadline = t0 + 14400
        last_print = 0.0
        while _time.time() < deadline:
            try:
                st = _sep_get_json(server_url, f"/transcribe_zh/status/{job_id}", timeout=15)
            except Exception:
                _time.sleep(15)
                continue
            state = st.get("state")
            if state == "done":
                res = _sep_get_json(server_url, f"/transcribe_zh/result/{job_id}", timeout=120)
                print(f"  -> [CPU Server OK] ASR done on VPS ({int(_time.time() - t0)}s)")
                return res
            if state == "error":
                print(f"  [ASR Warn] VPS ASR error: {st.get('error')}")
                return None
            if _time.time() - last_print >= 30:
                last_print = _time.time()
                print(f"    [VPS ASR] processing... {int(_time.time() - t0)}s elapsed")
            _time.sleep(15)
        print("  [ASR Warn] VPS ASR job timeout (4h)")
        return None
    except _JobUnsupported:
        raise
    except Exception as e:
        print(f"  [ASR Warn] remote ASR job failed: {e}")
        return None


def request_local_asr_transcribe(
    server_url: str,
    vocals_wav: Path,
    work_dir: Path,
    hw: HardwareProfile,
    asr_engine: str = "minicpm",
    language: str = WHISPER_LANGUAGE,
    beam_size: int = WHISPER_BEAM_SIZE,
    video_path: Optional[Path] = None,
) -> Optional[dict]:
    if not vocals_wav.exists() or vocals_wav.stat().st_size < 1000:
        return None

    vocals_16k = _ensure_vocals_16k(vocals_wav, work_dir, hw)
    req_engine = (asr_engine or "paraformer").strip().lower()
    use_omni = req_engine in ("minicpm", "minicpm_o", "omni")

    proxy_video: Optional[Path] = None
    if use_omni and video_path is not None:
        proxy_video = _ensure_visual_proxy_video(video_path, work_dir, hw)

    # v15: VPS route uses the job flow (chunked upload + polling, no
    # total timeout). Old server without job endpoints -> sync POST.
    if not use_omni and CPU_SERVER_URL and server_url.rstrip("/") == CPU_SERVER_URL.rstrip("/"):
        try:
            return _request_remote_asr_job(
                server_url, vocals_16k, req_engine, language, beam_size
            )
        except _JobUnsupported:
            print("  [ASR] VPS server job endpoints not updated yet -> sync POST")

    url = server_url.rstrip("/") + "/transcribe_zh"
    boundary = f"----AsrBoundary{uuid.uuid4().hex}"
    body = io.BytesIO()

    def add_field(name: str, value: str) -> None:
        body.write(f"--{boundary}\r\n".encode("utf-8"))
        body.write(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"))
        body.write(f"{value}\r\n".encode("utf-8"))

    add_field("language", language)
    add_field("beam_size", str(beam_size))
    add_field("asr_engine", req_engine)
    add_field("hf_token", HF_TOKEN)

    body.write(f"--{boundary}\r\n".encode("utf-8"))
    body.write(
        b'Content-Disposition: form-data; name="vocals_audio"; filename="vocals_16k.wav"\r\n'
    )
    body.write(b"Content-Type: audio/wav\r\n\r\n")
    body.write(vocals_16k.read_bytes())
    body.write(b"\r\n")

    if proxy_video is not None and proxy_video.exists() and proxy_video.stat().st_size > 1000:
        body.write(f"--{boundary}\r\n".encode("utf-8"))
        body.write(
            b'Content-Disposition: form-data; name="video_file"; filename="proxy.mp4"\r\n'
        )
        body.write(b"Content-Type: video/mp4\r\n\r\n")
        body.write(proxy_video.read_bytes())
        body.write(b"\r\n")

    body.write(f"--{boundary}--\r\n".encode("utf-8"))

    payload = body.getvalue()
    req = urllib.request.Request(
        url,
        data=_ProgressReader(payload, "ASR"),
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Content-Length": str(len(payload)),
            **_auth_headers_for(server_url),
        },
        method="POST",
    )

    # v19: 360s was too small for a COLD server - the first run spent
    # ~18 min downloading Paraformer/VAD/ct-punc models while the
    # client gave up at 360s, even though the server finished the
    # ASR fine (83s) and its result was thrown away. Warm ASR takes
    # ~2-3 min, so 1800s is pure headroom for the one-time cold load.
    timeout_sec = 1500.0 if use_omni else 1800.0
    if not use_omni and CPU_SERVER_URL and server_url.rstrip("/") == CPU_SERVER_URL.rstrip("/"):
        timeout_sec = 1800.0  # v9: Paraformer on VPS CPU is slower than on the 3060
    # v11: the VPS route rides an SSH tunnel that can drop mid-request;
    # retry the POST a few times before giving up to the ASR fallback.
    _watch_stop = _start_remote_watcher(server_url, "asr")
    attempts = 1
    if not use_omni and CPU_SERVER_URL and server_url.rstrip("/") == CPU_SERVER_URL.rstrip("/"):
        attempts = 3
    elif not use_omni:
        # v19: one retry on the local route too - if attempt 1 died on
        # a cold-start timeout, the server is warm by the retry.
        attempts = 2
    import time as _time
    for _attempt in range(attempts):
        try:
            with _NO_PROXY_OPENER.open(req, timeout=timeout_sec) as resp:
                if resp.status == 200:
                    _watch_stop.set()
                    return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            print(f"  [ASR Warn] 3060 /transcribe_zh ({req_engine}) failed: {e}")
        if _attempt + 1 < attempts:
            print(f"  [ASR Retry] attempt {_attempt + 2}/{attempts} in 15s...")
            _time.sleep(15)
            req = urllib.request.Request(
                url,
                data=_ProgressReader(payload, "ASR"),
                headers={
                    "Content-Type": f"multipart/form-data; boundary={boundary}",
                    "Content-Length": str(len(payload)),
                    **_auth_headers_for(server_url),
                },
                method="POST",
            )
    _watch_stop.set()
    return None


def request_local_ai_voice_analysis_raw(
    server_url: str,
    vocals_wav: Path,
    segments_payload: list[dict],
    work_dir: Path,
    hw: HardwareProfile,
    video_path: Optional[Path] = None,
) -> Optional[dict]:
    # v21: make the analyze route visible in the dub window (like the
    # ASR [Route] line) - if a run dies, the last lines must show
    # exactly which machine was carrying the heaviest CPU stage.
    if CPU_SERVER_URL:
        if server_url.rstrip("/") == CPU_SERVER_URL.rstrip("/"):
            print("  [Route] Analyze = VPS")
        elif ANALYZE_ON_CPU_SERVER and DIARIZER_ENGINE not in ("minicpm",):
            print("  [Route] Analyze = PC (local) - VPS unreachable, PC carries the load")
        else:
            print("  [Route] Analyze = PC GPU (local)")
    # v28 (James's rule: GPU, never CPU, on this PC): if the LOCAL
    # server reports a CPU-only torch build, refuse to run analyze on
    # it - a silent CPU analyze is the load profile that kills this PC.
    if not (CPU_SERVER_URL and server_url.rstrip("/") == CPU_SERVER_URL.rstrip("/")):
        _h = check_gpu_server_alive(server_url)
        if _h is not None and str(_h.get("gpu", "")).strip().upper() == "CPU":
            print("  [GPU Guard] Local server က CPU mode ဖြစ်နေတယ် (torch CUDA မရ) - analyze ကို CPU နဲ့ မလုပ်ဘူး၊ ရပ်လိုက်တယ်")
            return None

    if not vocals_wav.exists() or vocals_wav.stat().st_size < 1000:
        return None

    vocals_16k = _ensure_vocals_16k(vocals_wav, work_dir, hw)
    proxy_video = (
        _ensure_visual_proxy_video(video_path, work_dir, hw)
        if DIARIZER_ENGINE != "gemini"
        else None
    )

    seg_json = json.dumps(segments_payload, ensure_ascii=False)
    req_engine = (
        DIARIZER_ENGINE
        if DIARIZER_ENGINE in ("minicpm", "pyannote", "campplus")
        else "pyannote"
    )

    url = server_url.rstrip("/") + "/analyze_vocals"
    boundary = f"----AnalyzeBoundary{uuid.uuid4().hex}"
    body = io.BytesIO()

    def add_field(name: str, value: str) -> None:
        body.write(f"--{boundary}\r\n".encode("utf-8"))
        body.write(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"))
        body.write(f"{value}\r\n".encode("utf-8"))

    add_field("segments_json", seg_json)
    add_field("diarizer_engine", req_engine)
    add_field("hf_token", HF_TOKEN)

    body.write(f"--{boundary}\r\n".encode("utf-8"))
    body.write(
        b'Content-Disposition: form-data; name="vocals_audio"; filename="vocals_16k.wav"\r\n'
    )
    body.write(b"Content-Type: audio/wav\r\n\r\n")
    body.write(vocals_16k.read_bytes())
    body.write(b"\r\n")

    if proxy_video is not None and proxy_video.exists() and proxy_video.stat().st_size > 1000:
        body.write(f"--{boundary}\r\n".encode("utf-8"))
        body.write(
            b'Content-Disposition: form-data; name="video_file"; filename="proxy.mp4"\r\n'
        )
        body.write(b"Content-Type: video/mp4\r\n\r\n")
        body.write(proxy_video.read_bytes())
        body.write(b"\r\n")

    body.write(f"--{boundary}--\r\n".encode("utf-8"))

    payload = body.getvalue()
    req = urllib.request.Request(
        url,
        data=_ProgressReader(payload, "Analyze"),
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Content-Length": str(len(payload)),
            **_auth_headers_for(server_url),
        },
        method="POST",
    )

    # v7: pyannote first run downloads the gated community-1 model
    # before diarizing; 600s was too short and every first run timed
    # out. v8: the real cost is per-segment analysis on the server
    # (YIN pitch + SenseVoice emotion for EVERY segment - a 2.3h drama
    # has ~3400 segments and takes 20-45 min). The result is cached to
    # ai_director_*_pre_cache.json, so this is one-time per video;
    # 3600s lets a long drama finish it exactly once.
    timeout_sec = 7200.0 if req_engine == "minicpm" else 3600.0
    # v11: same tunnel-drop protection as ASR - one retry for the VPS
    # route before the caller falls back to local analysis.
    _watch_stop = _start_remote_watcher(server_url, "analyze")
    attempts = 1
    if CPU_SERVER_URL and server_url.rstrip("/") == CPU_SERVER_URL.rstrip("/"):
        attempts = 2
    import time as _time
    for _attempt in range(attempts):
        try:
            with _NO_PROXY_OPENER.open(req, timeout=timeout_sec) as resp:
                if resp.status == 200:
                    _watch_stop.set()
                    return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            print(f"  [Local AI Analyzer Warn] 3060 /analyze_vocals failed: {e}")
        if _attempt + 1 < attempts:
            print(f"  [Analyzer Retry] attempt {_attempt + 2}/{attempts} in 15s...")
            _time.sleep(15)
            req = urllib.request.Request(
                url,
                data=_ProgressReader(payload, "Analyze"),
                headers={
                    "Content-Type": f"multipart/form-data; boundary={boundary}",
                    "Content-Length": str(len(payload)),
                    **_auth_headers_for(server_url),
                },
                method="POST",
            )
    _watch_stop.set()
    return None


def enrich_zh_segments_with_gpu_director(
    zh_segments: list[dict],
    vocals_path: Optional[Path],
    v_cache: Path,
    work_dir: Path,
    hw: HardwareProfile,
    gpu_info: Optional[dict],
    video_path: Optional[Path] = None,
) -> list[dict]:
    """
    HYBRID PRE-TRANSLATION STEP:
    - If MiniCPM Direct Omni ASR already ran, speakers + monologues + purity metadata are ALREADY locked -> skip 2nd pass!
    - Otherwise run MiniCPM-o 4.5 / Pyannote Community-1 to lock speakers, monologues, text corrections & ref purity.
    """
    if zh_segments and all(bool(s.get("ai_cast_locked")) for s in zh_segments):
        print(
            "  -> [Hybrid Director] MiniCPM Direct Omni ASR already locked speakers & purity -> skipping 2nd GPU pass!"
        )
        return zh_segments

    if (
        DIARIZER_ENGINE not in ("minicpm", "pyannote", "campplus")
        or gpu_info is None
        or vocals_path is None
        or SKIP_VOCAL_REMOVE
    ):
        return zh_segments

    cache_file = v_cache / f"ai_director_{DIARIZER_ENGINE}_pre_cache.json"
    analysis: Optional[dict] = None

    if cache_file.exists() and cache_file.stat().st_size > 20:
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(cached.get("lines"), list) and len(cached["lines"]) == len(zh_segments):
                analysis = cached
                print(
                    f"  [Cache] Reusing Pre-Translation AI Director ({analysis.get('method')})!"
                )
        except Exception:
            analysis = None

    if analysis is None:
        print(
            f"  -> [Hybrid Director] 3060 GPU ({DIARIZER_ENGINE.upper()}) ဖြင့် ဘာသာမပြန်ခင် "
            f"ဇာတ်ကောင်၊ စိတ်ထဲကတွေးတာနဲ့ တရုတ်စာ စစ်ဆေးနေပါသည်..."
        )
        seg_payload = [
            {
                "start_sec": float(s["start_sec"]),
                "end_sec": float(s["end_sec"]),
                "text": str(s.get("text", "")),
            }
            for s in zh_segments
        ]
        analysis = request_local_ai_voice_analysis_raw(
            (GPU_SERVER_URL if (DIARIZER_ENGINE == "minicpm" or not ANALYZE_ON_CPU_SERVER) else cpu_route_url()), vocals_path, seg_payload, work_dir, hw, video_path=video_path
        )
        if analysis and analysis.get("status") == "ok":
            cache_file.write_text(
                json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(
                f"  -> [Hybrid Director OK] method={analysis.get('method')} | speakers={analysis.get('num_speakers')}"
            )

    if not analysis or not isinstance(analysis.get("lines"), list):
        return zh_segments

    actual_method = str(analysis.get("method", ""))
    used_minicpm = "minicpm" in actual_method.lower()

    vocals_mono: Optional[np.ndarray] = None
    vocals_sr = 16000
    if not used_minicpm and vocals_path.exists():
        try:
            v_aud, vocals_sr = sf.read(str(vocals_path), dtype="float32", always_2d=True)
            vocals_mono = np.mean(v_aud, axis=1)
        except Exception:
            vocals_mono = None

    corrected_cnt = 0
    mono_cnt = 0
    bgm_dropped_cnt = 0
    enriched: list[dict] = []

    line_by_idx = {int(item.get("index", -1)): item for item in analysis["lines"]}

    for idx, orig_seg in enumerate(zh_segments):
        seg = dict(orig_seg)
        item = line_by_idx.get(idx)
        if not item:
            enriched.append(seg)
            continue

        if bool(item.get("is_bgm_singing", False)):
            bgm_dropped_cnt += 1
            continue

        g = str(item.get("gender", "female")).lower()
        sl = int(item.get("speaker_slot", 1))
        vs = str(item.get("voice_size", "normal")).lower()
        spk_lbl = str(item.get("speaker_label", "")).strip().upper()
        if not spk_lbl:
            spk_lbl = f"{'M' if g == 'male' else 'F'}{sl}"

        seg["gender"] = g if g in ("male", "female") else "female"
        seg["speaker_slot"] = max(1, min(5, sl))
        seg["voice_size"] = vs if vs in ("deep", "normal", "high") else "normal"
        seg["speaker_label"] = spk_lbl
        seg["emotion"] = str(item.get("emotion", "NEUTRAL")).upper()
        seg["is_inner_monologue"] = bool(item.get("is_inner_monologue", False))
        seg["ai_cast_locked"] = True
        seg["used_minicpm"] = used_minicpm

        # Propagate single-speaker Voice-Ref Purity metadata
        seg["has_overlap"] = bool(item.get("has_overlap", False))
        seg["clean_ref_start"] = item.get("clean_ref_start")
        seg["clean_ref_end"] = item.get("clean_ref_end")
        seg["ref_purity_score"] = float(item.get("ref_purity_score", 0.0) or 0.0)
        seg["ref_gender_mismatch"] = bool(item.get("ref_gender_mismatch", False))
        seg["snr_db"] = float(item.get("snr_db", 0.0) or 0.0)
        seg["line_f0_hz"] = item.get("line_f0_hz")

        if seg["is_inner_monologue"]:
            mono_cnt += 1

        if used_minicpm:
            seg["f0_gender_confident"] = True
        else:
            line_f0 = item.get("line_f0_hz")
            if line_f0 is None and vocals_mono is not None:
                est_f0, vr = estimate_segment_f0_hz(
                    vocals_mono, vocals_sr, float(seg["start_sec"]), float(seg["end_sec"])
                )
                line_f0 = est_f0 if vr >= 0.35 else None
            seg["f0_gender_confident"] = (
                (g == "male" and line_f0 is not None and float(line_f0) <= 142.0)
                or (g == "female" and line_f0 is not None and float(line_f0) >= 198.0)
            )

        corr_zh = str(item.get("corrected_text", "")).strip()
        orig_zh = str(seg.get("text", "")).strip()
        if corr_zh and corr_zh != orig_zh:
            seg["asr_raw_text"] = orig_zh
            seg["text"] = corr_zh
            corrected_cnt += 1

        enriched.append(seg)

    for new_i, seg in enumerate(enriched, start=1):
        seg["index"] = new_i

    if corrected_cnt or mono_cnt or bgm_dropped_cnt:
        print(
            f"  -> [Hybrid Reasoning Summary] တရုတ်စာပြင်ပြီး: {corrected_cnt} ကြောင်း | "
            f"စိတ်ထဲကတွေးတာ: {mono_cnt} ကြောင်း | သီချင်းစာသားဖယ်ရှား: {bgm_dropped_cnt} ကြောင်း"
        )
    return enriched


# ======================== ACCURACY, GHOST NOISE & VOCATIVE GUARDS ========================
_GHOST_FILLER_CHARS = {"嗯", "啊", "呃", "哦", "诶", "唉", "唔", "哎", "呵", "哈"}
_PROTECTED_SHORT_WORDS = {
    "爸", "妈", "哥", "姐", "弟", "妹", "爷", "奶", "叔", "姨", "爹", "娘",
    "喂", "好", "是", "不", "别", "走", "来", "看", "等", "滚", "行", "对",
    "爸爸", "妈妈", "哥哥", "姐姐", "弟弟", "妹妹", "爷爷", "奶奶", "叔叔", "阿姨",
    "好的", "是的", "不是", "不要", "别走", "等等", "来了", "快走", "闭嘴",
}
_ZH_SENT_END_PUNCT = ("。", "！", "？", "!", "?")
_ZH_DANGLING_TAILS = (
    "的", "了", "着", "把", "被", "给", "跟", "和", "对", "向", "在", "从", "比",
    "就", "才", "还", "也", "都", "要", "想", "会", "能", "而", "但", "可", "却",
    "因为", "所以", "但是", "不过", "虽然", "如果", "要是", "只要", "除非",
    "而且", "并且", "或者", "然后", "可是", "其实", "结果", "毕竟", "既然",
)


def _zh_clean_len(txt: str) -> int:
    return len(re.sub(r"[，。！？、；：,\.!?\s…\"“”‘’]+", "", txt or ""))


def _is_incomplete_zh_clause(txt: str) -> bool:
    t = (txt or "").strip()
    if not t:
        return False
    if not t.endswith(_ZH_SENT_END_PUNCT):
        return True
    no_punc = re.sub(r"[，。！？、；：,\.!?\s…\"“”‘’]+$", "", t)
    return any(no_punc.endswith(tail) for tail in _ZH_DANGLING_TAILS)


def _same_speaker_segments(a: dict, b: dict) -> bool:
    """Returns True ONLY when both segments are AI-verified to belong to the exact same speaker."""
    if not (bool(a.get("ai_cast_locked")) and bool(b.get("ai_cast_locked"))):
        return False
    if bool(a.get("is_inner_monologue", False)) != bool(b.get("is_inner_monologue", False)):
        return False

    lbl_a = str(a.get("speaker_label", "")).strip().upper()
    lbl_b = str(b.get("speaker_label", "")).strip().upper()
    if lbl_a and lbl_b:
        if lbl_a != lbl_b:
            return False
    else:
        if (a.get("gender"), a.get("speaker_slot")) != (b.get("gender"), b.get("speaker_slot")):
            return False

    # Acoustic F0 sanity guard: never merge across male/female pitch boundary!
    f0_a = a.get("line_f0_hz")
    f0_b = b.get("line_f0_hz")
    if f0_a is not None and f0_b is not None:
        fa, fb = float(f0_a), float(f0_b)
        if (fa <= 152.0 and fb >= 188.0) or (fa >= 188.0 and fb <= 152.0):
            return False
    return True


def merge_same_speaker_incomplete_clauses(zh_segments: list[dict]) -> list[dict]:
    """
    လူတူ (F1+F1 / M1+M1) စကားတစ်ဝက်ပြတ်နေတဲ့ တရုတ်စာကြောင်း ၂ ကြောင်းကို
    Gemini ဘာသာမပြန်ခင် ၁ ကြောင်းတည်း ပြန်ပေါင်းပေးခြင်း (တရုတ် SVO -> မြန်မာ SOV အဓိပ္ပာယ်အပြည့်ထွက်စေရန်)။
    လူမတူရင် (M1 vs F1 / F1 vs F2) ဘယ်တော့မှ မပေါင်းပါ။
    """
    if not MERGE_SAME_SPEAKER_CLAUSES or len(zh_segments) <= 1:
        return zh_segments

    merged: list[dict] = [dict(zh_segments[0])]
    merge_count = 0

    for nxt_raw in zh_segments[1:]:
        cur = merged[-1]
        nxt = dict(nxt_raw)

        if not _same_speaker_segments(cur, nxt):
            merged.append(nxt)
            continue

        gap = float(nxt["start_sec"]) - float(cur["end_sec"])
        comb_dur = float(nxt["end_sec"]) - float(cur["start_sec"])
        cur_txt = str(cur.get("text", "")).strip()
        nxt_txt = str(nxt.get("text", "")).strip()
        cur_len = _zh_clean_len(cur_txt)
        nxt_len = _zh_clean_len(nxt_txt)

        if (
            gap < -0.15
            or comb_dur > SAME_SPEAKER_MERGE_MAX_DUR_SEC
            or (cur_len + nxt_len) > SAME_SPEAKER_MERGE_MAX_ZH_CHARS
        ):
            merged.append(nxt)
            continue

        incomplete = _is_incomplete_zh_clause(cur_txt)
        short_vocative_lead = (
            cur_len <= 4
            and not cur_txt.endswith(("？", "?", "！", "!"))
            and gap <= 0.35
        )
        short_tail_continuation = (
            nxt_len <= 4
            and not cur_txt.endswith(_ZH_SENT_END_PUNCT)
            and gap <= SAME_SPEAKER_MERGE_MAX_GAP_SEC
        )

        should_merge = (
            (incomplete and gap <= SAME_SPEAKER_MERGE_MAX_GAP_SEC)
            or short_vocative_lead
            or short_tail_continuation
        )

        if not should_merge:
            merged.append(nxt)
            continue

        # Join Chinese text naturally (replace false period on short vocative with comma)
        if short_vocative_lead and cur_txt.endswith("。"):
            joined_txt = cur_txt[:-1] + "，" + nxt_txt
        elif cur_txt and cur_txt[-1] in ("，", "、", "；", ",", "…", "。", "！", "？", "!", "?"):
            joined_txt = cur_txt + nxt_txt
        else:
            joined_txt = (cur_txt + "，" + nxt_txt) if gap >= 0.12 else (cur_txt + nxt_txt)

        cur["text"] = joined_txt.strip()
        cur["end_sec"] = round(max(float(cur["end_sec"]), float(nxt["end_sec"])), 3)

        # Keep the cleanest single-speaker Voice-Ref sub-span metadata between cur and nxt
        p_cur = float(cur.get("ref_purity_score", 0.0) or 0.0)
        p_nxt = float(nxt.get("ref_purity_score", 0.0) or 0.0)
        if p_nxt > p_cur:
            cur["ref_purity_score"] = p_nxt
            cur["clean_ref_start"] = nxt.get("clean_ref_start")
            cur["clean_ref_end"] = nxt.get("clean_ref_end")
            cur["snr_db"] = nxt.get("snr_db", cur.get("snr_db", 0.0))
            cur["line_f0_hz"] = nxt.get("line_f0_hz", cur.get("line_f0_hz"))
            cur["ref_gender_mismatch"] = bool(nxt.get("ref_gender_mismatch", False))
        elif p_cur == 0.0 and p_nxt == 0.0:
            cur["ref_gender_mismatch"] = bool(
                cur.get("ref_gender_mismatch", False) or nxt.get("ref_gender_mismatch", False)
            )
        cur["has_overlap"] = bool(cur.get("has_overlap", False) or nxt.get("has_overlap", False))

        # Preserve non-NEUTRAL emotion if cur was neutral
        cur_emo = str(cur.get("emotion", "NEUTRAL")).upper()
        nxt_emo = str(nxt.get("emotion", "NEUTRAL")).upper()
        if cur_emo == "NEUTRAL" and nxt_emo != "NEUTRAL":
            cur["emotion"] = nxt_emo

        merge_count += 1

    for idx, seg in enumerate(merged, start=1):
        seg["index"] = idx

    if merge_count > 0:
        print(
            f"  -> [Same-Speaker Clause Merge] လူတူ ဝါကျတစ်ဝက်ပြတ်နေသော ({merge_count}) နေရာကို "
            f"အဓိပ္ပာယ်ပြည့်အောင် ပြန်ပေါင်းပြီးပါပြီ ({len(zh_segments)} -> {len(merged)} lines)!"
        )
    return merged


def filter_ghost_noise_segments(
    zh_segments: list[dict], vocals_path: Optional[Path]
) -> list[dict]:
    """ခြေသံ/တံခါးသံကို ASR က '嗯/啊' (0.35s အောက်) မှားဖမ်းမိတဲ့ အမှိုက်လိုင်းများ ရှင်းထုတ်ခြင်း (爸/妈 စတဲ့ ခေါ်သံများကို မဖျက်ပါ)"""
    if not FILTER_GHOST_NOISE_SEGMENTS or not zh_segments:
        return zh_segments

    vocals_mono: Optional[np.ndarray] = None
    sr = 16000
    if vocals_path is not None and vocals_path.exists() and vocals_path.stat().st_size > 1000:
        try:
            aud, sr = sf.read(str(vocals_path), dtype="float32", always_2d=True)
            vocals_mono = np.mean(aud, axis=1)
        except Exception:
            vocals_mono = None

    kept: list[dict] = []
    dropped = 0
    for i, seg in enumerate(zh_segments):
        s_t = float(seg["start_sec"])
        e_t = float(seg["end_sec"])
        dur = e_t - s_t
        txt_clean = re.sub(r"[，。！？、；：,\.!?\s…\"“”‘’]+", "", str(seg.get("text", "")))

        if not txt_clean:
            dropped += 1
            continue

        # Never drop real short kinship calls or essential 1-2 char words (爸, 妈, 哥, 姐, 走, 等...)
        if txt_clean in _PROTECTED_SHORT_WORDS:
            kept.append(dict(seg))
            continue

        is_single_filler = len(txt_clean) == 1 and txt_clean in _GHOST_FILLER_CHARS
        gap_next = (
            float(zh_segments[i + 1]["start_sec"]) - e_t
            if i + 1 < len(zh_segments)
            else 99.0
        )
        gap_prev = s_t - float(zh_segments[i - 1]["end_sec"]) if i > 0 else 99.0

        rms_val = 1.0
        if vocals_mono is not None:
            i0 = max(0, int(round(s_t * sr)))
            i1 = min(vocals_mono.shape[0], int(round(e_t * sr)))
            if i1 > i0:
                clip = vocals_mono[i0:i1]
                rms_val = float(np.sqrt(np.mean(clip * clip)) + 1e-9)

        # Drop isolated ultra-short intro/mid ghost blip (e.g. footsteps at 00:00.53 -> "嗯")
        if is_single_filler and dur <= 0.40 and (
            rms_val < 0.028 or (s_t < 1.2 and gap_next > 2.0) or (gap_prev > 2.5 and gap_next > 2.5)
        ):
            dropped += 1
            continue

        if dur < 0.30 and rms_val < 0.014:
            dropped += 1
            continue

        kept.append(dict(seg))

    if dropped:
        for idx, seg in enumerate(kept, start=1):
            seg["index"] = idx
        print(f"  -> [Ghost Noise Guard] ခြေသံ/အမှိုက် ASR ({dropped}) ကြောင်း ဖယ်ရှားပြီးပါပြီ!")
    return kept


def apply_vocative_gender_guard(lines: list[DialogueLine]) -> None:
    """
    'မိန်းမ' (老婆) လို့ လှမ်းခေါ်နေတဲ့ အဖေ/ခင်ပွန်းလိုင်းကို မိန်းကလေးအသံ မဖြစ်စေဖို့
    (သို့) 'ယောက်ျား' (老公) လို့ ခေါ်နေတာကို ယောက်ျားလေးအသံ မဖြစ်စေဖို့ စစ်ပြင်ပေးခြင်း။
    """
    fixed = 0
    for line in lines:
        zh = (line.chinese_text or "").strip()
        my = strip_all_tags(line.burmese_text)
        short_call = len(re.sub(r"[\s，。！？、,.!?]+", "", zh)) <= 6 or burmese_spoken_char_len(my) <= 10

        calls_wife = (
            bool(re.match(r"^[喂哎唉]?\s*老婆[，。！？,!?\s]*$", zh))
            or (short_call and ("老婆" in zh or my.startswith("မိန်းမ")))
        )
        calls_husband = (
            bool(re.match(r"^[喂哎唉]?\s*老公[，。！？,!?\s]*$", zh))
            or (short_call and ("老公" in zh or my.startswith("ယောက်ျား")))
        )

        if calls_wife and line.gender == "female":
            line.gender = "male"
            line.speaker_slot = 2 if any(l.gender == "male" and l.speaker_slot == 1 for l in lines) else 1
            fixed += 1
        elif calls_husband and line.gender == "male":
            line.gender = "female"
            line.speaker_slot = 2 if any(l.gender == "female" and l.speaker_slot == 1 for l in lines) else 1
            fixed += 1

    if fixed:
        print(f"  -> [Vocative Gender Guard] ခေါ်ဝေါ်ပုံ (မိန်းမ/ယောက်ျား) ကြည့်ပြီး ကျား/မ ({fixed}) ကြောင်း ပြန်တည့်ပြီးပါပြီ!")


def estimate_segment_f0_hz(
    mono: np.ndarray, sr: int, start_sec: float, end_sec: float
) -> tuple[Optional[float], float]:
    s_i = max(0, int(round(start_sec * sr)))
    e_i = min(mono.shape[0], int(round(end_sec * sr)))
    seg = mono[s_i:e_i]
    if seg.size < int(0.35 * sr):
        return None, 0.0

    frame_len = max(512, int(0.04 * sr))
    hop = max(256, int(0.02 * sr))
    min_lag = max(1, int(sr / 340.0))
    max_lag = min(frame_len - 1, int(sr / 75.0))
    if max_lag <= min_lag or seg.size < frame_len:
        return None, 0.0

    f0_vals: list[float] = []
    total_frames = 0
    for pos in range(0, seg.size - frame_len, hop):
        frame = seg[pos : pos + frame_len]
        frame = frame - float(np.mean(frame))
        rms = float(np.sqrt(np.mean(frame * frame)))
        if rms < 0.012:
            continue
        total_frames += 1
        n_fft = 1 << (frame_len * 2 - 1).bit_length()
        spec = np.fft.rfft(frame, n=n_fft)
        acf = np.fft.irfft(spec * np.conj(spec), n=n_fft)[:frame_len]
        if acf[0] <= 1e-9:
            continue
        acf_norm = acf / acf[0]
        window = acf_norm[min_lag:max_lag]
        best_rel = int(np.argmax(window))
        peak_val = float(window[best_rel])
        if peak_val >= 0.45:
            lag = min_lag + best_rel
            f0_vals.append(float(sr) / float(lag))

    if total_frames == 0 or len(f0_vals) < 3:
        return None, 0.0
    voiced_ratio = len(f0_vals) / float(total_frames)
    return float(np.median(f0_vals)), voiced_ratio


def tighten_asr_segments_on_vocals(
    zh_segments: list[dict], vocals_path: Optional[Path]
) -> list[dict]:
    if (
        not TIGHTEN_ASR_TIMESTAMPS_ON_VOCALS
        or not zh_segments
        or vocals_path is None
        or not vocals_path.exists()
        or vocals_path.stat().st_size < 1000
    ):
        return zh_segments

    try:
        audio, sr = sf.read(str(vocals_path), dtype="float32", always_2d=True)
        mono = np.mean(audio, axis=1)
    except Exception as e:
        print(f"  [Timing Tighten Warn] Could not read vocals: {e}")
        return zh_segments

    total_len = mono.shape[0]
    frame_sec = 0.04
    frame_len = max(1, int(frame_sec * sr))
    adjusted_cnt = 0
    out_segs: list[dict] = []

    for seg in zh_segments:
        s_orig = float(seg["start_sec"])
        e_orig = float(seg["end_sec"])
        zh_txt = str(seg.get("text", "")).strip()
        dur_orig = e_orig - s_orig

        s_new, e_new = s_orig, e_orig
        i0 = max(0, int(round(s_orig * sr)))
        i1 = min(total_len, int(round(e_orig * sr)))

        if i1 - i0 >= frame_len * 4:
            chunk = mono[i0:i1]
            n_f = chunk.size // frame_len
            frames = chunk[: n_f * frame_len].reshape(n_f, frame_len)
            rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
            peak_rms = float(np.max(rms))

            if peak_rms >= 0.008:
                thresh = max(0.010, peak_rms * 0.18)
                active = np.flatnonzero(rms >= thresh)
                if active.size > 0:
                    islands: list[tuple[int, int, float]] = []
                    cur_s = int(active[0])
                    prev_a = int(active[0])
                    for a in active[1:]:
                        a_int = int(a)
                        if (a_int - prev_a) * frame_sec > 1.2:
                            e_energy = float(np.sum(rms[cur_s : prev_a + 1]))
                            islands.append((cur_s, prev_a + 1, e_energy))
                            cur_s = a_int
                        prev_a = a_int
                    islands.append((cur_s, prev_a + 1, float(np.sum(rms[cur_s : prev_a + 1]))))

                    zh_chars = len(re.sub(r"[\s，。！？、…,.!?]+", "", zh_txt))
                    expected_max_dur = max(1.6, (zh_chars / 2.6) + 1.4)

                    if len(islands) > 1 and dur_orig > expected_max_dur + 1.5:
                        max_e = max(isl[2] for isl in islands)
                        strong = [isl for isl in islands if isl[2] >= max_e * 0.22]
                        if strong:
                            first_f = strong[0][0]
                            last_f = strong[-1][1]
                        else:
                            first_f, last_f = islands[0][0], islands[-1][1]
                    else:
                        first_f = int(active[0])
                        last_f = int(active[-1]) + 1

                    pad_s = 0.08
                    pad_e = 0.14
                    cand_s = max(s_orig, s_orig + first_f * frame_sec - pad_s)
                    cand_e = min(e_orig, s_orig + last_f * frame_sec + pad_e)

                    if (cand_e - cand_s) > expected_max_dur + 2.5 and zh_chars <= 16:
                        best_isl = max(islands, key=lambda x: x[2])
                        cand_s = max(s_orig, s_orig + best_isl[0] * frame_sec - pad_s)
                        cand_e = min(e_orig, s_orig + best_isl[1] * frame_sec + pad_e)

                    if cand_e - cand_s >= 0.35:
                        s_new = round(cand_s, 3)
                        e_new = round(cand_e, 3)

        if abs(s_new - s_orig) >= 0.35 or abs(e_new - e_orig) >= 0.35:
            adjusted_cnt += 1

        seg_copy = dict(seg)
        seg_copy["start_sec"] = s_new
        seg_copy["end_sec"] = e_new
        out_segs.append(seg_copy)

    out_segs.sort(key=lambda x: float(x["start_sec"]))
    for i, seg in enumerate(out_segs):
        seg["index"] = i + 1
        if i + 1 < len(out_segs):
            nxt_s = float(out_segs[i + 1]["start_sec"])
            if float(seg["end_sec"]) > nxt_s:
                seg["end_sec"] = round(max(float(seg["start_sec"]) + 0.25, nxt_s - 0.02), 3)

    if adjusted_cnt > 0:
        print(f"  -> [Timing Tighten] {adjusted_cnt}/{len(out_segs)} ကြောင်းရဲ့ အသံတိတ်အပို Timing တွေကို တိတိကျကျ ဖြတ်ညှိပြီးပါပြီ!")
    return out_segs


def deduplicate_dialogue_lines(lines: list[DialogueLine]) -> list[DialogueLine]:
    if not DEDUPLICATE_ADJACENT_LINES or len(lines) < 2:
        return lines
    cleaned: list[DialogueLine] = [lines[0]]
    removed = 0
    for line in lines[1:]:
        prev = cleaned[-1]
        cur_t = re.sub(r"[\s။၊,.!?…]+", "", strip_all_tags(line.burmese_text))
        prev_t = re.sub(r"[\s။၊,.!?…]+", "", strip_all_tags(prev.burmese_text))
        gap = line.start_sec - prev.end_sec
        if (
            cur_t
            and gap <= 0.6
            and (cur_t == prev_t or (len(cur_t) <= 14 and prev_t.endswith(cur_t)))
        ):
            removed += 1
            continue
        cleaned.append(line)
    if removed:
        print(f"  -> [Dedupe] ထပ်နေသော စာကြောင်း ({removed}) ကြောင်း ရှင်းထုတ်ပြီးပါပြီ!")
    return cleaned


def strip_voxcpm_tail_noise(audio: np.ndarray, sr: int) -> np.ndarray:
    if not ENABLE_VOXCPM_HALLUCINATION_GUARD or audio.shape[0] < int(0.6 * sr):
        return audio
    mono = np.mean(audio, axis=1)
    peak = float(np.max(np.abs(mono)) + 1e-9)
    if peak < 1e-4:
        return audio
    frame_len = max(1, int(0.02 * sr))
    n_f = mono.size // frame_len
    rms = np.sqrt(np.mean(mono[: n_f * frame_len].reshape(n_f, frame_len) ** 2, axis=1))
    active = rms > max(0.008, peak * 0.04)
    if not np.any(active):
        return audio

    islands: list[tuple[int, int]] = []
    in_s, s_i, sil = False, 0, 0
    for idx, is_a in enumerate(active):
        if is_a:
            if not in_s:
                s_i = idx
                in_s = True
            sil = 0
        else:
            if in_s:
                sil += 1
                if sil >= 14:
                    islands.append((s_i, idx - sil + 1))
                    in_s = False
    if in_s:
        islands.append((s_i, int(np.flatnonzero(active)[-1]) + 1))

    while len(islands) >= 2:
        last_s, last_e = islands[-1]
        last_dur = (last_e - last_s) * 0.02
        if last_dur <= 0.35:
            islands.pop()
        else:
            break

    keep_end = min(audio.shape[0], int((islands[-1][1] * 0.02 + 0.03) * sr))
    return audio[:keep_end].copy()


def apply_local_ai_casting_and_acting(
    lines: list[DialogueLine],
    vocals_path: Optional[Path],
    v_cache: Path,
    work_dir: Path,
    hw: HardwareProfile,
    gpu_info: Optional[dict],
    video_path: Optional[Path] = None,
) -> None:
    if lines and all(line.ai_cast_locked for line in lines):
        print(f"  -> [AI Director] Pre-translation casting already locked -> skipping duplicate pass!")
        return

    use_local_casting = DIARIZER_ENGINE in ("minicpm", "pyannote", "campplus")
    if (
        not (use_local_casting or ENABLE_EMOTION_ACTING)
        or gpu_info is None
        or vocals_path is None
        or SKIP_VOCAL_REMOVE
    ):
        return

    cache_file = v_cache / f"ai_director_{DIARIZER_ENGINE}_cache.json"
    analysis: Optional[dict] = None

    if cache_file.exists() and cache_file.stat().st_size > 20:
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(cached.get("lines"), list) and len(cached["lines"]) == len(lines):
                analysis = cached
                print(f"  [Cache] Reusing AI Director ({analysis.get('method')})!")
        except Exception:
            analysis = None

    if analysis is None:
        print(
            f"  -> 3060 GPU ({DIARIZER_ENGINE.upper()}) ဖြင့် ဇာတ်ကောင်လူခွဲခြင်းနှင့် ခံစားချက်ဖမ်းနေပါသည်..."
        )
        seg_payload = [
            {
                "start_sec": float(l.start_sec),
                "end_sec": float(l.end_sec),
                "text": str(l.chinese_text or ""),
            }
            for l in lines
        ]
        analysis = request_local_ai_voice_analysis_raw(
            (GPU_SERVER_URL if (DIARIZER_ENGINE == "minicpm" or not ANALYZE_ON_CPU_SERVER) else cpu_route_url()), vocals_path, seg_payload, work_dir, hw, video_path=video_path
        )
        if analysis and analysis.get("status") == "ok":
            cache_file.write_text(
                json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(
                f"  -> [AI Director OK] method={analysis.get('method')} | speakers={analysis.get('num_speakers')}"
            )

    if not analysis or not isinstance(analysis.get("lines"), list):
        return

    used_minicpm = "minicpm" in str(analysis.get("method", "")).lower()
    vocals_mono: Optional[np.ndarray] = None
    vocals_sr: int = 16000
    if not used_minicpm and vocals_path.exists():
        try:
            v_aud, vocals_sr = sf.read(str(vocals_path), dtype="float32", always_2d=True)
            vocals_mono = np.mean(v_aud, axis=1)
        except Exception:
            vocals_mono = None

    line_f0_cache: dict[int, tuple[Optional[float], float]] = {}
    if vocals_mono is not None:
        for item in analysis["lines"]:
            idx = int(item.get("index", -1))
            if 0 <= idx < len(lines):
                l_obj = lines[idx]
                line_f0_cache[idx] = estimate_segment_f0_hz(
                    vocals_mono, vocals_sr, l_obj.start_sec, l_obj.end_sec
                )

    emo_summary: dict[str, int] = {}
    kept_gemini_gender_cnt = 0
    f0_verified_override_cnt = 0

    for item in analysis["lines"]:
        idx = int(item.get("index", -1))
        if not (0 <= idx < len(lines)):
            continue
        line = lines[idx]

        # Attach purity metadata for clean voice-ref extraction
        line.has_overlap = bool(item.get("has_overlap", False))
        if item.get("clean_ref_start") is not None:
            line.clean_ref_start = float(item["clean_ref_start"])
        if item.get("clean_ref_end") is not None:
            line.clean_ref_end = float(item["clean_ref_end"])
        line.ref_purity_score = float(item.get("ref_purity_score", 0.0) or 0.0)
        line.ref_gender_mismatch = bool(item.get("ref_gender_mismatch", False))
        line.snr_db = float(item.get("snr_db", 0.0) or 0.0)
        if item.get("line_f0_hz") is not None:
            line.line_f0_hz = float(item["line_f0_hz"])

        if use_local_casting:
            g = item.get("gender")
            vs = item.get("voice_size")
            sl = item.get("speaker_slot")

            if item.get("is_inner_monologue"):
                line.is_inner_monologue = True

            if g in ("male", "female"):
                if used_minicpm or LOCAL_DIARIZER_OVERRIDE_GENDER:
                    line.gender = g
                elif g != line.gender:
                    f0_srv = item.get("line_f0_hz")
                    f0_loc, vr = line_f0_cache.get(idx, (None, 0.0))
                    f0 = f0_srv if f0_srv is not None else (f0_loc if vr >= 0.35 else None)
                    strong_male = f0 is not None and float(f0) <= 142.0
                    strong_female = f0 is not None and float(f0) >= 198.0
                    if (g == "male" and strong_male) or (g == "female" and strong_female):
                        line.gender = g
                        f0_verified_override_cnt += 1
                    else:
                        kept_gemini_gender_cnt += 1

            if vs in ("deep", "normal", "high"):
                line.voice_size = vs
            if isinstance(sl, int) and 1 <= sl <= 5:
                line.speaker_slot = sl

        if ENABLE_EMOTION_ACTING:
            emo = str(item.get("emotion", "NEUTRAL")).upper()
            emo_summary[emo] = emo_summary.get(emo, 0) + 1
            if not line.emotion_tag.strip() and emo != "NEUTRAL":
                line.emotion_tag = emo.lower()

    if kept_gemini_gender_cnt or f0_verified_override_cnt:
        print(
            f"  -> [Gender Guard] Kept Gemini context gender on {kept_gemini_gender_cnt} uncertain lines | "
            f"F0-verified overrides: {f0_verified_override_cnt}"
        )

    if emo_summary:
        summary_str = ", ".join(f"{k}:{v}" for k, v in sorted(emo_summary.items()))
        print(f"  -> [AI Emotion Summary] {summary_str}")


def request_voxcpm_from_gpu_server(
    server_url: str,
    text: str,
    style_hint: str,
    ref_wav: Optional[Path],
    out_wav: Path,
    seed: int = -1,
    use_style_hint: bool = False,
    is_inner_monologue: bool = False,
) -> bool:
    url = server_url.rstrip("/") + "/tts_voxcpm"

    def _build_payload(use_seed: int) -> tuple[bytes, str]:
        boundary = f"----DubBoundary{uuid.uuid4().hex}"
        body = io.BytesIO()

        def add_field(name: str, value: str) -> None:
            body.write(f"--{boundary}\r\n".encode("utf-8"))
            body.write(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"))
            body.write(f"{value}\r\n".encode("utf-8"))

        add_field("text", text)
        add_field("style_hint", style_hint)
        add_field("cfg_value", str(VOXCPM_CFG_VALUE))
        add_field("inference_timesteps", str(VOXCPM_STEPS))
        add_field("seed", str(use_seed))
        add_field("use_style_hint", "true" if use_style_hint else "false")
        add_field("is_inner_monologue", "true" if is_inner_monologue else "false")

        if ref_wav is not None and ref_wav.exists() and ref_wav.stat().st_size > 0:
            body.write(f"--{boundary}\r\n".encode("utf-8"))
            body.write(
                f'Content-Disposition: form-data; name="ref_audio"; filename="{ref_wav.name}"\r\n'.encode(
                    "utf-8"
                )
            )
            body.write(b"Content-Type: audio/wav\r\n\r\n")
            body.write(ref_wav.read_bytes())
            body.write(b"\r\n")

        body.write(f"--{boundary}--\r\n".encode("utf-8"))
        return body.getvalue(), boundary

    for attempt in range(1, 3):
        # v38: a rambling line used to be re-sent byte-identical (same
        # seed), so the retry rambled for exactly as long and timed
        # out again. Rebuild per attempt with a shifted seed so the
        # retry is a genuinely fresh generation.
        use_seed = seed if seed < 0 else seed + attempt - 1
        payload, boundary = _build_payload(use_seed)
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Content-Length": str(len(payload)),
            },
            method="POST",
        )
        try:
            # v38: 180s was shorter than one slow line's generation
            # (~7.5 min observed) - the line fell back to Edge-TTS
            # while the server was still happily generating it.
            with _NO_PROXY_OPENER.open(req, timeout=600.0) as resp:
                if resp.status == 200:
                    out_wav.write_bytes(resp.read())
                    if out_wav.exists() and out_wav.stat().st_size > 100:
                        return True
        except Exception as e:
            print(f"  [GPU Server Error attempt {attempt}/2] {e}")
    return False

# ======================== AUDIO NORMALIZATION & TIMING HELPERS ========================
def build_atempo_chain(speed: float) -> str:
    ratio = max(0.5, float(speed))
    parts: list[str] = []
    while ratio > 2.0:
        parts.append("atempo=2.0")
        ratio /= 2.0
    while ratio < 0.5:
        parts.append("atempo=0.5")
        ratio /= 0.5
    parts.append(f"atempo={ratio:.4f}")
    return ",".join(parts)


def trim_edge_silence_stereo(audio: np.ndarray, sr: int) -> np.ndarray:
    if not TRIM_CLIP_EDGE_SILENCE or audio.shape[0] == 0:
        return audio
    mono = np.mean(audio, axis=1)
    mono = mono - float(np.mean(mono))
    peak = float(np.max(np.abs(mono)))
    if peak < 1e-4:
        return audio

    thresh = max(0.006, peak * 0.025)
    nz = np.flatnonzero(np.abs(mono) > thresh)
    if nz.size == 0:
        return audio

    pad = int(0.025 * sr)
    s_idx = max(0, int(nz[0]) - pad)
    e_idx = min(audio.shape[0], int(nz[-1]) + 1 + pad)
    return audio[s_idx:e_idx].copy()


def normalize_clip_loudness(audio: np.ndarray, sr: int) -> np.ndarray:
    if not NORMALIZE_CLIP_LOUDNESS or audio.shape[0] == 0:
        return audio

    out = audio.astype(np.float32, copy=True)
    out -= np.mean(out, axis=0, keepdims=True)
    mono = np.mean(out, axis=1)
    peak = float(np.max(np.abs(mono)))
    if peak < 1e-4:
        return out

    gate = max(0.008, peak * 0.06)
    active = mono[np.abs(mono) > gate]
    if active.size < int(0.04 * sr):
        active = mono

    rms = float(np.sqrt(np.mean(active * active))) + 1e-8
    target_rms = 10.0 ** (TARGET_SPEECH_DBFS / 20.0)
    gain = min(target_rms / rms, MAX_SPEECH_GAIN_BOOST)
    out *= gain

    knee = 0.76
    ceiling = 0.94
    span = ceiling - knee
    abs_out = np.abs(out)
    over = abs_out > knee
    if np.any(over):
        out[over] = np.sign(out[over]) * (
            knee + span * np.tanh((abs_out[over] - knee) / span)
        )

    fade_len = min(int(0.008 * sr), out.shape[0] // 4)
    if fade_len > 1:
        ramp = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)[:, None]
        out[:fade_len] *= ramp
        out[-fade_len:] *= ramp[::-1]

    return out


# ======================== EXPRESSION & ACTING FUSION ========================
def _measure_segment_acoustics(
    seg_mono: np.ndarray, sr: int
) -> Optional[tuple[float, float]]:
    max_n = int(12.0 * sr)
    if seg_mono.size > max_n:
        seg_mono = seg_mono[:max_n]
    if seg_mono.size < int(0.15 * sr):
        return None

    frame_len = max(256, int(0.025 * sr))
    hop = max(128, int(0.0125 * sr))
    n_frames = 1 + (seg_mono.size - frame_len) // hop
    if n_frames <= 0:
        rms = float(np.sqrt(np.mean(seg_mono**2)))
        if rms < 0.005:
            return None
        return 20.0 * float(np.log10(rms + 1e-6)), 1200.0

    idx = np.arange(frame_len)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = seg_mono[idx]
    frame_rms = np.sqrt(np.mean(frames**2, axis=1))

    peak_rms = float(np.max(frame_rms))
    if peak_rms < 0.005:
        return None
    active_mask = frame_rms >= max(0.005, peak_rms * 0.25)
    active_rms = frame_rms[active_mask]
    if active_rms.size == 0:
        return None

    eff_rms = float(np.percentile(active_rms, 75))
    db_val = 20.0 * float(np.log10(eff_rms + 1e-6))

    active_frames = frames[active_mask]
    window = np.hanning(frame_len).astype(np.float32)
    spec = np.abs(np.fft.rfft(active_frames * window[None, :], axis=1))
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / sr)
    spec_sum = np.sum(spec, axis=1) + 1e-8
    centroids = np.sum(spec * freqs[None, :], axis=1) / spec_sum
    med_centroid = float(np.median(centroids))

    return db_val, med_centroid


def analyze_line_expressions(
    vocals_path: Optional[Path], lines: list[DialogueLine]
) -> list[LineExpression]:
    raw_metrics: list[Optional[tuple[float, float]]] = [None] * len(lines)
    char_dbs: dict[tuple[str, int], list[float]] = {}
    all_dbs: list[float] = []

    if (
        ENABLE_EMOTION_ACTING
        and not SKIP_VOCAL_REMOVE
        and vocals_path is not None
        and vocals_path.exists()
        and vocals_path.stat().st_size > 0
    ):
        try:
            audio, sr = sf.read(str(vocals_path), dtype="float32", always_2d=True)
            mono = np.mean(audio, axis=1)
            total_len = mono.shape[0]
            for idx, line in enumerate(lines):
                dur = line.end_sec - line.start_sec
                pad = 0.04 if dur > 0.5 else 0.0
                s_idx = max(0, int(round((line.start_sec + pad) * sr)))
                e_idx = min(total_len, int(round((line.end_sec - pad) * sr)))
                m = _measure_segment_acoustics(mono[s_idx:e_idx], sr) if e_idx > s_idx else None
                raw_metrics[idx] = m
                if m is not None:
                    key = (line.gender, line.speaker_slot)
                    char_dbs.setdefault(key, []).append(m[0])
                    all_dbs.append(m[0])
        except Exception:
            pass

    global_db = float(np.median(all_dbs)) if all_dbs else -24.0
    char_base_db: dict[tuple[str, int], float] = {
        k: (float(np.median(v)) if len(v) >= 3 else global_db)
        for k, v in char_dbs.items()
    }

    results: list[LineExpression] = []
    acting_counts: dict[str, int] = {}

    for line, m in zip(lines, raw_metrics):
        key = (line.gender, line.speaker_slot)
        rel_db = (m[0] - char_base_db.get(key, global_db)) if m is not None else 0.0

        emo_key = normalize_emotion_key(line.emotion_tag)
        if not emo_key:
            if rel_db >= 3.8:
                emo_key = "shout"
            elif rel_db >= 1.8:
                emo_key = "urgent"
            elif rel_db <= -5.2:
                emo_key = "whisper"
            elif rel_db <= -2.4:
                emo_key = "soft"
            else:
                emo_key = "normal"

        if emo_key in ("angry", "furious", "shout"):
            p_delta, r_delta, vol_mult, sp_mult = 2, 7, 1.18, 1.06
        elif emo_key in ("sad", "crying"):
            p_delta, r_delta, vol_mult, sp_mult = -2, -5, 0.88, 0.94
        elif emo_key == "whisper":
            p_delta, r_delta, vol_mult, sp_mult = -2, -6, 0.82, 0.93
        elif emo_key == "soft":
            p_delta, r_delta, vol_mult, sp_mult = -1, -3, 0.91, 0.96
        elif emo_key in ("cute", "sweet"):
            p_delta, r_delta, vol_mult, sp_mult = 1, -2, 1.02, 0.97
        elif emo_key in ("panicked", "fearful", "excited", "urgent"):
            p_delta, r_delta, vol_mult, sp_mult = 2, 7, 1.14, 1.05
        else:
            p_delta, r_delta, vol_mult, sp_mult = 0, 0, 1.0, 1.0

        acting_counts[emo_key] = acting_counts.get(emo_key, 0) + 1
        results.append(
            LineExpression(
                rel_db=rel_db,
                pitch_delta=p_delta,
                rate_delta=r_delta,
                vol_gain=vol_mult,
                speed_mult=sp_mult,
                label=emo_key,
            )
        )

    summary = ", ".join(f"{k}:{v}" for k, v in sorted(acting_counts.items()))
    print(f"  -> Acting Performance Map: {summary}")
    return results


def build_voxcpm_emotion_hint(expr: LineExpression) -> tuple[str, bool]:
    if not (ENABLE_EMOTION_ACTING and ENABLE_VOXCPM_EMOTION_HINT):
        return "", False
    cue = SHORT_EMOTION_CUES.get(expr.label, "")
    if not cue:
        return "", False
    return cue, True


def get_character_seed(gender: str, slot: int) -> int:
    raw = f"locked_char:{gender}:{slot}".encode("utf-8")
    return (int.from_bytes(hashlib.md5(raw).digest()[:4], "big") % 900000) + 100000


def apply_gain_envelope(
    audio: np.ndarray,
    clip_gains: list[tuple[int, int, float]],
    sr: int,
) -> np.ndarray:
    out = audio.copy()
    env = np.ones(out.shape[0], dtype=np.float32)
    fade_n = max(1, int(0.03 * sr))

    for s_idx, e_idx, gain in clip_gains:
        s = max(0, min(out.shape[0], s_idx))
        e = max(s, min(out.shape[0], e_idx))
        if e <= s or abs(gain - 1.0) < 0.02:
            continue
        seg_len = e - s
        f = min(fade_n, seg_len // 2)
        if f > 1:
            env[s : s + f] = np.linspace(1.0, gain, f, dtype=np.float32)
            env[s + f : e - f] = gain
            env[e - f : e] = np.linspace(gain, 1.0, f, dtype=np.float32)
        else:
            env[s:e] = gain

    out *= env[:, None]
    np.clip(out, -0.98, 0.98, out=out)
    return out


# ======================== PLAYWRIGHT GEMINI WEB ========================
async def _find_prompt_box(page):
    for sel in [
        "div.ql-editor[contenteditable='true']",
        "rich-textarea div[contenteditable='true']",
        "div[contenteditable='true'][role='textbox']",
        "textarea",
    ]:
        loc = page.locator(sel).first
        if await loc.count() > 0 and await loc.is_visible():
            return loc
    raise RuntimeError("Gemini prompt box not found.")


async def _ensure_auto_model(page) -> None:
    """v37: James asked for speed - select Gemini's Auto model (it
    adapts per prompt) instead of forcing the top Neon/Pro tier.
    The AUTO_SELECT_PRO config flag still gates whether we switch
    at all (name kept so existing dub_config.json files still work)."""
    if not AUTO_SELECT_PRO:
        return
    switcher_selectors = [
        "button:has-text('Neon')",
        "button:has-text('Hydrogen')",
        "button:has-text('Pro')",
        "button:has-text('Flash')",
        "button:has-text('Auto')",
        "button:has-text('Thinking')",
        "button[aria-label*='model' i]",
        "button[aria-label*='Model' i]",
    ]
    try:
        for sel in switcher_selectors:
            loc = page.locator(sel).first
            if await loc.count() > 0 and await loc.is_visible():
                txt = (await loc.inner_text()).strip()
                if "auto" in txt.lower():
                    print(f"  -> Gemini model is already Auto ({txt}).")
                    return
                await loc.click()
                await asyncio.sleep(1.0)
                break
        else:
            return
    except Exception:
        return

    try:
        for opt_sel in [
            "[role='menuitem']:has-text('Auto')",
            "[role='option']:has-text('Auto')",
            "button:has-text('Auto')",
        ]:
            opt = page.locator(opt_sel).first
            if await opt.count() > 0 and await opt.is_visible():
                await opt.click()
                print("  -> Switched Gemini model to Auto (fast mode).")
                await asyncio.sleep(0.5)
                return
    except Exception:
        pass


async def _upload_video_to_gemini_web(page, video_path: Path) -> None:
    print(f"  -> Uploading {video_path.name} to Gemini Web...")
    await asyncio.sleep(1.5)

    file_inputs = page.locator("input[type='file']")
    if await file_inputs.count() > 0:
        try:
            await file_inputs.first.set_input_files(
                str(video_path.resolve()), timeout=10000
            )
            await asyncio.sleep(5)
            return
        except Exception:
            pass

    trigger_selectors = [
        "button[data-test-id*='upload']",
        "button.upload-card-button",
        "uploader button",
        "button:has(mat-icon[fonticon='add'])",
        "button:has(mat-icon[data-mat-icon-name='add'])",
        "button:has(mat-icon[fonticon='add_2'])",
        "button:has(mat-icon[data-mat-icon-name='add_2'])",
        "button:has(mat-icon:text-is('add'))",
        "button[aria-label*='upload' i]",
        "button[aria-label*='add' i]",
        "button[aria-label*='file' i]",
        "button[aria-label*='上传']",
        "button[aria-label*='添加']",
    ]

    clicked_trigger = False
    for sel in trigger_selectors:
        loc = page.locator(sel)
        cnt = await loc.count()
        for idx in range(cnt):
            btn = loc.nth(idx)
            if await btn.is_visible():
                try:
                    await btn.click(timeout=2000)
                    await asyncio.sleep(1.0)
                    clicked_trigger = True
                    break
                except Exception:
                    pass
        if clicked_trigger:
            break

    if await file_inputs.count() > 0:
        try:
            await file_inputs.first.set_input_files(
                str(video_path.resolve()), timeout=10000
            )
            await asyncio.sleep(5)
            return
        except Exception:
            pass

    menu_selectors = [
        "button[data-test-id='local-images-files-uploader-button']",
        "[role='menuitem']:has-text('上传文件')",
        "button:has-text('上传文件')",
        "[role='menuitem']:has-text('Upload')",
        "button:has-text('Upload file')",
        "span:has-text('Upload file')",
    ]
    for sel in menu_selectors:
        item = page.locator(sel).first
        if await item.count() > 0 and await item.is_visible():
            try:
                async with page.expect_file_chooser(timeout=10000) as fc_info:
                    await item.click()
                fc = await fc_info.value
                await fc.set_files(str(video_path.resolve()))
                await asyncio.sleep(5)
                return
            except Exception:
                pass

    print("\n  [Manual Upload Fallback] ဖိုင်တင်ခလုတ် Auto ရှာမတွေ့ပါ။")
    print(f"  Browser ထဲကို ဒီဖိုင်လေး ဆွဲထည့်ပေးပါ: {video_path.resolve()}")
    input("  ဖိုင်တင်ပြီးသွားရင် app.py က Continue ခလုတ် (သို့) Enter နှိပ်ပါ...")


async def _is_gemini_generating(page) -> bool:
    stop_selectors = [
        "button[aria-label*='Stop' i]",
        "button[aria-label*='停止']",
        "button:has(mat-icon[fonticon='stop'])",
        "button:has(mat-icon[data-mat-icon-name='stop'])",
        "button.stop-button",
    ]
    for sel in stop_selectors:
        loc = page.locator(sel).last
        try:
            if await loc.count() > 0 and await loc.is_visible():
                return True
        except Exception:
            pass
    return False


async def _read_latest_gemini_reply(page, response_selectors: list[str]) -> str:
    # Strategy 1 (v5): JS evaluation. Gemini's current UI renders the reply
    # inside <model-response>; read the LAST response element's full text
    # directly from the DOM (locator inner_text missed it in production,
    # returning a frozen 656-char fragment while the real reply was
    # complete on screen).
    try:
        js_txt = await page.evaluate(
            """() => {
                // v6: read ONLY the last <model-response>. The v5
                // longest-match also matched the USER prompt bubble
                // (also .markdown / message-content), so the reader
                // flickered between prompt and reply and the stability
                // check never fired.
                const responses = document.querySelectorAll('model-response');
                if (responses.length) {
                    const t = (responses[responses.length - 1].innerText || '').trim();
                    if (t) return t;
                }
                const sels = ['message-content', '.markdown-main-panel', '.markdown'];
                let best = '';
                for (const sel of sels) {
                    const els = document.querySelectorAll(sel);
                    if (els.length) {
                        const t = (els[els.length - 1].innerText || '').trim();
                        if (t.length > best.length) best = t;
                    }
                }
                return best;
            }"""
        )
        if js_txt and len(str(js_txt).strip()) > 0:
            return str(js_txt).strip()
    except Exception:
        pass
    # Strategy 2: original locator path.
    best_text = ""
    for sel in response_selectors:
        loc = page.locator(sel)
        cnt = await loc.count()
        if cnt > 0:
            try:
                txt = (await loc.nth(cnt - 1).inner_text()).strip()
                if len(txt) > len(best_text):
                    best_text = txt
            except Exception:
                pass
    return best_text


async def _dismiss_gemini_overlays(page) -> None:
    """v7: Gemini's Angular overlay backdrops (open menus/dialogs) can
    cover the prompt box and make Playwright clicks time out with
    'cdk-overlay-backdrop intercepts pointer events' - that killed a
    production run at chunk 3. Press Escape and click any visible
    backdrop to clear the overlay before interacting."""
    try:
        await page.keyboard.press("Escape")
    except Exception:
        pass
    try:
        backdrop = page.locator(".cdk-overlay-backdrop").first
        if await backdrop.count() > 0 and await backdrop.is_visible():
            await backdrop.click(timeout=1500)
            await asyncio.sleep(0.4)
    except Exception:
        pass


async def _start_fresh_gemini_chat(page):
    """v32: begin from a clean conversation. The persistent profile
    can restore the last-open (long, personal) chat, and Gemini
    errors out ("Sorry, something went wrong") when a big prompt
    lands in a very long conversation."""
    try:
        await page.goto(GEMINI_URL, wait_until="domcontentloaded")
        await asyncio.sleep(1.5)
        for sel in ("a[href='/app']", "text=New chat", "text=New conversation"):
            try:
                loc = page.locator(sel).first
                if await loc.count() > 0 and await loc.is_visible():
                    await loc.click(timeout=2500)
                    await asyncio.sleep(1.5)
                    break
            except Exception:
                continue
        # v33: verify - a truly fresh chat has no model responses
        # yet. If we are still inside a restored old conversation,
        # move to a clean tab in the same (signed-in) context.
        try:
            n_resp = await page.locator("model-response").count()
        except Exception:
            n_resp = 0
        if n_resp == 0:
            return page
        print("  -> [Gemini] Restored old chat detected - opening a clean tab...")
        new_page = await page.context.new_page()
        await new_page.goto(GEMINI_URL, wait_until="domcontentloaded")
        await asyncio.sleep(1.5)
        try:
            await page.close()
        except Exception:
            pass
        return new_page
    except Exception:
        return page


async def _send_prompt_and_get_reply(
    page,
    prompt_text: str,
    wait_for_upload: bool = True,
) -> str:
    response_selectors = [
        "model-response message-content",
        "message-content",
        "model-response",
        ".markdown",
        "[data-message-author-role='model']",
    ]
    prev_reply = await _read_latest_gemini_reply(page, response_selectors)

    box = await _find_prompt_box(page)
    await _dismiss_gemini_overlays(page)
    try:
        await box.click(timeout=6000)
    except Exception:
        await _dismiss_gemini_overlays(page)
        try:
            await box.click(timeout=6000)
        except Exception:
            await box.evaluate("el => el.focus()")
    await box.fill(prompt_text)
    await asyncio.sleep(0.6)

    send_btn = page.locator(
        "button[aria-label*='send' i], button[aria-label*='发送'], button.send-button"
    ).last

    ready_to_send = False
    max_send_wait = 120 if wait_for_upload else 15
    for sec in range(max_send_wait):
        try:
            if (
                await send_btn.count() > 0
                and await send_btn.is_visible()
                and await send_btn.is_enabled()
                and (await send_btn.get_attribute("aria-disabled")) != "true"
            ):
                ready_to_send = True
                break
        except Exception:
            pass
        if wait_for_upload and sec > 0 and sec % 15 == 0:
            print(f"  -> Waiting for video upload to finish... ({sec}s)")
        await asyncio.sleep(1)

    if ready_to_send:
        await send_btn.click()
    else:
        await page.keyboard.press("Enter")

    print("  -> Prompt sent to Gemini Web. Waiting for response...")

    last_text = ""
    last_sig = None
    stable_ticks = 0
    last_len = -1
    len_ticks = 0
    elapsed = 0.0
    hard_limit = MAX_WAIT_SECONDS + 300
    poll_sec = 1.5 if not wait_for_upload else 3.0

    while elapsed < hard_limit:
        await asyncio.sleep(poll_sec)
        elapsed += poll_sec

        generating = await _is_gemini_generating(page)
        current_text = await _read_latest_gemini_reply(page, response_selectors)

        if current_text and current_text != prev_reply and (
            "-->" in current_text or "|" in current_text or len(current_text) > 35
        ):
            # v32: Gemini's own failure notice is 58 chars, so it
            # passed the length check and got "parsed" as a reply,
            # killing the whole video. Raise instead - the chunk
            # loop's retry resends the prompt.
            _low = current_text.lower()
            if "go against my guidelines" in _low:
                raise RuntimeError(f"Gemini Web guidelines refusal: {current_text[:120]}")
            if (
                "something went wrong" in _low
                or "having a hard time fulfilling your request" in _low
                or "can i help you with something else" in _low
                or "encountering an error" in _low
                or "try something else" in _low
            ):
                raise RuntimeError(f"Gemini Web error/deflection reply: {current_text[:120]}")
            # v6: stability by signature (length + first 200 chars), not
            # exact equality - Gemini's UI re-renders the reply node and
            # tiny trailing diffs kept resetting the v5 exact-match check,
            # so a finished reply was never accepted. The generating flag
            # is no longer part of acceptance (it false-positived before).
            sig = (len(current_text), " ".join(current_text.split())[:200])
            if sig == last_sig:
                stable_ticks += 1
                if stable_ticks >= 3:
                    return current_text
            else:
                last_sig = sig
                last_text = current_text
                stable_ticks = 0
            # v36: length-stability path. A long reply's innerText can
            # flap inside its first 200 chars (UI re-renders / collapse
            # states) while the reply is actually complete - the sig
            # check then never fires and the tool waited 400s+ at a
            # frozen 4720 chars while the translation sat finished on
            # screen. If the length is stable and Gemini is no longer
            # generating, the reply is done.
            if len(current_text) == last_len:
                len_ticks += 1
            else:
                last_len = len(current_text)
                len_ticks = 0
            if len_ticks >= 6 and not generating:
                return current_text

        if int(elapsed) % 15 == 0 and elapsed >= 15:
            status = "generating..." if generating else "waiting..."
            preview = " ".join((current_text or "")[:80].split())
            print(
                f"  -> Waiting for Gemini Web reply... ({int(elapsed)}s | {status} | {len(current_text)} chars | {preview})"
            )

        if elapsed >= MAX_WAIT_SECONDS and not generating:
            break

    if last_text and last_text != prev_reply:
        return last_text

    print("\n  [Wait Fallback] Chrome ထဲမှာ Gemini ဖြေပြီးသွားရင် Continue (သို့) Enter နှိပ်ပါ...")
    input("  Press Enter after Gemini finishes replying...")
    manual_text = await _read_latest_gemini_reply(page, response_selectors)
    if manual_text and manual_text != prev_reply:
        return manual_text
    # v5: dump the page HTML so the reply-extraction mismatch can be
    # diagnosed exactly instead of guessed from screenshots.
    try:
        dbg = BASE_DIR / "gemini_debug_last.html"
        dbg.write_text(await page.content(), encoding="utf-8", errors="ignore")
        print(f"  [Debug] Saved Gemini page HTML to {dbg} - send this file to Pip if it still fails.")
    except Exception:
        pass
    raise TimeoutError("Gemini Web response timed out.")


def _compute_segment_budget(seg: dict, next_seg: Optional[dict]) -> tuple[float, int]:
    s_sec = float(seg["start_sec"])
    e_sec = float(seg["end_sec"])
    base_dur = max(0.50, e_sec - s_sec)
    if next_seg is not None:
        gap = max(0.0, float(next_seg["start_sec"]) - e_sec)
        avail_dur = base_dur + min(0.30, gap * 0.65)
    else:
        avail_dur = base_dur + 0.35
    max_chars = max(10, int(round(avail_dur * BURMESE_CHARS_PER_SEC_BUDGET)))
    return round(avail_dur, 2), max_chars


def build_zh_srt_translation_prompt(
    chunk_segments: list[dict],
    next_after_chunk: Optional[dict] = None,
    prev_context_lines: Optional[list[DialogueLine]] = None,
) -> str:
    """
    Context-Aware & Faithful Chinese -> Spoken Burmese Translation Prompt:
    - Enforces Same-Speaker Continuation Rule (prevents hallucinating fake replies like 'ဘာလဲ' mid-sentence)
    - Keeps character names & gender honorifics accurate (never calls a female character ကို...)
    - Filters out accidental background song lyrics / noise via [SKIP_BGM]
    """
    prev_block = ""
    if prev_context_lines:
        ctx_rows = []
        for pl in prev_context_lines[-5:]:
            spk = f"{'M' if pl.gender == 'male' else 'F'}{pl.speaker_slot}"
            mono = " [INNER]" if pl.is_inner_monologue else ""
            ctx_rows.append(f"  - [{spk}]{mono} ZH: {pl.chinese_text} => MY: {pl.burmese_text}")
        prev_block = (
            "PREVIOUS SCENE CONTEXT (for continuity of names, genders, pronouns, and plot ONLY — DO NOT re-translate these):\n"
            + "\n".join(ctx_rows)
            + "\n\n"
        )

    srt_lines = []
    has_ai_speakers = any(s.get("speaker_label") for s in chunk_segments)

    # Detect cross-line same-speaker continuations so Gemini translates them as ONE flowing Burmese sentence
    cont_next: dict[int, int] = {}
    cont_prev: dict[int, int] = {}
    for i in range(len(chunk_segments) - 1):
        a = chunk_segments[i]
        b = chunk_segments[i + 1]
        gap = float(b["start_sec"]) - float(a["end_sec"])
        same_spk = _same_speaker_segments(a, b) or (
            not has_ai_speakers and gap <= 0.65 and _is_incomplete_zh_clause(str(a.get("text", "")))
        )
        if same_spk and gap <= CROSS_LINE_CONT_MAX_GAP_SEC:
            if _is_incomplete_zh_clause(str(a.get("text", ""))) or gap <= 0.45:
                cont_next[i] = int(b["index"])
                cont_prev[i + 1] = int(a["index"])

    for i, seg in enumerate(chunk_segments):
        idx = int(seg["index"])
        t_start = format_srt_time(float(seg["start_sec"]))
        t_end = format_srt_time(float(seg["end_sec"]))
        zh_txt = str(seg.get("text", "")).strip()
        nxt = chunk_segments[i + 1] if i + 1 < len(chunk_segments) else next_after_chunk

        meta_parts: list[str] = []
        if seg.get("speaker_label"):
            conf_tag = "" if seg.get("f0_gender_confident", False) else "?"
            meta_parts.append(f"Speaker: {seg['speaker_label']}{conf_tag}")
        if i in cont_prev and i in cont_next:
            meta_parts.append(f"CONT {cont_prev[i]} -> {cont_next[i]}")
        elif i in cont_next:
            meta_parts.append(f"CONT -> {cont_next[i]}")
        elif i in cont_prev:
            meta_parts.append(f"CONT FROM {cont_prev[i]}")
        if seg.get("is_inner_monologue"):
            meta_parts.append("INNER MONOLOGUE")
        if seg.get("emotion") and str(seg.get("emotion")).upper() != "NEUTRAL":
            meta_parts.append(f"Emo: {str(seg['emotion']).upper()}")
        if ENABLE_GEMINI_TIMING_FIT:
            avail_dur, max_chars = _compute_segment_budget(seg, nxt)
            meta_parts.append(f"Time: {avail_dur:.1f}s | Max ~{max_chars} chars")

        header = f"{idx} [{' | '.join(meta_parts)}]" if meta_parts else f"{idx}"
        srt_lines.append(f"{header}\n{t_start} --> {t_end}\n{zh_txt}")

    zh_srt_block = "\n\n".join(srt_lines)

    speaker_rule = (
        "2. ACCURATE SPEAKERS, CROSS-LINE FLOW (CHINESE SVO -> BURMESE SOV) & HONORIFICS:\n"
        "   - Each block includes `Speaker: M1/F1` (if marked with `?`, verify gender from dialogue context and correct `[M1]`/`[F1]` if needed).\n"
        "   - CROSS-LINE SENTENCE FLOW RULE (VERY IMPORTANT): NEVER translate Chinese line-by-line mechanically! Chinese is SVO while Burmese is SOV. Whenever consecutive lines belong to the SAME speaker (especially marked `CONT -> N` / `CONT FROM M`), read ALL linked Chinese lines TOGETHER as ONE complete sentence first, translate the complete meaning into natural spoken Burmese, and then split the Burmese smoothly at a natural breath pause across those exact line indices (keeping the SAME speaker tag on each).\n"
        "     * Example — Linked Chinese lines: `1: 我昨天跟林三木去` + `2: 游乐场玩了一整天。`\n"
        "       BAD (choppy literal): `1: ငါ မနေ့က လင်းဆန်းမုနဲ့ သွား` / `2: ကစားကွင်းမှာ တစ်နေကုန် ဆော့ခဲ့တယ်။`\n"
        "       GOOD (natural combined flow): `1: မနေ့က လင်းဆန်းမုနဲ့ ကစားကွင်းသွားပြီး` / `2: တစ်နေကုန် ဆော့ခဲ့တာလေ။`\n"
        "     * NEVER add a period `။` in the middle of a linked sentence, and NEVER invent a fake reply like `ဘာလဲ` when the same speaker just pauses after calling a name!\n"
        "   - STRICT GENDER HONORIFICS ON NAMES: NEVER blindly add `ကို` to Chinese nicknames like `小堂`, `小鱼儿`, `小雅`, `若晴`. Check the character's gender from context first.\n"
        "   - Strictly match Burmese pronouns to speaker gender:\n"
        "     * Female speaker: `ကျွန်မ`/`ရှင်` or `ငါ`/`နင်`. NEVER `ကျွန်တော်`.\n"
        "     * Male speaker: `ငါ`/`မင်း` or `ကျွန်တော်`/`ခင်ဗျား/မင်း`. NEVER `ကျွန်မ` or `ရှင်`.\n"
        "   - For `INNER MONOLOGUE` lines, translate as natural reflective inner thoughts.\n"
        if has_ai_speakers
        else (
            "2. Prefix EACH Burmese line with an accurate `[M1]`/`[F1]` speaker tag based on story context and strict gender pronouns. "
            "For consecutive lines from the same speaker (marked `CONT ->`/`CONT FROM`), read them TOGETHER as one sentence and translate smoothly into natural Burmese SOV flow across those lines.\n"
        )
    )

    timing_rule = (
        "4. NATURAL SPOKEN FLOW + TIMING-FIT: Stay close to `Max ~YY chars` using crisp, natural spoken Burmese "
        "(အပြောစကားစစ်စစ်: တယ်/မယ်/ဘူး/လဲ/နော်/ပေါ့/ပါ). Avoid stiff literary Burmese (`ဖြစ်ပါသည်`, `ပြုလုပ်`) AND avoid robotic truncated stubs.\n"
        if ENABLE_GEMINI_TIMING_FIT
        else "4. Keep each line crisp, flowing, and natural for Burmese dubbing.\n"
    )

    return (
        "You are a master Chinese-to-Burmese short drama localization director. "
        "Read the ENTIRE scene below first to understand the plot, character cast/genders, and tone before translating.\n\n"
        "CRITICAL TRANSLATION RULES:\n"
        "1. 100% FAITHFUL TO CHINESE MEANING + ASR TYPO REPAIR:\n"
        "   - Translate the TRUE meaning of the Chinese dialogue in context — never hallucinate or translate literally into nonsense "
        "(e.g., `管够` = `အဝစားရမယ်/လုံလောက်အောင်ကျွေးမယ်`; `好多肉` = `အသားတွေအများကြီးပဲ`; `十年前` = `လွန်ခဲ့တဲ့ ဆယ်နှစ်က`).\n"
        "   - If ASR mishears a homophone (错别字), use the surrounding scene context to infer the real Chinese phrase and translate accurately.\n"
        "   - BGM/NOISE FILTER: If a line is clearly accidental background song lyrics or random footstep noise (not spoken dialogue), output `[SKIP_BGM]` as its text.\n"
        "   - Keep every character's Burmese transliterated name 100% consistent throughout.\n"
        f"{speaker_rule}"
        "3. FORMAT & EMOTION TAG: Keep EVERY exact index number (plain number only on the index line) and exact timestamp (`start --> end`) unchanged.\n"
        "   - Format each dialogue line as: `[F1] (emotion) မြန်မာစကား`\n"
        "   - Emotion choices: `(normal)`, `(angry)`, `(furious)`, `(crying)`, `(sad)`, `(whisper)`, `(soft)`, `(mocking)`, `(cold)`, `(panicked)`, `(surprised)`, `(cute)`, `(sweet)`, `(happy)`, `(excited)`.\n"
        f"{timing_rule}"
        "5. Output ONLY the translated Burmese SRT directly as plain text (no intro, no markdown explanations).\n\n"
        f"{prev_block}"
        f"{zh_srt_block}"
    )


def build_shorten_overlong_prompt(overlong_items: list[tuple[int, float, int, DialogueLine]]) -> str:
    rows = []
    for idx, dur, max_c, line in overlong_items:
        emo = f"({line.emotion_tag}) " if line.emotion_tag else ""
        zh_ref = f" | ZH: {line.chinese_text}" if line.chinese_text else ""
        rows.append(
            f"{idx} | [Time: {dur:.1f}s | MUST be <= {max_c} chars]{zh_ref} | MY: {emo}{line.burmese_text}"
        )
    block = "\n".join(rows)
    return (
        "These Burmese dubbing lines are TOO LONG for their video timestamps. "
        "Tighten ONLY the lines below into shorter, punchy spoken Burmese that strictly fits `<= XX chars` "
        "WITHOUT changing or losing the original Chinese (`ZH:`) meaning.\n"
        "Output ONLY one line per item in exact format: `INDEX | (emotion) shorter Burmese text`\n\n"
        f"{block}"
    )


async def _auto_shorten_overlong_chunk(
    page,
    chunk_lines: list[DialogueLine],
    chunk_segments: list[dict],
    next_after_chunk: Optional[dict],
) -> list[DialogueLine]:
    if not (ENABLE_GEMINI_TIMING_FIT and AUTO_SHORTEN_LONG_LINES_WITH_GEMINI):
        return chunk_lines

    seg_map = {int(s["index"]): (i, s) for i, s in enumerate(chunk_segments)}
    overlong: list[tuple[int, float, int, DialogueLine]] = []
    line_by_idx: dict[int, DialogueLine] = {}

    for pos, line in enumerate(chunk_lines):
        matched_idx = None
        avail_dur = max(0.5, line.end_sec - line.start_sec)
        for seg_idx, (s_pos, seg) in seg_map.items():
            if abs(float(seg["start_sec"]) - line.start_sec) < 0.05:
                matched_idx = seg_idx
                nxt = (
                    chunk_segments[s_pos + 1]
                    if s_pos + 1 < len(chunk_segments)
                    else next_after_chunk
                )
                avail_dur, max_c = _compute_segment_budget(seg, nxt)
                break
        if matched_idx is None:
            matched_idx = pos + 1
            max_c = max(10, int(round(avail_dur * BURMESE_CHARS_PER_SEC_BUDGET)))

        line_by_idx[matched_idx] = line
        cur_len = burmese_spoken_char_len(line.burmese_text)
        if cur_len > max(18, int(round(max_c * 1.35))):
            overlong.append((matched_idx, avail_dur, max_c, line))

    if not overlong:
        return chunk_lines

    print(
        f"  -> [Timing-Fit 2nd Pass] စာရှည်နေသော {len(overlong)} ကြောင်းကို မူရင်းအဓိပ္ပာယ်မပျက်အောင် ပြန်ချုံ့ခိုင်းနေသည်..."
    )
    try:
        prompt = build_shorten_overlong_prompt(overlong)
        reply = await _send_prompt_and_get_reply(page, prompt, wait_for_upload=False)
        fixed_cnt = 0
        for row in reply.splitlines():
            m = re.match(r"^\s*(\d+)\s*[|:\.)]\s*(.+)$", row.strip())
            if not m:
                continue
            r_idx = int(m.group(1))
            if r_idx not in line_by_idx:
                continue
            _, _, _, _, new_emo, _, new_txt = extract_voice_tag(m.group(2).strip())
            if new_txt and burmese_spoken_char_len(new_txt) < burmese_spoken_char_len(
                line_by_idx[r_idx].burmese_text
            ):
                line_by_idx[r_idx].burmese_text = new_txt
                if new_emo and not line_by_idx[r_idx].emotion_tag:
                    line_by_idx[r_idx].emotion_tag = new_emo
                fixed_cnt += 1
        print(f"  -> [Timing-Fit Done] {fixed_cnt}/{len(overlong)} ကြောင်း ပြန်ချုံ့ပြီးပါပြီ!")
    except Exception as e:
        print(f"  -> [Timing-Fit Warn] 2nd pass skipped: {e}")

    return chunk_lines


async def translate_zh_segments_via_gemini_web(
    zh_segments: list[dict], hw: HardwareProfile
) -> list[DialogueLine]:
    USER_DATA_DIR.mkdir(exist_ok=True)
    chunks = [
        zh_segments[i : i + GEMINI_TRANSLATE_CHUNK_SIZE]
        for i in range(0, len(zh_segments), GEMINI_TRANSLATE_CHUNK_SIZE)
    ]

    all_lines: list[DialogueLine] = []
    async with async_playwright() as p:
        launch_kwargs = {
            "user_data_dir": str(USER_DATA_DIR.resolve()),
            "headless": False,
            "ignore_default_args": ["--enable-automation", "--no-sandbox"],
            "args": ["--start-maximized"],
        }
        if hw.use_real_chrome:
            launch_kwargs["channel"] = "chrome"

        context = await p.chromium.launch_persistent_context(**launch_kwargs)
        try:
            page = context.pages[0] if context.pages else await context.new_page()
            await page.goto(GEMINI_URL, wait_until="domcontentloaded")
            await asyncio.sleep(2.0)

            try:
                await _find_prompt_box(page)
            except Exception:
                print(
                    "\n  [Action Required] Browser ထဲမှာ Google Account ဝင်ပြီး Gemini Chat ပွင့်လာရင် app.py က Continue နှိပ်ပါ။"
                )
                input("  Press Enter when Gemini chat is ready...")

            page = await _start_fresh_gemini_chat(page)
            await _ensure_auto_model(page)

            async def _get_chunk_lines(sub_chunk, next_after, prev_lines, tag):
                nonlocal page
                sub_prompt = build_zh_srt_translation_prompt(
                    sub_chunk,
                    next_after_chunk=next_after,
                    prev_context_lines=prev_lines,
                )
                last_err: Optional[Exception] = None
                for attempt in range(1, 4):
                    try:
                        raw = await _send_prompt_and_get_reply(
                            page, sub_prompt, wait_for_upload=False
                        )
                        return parse_translated_chunk_locked_to_asr(raw, sub_chunk)
                    except Exception as e:
                        last_err = e
                        print(
                            f"  -> [Chunk Retry] {tag} attempt {attempt}/3 failed ({e}); retrying..."
                        )
                        await _dismiss_gemini_overlays(page)
                        if attempt == 2:
                            page = await _start_fresh_gemini_chat(page)
                        await asyncio.sleep(3)
                raise last_err or RuntimeError("Gemini chunk failed")

            for c_idx, chunk in enumerate(chunks, start=1):
                next_after = chunks[c_idx][0] if c_idx < len(chunks) else None
                print(
                    f"  -> [Gemini Context Translation] တရုတ် SRT ဘာသာပြန်ခိုင်းနေသည် "
                    f"(Chunk {c_idx}/{len(chunks)} | {len(chunk)} lines)..."
                )
                try:
                    chunk_lines = await _get_chunk_lines(
                        chunk,
                        next_after,
                        all_lines[-5:] if all_lines else None,
                        f"Chunk {c_idx}/{len(chunks)}",
                    )
                except Exception as e:
                    # v35: resending a guidelines-refused prompt will
                    # not heal it - split the chunk so the flagged
                    # lines are isolated into a smaller piece.
                    if "guidelines" in str(e).lower() and len(chunk) > 12:
                        mid = len(chunk) // 2
                        print(
                            f"  -> [Chunk Split] Chunk {c_idx}/{len(chunks)} refused (guidelines); "
                            f"splitting {len(chunk)} -> {mid}+{len(chunk) - mid} lines..."
                        )
                        first = await _get_chunk_lines(
                            chunk[:mid],
                            chunk[mid],
                            all_lines[-5:] if all_lines else None,
                            f"Chunk {c_idx}a/{len(chunks)}",
                        )
                        second = await _get_chunk_lines(
                            chunk[mid:],
                            next_after,
                            first[-5:],
                            f"Chunk {c_idx}b/{len(chunks)}",
                        )
                        chunk_lines = first + second
                    else:
                        raise
                chunk_lines = await _auto_shorten_overlong_chunk(
                    page, chunk_lines, chunk, next_after
                )
                print(
                    f"  -> Chunk {c_idx}/{len(chunks)} Done! ({len(chunk_lines)} lines ready)"
                )
                all_lines.extend(chunk_lines)

            return sorted(all_lines, key=lambda x: x.start_sec)
        finally:
            await context.close()


async def fetch_script_via_gemini_web(
    small_video_path: Path, hw: HardwareProfile
) -> list[DialogueLine]:
    USER_DATA_DIR.mkdir(exist_ok=True)

    async with async_playwright() as p:
        launch_kwargs = {
            "user_data_dir": str(USER_DATA_DIR.resolve()),
            "headless": False,
            "ignore_default_args": ["--enable-automation", "--no-sandbox"],
            "args": ["--start-maximized"],
        }
        if hw.use_real_chrome:
            launch_kwargs["channel"] = "chrome"

        context = await p.chromium.launch_persistent_context(**launch_kwargs)
        try:
            page = context.pages[0] if context.pages else await context.new_page()
            await page.goto(GEMINI_URL, wait_until="domcontentloaded")
            await asyncio.sleep(2.5)

            try:
                await _find_prompt_box(page)
            except Exception:
                print(
                    "\n  [Action Required] Browser ထဲမှာ Google Account ဝင်ပြီး Gemini Chat ပွင့်လာရင် Continue နှိပ်ပါ။"
                )
                input("  Press Enter when Gemini chat is ready...")

            await _ensure_auto_model(page)
            await _upload_video_to_gemini_web(page, small_video_path)
            raw_reply = await _send_prompt_and_get_reply(
                page, GEMINI_WEB_PROMPT, wait_for_upload=True
            )
            lines = parse_web_reply_to_lines(raw_reply)
            print(f"  -> Got {len(lines)} lines from Gemini Web!")
            return lines
        finally:
            await context.close()


# ======================== HELPER FUNCTIONS ========================
def get_video_cache_dir(video_path: Path) -> Path:
    sig = f"{video_path.name}_{video_path.stat().st_size}".encode("utf-8")
    v_cache = CACHE_DIR / hashlib.md5(sig).hexdigest()[:12]
    v_cache.mkdir(parents=True, exist_ok=True)
    return v_cache


def run_cmd(cmd: list[str], desc: str) -> None:
    print(f"  -> {desc}...")
    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        err_tail = "\n".join(result.stderr.strip().splitlines()[-8:])
        raise RuntimeError(f"Command failed ({desc}):\n{err_tail}")


def get_media_duration(file_path: Path, hw: HardwareProfile) -> float:
    out = subprocess.check_output(
        [
            hw.ffprobe_bin,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(file_path),
        ],
        text=True,
        encoding="utf-8",
        errors="replace",
    ).strip()
    return float(out)


def format_srt_time(seconds: float) -> str:
    ms = int(round(max(0.0, seconds) * 1000))
    hrs, rem = divmod(ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"


def save_asr_zh_srt(segments: list[dict], srt_path: Path) -> None:
    blocks = []
    for seg in segments:
        idx = int(seg["index"])
        t_s = format_srt_time(float(seg["start_sec"]))
        t_e = format_srt_time(float(seg["end_sec"]))
        txt = str(seg.get("text", "")).strip()
        if txt:
            blocks.append(f"{idx}\n{t_s} --> {t_e}\n{txt}\n")
    srt_path.write_text("\n".join(blocks), encoding="utf-8")


def save_clean_srt(lines: list[DialogueLine], srt_path: Path) -> None:
    blocks = []
    idx = 0
    for line in lines:
        clean_txt = strip_all_tags(line.burmese_text)
        if not clean_txt or is_skip_bgm_marker(clean_txt):
            continue
        idx += 1
        blocks.append(
            f"{idx}\n{format_srt_time(line.start_sec)} --> {format_srt_time(line.end_sec)}\n{clean_txt}\n"
        )
    srt_path.write_text("\n".join(blocks), encoding="utf-8")


def format_ass_time(seconds: float) -> str:
    cs = int(round(max(0.0, seconds) * 100))
    hrs, rem = divmod(cs, 360_000)
    mins, rem = divmod(rem, 6_000)
    secs, centis = divmod(rem, 100)
    return f"{hrs}:{mins:02d}:{secs:02d}.{centis:02d}"


def save_neon_high_ass(lines: list[DialogueLine], ass_path: Path) -> None:
    header = f"""[Script Info]
Title: Neon High Burmese Subtitles
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: NeonHigh,Pyidaungsu,64,&H00FFFFFF,&H000000FF,{NEON_GLOW_COLOR},&H60000000,-1,0,0,0,100,100,0,0,1,3.5,1.5,2,60,60,{SUBTITLE_HIGH_MARGIN_V},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    for line in lines:
        clean_txt = strip_all_tags(line.burmese_text)
        if not clean_txt or is_skip_bgm_marker(clean_txt):
            continue
        safe_txt = clean_txt.replace("{", "(").replace("}", ")").replace("\n", r"\N")
        start_t = format_ass_time(line.start_sec)
        end_t = format_ass_time(line.end_sec)
        events.append(
            f"Dialogue: 0,{start_t},{end_t},NeonHigh,,0,0,0,,{{\\blur8}}{safe_txt}"
        )

    ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8-sig")


def save_script_cache(lines: list[DialogueLine], json_path: Path) -> None:
    json_path.write_text(
        json.dumps(
            DubbingScript(lines=lines).model_dump(), ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )


def _is_valid_human_ref_wav(wav_path: Path) -> bool:
    try:
        info = sf.info(str(wav_path))
        return info.duration >= 1.5
    except Exception:
        return False


def _list_valid_gender_refs(gender: str) -> list[Path]:
    prefix = f"{gender.lower()}_"
    all_wavs = sorted(
        p
        for p in VOICE_REFS_DIR.glob("*.wav")
        if p.name.lower().startswith(prefix) and p.stat().st_size > 0
    )
    priority_order = ("normal", "high", "deep")

    def sort_key(p: Path) -> tuple[int, str]:
        low = p.stem.lower()
        for idx, tag in enumerate(priority_order):
            if f"_{tag}" in low:
                return (idx, low)
        return (len(priority_order), low)

    return [p for p in sorted(all_wavs, key=sort_key) if _is_valid_human_ref_wav(p)]


def resolve_voice_ref(
    gender: str, voice_size: str, slot: int, used_refs: Optional[set[Path]] = None
) -> tuple[Optional[Path], bool]:
    if not USE_VOICE_REFS_FOR_VOXCPM:
        return None, False

    g = "male" if gender.lower() == "male" else "female"
    gender_pool = _list_valid_gender_refs(g)
    if not gender_pool:
        return None, False

    exact = VOICE_REFS_DIR / f"{g}_{voice_size}_{slot}.wav"
    if exact in gender_pool:
        return exact, True

    if slot == 1:
        legacy = VOICE_REFS_DIR / f"{g}_{voice_size}.wav"
        if legacy in gender_pool:
            return legacy, True

    same_style = [p for p in gender_pool if f"{g}_{voice_size}" in p.stem.lower()]
    if same_style:
        if used_refs is not None:
            unused = [p for p in same_style if p not in used_refs]
            if unused:
                return unused[0], True
        return same_style[(slot - 1) % len(same_style)], False

    if used_refs is not None:
        unused_any = [p for p in gender_pool if p not in used_refs]
        if unused_any:
            return unused_any[0], True

    return gender_pool[(slot - 1) % len(gender_pool)], False


def _sanitize_drama_folder(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", name.strip())
    cleaned = re.sub(r"\s+", "_", cleaned).strip(" .")
    return cleaned or "drama_refs"


def _measure_pure_ref_snr_and_stability(seg: np.ndarray, sr: int) -> tuple[float, float]:
    """Local double-check: measures SNR (dB) and RMS steadiness for pure single-speaker voice ref."""
    frame_len = max(256, int(0.025 * sr))
    hop = max(128, int(0.0125 * sr))
    if seg.size < frame_len * 5:
        return 0.0, 0.0
    n_f = 1 + (seg.size - frame_len) // hop
    idx = np.arange(frame_len)[None, :] + (np.arange(n_f) * hop)[:, None]
    frames = seg[idx]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    speech_lvl = float(np.percentile(rms, 85))
    noise_lvl = float(np.percentile(rms, 15)) + 1e-5
    if speech_lvl < 0.012:
        return 0.0, 0.0
    snr_db = float(20.0 * np.log10(speech_lvl / noise_lvl))
    peak = float(np.max(np.abs(seg)) + 1e-9)
    crest = peak / (float(np.sqrt(np.mean(seg * seg))) + 1e-9)
    # Reject clipped screams or impulsive door-slam spikes
    stability = 0.0 if (peak > 0.985 or crest > 12.0) else max(0.2, min(1.0, 1.0 - max(0.0, crest - 6.0) / 10.0))
    return snr_db, stability


def _prepare_clean_ref_mono(seg: np.ndarray, sr: int) -> np.ndarray:
    out = seg.astype(np.float32, copy=True)
    out -= float(np.mean(out))
    # Simple 1st-order DC / rumble high-pass (~85 Hz)
    alpha = 0.985
    hp = np.empty_like(out)
    hp[0] = out[0]
    for k in range(1, out.size):
        hp[k] = alpha * (hp[k - 1] + out[k] - out[k - 1])
    out = hp

    peak = float(np.max(np.abs(out)) + 1e-9)
    if peak < 1e-4:
        return out
    thresh = max(0.007, peak * 0.035)
    nz = np.flatnonzero(np.abs(out) > thresh)
    if nz.size > 0:
        pad = int(0.025 * sr)
        s_i = max(0, int(nz[0]) - pad)
        e_i = min(out.size, int(nz[-1]) + 1 + pad)
        out = out[s_i:e_i]

    peak = float(np.max(np.abs(out)) + 1e-9)
    out = (out / peak) * 0.88
    fade = min(int(0.018 * sr), out.size // 6)
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[:fade] *= ramp
        out[-fade:] *= ramp[::-1]
    return out


def extract_drama_character_voice_refs(
    vocals_path: Optional[Path],
    lines: list[DialogueLine],
    expressions: list[LineExpression],
    drama_stem: str,
) -> dict[tuple[str, int], dict[str, Path]]:
    """
    PURE SINGLE-SPEAKER VOICE REF EXTRACTOR (အခြားအသံ/ဆူညံသံ လုံးဝမပါအောင် စစ်ထုတ်ခြင်း):
    1. Strictly rejects any line with Pyannote overlap (`has_overlap=True` unless clean sub-span >= 2.0s),
       inner monologue echo, shouting/crying distortion, or low SNR (< 10 dB).
    2. Cross-checks against ALL other characters' timestamps so no neighbor speaker enters within ±0.28s.
    3. Verifies F0 pitch matches the character's true gender (prevents cross-gender ref bleed!).
    4. Extracts ONE consistent pure ref (`{char_name}_pure.wav`) per character so voice timbre stays 100% stable.
    5. If no line passes the strict purity check for a character, returns nothing for that character so
       VoxCPM2 automatically falls back to the studio-clean `voice_refs/` Burmese reference WAV!
    """
    if (
        not AUTO_EXTRACT_DRAMA_VOICE_REFS
        or not USE_VOICE_REFS_FOR_VOXCPM
        or SKIP_VOCAL_REMOVE
        or vocals_path is None
        or not vocals_path.exists()
        or vocals_path.stat().st_size < 1000
    ):
        return {}

    safe_drama = _sanitize_drama_folder(drama_stem or "drama")
    drama_ref_dir = VOICE_REFS_DIR / safe_drama
    drama_ref_dir.mkdir(parents=True, exist_ok=True)
    map_path = drama_ref_dir / "voice_map.json"

    custom_names: dict[str, str] = {}
    if map_path.exists():
        try:
            old_map = json.loads(map_path.read_text(encoding="utf-8"))
            if isinstance(old_map.get("characters"), dict):
                for key_str, info in old_map["characters"].items():
                    if isinstance(info, dict) and info.get("name"):
                        custom_names[key_str] = _sanitize_drama_folder(str(info["name"]))
        except Exception:
            pass

    try:
        audio, sr = sf.read(str(vocals_path), dtype="float32", always_2d=True)
        mono = np.mean(audio, axis=1)
    except Exception as e:
        print(f"  [AutoRef Warn] Could not read vocals for pure ref extraction: {e}")
        return {}

    total_len = mono.shape[0]
    by_char: dict[tuple[str, int], list[tuple[DialogueLine, LineExpression]]] = {}
    for line, expr in zip(lines, expressions):
        by_char.setdefault((line.gender, line.speaker_slot), []).append((line, expr))

    extracted: dict[tuple[str, int], dict[str, Path]] = {}
    voice_map_out: dict = {"drama": safe_drama, "characters": {}}

    print(
        f"  -> [Pure VoiceRefs] ဇာတ်ကောင် ({len(by_char)}) ဦးအတွက် အခြားအသံလုံးဝမပါတဲ့ "
        f"Single-Speaker Voice Ref စစ်ထုတ်နေသည်..."
    )

    for (gender, slot), items in sorted(by_char.items()):
        key_str = f"{'M' if gender == 'male' else 'F'}{slot}"
        char_name = custom_names.get(key_str, key_str)

        # Gather all intervals spoken by OTHER characters to guarantee zero cross-talk
        other_spans = [
            (l.start_sec - AUTO_REF_NEIGHBOR_GUARD_SEC, l.end_sec + AUTO_REF_NEIGHBOR_GUARD_SEC)
            for l in lines
            if (l.gender, l.speaker_slot) != (gender, slot)
        ]

        pure_candidates: list[tuple[float, float, np.ndarray]] = []

        for line, expr in items:
            # 1. Never clone from echo inner monologues or distorted screaming/crying
            if line.is_inner_monologue or expr.label in ("shout", "furious", "crying"):
                continue

            # 2. Use GPU-computed overlap-free sub-span if available, else raw segment trimmed inward
            s_t = line.clean_ref_start if line.clean_ref_start is not None else line.start_sec
            e_t = line.clean_ref_end if line.clean_ref_end is not None else line.end_sec

            # Reject gender-mismatched refs immediately (prevents Male voice hijacking Female Ref!)
            if line.ref_gender_mismatch:
                continue

            # Reject overlapped lines unless an isolated clean sub-span >= 2.0s survived
            if line.has_overlap and (e_t - s_t) < 2.0:
                continue

            # CRITICAL: If GPU server evaluated purity (ai_cast_locked or clean_ref_start set),
            # ref_purity_score == 0.0 means REJECTED -> NEVER let 0.0 slip through!
            gpu_evaluated = line.ai_cast_locked or (line.clean_ref_start is not None)
            if gpu_evaluated and line.ref_purity_score < AUTO_REF_MIN_PURITY_SCORE:
                continue
            if (not gpu_evaluated) and line.ref_purity_score > 0.0 and line.ref_purity_score < AUTO_REF_MIN_PURITY_SCORE:
                continue

            # Trim 0.08s inward on both edges to eliminate neighbor breath/click bleed
            s_t += 0.08
            e_t -= 0.08
            if (e_t - s_t) < 0.85:
                continue

            # 3. Hard cross-check against EVERY other character's timeline (±0.28s guard)
            if any(min(e_t, oe) > max(s_t, os_t) for os_t, oe in other_spans):
                continue

            # 4. Strict gender-pitch consistency guard (prevents accidentally cloning opposite gender!)
            f0_val = line.line_f0_hz
            if f0_val is None:
                est_f0, vr = estimate_segment_f0_hz(mono, sr, s_t, e_t)
                f0_val = est_f0 if vr >= 0.35 else None
            if f0_val is not None:
                if gender == "male" and f0_val > 158.0:
                    continue
                if gender == "female" and f0_val < 180.0:
                    continue

            s_i = max(0, int(round(s_t * sr)))
            e_i = min(total_len, int(round(e_t * sr)))
            seg = mono[s_i:e_i]
            if seg.size > int(AUTO_REF_MAX_SEC * sr):
                seg = seg[: int(AUTO_REF_MAX_SEC * sr)]

            snr_db, stability = _measure_pure_ref_snr_and_stability(seg, sr)
            if snr_db < AUTO_REF_MIN_SNR_DB or stability <= 0.0:
                continue

            dur = seg.size / float(sr)
            purity_bonus = line.ref_purity_score if line.ref_purity_score > 0.0 else 0.75
            dur_bonus = min(1.0, dur / 4.2)
            score = purity_bonus * stability * (snr_db / 20.0) * (0.4 + 0.6 * dur_bonus)
            pure_candidates.append((score, snr_db, seg))

        if not pure_candidates:
            print(
                f"     * {char_name} ({gender}:{slot}) -> အခြားအသံကင်းစင်တဲ့ Ref မတွေ့၍ studio voice_refs/ ကိုပဲ သုံးမည်"
            )
            continue

        # Prefer a single uninterrupted pure clip >= 2.2s; otherwise stitch top 2-3 pure clips cleanly
        long_pure = [c for c in pure_candidates if (c[2].size / float(sr)) >= AUTO_REF_MIN_SEC]
        if long_pure:
            best_score, best_snr, best_seg = max(long_pure, key=lambda x: x[0])
            norm_audio: Optional[np.ndarray] = _prepare_clean_ref_mono(best_seg, sr)
        else:
            ranked = sorted(pure_candidates, key=lambda x: x[0], reverse=True)
            pieces: list[np.ndarray] = []
            gap = np.zeros(int(0.14 * sr), dtype=np.float32)
            acc_sec = 0.0
            best_snr = ranked[0][1]
            for _, _, seg in ranked[:4]:
                cleaned = _prepare_clean_ref_mono(seg, sr)
                pieces.append(cleaned)
                acc_sec += cleaned.size / float(sr)
                if acc_sec >= 4.5:
                    break
                pieces.append(gap)
            norm_audio = (
                np.concatenate(pieces)[: int(AUTO_REF_MAX_SEC * sr)]
                if (pieces and acc_sec >= 1.8)
                else None
            )

        if norm_audio is not None and (norm_audio.size / float(sr)) >= 1.6:
            out_p = drama_ref_dir / f"{char_name}_pure.wav"
            sf.write(str(out_p), norm_audio, sr, subtype="PCM_16")
            extracted[(gender, slot)] = {"normal": out_p}
            voice_map_out["characters"][key_str] = {
                "name": char_name,
                "gender": gender,
                "speaker_slot": slot,
                "dur_sec": round(norm_audio.size / float(sr), 2),
                "snr_db": round(best_snr, 1),
                "styles": {"normal": str(out_p.name)},
            }
            print(
                f"     * {char_name} ({gender}:{slot}) -> PURE Ref: {out_p.name} "
                f"({norm_audio.size / float(sr):.1f}s | SNR={best_snr:.1f}dB | 0% overlap)"
            )
        else:
            print(
                f"     * {char_name} ({gender}:{slot}) -> Pure clip တိုလွန်း၍ studio voice_refs/ ကိုပဲ သုံးမည်"
            )

    if voice_map_out["characters"]:
        map_path.write_text(
            json.dumps(voice_map_out, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return extracted


# ======================== PIPELINE STEPS ========================
def extract_and_remove_vocals(
    video_path: Path,
    work_dir: Path,
    v_cache: Path,
    out_bg_wav: Path,
    hw: HardwareProfile,
) -> tuple[Path, Path]:
    cached_bgm = v_cache / (
        "bgm_original.wav" if SKIP_VOCAL_REMOVE else "bgm_no_vocals.wav"
    )
    cached_vocals = v_cache / (
        "bgm_original.wav" if SKIP_VOCAL_REMOVE else "vocals_only.wav"
    )

    if not (
        cached_bgm.exists()
        and cached_bgm.stat().st_size > 0
        and cached_vocals.exists()
        and cached_vocals.stat().st_size > 0
    ):
        raw_audio = work_dir / "original_audio.wav"
        run_cmd(
            [
                hw.ffmpeg_bin,
                "-y",
                "-i",
                str(video_path),
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ar",
                "44100",
                "-ac",
                "2",
                str(raw_audio),
            ],
            "Extracting audio from video",
        )

        if SKIP_VOCAL_REMOVE:
            shutil.copyfile(raw_audio, cached_bgm)
        elif (
            DEMUCS_ON_CPU_SERVER
            and CPU_SERVER_URL
            and cpu_route_url() == CPU_SERVER_URL
            and request_remote_separate(CPU_SERVER_URL, raw_audio, cached_vocals, cached_bgm)
        ):
            pass  # v9: Demucs done on the VPS CPU server; cache paths filled
        else:
            if hw.demucs_device == "cuda":
                request_gpu_server_free_vram(GPU_SERVER_URL)
            else:
                # v28 (James's rule): never run Demucs on this PC's CPU.
                raise RuntimeError("Demucs: CUDA မရလို့ ရပ်လိုက်တယ် - CPU နဲ့ မလုပ်ဘူး (GPU only)")
            demucs_out = work_dir / "demucs_out"
            run_cmd(
                [
                    sys.executable,
                    "-m",
                    "demucs",
                    "--two-stems=vocals",
                    "-n",
                    "htdemucs",
                    "-d",
                    hw.demucs_device,
                    *hw.demucs_extra_args,
                    "-o",
                    str(demucs_out),
                    str(raw_audio),
                ],
                f"Removing vocals with Demucs ({hw.demucs_device.upper()})",
            )
            stem_dir = demucs_out / "htdemucs" / "original_audio"
            no_vocals = stem_dir / "no_vocals.wav"
            vocals = stem_dir / "vocals.wav"
            if not no_vocals.exists() or not vocals.exists():
                raise FileNotFoundError(f"Demucs outputs not found in {stem_dir}")
            shutil.copyfile(no_vocals, cached_bgm)
            shutil.copyfile(vocals, cached_vocals)
    else:
        print("  [Cache] Reusing saved BGM & clean Vocals -> skipping Demucs!")

    shutil.copyfile(str(cached_bgm), str(out_bg_wav))
    print(f"  -> Saved BG audio: {out_bg_wav}")
    return cached_bgm, cached_vocals


def create_full_small_video(
    video_path: Path,
    vocals_path: Path,
    v_cache: Path,
    stem: str,
    hw: HardwareProfile,
) -> Path:
    cached_small = v_cache / "full_480p_vocals.mp4"
    easy_copy = CACHE_DIR / f"{stem}_small.mp4"

    if not (cached_small.exists() and cached_small.stat().st_size > 0):
        temp_small = v_cache / "full_480p_tmp.mp4"
        run_cmd(
            [
                hw.ffmpeg_bin,
                "-y",
                "-threads",
                str(hw.ffmpeg_threads),
                "-i",
                str(video_path),
                "-i",
                str(vocals_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-vf",
                "scale=w=360:h=640:force_original_aspect_ratio=decrease,scale=trunc(iw/2)*2:trunc(ih/2)*2,fps=0.5",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "30",
                "-c:a",
                "aac",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-b:a",
                "64k",
                "-movflags",
                "+faststart",
                "-shortest",
                str(temp_small),
            ],
            "Saving lightweight small video into cache",
        )
        shutil.move(str(temp_small), str(cached_small))
    else:
        print("  [Cache] Reusing small video!")

    if not easy_copy.exists() or easy_copy.stat().st_size != cached_small.stat().st_size:
        shutil.copyfile(str(cached_small), str(easy_copy))

    return cached_small


async def get_dialogue_lines(
    safe_video: Path,
    vocals_path: Path,
    v_cache: Path,
    work_dir: Path,
    stem: str,
    hw: HardwareProfile,
    gpu_info: Optional[dict],
) -> list[DialogueLine]:
    script_cache_json = v_cache / f"dialogue_script_{ASR_ENGINE}_{DIARIZER_ENGINE}.json"

    if script_cache_json.exists() and script_cache_json.stat().st_size > 0:
        print(f"  [Cache] Reusing cached dialogue script ({ASR_ENGINE} + {DIARIZER_ENGINE})!")
        script = DubbingScript.model_validate_json(
            script_cache_json.read_text(encoding="utf-8")
        )
        lines = []
        for line in sorted(script.lines, key=lambda x: x.start_sec):
            clean_txt = strip_all_tags(line.burmese_text)
            if clean_txt and not is_skip_bgm_marker(clean_txt):
                line.burmese_text = clean_txt
                lines.append(line)
        return lines

    if ASR_ENGINE in ("minicpm", "paraformer", "whisper") and gpu_info is not None:
        asr_cache = v_cache / f"asr_{ASR_ENGINE}_zh_segments.json"
        zh_segments: Optional[list[dict]] = None

        if asr_cache.exists() and asr_cache.stat().st_size > 20:
            try:
                cached_w = json.loads(asr_cache.read_text(encoding="utf-8"))
                if isinstance(cached_w.get("segments"), list) and cached_w["segments"]:
                    zh_segments = cached_w["segments"]
                    print(
                        f"  [Cache] Reusing {ASR_ENGINE.upper()} Chinese SRT ({len(zh_segments)} lines)!"
                    )
            except Exception:
                zh_segments = None

        if zh_segments is None:
            if ASR_ENGINE == "minicpm":
                print(
                    "  -> [MiniCPM Direct Omni ASR] 3060 GPU ဖြင့် ဗီဒီယို+အသံ+စာတန်း ကြည့်ပြီး "
                    "တရုတ်စာတိုက်ရိုက်ဖမ်း + လူခွဲ + စိတ်ထဲကတွေးတာ စစ်နေပါသည်..."
                )
            else:
                print(
                    f"  -> 3060 GPU ({ASR_ENGINE.upper()}) ဖြင့် တစ်ခွန်းချင်း တရုတ် SRT အတိအကျ ထုတ်နေပါသည်..."
                )
            if ASR_ENGINE != "minicpm":
                _r_asr = "VPS (job flow)" if ASR_ON_CPU_SERVER else "PC GPU"
                _r_dem = "VPS" if DEMUCS_ON_CPU_SERVER else "PC GPU"
                _r_ana = "VPS" if ANALYZE_ON_CPU_SERVER else "PC GPU"
                print(f"  [Route] ASR = {_r_asr} | Demucs = {_r_dem} | Analyze = {_r_ana} (local stages GPU only)")
            w_res = await asyncio.to_thread(
                request_local_asr_transcribe,
                cpu_route_url() if (ASR_ON_CPU_SERVER and ASR_ENGINE != "minicpm") else GPU_SERVER_URL,
                vocals_path,
                work_dir,
                hw,
                ASR_ENGINE,
                WHISPER_LANGUAGE,
                WHISPER_BEAM_SIZE,
                safe_video if ASR_ENGINE == "minicpm" else None,
            )
            if w_res and w_res.get("status") == "ok" and w_res.get("segments"):
                zh_segments = w_res["segments"]
                asr_cache.write_text(
                    json.dumps(w_res, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                save_asr_zh_srt(zh_segments, v_cache / f"asr_{ASR_ENGINE}_zh.srt")
                print(
                    f"  -> [ASR OK] {len(zh_segments)} clean lines in {w_res.get('elapsed_sec')}s "
                    f"({w_res.get('model')} | {w_res.get('device')})"
                )

        if zh_segments:
            zh_segments = await asyncio.to_thread(
                filter_ghost_noise_segments, zh_segments, vocals_path
            )
            zh_segments = await asyncio.to_thread(
                tighten_asr_segments_on_vocals, zh_segments, vocals_path
            )
            zh_segments = await asyncio.to_thread(
                enrich_zh_segments_with_gpu_director,
                zh_segments,
                vocals_path,
                v_cache,
                work_dir,
                hw,
                gpu_info,
                safe_video,
            )
            zh_segments = await asyncio.to_thread(
                merge_same_speaker_incomplete_clauses,
                zh_segments,
            )
            lines = await translate_zh_segments_via_gemini_web(zh_segments, hw)
            lines = deduplicate_dialogue_lines(lines)
            apply_vocative_gender_guard(lines)
            if lines:
                save_script_cache(lines, script_cache_json)
                return lines
        else:
            print("  [Fallback] 3060 ASR မရသေး၍ ဗီဒီယိုတင်သည့်နည်း (Gemini Video) သို့ ပြောင်းသုံးပါမည်။")

    full_small_video = create_full_small_video(safe_video, vocals_path, v_cache, stem, hw)
    lines = await fetch_script_via_gemini_web(full_small_video, hw)
    apply_vocative_gender_guard(lines)
    save_script_cache(lines, script_cache_json)
    return lines


def get_edge_fallback_params(
    line: DialogueLine,
    expr: LineExpression,
) -> tuple[str, str, str]:
    voice, base_hz, eq_filter = VOICE_STYLE_MAP.get(
        (line.gender, line.voice_size),
        VOICE_STYLE_MAP[(line.gender, "normal")],
    )
    expr_hz = expr.pitch_delta if ENABLE_EMOTION_ACTING else 0
    slot = ((max(1, line.speaker_slot) - 1) % 5) + 1
    offset = SLOT_PITCH_OFFSET.get(slot, 0)
    final_hz = max(-3, min(3, base_hz + offset + expr_hz))
    return voice, f"{final_hz:+d}Hz", eq_filter


async def _run_edge_tts(
    text: str, voice: str, pitch_str: str, rate_pct: int, out_mp3: Path
) -> bool:
    rate_str = f"{clamp_rate_pct(rate_pct):+d}%"
    for attempt in range(1, 4):
        try:
            communicate = edge_tts.Communicate(
                text=text, voice=voice, pitch=pitch_str, rate=rate_str
            )
            await communicate.save(str(out_mp3))
            return out_mp3.exists() and out_mp3.stat().st_size > 0
        except Exception as e:
            if "NoAudioReceived" in str(e) and attempt >= 2:
                return False
            if attempt == 3:
                raise
            await asyncio.sleep(1.5 * attempt)
    return False


async def synthesize_edge_fallback_line(
    line: DialogueLine,
    target_dur: float,
    max_slot: float,
    out_mp3: Path,
    hw: HardwareProfile,
    expr: LineExpression,
) -> bool:
    text = clean_text_for_tts(line.burmese_text)
    if not text or not re.search(r"[\u1000-\u109F\w]", text):
        return False

    voice, pitch_str, _ = get_edge_fallback_params(line, expr)
    rate_shift = expr.rate_delta if ENABLE_EMOTION_ACTING else 0
    init_rate = clamp_rate_pct(line.rate_pct + rate_shift)

    if not await _run_edge_tts(text, voice, pitch_str, init_rate, out_mp3):
        return False

    if AUTO_FIT_TTS_DURATION:
        tts_dur = get_media_duration(out_mp3, hw)
        eff_target = min(max(0.5, target_dur), max_slot)
        current_speed = 1.0 + (init_rate / 100.0)
        new_rate = init_rate

        if eff_target >= 1.2 and tts_dur < eff_target * 0.78 and init_rate > MIN_RATE_PCT:
            needed_speed = current_speed * (tts_dur / (eff_target * 0.92))
            new_rate = min(clamp_rate_pct(int(round((needed_speed - 1.0) * 100))), init_rate)
        elif tts_dur > max_slot and init_rate < MAX_RATE_PCT:
            needed_speed = current_speed * (tts_dur / max(0.35, max_slot * 0.96))
            new_rate = max(clamp_rate_pct(int(round((needed_speed - 1.0) * 100))), init_rate)

        if abs(new_rate - init_rate) >= 5:
            await _run_edge_tts(text, voice, pitch_str, new_rate, out_mp3)

    return out_mp3.exists() and out_mp3.stat().st_size > 0


def _assemble_clips_to_canvas(
    valid_entries: list[tuple[int, DialogueLine, LineExpression, Path]],
    work_dir: Path,
    hw: HardwareProfile,
    sr: int,
    apply_eq: bool,
    base_speed: float = 1.0,
) -> np.ndarray:
    stem_clips: dict[tuple[str, int], list[tuple[np.ndarray, int]]] = {}
    stem_gains: dict[tuple[str, int], list[tuple[int, int, float]]] = {}
    global_last_end = -1
    total_samples = sr

    for idx, (orig_i, line, expr, clip_path) in enumerate(valid_entries):
        decoded_wav = work_dir / f"dec_{clip_path.stem}_{orig_i:04d}.wav"
        subprocess.run(
            [
                hw.ffmpeg_bin,
                "-y",
                "-i",
                str(clip_path),
                "-acodec",
                "pcm_s16le",
                "-ar",
                str(sr),
                "-ac",
                "2",
                str(decoded_wav),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )

        raw_audio, _ = sf.read(str(decoded_wav), dtype="float32", always_2d=True)
        raw_audio = (
            np.repeat(raw_audio, 2, axis=1)
            if raw_audio.shape[1] == 1
            else raw_audio[:, :2]
        )
        trimmed_audio = trim_edge_silence_stereo(raw_audio, sr)
        trimmed_audio = strip_voxcpm_tail_noise(trimmed_audio, sr)
        if trimmed_audio.shape[0] < int(0.05 * sr):
            continue

        trimmed_wav = work_dir / f"trim_{clip_path.stem}_{orig_i:04d}.wav"
        sf.write(str(trimmed_wav), trimmed_audio, sr, subtype="PCM_16")
        clip_dur = trimmed_audio.shape[0] / float(sr)

        start_sample = int(round(max(0.0, line.start_sec) * sr))
        if ENFORCE_GLOBAL_NON_OVERLAP and global_last_end > start_sample:
            start_sample = global_last_end + int(0.02 * sr)
        eff_start_sec = start_sample / float(sr)

        sub_dur = max(0.35, line.end_sec - eff_start_sec)
        if idx + 1 < len(valid_entries):
            next_start_sec = valid_entries[idx + 1][1].start_sec
            gap_until_next = next_start_sec - eff_start_sec - GAP_GUARD_SEC
            if gap_until_next >= sub_dur:
                max_slot = min(gap_until_next, sub_dur + MAX_SPILLOVER_SEC)
            else:
                max_slot = max(0.30, gap_until_next)
            hard_limit_sec = min(
                max(0.35, next_start_sec - eff_start_sec - 0.03),
                sub_dur + MAX_SPILLOVER_SEC + 0.15,
            )
        else:
            max_slot = sub_dur + MAX_SPILLOVER_SEC
            hard_limit_sec = sub_dur + 0.45

        key = (line.gender, line.speaker_slot)
        _, _, eq_filter = get_edge_fallback_params(line, expr)

        emo_base_speed = base_speed * (expr.speed_mult if ENABLE_EMOTION_ACTING else 1.0)
        eff_dur_after_base = clip_dur / max(0.5, emo_base_speed)

        if eff_dur_after_base > max_slot:
            needed_speed = (clip_dur / max(0.25, max_slot)) * 1.03
            speed_cap = HARD_FIT_MAX_SPEED if NO_MID_SENTENCE_CUT else MAX_TTS_SPEED
            applied_speed = min(max(emo_base_speed, needed_speed), speed_cap)
        else:
            applied_speed = emo_base_speed

        if (
            NO_MID_SENTENCE_CUT
            and ENFORCE_GLOBAL_NON_OVERLAP
            and hard_limit_sec is not None
            and (clip_dur / max(0.5, applied_speed)) > hard_limit_sec
        ):
            fit_speed = (clip_dur / max(0.25, hard_limit_sec)) * 1.02
            applied_speed = min(max(applied_speed, fit_speed), HARD_FIT_MAX_SPEED)

        filters: list[str] = []
        if abs(applied_speed - 1.0) > 0.02:
            filters.append(build_atempo_chain(applied_speed))

        if apply_eq and eq_filter and eq_filter != "anull":
            filters.append(eq_filter)
        else:
            filters.append("highpass=f=80")
        af = ",".join(filters)

        fit_wav = work_dir / f"fit_{clip_path.stem}_{orig_i:04d}.wav"
        subprocess.run(
            [
                hw.ffmpeg_bin,
                "-y",
                "-i",
                str(trimmed_wav),
                "-filter:a",
                af,
                "-acodec",
                "pcm_s16le",
                "-ar",
                str(sr),
                "-ac",
                "2",
                str(fit_wav),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )

        audio, _ = sf.read(str(fit_wav), dtype="float32", always_2d=True)
        audio = np.repeat(audio, 2, axis=1) if audio.shape[1] == 1 else audio[:, :2]
        audio = normalize_clip_loudness(audio, sr)

        if ENFORCE_GLOBAL_NON_OVERLAP and hard_limit_sec is not None:
            hard_limit_samples = int(round(hard_limit_sec * sr))
            if not NO_MID_SENTENCE_CUT:
                if audio.shape[0] > hard_limit_samples and hard_limit_samples > int(0.15 * sr):
                    audio = audio[:hard_limit_samples].copy()
                    fade_out_n = min(int(0.035 * sr), audio.shape[0] // 3)
                    if fade_out_n > 1:
                        ramp = np.linspace(1.0, 0.0, fade_out_n, dtype=np.float32)[:, None]
                        audio[-fade_out_n:] *= ramp
            else:
                soft_max_samples = hard_limit_samples + int(0.25 * sr)
                if audio.shape[0] > soft_max_samples and soft_max_samples > int(0.2 * sr):
                    audio = audio[:soft_max_samples].copy()
                    fade_out_n = min(int(0.04 * sr), audio.shape[0] // 3)
                    if fade_out_n > 1:
                        ramp = np.linspace(1.0, 0.0, fade_out_n, dtype=np.float32)[:, None]
                        audio[-fade_out_n:] *= ramp

        end_sample = start_sample + audio.shape[0]
        global_last_end = end_sample
        if end_sample > total_samples:
            total_samples = end_sample

        stem_clips.setdefault(key, []).append((audio, start_sample))
        stem_gains.setdefault(key, []).append(
            (
                start_sample,
                end_sample,
                expr.vol_gain if ENABLE_EMOTION_ACTING else 1.0,
            )
        )

    combined = np.zeros((total_samples, 2), dtype=np.float32)
    for key, clips in stem_clips.items():
        gains = stem_gains.get(key, [])
        stem_canvas = np.zeros((total_samples, 2), dtype=np.float32)
        for audio, start_sample in clips:
            stem_canvas[start_sample : start_sample + audio.shape[0]] += audio
        np.clip(stem_canvas, -1.0, 1.0, out=stem_canvas)
        combined += apply_gain_envelope(stem_canvas, gains, sr)

    knee = 0.82
    ceiling = 0.97
    span = ceiling - knee
    abs_c = np.abs(combined)
    over = abs_c > knee
    if np.any(over):
        combined[over] = np.sign(combined[over]) * (
            knee + span * np.tanh((abs_c[over] - knee) / span)
        )

    return combined


async def build_dub_wav(
    lines: list[DialogueLine],
    work_dir: Path,
    v_cache: Path,
    out_dub_wav: Path,
    hw: HardwareProfile,
    vocals_path: Optional[Path] = None,
    gpu_info: Optional[dict] = None,
    video_path: Optional[Path] = None,
    drama_stem: str = "",
) -> None:
    tts_dir = work_dir / "tts_clips"
    tts_dir.mkdir(exist_ok=True)
    sr = 44100

    await asyncio.to_thread(
        apply_local_ai_casting_and_acting,
        lines,
        vocals_path,
        v_cache,
        work_dir,
        hw,
        gpu_info,
        video_path,
    )

    expressions = analyze_line_expressions(vocals_path, lines)
    drama_char_refs = await asyncio.to_thread(
        extract_drama_character_voice_refs,
        vocals_path,
        lines,
        expressions,
        drama_stem,
    )

    grouped_lines: dict[tuple[str, int], list[DialogueLine]] = {}
    for line in lines:
        key = (line.gender, line.speaker_slot)
        grouped_lines.setdefault(key, []).append(line)

    print(f"  -> Locked Character Cast ({len(grouped_lines)} distinct characters):")
    char_refs: dict[tuple[str, int], tuple[Optional[Path], bool, str]] = {}
    used_refs_by_gender: dict[str, set[Path]] = {"female": set(), "male": set()}

    for key, char_lines in sorted(grouped_lines.items()):
        gender, slot = key
        vs_counts: dict[str, int] = {}
        for cl in char_lines:
            vs_counts[cl.voice_size] = vs_counts.get(cl.voice_size, 0) + 1
        dominant_vsize = max(vs_counts, key=vs_counts.get) if vs_counts else "normal"
        for cl in char_lines:
            cl.voice_size = dominant_vsize  # type: ignore[assignment]

        ref_wav, is_unique = resolve_voice_ref(
            gender, dominant_vsize, slot, used_refs=used_refs_by_gender[gender]
        )
        if ref_wav is not None:
            used_refs_by_gender[gender].add(ref_wav)

        stem_label = f"{gender}_{dominant_vsize}_{slot}"
        # v31 (James's rule): a studio ref named exactly like the
        # character (voice_refs/male_normal_1.wav for male_normal_1)
        # is a hard lock - it must beat the auto-extracted drama ref,
        # which previously won for every character with enough lines
        # (the MC got M1_pure.wav instead of his chosen studio file).
        exact_lock = bool(
            ref_wav is not None and ref_wav.name.lower() == f"{stem_label}.wav".lower()
        )
        if exact_lock:
            mode_note = f"LOCKED Studio Ref: {ref_wav.name}"
        elif key in drama_char_refs and drama_char_refs[key].get("normal"):
            mode_note = f"PURE Auto-Ref: {drama_char_refs[key]['normal'].name}"
        elif ref_wav:
            mode_note = f"LOCKED Studio Ref: {ref_wav.name}"
        else:
            mode_note = "Burmese LoRA (No Ref found)"
        char_refs[key] = (ref_wav, is_unique, mode_note, exact_lock)
        print(f"     * {stem_label} ({len(char_lines)} lines) -> {mode_note}")

    # v40: James picks each character's voice himself in a local web
    # UI (voice_ui.py) before TTS starts. Config: voice_cast_ui.
    if VOICE_CAST_UI and MAIN_DUB_ENGINE == "voxcpm" and grouped_lines:
        try:
            import voice_ui as _vui

            _pool = sorted(VOICE_REFS_DIR.glob("*.wav"), key=lambda p: p.name.lower())
            _audio_map: dict[str, Path] = {}
            _options_by_id: dict[str, tuple[str, Optional[Path]]] = {}
            _studio_id: dict[Path, str] = {}
            for _j, _p in enumerate(_pool):
                _oid = f"s{_j}"
                _studio_id[_p] = _oid
                _audio_map[_oid] = _p
                _options_by_id[_oid] = (_p.name, _p)
            _options_by_id["none"] = ("No Ref", None)

            _chars = []
            for _ci, (_key, _clines) in enumerate(sorted(grouped_lines.items())):
                _gender, _slot = _key
                _vsize = _clines[0].voice_size if _clines else "normal"
                _studio_ref, _uniq, _note, _lock = char_refs[_key]
                _auto = drama_char_refs.get(_key) or {}
                _opts = []
                for _style, _p in sorted(_auto.items()):
                    if _p is None:
                        continue
                    _oid = f"a{_ci}_{_style}"
                    _audio_map[_oid] = _p
                    _options_by_id[_oid] = (_p.name, _p)
                    _opts.append({"id": _oid, "name": _p.name, "kind": "auto"})
                _same = [p for p in _pool if p.name.lower().startswith(_gender)]
                _other = [p for p in _pool if not p.name.lower().startswith(_gender)]
                for _p in _same + _other:
                    _opts.append({"id": _studio_id[_p], "name": _p.name, "kind": "studio"})
                _opts.append({"id": "none", "name": "No Ref (LoRA only)", "kind": "none"})
                if _lock and _studio_ref is not None and _studio_ref in _studio_id:
                    _cur = _studio_id[_studio_ref]
                elif _auto.get("normal") is not None:
                    _cur = f"a{_ci}_normal"
                elif _studio_ref is not None and _studio_ref in _studio_id:
                    _cur = _studio_id[_studio_ref]
                else:
                    _cur = "none"
                _samples = [
                    cl.burmese_text.strip()
                    for cl in _clines
                    if cl.burmese_text and cl.burmese_text.strip()
                ][:4]
                _chars.append({
                    "id": f"{_gender}:{_slot}",
                    "label": f"{_gender}_{_vsize}_{_slot}",
                    "gender": _gender,
                    "lines": len(_clines),
                    "samples": _samples,
                    "current": _cur,
                    "auto": _cur,
                    "options": _opts,
                })

            _saved_file = work_dir / "voice_cast_ui.json"
            _saved = {}
            if _saved_file.exists():
                try:
                    _saved = json.loads(_saved_file.read_text(encoding="utf-8"))
                except Exception:
                    _saved = {}
            _picks = _vui.pick_voices(
                f"Voice Casting - {drama_stem or 'video'}",
                _chars,
                _audio_map,
                saved=_saved,
            )
            if _picks:
                _new_saved = {}
                for _cid, _oid in _picks.items():
                    _g, _s = _cid.split(":")
                    _key2 = (_g, int(_s))
                    if _key2 not in char_refs or _oid not in _options_by_id:
                        continue
                    _name, _path = _options_by_id[_oid]
                    _new_saved[_cid] = _name
                    if _oid == "none":
                        drama_char_refs[_key2] = {}
                        char_refs[_key2] = (None, True, "UI Pick: No Ref", True)
                    else:
                        char_refs[_key2] = (_path, True, f"UI Pick: {_name}", True)
                    print(f"     * [Voice UI] {_key2[0]}_{_key2[1]} -> {_name}")
                try:
                    _saved_file.write_text(
                        json.dumps(_new_saved, ensure_ascii=False, indent=1),
                        encoding="utf-8",
                    )
                except Exception:
                    pass
        except Exception as _e:
            print(f"  -> [Voice UI] skipped ({_e}); using automatic casting.")

    if gpu_info is not None and MAIN_DUB_ENGINE == "voxcpm":
        lora_active = bool(gpu_info.get("lora_loaded"))
        lora_tag = "Burmese LoRA ACTIVE" if lora_active else "Base Model"
        print(
            f"  -> Sending {len(lines)} lines to RTX 3060 GPU ({lora_tag} | EmotionHint={ENABLE_EMOTION_ACTING and ENABLE_VOXCPM_EMOTION_HINT})..."
        )
        vox_entries: list[tuple[int, DialogueLine, LineExpression, Path]] = []

        for i, (line, expr) in enumerate(zip(lines, expressions)):
            text = clean_text_for_tts(line.burmese_text)
            if not text or not re.search(r"[\u1000-\u109F\w]", text):
                continue

            key = (line.gender, line.speaker_slot)
            _studio_ref, _, _, _exact_lock = char_refs[key]
            auto_styles = drama_char_refs.get(key)
            if _exact_lock and _studio_ref is not None:
                ref_wav = _studio_ref
            elif auto_styles and auto_styles.get("normal"):
                ref_wav = auto_styles["normal"]
            else:
                ref_wav = _studio_ref

            style_hint, allow_hint = build_voxcpm_emotion_hint(expr)
            char_seed = get_character_seed(line.gender, line.speaker_slot)
            vox_wav = tts_dir / f"vox_{i:04d}.wav"

            ref_lbl = ref_wav.name if ref_wav else "no-ref"
            emo_lbl = expr.label if allow_hint else "plain"
            mono_lbl = " [MONO]" if line.is_inner_monologue else ""
            print(
                f"     [{i+1}/{len(lines)}] ({line.gender}:{line.speaker_slot} | {ref_lbl} | {emo_lbl}){mono_lbl} -> {text[:36]}"
            )
            ok = await asyncio.to_thread(
                request_voxcpm_from_gpu_server,
                GPU_SERVER_URL,
                text,
                style_hint,
                ref_wav,
                vox_wav,
                char_seed,
                allow_hint,
                line.is_inner_monologue,
            )
            if ok and ENABLE_VOXCPM_HALLUCINATION_GUARD:
                try:
                    gen_dur = sf.info(str(vox_wav)).duration
                    est_dur = max(1.2, burmese_spoken_char_len(text) / 5.5)
                    if gen_dur > est_dur * 2.4 and gen_dur > 3.2:
                        print(f"     [Hallucination Guard] Line {i+1} too long ({gen_dur:.1f}s vs ~{est_dur:.1f}s) -> retrying clean")
                        retry_wav = tts_dir / f"vox_{i:04d}_retry.wav"
                        ok_r = await asyncio.to_thread(
                            request_voxcpm_from_gpu_server,
                            GPU_SERVER_URL,
                            text,
                            "",
                            ref_wav,
                            retry_wav,
                            char_seed + 17,
                            False,
                            line.is_inner_monologue,
                        )
                        if ok_r and sf.info(str(retry_wav)).duration < gen_dur:
                            shutil.move(str(retry_wav), str(vox_wav))
                except Exception:
                    pass
            if ok:
                vox_entries.append((i, line, expr, vox_wav))
            else:
                fb_mp3 = tts_dir / f"edge_{i:04d}.mp3"
                target_dur = max(0.5, line.end_sec - line.start_sec)
                max_slot = (
                    max(0.4, lines[i + 1].start_sec - line.start_sec - 0.05)
                    if i + 1 < len(lines)
                    else max(0.4, target_dur + 0.5)
                )
                print(f"     [Fallback] GPU line {i+1} failed -> using Edge-TTS")
                if await synthesize_edge_fallback_line(
                    line, target_dur, max_slot, fb_mp3, hw, expr
                ):
                    vox_entries.append((i, line, expr, fb_mp3))

        if not vox_entries:
            raise RuntimeError("No audio clips generated from VoxCPM2.")

        final_canvas = await asyncio.to_thread(
            _assemble_clips_to_canvas,
            vox_entries,
            work_dir,
            hw,
            sr,
            False,
            VOXCPM_BASE_SPEED,
        )
        temp_out = work_dir / "burmese_voxcpm_dub_out.wav"
        sf.write(str(temp_out), final_canvas, sr, subtype="PCM_16")
        shutil.copyfile(str(temp_out), str(out_dub_wav))
        print(f"  -> Saved VoxCPM2 Burmese LoRA Dub: {out_dub_wav}")
        return

    print(f"  -> [Offline Fallback] Generating {len(lines)} lines with Edge-TTS...")
    edge_entries: list[tuple[int, DialogueLine, LineExpression, Path]] = []
    for i, (line, expr) in enumerate(zip(lines, expressions)):
        target_dur = max(0.5, line.end_sec - line.start_sec)
        max_slot = (
            max(0.4, lines[i + 1].start_sec - line.start_sec - 0.05)
            if i + 1 < len(lines)
            else max(0.4, target_dur + 0.5)
        )
        mp3_path = tts_dir / f"edge_{i:04d}.mp3"
        if await synthesize_edge_fallback_line(
            line, target_dur, max_slot, mp3_path, hw, expr
        ):
            edge_entries.append((i, line, expr, mp3_path))

    if not edge_entries:
        raise RuntimeError("No TTS audio clips generated.")

    final_canvas = await asyncio.to_thread(
        _assemble_clips_to_canvas,
        edge_entries,
        work_dir,
        hw,
        sr,
        True,
        1.0,
    )
    temp_out = work_dir / "burmese_edge_dub_out.wav"
    sf.write(str(temp_out), final_canvas, sr, subtype="PCM_16")
    shutil.copyfile(str(temp_out), str(out_dub_wav))
    print(f"  -> Saved Edge-TTS Dub: {out_dub_wav}")


async def process_video(video_path: Path, hw: HardwareProfile) -> None:
    print("\n==================================================")
    print(f"Processing Short Drama: {video_path.name}")
    print("==================================================")

    OUTPUT_DIR.mkdir(exist_ok=True)
    stem = video_path.stem
    safe_folder_name = stem.rstrip(" .") or "video_output"
    file_stem = stem
    # Guard against Windows 260-char path limit on ultra-long TikTok/Douyin filenames
    if len(str(OUTPUT_DIR / safe_folder_name / f"{file_stem}_neon_high.ass")) > 215:
        short_hash = hashlib.md5(stem.encode("utf-8")).hexdigest()[:6]
        safe_base = re.sub(r'[\\/:*?"<>|]+', "_", stem).strip(" .")[:42].rstrip(" .")
        safe_folder_name = f"{safe_base}_{short_hash}"
        file_stem = safe_folder_name
        print(f"  -> [Path Guard] ဖိုင်နာမည်ရှည်လွန်း၍ Windows Limit မကျော်အောင် '{safe_folder_name}' အဖြစ် အတိုချုံ့သိမ်းပါမည်")
    video_out_dir = OUTPUT_DIR / safe_folder_name
    video_out_dir.mkdir(parents=True, exist_ok=True)

    out_srt = video_out_dir / f"{file_stem}.srt"
    out_ass = video_out_dir / f"{file_stem}_neon_high.ass"
    out_dub_wav = video_out_dir / f"{file_stem}_dub.wav"
    out_bg_wav = video_out_dir / f"{file_stem}_bg.wav"

    if (
        SKIP_IF_ALL_OUTPUT_EXISTS
        and out_srt.exists()
        and out_dub_wav.exists()
        and out_bg_wav.exists()
        and (not EXPORT_NEON_HIGH_ASS or out_ass.exists())
    ):
        print(f"  [Skip] Already completed outputs in: {video_out_dir}")
        return

    gpu_info = check_gpu_server_alive(GPU_SERVER_URL) if USE_GPU_SERVER else None
    if USE_GPU_SERVER:
        if gpu_info:
            print(
                f"  [GPU Server ON] Connected to {GPU_SERVER_URL} "
                f"({gpu_info.get('gpu')} | {gpu_info.get('model')} | LoRA={gpu_info.get('lora_loaded')} | "
                f"Paraformer={gpu_info.get('paraformer_available')} | Pyannote={gpu_info.get('pyannote_installed')} | "
                f"MiniCPM_ASR={gpu_info.get('minicpm_direct_asr', False)})"
            )
        else:
            print(
                f"  [GPU Server OFF/Unreachable] {GPU_SERVER_URL} မပွင့်သေးလို့ Local Mode သုံးပါမည်။"
            )

    v_cache = get_video_cache_dir(video_path)

    with tempfile.TemporaryDirectory() as tmp:
        work_dir = Path(tmp)
        safe_video = work_dir / f"input{video_path.suffix.lower()}"
        shutil.copyfile(video_path, safe_video)

        _, vocals_path = extract_and_remove_vocals(
            safe_video, work_dir, v_cache, out_bg_wav, hw
        )
        lines = await get_dialogue_lines(
            safe_video,
            vocals_path,
            v_cache,
            work_dir,
            stem,
            hw,
            gpu_info,
        )
        if not lines:
            print("  [Skip] No dialogue lines available.")
            return

        save_clean_srt(lines, out_srt)
        print(f"  -> Saved clean SRT: {out_srt}")
        if EXPORT_NEON_HIGH_ASS:
            save_neon_high_ass(lines, out_ass)
            print(f"  -> Saved Neon High ASS: {out_ass}")

        await build_dub_wav(
            lines,
            work_dir,
            v_cache,
            out_dub_wav,
            hw,
            vocals_path=vocals_path,
            gpu_info=gpu_info,
            video_path=safe_video,
            drama_stem=stem,
        )

    print(f"\nDone [{stem}] -> {video_out_dir} ထဲမှာ ထွက်လာတဲ့ ဖိုင်များ:")
    print(f"  1. {out_srt.name}")
    if out_ass.exists():
        print(f"  2. {out_ass.name}  (Neon High Subtitle)")
    print(f"  3. {out_dub_wav.name}  (Main Dub - VoxCPM2 Burmese LoRA)")
    print(f"  4. {out_bg_wav.name}  (BGM)")


async def main() -> None:
    load_runtime_config()
    INPUT_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)
    CACHE_DIR.mkdir(exist_ok=True)
    VOICE_REFS_DIR.mkdir(exist_ok=True)

    hw = detect_hardware_profile(BASE_DIR)

    videos = sorted(
        p for p in INPUT_DIR.iterdir() if p.suffix.lower() in {".mp4", ".mov", ".mkv"}
    )
    if not videos:
        print(f"No video files found in '{INPUT_DIR}'.")
        return

    for video in videos:
        try:
            await process_video(video, hw)
        except Exception as e:
            print(f"  [Error] Failed on {video.name}: {e}")


if __name__ == "__main__":
    asyncio.run(main())
