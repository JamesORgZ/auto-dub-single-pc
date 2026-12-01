import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class HardwareProfile:
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"
    ffmpeg_threads: int = 4
    demucs_device: str = "cpu"
    demucs_extra_args: list[str] = field(default_factory=list)
    use_real_chrome: bool = False


def _find_binary(name: str, base_dir: Path) -> str:
    exe = f"{name}.exe" if os.name == "nt" else name
    candidates = [
        base_dir / exe,
        base_dir / "bin" / exe,
        base_dir / "ffmpeg" / "bin" / exe,
        Path("C:/ffmpeg/bin") / exe,
    ]
    for c in candidates:
        if c.exists():
            return str(c)

    found = shutil.which(name) or shutil.which(exe)
    if found:
        return found

    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "")
        if local_app:
            winget_root = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
            if winget_root.exists():
                for hit in winget_root.rglob(exe):
                    return str(hit)
    return name


def _has_real_chrome() -> bool:
    if os.name != "nt":
        return shutil.which("google-chrome") is not None
    chrome_paths = [
        Path(os.environ.get("PROGRAMFILES", "C:/Program Files"))
        / "Google/Chrome/Application/chrome.exe",
        Path(os.environ.get("PROGRAMFILES(X86)", "C:/Program Files (x86)"))
        / "Google/Chrome/Application/chrome.exe",
        Path(os.environ.get("LOCALAPPDATA", ""))
        / "Google/Chrome/Application/chrome.exe",
    ]
    return any(p.exists() for p in chrome_paths)


def detect_hardware_profile(base_dir: Path) -> HardwareProfile:
    ffmpeg_bin = _find_binary("ffmpeg", base_dir)
    ffprobe_bin = _find_binary("ffprobe", base_dir)
    cpu_cnt = os.cpu_count() or 4
    ffmpeg_threads = max(2, min(8, cpu_cnt))

    demucs_device = "cpu"
    gpu_label = "CPU"
    try:
        import torch

        if torch.cuda.is_available():
            demucs_device = "cuda"
            gpu_label = torch.cuda.get_device_name(0)
    except Exception:
        pass

    use_real_chrome = _has_real_chrome()
    print(
        f"[Hardware] Demucs={demucs_device.upper()} ({gpu_label}) | "
        f"FFmpeg Threads={ffmpeg_threads} | RealChrome={use_real_chrome}"
    )
    return HardwareProfile(
        ffmpeg_bin=ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
        ffmpeg_threads=ffmpeg_threads,
        demucs_device=demucs_device,
        demucs_extra_args=[],
        use_real_chrome=use_real_chrome,
    )
