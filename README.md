# Auto-Dub Single PC — code only (auto-update repo)

Chinese short-drama → Burmese auto-dubbing tool for one Windows PC (RTX 3060 Ti).
This repo holds **code only** for the auto-update system: `2_run_single_pc.bat`
runs `update.py` at startup, which downloads newer code from here and
overwrites code files only.

Never stored here / never overwritten by updates (they live only on the PC):
`dub_config.json`, `hf_token.txt`, `venv/`, `burmese_lora/`, `voice_refs/`,
`cache/`, `input_videos/`, `output/`, `playwright_gemini_profile/`,
`1_install_single_pc.bat`, `2_run_single_pc.bat`.

Files:
- `gpu_server.py` — FastAPI GPU server (VoxCPM2 + Burmese LoRA TTS, ASR, diarization), port 8000
- `dub_all.py` — dubbing pipeline (Demucs → ASR → Gemini Web translation → casting → TTS → SRT/ASS/WAV)
- `auto_hardware.py` — ffmpeg / GPU / Chrome detection
- `update.py` — auto-updater (also migrates a hardcoded HF token to `hf_token.txt`)
- `start_gpu_server.bat` — helper window launcher for the GPU server
- `requirements_single_pc.txt` — pip dependencies
