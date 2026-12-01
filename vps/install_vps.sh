#!/usr/bin/env bash
# Auto-Dub CPU Server installer for the VPS (hybrid mode).
# Installs a CPU-only copy of gpu_server.py as a systemd service.
# ASR / analyze / Demucs run here; VoxCPM2 TTS stays on the local PC.
# Safe to re-run: existing token files are never overwritten.
set -e

APP=/opt/dub-server
REPO_RAW="https://raw.githubusercontent.com/JamesORgZ/auto-dub-single-pc/main"

echo "=== [1/7] System packages ==="
apt-get update -qq
apt-get install -y -qq ffmpeg curl git openssl > /dev/null

echo "=== [2/7] App dir + server code ==="
mkdir -p "$APP"
cd "$APP"
curl -fsSL "$REPO_RAW/gpu_server.py" -o gpu_server.py
curl -fsSL "$REPO_RAW/vps/requirements_vps.txt" -o requirements_vps.txt
curl -fsSL "$REPO_RAW/vps/predownload_models.py" -o predownload_models.py
curl -fsSL "$REPO_RAW/vps/dub-cpu-server.service" -o dub-cpu-server.service
curl -fsSL "$REPO_RAW/visual_speaker.py" -o visual_speaker.py || true

echo "=== [3/7] Python 3.12 venv (via uv) ==="
if ! command -v uv > /dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:/root/.local/bin:$PATH"
uv python install 3.12
[ -d venv ] || uv venv --python 3.12 venv

echo "=== [4/7] PyTorch CPU + requirements (several minutes) ==="
uv pip install --python venv/bin/python torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python venv/bin/python -r requirements_vps.txt

echo "=== [5/7] Server token ==="
if [ ! -s server.env ]; then
  TOKEN=$(openssl rand -hex 24)
  printf 'DUB_SERVER_TOKEN=%s\n' "$TOKEN" > server.env
  chmod 600 server.env
  echo "  Generated a NEW server token (also printed at the end)."
else
  echo "  server.env already exists - keeping the existing token."
fi
if [ ! -s hf_token.txt ]; then
  echo "  !! hf_token.txt is MISSING. Pyannote needs your HuggingFace token:"
  echo "  !!   nano $APP/hf_token.txt    (paste token, Ctrl+O, Enter, Ctrl+X)"
  echo "  !! then re-run this installer (or predownload_models.py) once more."
fi

echo "=== [6/7] Model pre-download ==="
venv/bin/python predownload_models.py || echo "  (pre-download incomplete - models will download on first use instead)"

echo "=== [7/7] systemd service ==="
cp dub-cpu-server.service /etc/systemd/system/dub-cpu-server.service
systemctl daemon-reload
systemctl enable --now dub-cpu-server
sleep 3
curl -s http://127.0.0.1:8000/health || true
echo

PUBIP=$(curl -s https://ifconfig.me || echo "YOUR_VPS_IP")
TOKEN=$(grep -o 'DUB_SERVER_TOKEN=.*' server.env | cut -d= -f2)
echo "=============================================================="
echo "DONE. On your PC, add these 2 lines inside dub_config.json :"
echo
echo "  \"cpu_server_url\": \"http://$PUBIP:8000\","
echo "  \"cpu_server_token\": \"$TOKEN\""
echo
echo "Also: open TCP port 8000 in the IONOS firewall panel."
echo "Keep this token private - do NOT screenshot this screen."
echo "=============================================================="
