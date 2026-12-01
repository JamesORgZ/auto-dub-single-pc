# Pre-downloads every model the CPU server needs, so the first real dub
# never stalls on a download. Run inside the server venv AFTER
# hf_token.txt has been created (pyannote is a gated model).
from pathlib import Path

print("[1/4] Paraformer-ZH (ASR) ...")
from funasr import AutoModel

AutoModel(model="paraformer-zh", device="cpu", disable_update=True)

print("[2/4] SenseVoice (emotion) ...")
try:
    AutoModel(model="iic/SenseVoiceSmall", device="cpu", disable_update=True)
except Exception as e:
    print(f"  SenseVoice ms hub failed ({e}); trying HF hub ...")
    AutoModel(model="FunAudioLLM/SenseVoiceSmall", device="cpu", disable_update=True, hub="hf")

print("[3/4] CAM++ (speaker embeddings) ...")
AutoModel(model="iic/speech_campplus_sv_zh-cn_16k-common", device="cpu", disable_update=True)

print("[4/4] Pyannote community-1 (diarization, gated) ...")
tok = ""
hf_file = Path(__file__).resolve().parent / "hf_token.txt"
if hf_file.exists():
    tok = hf_file.read_text(encoding="utf-8").strip()
if not tok:
    print("  !! hf_token.txt missing/empty - pyannote download SKIPPED.")
    print("  !! Create /opt/dub-server/hf_token.txt with your HuggingFace token,")
    print("  !! then run this script again.")
else:
    from pyannote.audio import Pipeline

    Pipeline.from_pretrained("pyannote/speaker-diarization-community-1", token=tok)
    print("  pyannote OK")

print("PREDOWNLOAD DONE")
