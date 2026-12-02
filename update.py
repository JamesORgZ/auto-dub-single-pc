# -*- coding: utf-8 -*-
"""
Auto-Dub Single PC auto-update (stdlib only).
At startup, checks GitHub for a newer version.txt; if newer, downloads the
repo zip and overwrites CODE files only. User files are NEVER touched:
  dub_config.json, hf_token.txt, venv/, burmese_lora/, voice_refs/, cache/,
  input_videos/, output/, playwright_gemini_profile/
Also migrates a HuggingFace token hardcoded in an old gpu_server.py into
hf_token.txt (protected) BEFORE any code file is overwritten, so the token
survives the move to token-free code. The token value is never printed.
Any failure (offline, GitHub down) = keep current version and continue.
"""
import io
import os
import re
import shutil
import sys
import time
import urllib.request
import zipfile

REPO = "JamesORgZ/auto-dub-single-pc"
RAW_VERSION = f"https://raw.githubusercontent.com/{REPO}/main/version.txt"
ZIP_URL = f"https://github.com/{REPO}/archive/refs/heads/main.zip"
HERE = os.path.dirname(os.path.abspath(__file__))
PROTECTED_FILES = {
    "dub_config.json", "hf_token.txt", "version.txt", "lora_path.txt",
    "1_install_single_pc.bat", "2_run_single_pc.bat",
}
PROTECTED_DIRS = {
    "venv", "burmese_lora", "voice_refs", "cache", "input_videos",
    "output", "playwright_gemini_profile", ".git", "__pycache__",
}
TIMEOUT = 12
_TOKEN_RE = re.compile(r"hf_[A-Za-z0-9_\-]{25,}")


def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "AutoDub-Updater"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return r.read()


def migrate_hf_token():
    """Save a token hardcoded in old code (or set in dub_config.json) into
    hf_token.txt so token-free updated code can still read it."""
    dest = os.path.join(HERE, "hf_token.txt")
    try:
        if os.path.exists(dest) and open(dest, encoding="utf-8").read().strip():
            return
    except Exception:
        pass
    for name in ("gpu_server.py", "dub_all.py", "dub_config.json"):
        path = os.path.join(HERE, name)
        if not os.path.exists(path):
            continue
        try:
            text = open(path, encoding="utf-8", errors="ignore").read()
        except Exception:
            continue
        m = _TOKEN_RE.search(text)
        if m:
            try:
                with open(dest, "w", encoding="utf-8") as f:
                    f.write(m.group(0))
                print("[update] HF token moved to hf_token.txt (protected, never updated)")
            except Exception:
                pass
            return


def remote_version():
    """Newest version from two independent sources, max wins.

    v23: raw.githubusercontent.com - even with the ?t= cache-buster -
    was served stale by an intermediary cache (the updater kept
    reading 21 minutes after 22 was pushed and verified). The GitHub
    API travels a different cache path, so ask both.
    """
    import base64
    import json as _json

    best = 0
    try:
        best = max(best, int(_get(f"{RAW_VERSION}?t={int(time.time())}").decode().strip() or 0))
    except Exception:
        pass
    try:
        doc = _json.loads(
            _get(f"https://api.github.com/repos/{REPO}/contents/version.txt?ref=main").decode()
        )
        best = max(best, int(base64.b64decode(doc["content"]).decode().strip() or 0))
    except Exception:
        pass
    if not best:
        raise RuntimeError("no version source reachable")
    return best


def local_version():
    try:
        with open(os.path.join(HERE, "version.txt")) as f:
            return int(f.read().strip() or 0)
    except Exception:
        return 0


def main():
    migrate_hf_token()
    cur = local_version()
    try:
        remote = remote_version()
    except Exception:
        print(f"[update] check skipped (offline?) - current version {cur}")
        return 0
    if remote <= cur:
        print(f"[update] up to date (version {cur})")
        return 0
    print(f"[update] new version {remote} found (current {cur}) - downloading...")
    try:
        data = _get(ZIP_URL)
        zf = zipfile.ZipFile(io.BytesIO(data))
        names = zf.namelist()
        root_prefix = names[0].split("/")[0] + "/"
        count = 0
        for name in names:
            if name.endswith("/"):
                continue
            rel = name[len(root_prefix):] if name.startswith(root_prefix) else name
            if not rel or rel in PROTECTED_FILES:
                continue
            if rel.split("/")[0] in PROTECTED_DIRS:
                continue
            dest = os.path.join(HERE, rel)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with zf.open(name) as src, open(dest, "wb") as out:
                shutil.copyfileobj(src, out)
            count += 1
        with open(os.path.join(HERE, "version.txt"), "w") as f:
            f.write(str(remote))
        print(f"[update] updated to version {remote} ({count} files). "
              f"Your settings, voices, LoRA and videos were NOT touched.")
    except Exception as e:
        print(f"[update] update failed ({e}) - starting current version {cur} anyway")
    return 0


if __name__ == "__main__":
    sys.exit(main())
