"""Voice-cast picker UI (v40).

A tiny local web page (stdlib only) that pauses the dub pipeline at
the casting step and lets James assign each character's voice
himself: every character gets a card with its line count and sample
lines, and every candidate reference (studio voice_refs + the
auto-extracted drama refs) can be played in the browser before he
picks. Submitting returns {character_id: option_id} to the caller.
"""

import html
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_PAGE_CSS = """
body{font-family:'Segoe UI',system-ui,sans-serif;background:#14161c;color:#e8eaf0;
margin:0;padding:24px;}
h1{font-size:22px;margin:0 0 4px;}
.sub{color:#9aa3b5;margin-bottom:20px;font-size:14px;}
.card{background:#1d2029;border:1px solid #2c303e;border-radius:12px;
padding:16px 18px;margin-bottom:16px;}
.card h2{font-size:17px;margin:0 0 2px;}
.meta{color:#9aa3b5;font-size:13px;margin-bottom:8px;}
.samples{background:#171a21;border-radius:8px;padding:8px 12px;margin-bottom:12px;
font-size:14px;line-height:1.7;color:#c9cfdd;}
.opt{display:flex;align-items:center;gap:10px;padding:7px 10px;border-radius:8px;}
.opt:hover{background:#232633;}
.opt input{width:18px;height:18px;accent-color:#e8b13a;}
.opt .name{font-family:Consolas,monospace;font-size:14px;}
.badge{font-size:11px;padding:2px 8px;border-radius:20px;background:#2c303e;color:#c9cfdd;}
.badge.auto{background:#274435;color:#9fe8bb;}
.badge.cur{background:#4d3d14;color:#ffd97a;}
audio{height:32px;max-width:230px;}
button.go{background:#e8b13a;color:#14161c;border:0;border-radius:10px;
padding:14px 28px;font-size:17px;font-weight:700;cursor:pointer;width:100%;}
button.go:hover{background:#f5c65c;}
#done{display:none;background:#274435;color:#c9ffd9;border-radius:10px;
padding:16px 20px;margin-bottom:16px;font-size:16px;}
.note{color:#9aa3b5;font-size:13px;margin-top:14px;line-height:1.7;}
"""


def _build_page(title, characters):
    parts = []
    parts.append("<!DOCTYPE html><html lang='my'><head><meta charset='utf-8'>")
    parts.append("<meta name='viewport' content='width=device-width,initial-scale=1'>")
    parts.append(f"<title>{html.escape(title)}</title><style>{_PAGE_CSS}</style></head><body>")
    parts.append(f"<h1>{html.escape(title)}</h1>")
    parts.append(
        "<div class='sub'>Character တစ်ယောက်ချင်းစီအတွက် သုံးမယ့် အသံကို ရွေးပါ။ "
        "အသံ file တွေကို Play နှိပ်ပြီး နားထောင်ကြည့်လို့ ရတယ်။ "
        "ရွေးပြီးရင် အောက်ဆုံးက ခလုတ်ကို နှိပ်ပါ။</div>"
    )
    parts.append("<div id='done'>&#10003; သိမ်းပြီးပြီ — Dubbing ဆက်လုပ်နေပြီ။ ဒီ tab ကို ပိတ်လို့ ရပြီ။</div>")
    for ch in characters:
        parts.append("<div class='card'>")
        parts.append(
            f"<h2>{html.escape(ch['label'])}</h2>"
            f"<div class='meta'>{html.escape(ch['gender'])} &middot; {ch['lines']} lines</div>"
        )
        if ch.get("samples"):
            smp = "<br>".join(html.escape(s) for s in ch["samples"])
            parts.append(f"<div class='samples'>{smp}</div>")
        for opt in ch["options"]:
            oid = html.escape(opt["id"], quote=True)
            checked = " checked" if opt["id"] == ch["current"] else ""
            kind = opt.get("kind", "studio")
            if kind == "auto":
                badge = "<span class='badge auto'>ဒီကားထဲက အသံ</span>"
            elif kind == "none":
                badge = "<span class='badge'>Ref မပါ</span>"
            else:
                badge = "<span class='badge'>Studio</span>"
            cur = "<span class='badge cur'>အလိုအလျောက် ရွေးထားသော</span>" if opt["id"] == ch["auto"] else ""
            audio = ""
            if kind != "none":
                audio = f"<audio controls preload='none' src='/audio/{oid}'></audio>"
            parts.append(
                f"<label class='opt'><input type='radio' name='{html.escape(ch['id'], quote=True)}' "
                f"value='{oid}'{checked}><span class='name'>{html.escape(opt['name'])}</span>"
                f"{badge}{cur}{audio}</label>"
            )
        parts.append("</div>")
    parts.append("<button class='go' onclick='applyAll()'>ဒီအသံတွေနဲ့ Dubbing စမယ်</button>")
    parts.append(
        "<div class='note'>ဒီ page ကို မပိတ်မချင်း tool က စောင့်နေမယ်။ "
        "ဘာမှ မပြောင်းဘဲ ခလုတ်နှိပ်ရင် အလိုအလျောက် ရွေးထားတဲ့အတိုင်း သွားမယ်။</div>"
    )
    parts.append(
        "<script>async function applyAll(){const picks={};"
        "document.querySelectorAll('input[type=radio]:checked').forEach(r=>{picks[r.name]=r.value;});"
        "const res=await fetch('/apply',{method:'POST',headers:{'Content-Type':'application/json'},"
        "body:JSON.stringify(picks)});"
        "if(res.ok){document.getElementById('done').style.display='block';window.scrollTo(0,0);}"
        "else{alert('Error - console window ကို ကြည့်ပါ');}}</script>"
    )
    parts.append("</body></html>")
    return "".join(parts).encode("utf-8")


def pick_voices(title, characters, audio_map, saved=None, port=7862, open_browser=True):
    """Block until James submits his picks in the browser.

    characters: [{id, label, gender, lines, samples, current, auto,
                  options: [{id, name, kind}]}]
    audio_map: {option_id: Path}
    saved: {character_id: option_name} from a previous run of the
        same video - pre-selects those options by file name.
    Returns {character_id: option_id}, or None if the server could
    not start (caller falls back to automatic casting).
    """
    saved = saved or {}
    for ch in characters:
        if saved.get(ch["id"]):
            for opt in ch["options"]:
                if opt["name"] == saved[ch["id"]]:
                    ch["current"] = opt["id"]
                    break

    page = _build_page(title, characters)
    result = {}
    done = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/?"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.end_headers()
                self.wfile.write(page)
            elif self.path.startswith("/audio/"):
                oid = self.path[len("/audio/"):]
                path = audio_map.get(oid)
                if path is not None and Path(path).exists():
                    data = Path(path).read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "audio/wav")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                else:
                    self.send_response(404)
                    self.end_headers()
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            if self.path == "/apply":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    picks = json.loads(self.rfile.read(length).decode("utf-8"))
                    if isinstance(picks, dict):
                        result.update(picks)
                except Exception:
                    pass
                body = b'{"ok": true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                done.set()
                threading.Thread(target=self.server.shutdown, daemon=True).start()
            else:
                self.send_response(404)
                self.end_headers()

    server = None
    chosen_port = None
    for cand in range(port, port + 10):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", cand), Handler)
            chosen_port = cand
            break
        except OSError:
            continue
    if server is None:
        return None

    url = f"http://127.0.0.1:{chosen_port}/"
    print(f"  -> [Voice UI] Open this page to pick each character's voice: {url}")
    print("  -> [Voice UI] Waiting for your picks in the browser...")
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return result
