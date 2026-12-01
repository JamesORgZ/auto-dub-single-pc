# Auto-Dub Hybrid — VPS CPU Server တင်နည်း

ရည်ရွယ်ချက်: CPU အလုပ် (Demucs / ASR / analyze) ကို VPS မှာ လုပ်ပြီး၊ GPU အလုပ် (VoxCPM2 အသံ) ကိုပဲ PC မှာ ထားမယ်။ ဒါဆို PC မှာ CPU 100% + GPU 88% တွဲ မတက်တော့ဘူး၊ power ပြတ်စရာ မရှိတော့ဘူး။

Gemini ဘာသာပြန်နဲ့ TTS က PC မှာပဲ အရင်အတိုင်း — ဘာမှ ပြောင်းစရာ မလိုဘူး။

---

## အဆင့် ၁ — PC မှာ v9 အရင် ယူပါ

`2_run_single_pc.bat` ကို တစ်ခါ run ပါ → update v9 ဆင်းလာမယ် (dub_all.py + gpu_server.py အသစ်)။ ပြီးရင် ပိတ်ထားလို့ ရတယ်။

## အဆင့် ၂ — VPS မှာ installer run ပါ

VPS ရဲ့ SSH terminal (IONOS panel က Web SSH သို့ PuTTY) မှာ ဒီ တစ်ကြောင်းကို paste လုပ်ပြီး Enter:

```
curl -fsSL https://raw.githubusercontent.com/JamesORgZ/auto-dub-single-pc/main/vps/install_vps.sh -o install_vps.sh && bash install_vps.sh
```

၅-၁၀ မိနစ် ကြာမယ် (Python + PyTorch CPU + model တွေ download)။

## အဆင့် ၃ — HF token ထည့်ပါ (pyannote အတွက်)

```
nano /opt/dub-server/hf_token.txt
```

ပွင့်လာရင် မင်းရဲ့ HuggingFace token ကို paste → `Ctrl+O` → Enter → `Ctrl+X`။
ပြီးရင် model ကြို down ဖို့:

```
cd /opt/dub-server && venv/bin/python predownload_models.py && systemctl restart dub-cpu-server
```

## အဆင့် ၄ — Token ကို PC မှာ ထည့်ပါ

Installer အဆုံးမှာ ဒီလို ပြမယ်:

```
"cpu_server_url": "http://<VPS IP>:8000",
"cpu_server_token": "<token အရှည်>"
```

⚠️ **အဲဒီ screen ကို screenshot မရိုက်ပါနဲ့** (token ပါတယ်)။ Token ကို စာနဲ့ မှတ်ပြီး PC က `dub_config.json` ကို Notepad နဲ့ ဖွင့်၊ ဒီ ၂ ကြောင်းကို `{` နောက်မှာ ကော်မာ မှန်အောင် ထည့်ပြီး save ပါ (URL က အောက်က tunnel အတွက် localhost ပုံစံ — installer ပြတဲ့ IP URL ကို မသုံးပါနဲ့):

```json
"cpu_server_url": "http://127.0.0.1:18000",
"cpu_server_token": "<installer ပြတဲ့ token>"
```

## အဆင့် ၅ — Firewall အစား SSH Tunnel သုံးပါ

IONOS panel firewall က save ခွင့် မပေးတဲ့ ပြဿနာ (Forbidden: Permission denied) ရှိလို့ panel ကို မသုံးတော့ဘူး။ အစား **SSH tunnel** သုံးမယ် — port 22 က ပွင့်ပြီးသားမို့ အဲဒီ လမ်းကြောင်းကနေ VPS server ဆီ ချိတ်တာ၊ port 8000 ကို အပြင်မှာ ဖွင့်စရာတောင် မလိုဘူး (ပို လုံခြုံတယ်)။

Dub မလုပ်ခင် PC မှာ **`3_open_vps_tunnel.bat`** ကို run ပါ → VPS root password ရိုက်ပါ → **အဲဒီ window ကို dub ပြီးတဲ့ အထိ ဖွင့်ထားပါ** (ပိတ်လိုက်ရင် ချိတ်ဆက်မှု ပြတ်မယ်)။ Tunnel ပြတ်သွားရင် bat ကို ပြန် run ရုံပဲ။

## အဆင့် ၆ — စမ်းပါ

1. Tunnel window ဖွင့်ထားရင်း Browser မှာ `http://127.0.0.1:18000/health` ဖွင့်ကြည့် → `{"status":"ok",...}` မြင်ရင် VPS server နဲ့ ချိတ်မိပြီ။
2. PC မှာ `2_run_single_pc.bat` run ပြီး `test 1.mp4` စမ်းပါ။ ဒါတွေ မြင်ရမယ်:
   - `[CPU Server ON] ... (VPS) -> ASR/analyze/Demucs ကို VPS မှာ လုပ်မည်`
   - `[CPU Server] Demucs ကို VPS မှာ လုပ်နေပါသည် (upload ... MB)...`
   - `[CPU Server OK] Demucs done on VPS`
3. PC Task Manager မှာ CPU က အရင်လို 100% အကြာကြီး မတက်တော့ဘူး ဆိုတာ စစ်ပါ။

---

## မှတ်ချက်တွေ

- VPS မှာ Demucs က CPU နဲ့ မို့ နှေးတယ် — video အရှည် ၂ နာရီကျော် ဆို Demucs ၁-၂ နာရီ၊ ASR ~၁၀-၁၅ မိနစ်၊ analyze ~၂၀-၄၅ မိနစ် ကြာနိုင်တယ်။ VPS က 24/7 မို့ နောက်ကွယ် run ထားရင် ပြဿနာ မဟုတ်ဘူး။ Cache စနစ် အရင်အတိုင်းပဲ — ပြီးသား အဆင့် ပြန် မလုပ်ဘူး။
- Upload: video တစ်ခုကို Demucs အတွက် အသံ file (~1.4GB အထိ) တစ်ခါ တင်ရတယ်၊ ASR/analyze အတွက် 16k vocals (~270MB) တင်ရတယ်။ အင်တာနက် နှေးရင် ဒီအဆင့်တွေ စောင့်ရမယ်။
- VPS server ကို token မပါဘဲ ဘယ်သူမှ သုံးလို့ မရဘူး (401 ပြန်တယ်)။ Token ကို ဘယ်သူ့မှ မပေးပါနဲ့၊ chat ထဲ မပို့ပါနဲ့။
- VPS ပိတ်ထား/ဆက်သွယ် မရရင် tool က local PC server နဲ့ အရင်အတိုင်း ဆက် run မယ် (PC load တော့ ပြန် တက်မယ်)။
- Server အခြေအနေ ကြည့်ချင်ရင် VPS မှာ: `systemctl status dub-cpu-server` / log: `journalctl -u dub-cpu-server -f`

---

## v11 Update (2026-12-01) — Tunnel ပြတ်/Upload ပြတ် ပြဿနာ ပြင်ပြီး

v10 စမ်းတုန်းက 1.4GB upload အလယ်မှာ SSH tunnel ပြတ်ပြီး request က server ဆီ မရောက်ခဲ့ဘူး။ v11 မှာ:

- **Tunnel bat က auto-reconnect ဖြစ်သွားပြီ** — tunnel ပြတ်ရင် ၅ စက္ကန့်အတွင်း သူ့အလိုလို ပြန် ချိတ်တယ် (password ပြန် ရိုက်ရနိုင်�ယ်)။ Window ကိုတော့ ဖွင့်ထားရမယ်။
- **Demucs upload က 32MB အပိုင်းလေးတွေ ခွဲတင်တယ်** — အပိုင်း တစ်ခု ပြတ်ရင် အဲဒီ အပိုင်းပဲ ပြန် တင်တယ်၊ အစက ပြန် တင်စရာ မလိုဘူး။ Download လည်း Range resume ပါတယ်။
- **ASR/analyze လည်း tunnel ပြတ်ရင် အလိုအလျောက် ပြန် စမ်းတယ်။**

**VPS server code ကိုလည်း v11 အတွက် တစ်ခါ update လုပ်ရမယ်** (PC က auto-update ဖြစ်ပေမဲ့ VPS က manual ပဲ) — VPS SSH မှာ:

```
cd /opt/dub-server && curl -fsSL -o gpu_server.py https://raw.githubusercontent.com/JamesORgZ/auto-dub-single-pc/main/gpu_server.py && systemctl restart dub-cpu-server
```

ပြီးရင် `systemctl status dub-cpu-server` မှာ active (running) ဖြစ်တာ စစ်ပါ။
