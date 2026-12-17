"""Chat with a brain from your phone: python phone_chat.py [v4|v3|v2] [port]
Open the address it prints on a phone on the same Wi-Fi. Read-only: it never teaches or changes the brain."""
import sys, os, json, socket, threading, io
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
import chat

VERSION = sys.argv[1] if len(sys.argv) > 1 else "v4"
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8765
brain = chat.Brain(version=VERSION)
lock = threading.Lock()          # one answer at a time (one GPU)

PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>AI __V__</title>
<style>
body{margin:0;font-family:system-ui,sans-serif;background:#111;color:#eee;display:flex;flex-direction:column;height:100dvh}
header{padding:10px 12px;background:#1c1c1c;font-size:14px;display:flex;gap:10px;flex-wrap:wrap;align-items:center}
header b{font-size:16px}
#log{flex:1;overflow-y:auto;padding:12px}
.m{max-width:85%;padding:9px 12px;border-radius:14px;margin:6px 0;white-space:pre-wrap;line-height:1.35}
.you{background:#2b5cd6;margin-left:auto}.ai{background:#2a2a2a}
.info{font-size:12px;color:#999;margin:-2px 0 8px 4px}
form{display:flex;gap:8px;padding:10px;background:#1c1c1c}
input[type=text]{flex:1;font-size:16px;padding:10px;border-radius:10px;border:0;background:#2a2a2a;color:#eee}
button{font-size:16px;padding:10px 14px;border-radius:10px;border:0;background:#2b5cd6;color:#fff}
label{display:flex;gap:4px;align-items:center}
</style></head><body>
<header><b>AI __V__</b>
<label>temp <select id="temp"><option>0</option><option>0.3</option><option selected>0.65</option><option>1</option><option>1.5</option></select></label>
<label><input type="checkbox" id="tools" checked> tools</label>
<button type="button" id="reset" style="padding:6px 10px;font-size:14px;background:#444">new chat</button>
<a href="/all" style="color:#8af">test every version</a>
<a href="/v5" style="color:#8af">try v5 live</a>
<a href="/progress" style="color:#8af">v5 progress</a></header>
<div id="log"></div>
<form id="f"><input type="text" id="msg" placeholder="Say something..." autocomplete="off"><button>Send</button></form>
<script>
const log=document.getElementById('log');
function add(cls,text){const d=document.createElement('div');d.className='m '+cls;d.textContent=text;log.appendChild(d);log.scrollTop=1e9;return d}
function info(text){const d=document.createElement('div');d.className='info';d.textContent=text;log.appendChild(d);log.scrollTop=1e9}
document.getElementById('f').onsubmit=async e=>{e.preventDefault();const box=document.getElementById('msg');const t=box.value.trim();if(!t)return;box.value='';
 add('you',t);const w=add('ai','...');
 try{const r=await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({message:t,temp:+document.getElementById('temp').value,tools:document.getElementById('tools').checked})});
 const j=await r.json();w.textContent=j.reply||'(empty)';info('sure '+j.sure+'%'+(j.fact?'  |  given: '+j.fact:''))}catch(err){w.textContent='(error: '+err+')'}};
document.getElementById('reset').onclick=async()=>{await fetch('/reset',{method:'POST'});log.innerHTML='';info('new chat started')};
</script></body></html>""".replace("__V__", VERSION)


def progress_page():
    """Last lines of the v5 training log (refreshes itself every 30 s)."""
    import html
    log = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_v5.log")
    try:
        with open(log, "rb") as f:
            f.seek(max(0, os.path.getsize(log) - 12000))
            lines = f.read().decode("utf-8", errors="replace").splitlines()[-45:]
    except OSError:
        lines = ["(no train_v5.log yet)"]
    return ("<!DOCTYPE html><html><head><meta charset='utf-8'><meta http-equiv='refresh' content='30'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'><title>v5 progress</title></head>"
            "<body style='margin:0;background:#111;color:#ddd;font:12px monospace'>"
            "<div style='padding:8px;background:#1c1c1c;font:14px system-ui'><b>v5 training</b> (updates every 30 s)"
            " &middot; <a style='color:#8af' href='/'>back to chat</a></div>"
            "<pre style='white-space:pre-wrap;padding:8px;margin:0'>" + html.escape("\n".join(lines)) +
            "</pre><script>scrollTo(0,document.body.scrollHeight)</script></body></html>")


V5_SAVE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "brain_v5_pretrain.pt")
v5 = {"model": None, "mtime": 0, "step": 0}


def v5_continue(text, temp, length):
    """Load the newest v5 save (only when the trainer wrote a new one) and let it continue the text.
    Read-only: the trainer keeps going on the GPU; this copy lives on the CPU."""
    import torch
    from model import GPT, generate
    mtime = os.path.getmtime(V5_SAVE)
    if mtime != v5["mtime"]:
        ck = torch.load(V5_SAVE, map_location="cpu", weights_only=True)
        m = GPT(ck["config"]); m.load_state_dict(ck["model"]); m.eval()
        v5.update(model=m, mtime=mtime, step=ck["step"], total=ck["total_steps"])
        del ck
    tok = brain.tok
    new, sure = generate(v5["model"], tok.encode(text), max_new=length, temperature=temp,
                         stop_ids={tok.special_ids["<|end|>"]}, repeat_penalty=1.3, no_repeat=chat.NO_REPEAT)
    return tok.decode(new), sure


V5_PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>v5 live</title>
<style>body{margin:0;font-family:system-ui,sans-serif;background:#111;color:#eee}
header{padding:10px 12px;background:#1c1c1c;font-size:14px;display:flex;gap:10px;flex-wrap:wrap;align-items:center}
main{padding:12px}textarea{width:100%;box-sizing:border-box;font-size:16px;padding:10px;border-radius:10px;border:0;background:#2a2a2a;color:#eee}
button{font-size:16px;padding:10px 14px;border-radius:10px;border:0;background:#2b5cd6;color:#fff}
.out{background:#2a2a2a;padding:10px;border-radius:10px;margin:10px 0;white-space:pre-wrap;line-height:1.4}
.out b{color:#8af;font-weight:normal}.info{font-size:12px;color:#999}a{color:#8af}</style></head><body>
<header><b>v5 LIVE (still learning)</b><a href="/">chat v4</a><a href="/progress">progress</a></header>
<main><p class="info">v5 can't chat yet: it is only learning to read. Start a sentence and it writes the rest.
It uses its newest save (a new one every ~40 min), so the same start gets better over the day.</p>
<textarea id="t" rows="3">The capital of France is</textarea>
<p><label>temp <select id="temp"><option>0</option><option>0.5</option><option selected>0.8</option><option>1.2</option></select></label>
<label>length <select id="len"><option>30</option><option selected>60</option><option>120</option></select></label>
<button id="go">Continue</button></p><div id="res"></div></main>
<script>
document.getElementById('go').onclick=async()=>{const t=document.getElementById('t').value;if(!t.trim())return;
 const d=document.createElement('div');d.className='out';d.textContent='thinking... (first time after a new save takes ~15 s)';
 const res=document.getElementById('res');res.prepend(d);
 try{const r=await fetch('/v5',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:t,temp:+document.getElementById('temp').value,length:+document.getElementById('len').value})});
 const j=await r.json();if(j.error){d.textContent=j.error;return}
 d.innerHTML='';const b=document.createElement('b');b.textContent=t;d.append(b,j.text);
 const i=document.createElement('div');i.className='info';i.textContent='step '+j.step+' of '+j.total+'  |  sure '+j.sure+'%';d.append(i)}
 catch(err){d.textContent='(error: '+err+')'}};
</script></body></html>"""


# ---------- "test every version" page: one message, every brain answers (each with no memory of earlier chats) ----------
HERE = os.path.dirname(os.path.abspath(__file__))
ALL = [("v1", None, "brain.pt"), ("v2", "v2", "brain_v2.pt"), ("v3", "v3", "brain_v3.pt"),
       ("v4", "v4", "brain_v4.pt")]          # the finished brains (not the _live copies), + v5 live at the end
others = {}


def ask_one(name, message, temp, tools, lessons=False):
    if name == "v5":
        text, sure = v5_continue(message, temp, 60)
        return {"reply": text, "sure": sure, "fact": "", "note": f"still reading, step {v5['step']:,} of {v5['total']:,}"
                                                               " - it only continues your text, can't chat yet"}
    version, file = next((v, f) for n, v, f in ALL if n == name)
    if name not in others:                   # load each brain once, on the CPU
        others[name] = chat.Brain(os.path.join(HERE, file), version=version)
        others[name].saved_memory = others[name].memory
    b = others[name]
    b.memory = b.saved_memory if lessons else []    # off = only what the brain itself knows
    b.history = []                           # fair test: just this one message
    b.temperature, b.use_lookup, b.use_calculator = temp, tools, tools
    text, sure = b.reply(message)
    return {"reply": text, "sure": sure, "fact": b.last_fact, "note": ""}


ALL_PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>test every version</title>
<style>body{margin:0;font-family:system-ui,sans-serif;background:#111;color:#eee}
header{padding:10px 12px;background:#1c1c1c;font-size:14px;display:flex;gap:12px;flex-wrap:wrap;align-items:center}
main{padding:12px;max-width:900px}form{display:flex;gap:8px}
input[type=text]{flex:1;font-size:16px;padding:10px;border-radius:10px;border:0;background:#2a2a2a;color:#eee}
button{font-size:16px;padding:10px 14px;border-radius:10px;border:0;background:#2b5cd6;color:#fff}
.q{margin:18px 0 6px;color:#8af}.card{display:flex;gap:10px;background:#222;border-radius:10px;padding:9px 11px;margin:5px 0}
.v{font-weight:bold;min-width:30px;color:#fc6}.r{white-space:pre-wrap;line-height:1.35;flex:1}
.i{font-size:12px;color:#999;margin-top:3px}a{color:#8af}label{display:flex;gap:4px;align-items:center}</style></head><body>
<header><b>Test every version</b>
<label>temp <select id="temp"><option selected>0</option><option>0.3</option><option>0.65</option><option>1</option></select></label>
<label><input type="checkbox" id="tools"> tools (lookup + calculator)</label>
<label><input type="checkbox" id="lessons"> your lessons (ideas you taught v1/v2 in chat)</label>
<a href="/">chat v4</a><a href="/v5">v5 live</a><a href="/progress">progress</a></header>
<main><p class="i">One message goes to v1, v2, v3, v4 and v5 (one after another, a few seconds each). Each answers with no earlier chat,
so it's a fair test. temp 0 = each brain's single best guess, so the same message always gets the same answers.</p>
<form id="f"><input type="text" id="msg" placeholder="Ask all of them..." autocomplete="off"><button>Ask all</button></form>
<div id="out"></div></main>
<script>
const NAMES=["v1","v2","v3","v4","v5"];
document.getElementById('f').onsubmit=async e=>{e.preventDefault();const box=document.getElementById('msg');const t=box.value.trim();if(!t)return;
 const out=document.getElementById('out');const blk=document.createElement('div');out.prepend(blk);
 const q=document.createElement('div');q.className='q';q.textContent='"'+t+'"';blk.append(q);
 const temp=+document.getElementById('temp').value, tools=document.getElementById('tools').checked, lessons=document.getElementById('lessons').checked;
 for(const n of NAMES){const c=document.createElement('div');c.className='card';
  const v=document.createElement('div');v.className='v';v.textContent=n;const r=document.createElement('div');r.className='r';r.textContent='...';
  c.append(v,r);blk.append(c);
  try{const res=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({brain:n,message:t,temp,tools,lessons})});
   const j=await res.json();if(j.error){r.textContent=j.error;continue}
   r.textContent=(n=='v5'?t:'')+(j.reply||'(empty)');const i=document.createElement('div');i.className='i';
   i.textContent='sure '+j.sure+'%'+(j.fact?'  |  given: '+j.fact:'')+(j.note?'  |  '+j.note:'');r.append(i)}
  catch(err){r.textContent='(error: '+err+')'}}};
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def send(self, code, body, kind):
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.startswith("/progress"):
            return self.send(200, progress_page(), "text/html; charset=utf-8")
        if self.path.startswith("/all"):
            return self.send(200, ALL_PAGE, "text/html; charset=utf-8")
        if self.path.startswith("/v5"):
            return self.send(200, V5_PAGE, "text/html; charset=utf-8")
        self.send(200, PAGE, "text/html; charset=utf-8")

    def do_POST(self):
        size = min(int(self.headers.get("Content-Length", 0)), 10000)
        try:
            body = json.loads(self.rfile.read(size) or b"{}")
        except Exception:
            body = {}
        with lock:
            if self.path == "/reset":
                brain.history = []
                return self.send(200, "{}", "application/json")
            if self.path == "/ask":
                try:
                    name = str(body.get("brain", ""))
                    res = ask_one(name, str(body.get("message", ""))[:1000].strip(),
                                  max(0.0, min(float(body.get("temp", 0)), 2.0)), bool(body.get("tools", False)),
                                  bool(body.get("lessons", False)))
                    s = float(res["sure"]); res["sure"] = round(s * 100) if s <= 1 else round(s)
                    print(f"[{name}] {body.get('message')}\n -> {res['reply']}\n")
                except Exception as e:
                    res = {"error": f"{body.get('brain')} failed: {e}"}
                return self.send(200, json.dumps(res), "application/json")
            if self.path == "/v5":
                text = str(body.get("text", ""))[:1000]
                try:
                    out, sure = v5_continue(text, max(0.0, min(float(body.get("temp", 0.8)), 2.0)),
                                            max(5, min(int(body.get("length", 60)), 200)))
                    sure = float(sure)
                    res = {"text": out, "step": v5["step"], "total": v5["total"],
                           "sure": round(sure * 100) if sure <= 1 else round(sure)}
                    print(f"v5 (step {v5['step']}): {text}|{out}\n")
                except Exception as e:
                    res = {"error": f"v5 not ready: {e}"}
                return self.send(200, json.dumps(res), "application/json")
            message = str(body.get("message", ""))[:1000].strip()
            brain.temperature = max(0.0, min(float(body.get("temp", chat.TEMPERATURE)), 2.0))
            brain.use_lookup = brain.use_calculator = bool(body.get("tools", True))
            text, sure = brain.reply(message) if message else ("", 0)
            print(f"you: {message}\n ai: {text}\n")
            out = {"reply": text, "sure": round(float(sure) * 100) if float(sure) <= 1 else round(float(sure)),
                   "fact": brain.last_fact}
        self.send(200, json.dumps(out), "application/json")

    def log_message(self, *args):
        pass


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


if __name__ == "__main__":
    print(f"{VERSION} is ready. On your phone (same Wi-Fi) open:  http://{lan_ip()}:{PORT}")
    print("Ctrl+C to stop. Chats show up here.\n")
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
