"""
compare.py - one message, v1 v2 v3 v4 v5 answer AT THE SAME TIME, side by side.

    python compare.py            then open http://localhost:8766
    python compare.py 8770       another port

Runs on the CPU (the GPU stays free for training). Reads the finished brains only,
never changes or saves any brain or memory file.
"""
import os
os.environ["AI_CPU"] = "1"                     # must be set before chat is imported

import sys, json, time, threading
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

import torch
torch.set_num_threads(3)                       # 5 brains x 3 = 15 of 16 cores (only busy while answering)

import chat

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8766
BRAINS = [("v1", None, "brain.pt"), ("v2", "v2", "brain_v2.pt"),
          ("v3", "v3", "brain_v3.pt"), ("v4", "v4", "brain_v4.pt"),
          ("v5", "v5", "brain_v5.pt")]          # v5 appears once its chat training has finished

# each brain gets its own worker thread: the 4 think in parallel, and each brain's
# lookup database is always used from the same thread
workers = {name: ThreadPoolExecutor(max_workers=1) for name, _, _ in BRAINS}
brains, info = {}, {name: {"ready": False, "params": 0, "error": ""} for name, _, _ in BRAINS}


def load(name, version, file):
    if name in brains:
        return
    info[name]["error"] = ""
    try:
        b = chat.Brain(os.path.join(HERE, file), version=version)   # finished brain, not the _live copy
        b.saved_memory = b.memory
        brains[name] = b
        info[name].update(ready=True, params=sum(p.numel() for p in b.model.parameters()))
    except BaseException as e:                 # chat.Brain uses sys.exit for missing brains
        info[name]["error"] = str(e)


for name, version, file in BRAINS:
    workers[name].submit(load, name, version, file)


def answer(name, message, temp, tools, lessons, remember):
    b = brains[name]
    b.memory = b.saved_memory if lessons else []
    if not remember:
        b.history = []
    b.temperature, b.use_lookup, b.use_calculator = temp, tools, tools
    t = time.time()
    with torch.no_grad():
        text, sure = b.reply(message)
    return {"reply": text, "sure": round(float(sure), 3), "fact": b.last_fact,
            "seconds": round(time.time() - t, 1)}


def reset_all():
    for name, b in brains.items():
        workers[name].submit(lambda b=b: setattr(b, "history", [])).result()


PAGE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Test v1 – v5</title>
<style>
:root{--bg:#0e1015;--panel:#161922;--panel2:#1c2030;--line:#262b3a;--text:#e7e9ee;--dim:#8b92a5;--faint:#5b6275;
--v1:#f5a524;--v2:#17c964;--v3:#3b82f6;--v4:#b26cf5;--v5:#f2557a}
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:var(--bg);color:var(--text);
font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
body{display:flex;flex-direction:column}
header{display:flex;align-items:center;gap:20px;padding:14px 22px;border-bottom:1px solid var(--line);flex-wrap:wrap}
h1{font-size:18px;margin:0;font-weight:650;letter-spacing:-.01em}
h1 span{color:var(--dim);font-weight:400;font-size:14px;margin-left:8px}
.controls{display:flex;align-items:center;gap:18px;margin-left:auto;flex-wrap:wrap}
.ctl{display:flex;align-items:center;gap:8px;color:var(--dim);font-size:13px;cursor:pointer;user-select:none}
.ctl b{color:var(--text);font-weight:600;min-width:30px;display:inline-block}
input[type=range]{accent-color:#8b9cff;width:110px}
.switch{position:relative;width:34px;height:20px;background:var(--line);border-radius:20px;transition:.15s;flex:none}
.switch::after{content:"";position:absolute;top:3px;left:3px;width:14px;height:14px;border-radius:50%;background:#aab0c0;transition:.15s}
input.tg{display:none}
input.tg:checked+.switch{background:#5b6cff}
input.tg:checked+.switch::after{left:17px;background:#fff}
button{font:inherit;cursor:pointer;border:0;border-radius:9px}
.ghost{background:transparent;color:var(--dim);border:1px solid var(--line);padding:6px 12px;font-size:13px}
.ghost:hover{color:var(--text);border-color:#3a4155}
main{flex:1;display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:12px;padding:12px 16px;min-height:0}
.col{background:var(--panel);border:1px solid var(--line);border-radius:14px;display:flex;flex-direction:column;min-height:0;overflow:hidden}
.col-head{padding:12px 14px;border-bottom:1px solid var(--line);display:flex;align-items:center;gap:10px;position:relative}
.col-head::before{content:"";position:absolute;left:0;top:0;right:0;height:3px;background:var(--c)}
.badge{width:34px;height:34px;border-radius:10px;display:grid;place-items:center;font-weight:700;font-size:14px;
background:color-mix(in srgb,var(--c) 18%,transparent);color:var(--c)}
.who{line-height:1.25}
.who .n{font-weight:650}
.who .d{color:var(--dim);font-size:12px}
.state{margin-left:auto;font-size:12px;color:var(--faint);display:flex;align-items:center;gap:6px;white-space:nowrap}
.dot{width:7px;height:7px;border-radius:50%;background:var(--faint)}
.state.ok .dot{background:var(--v2)}
.state.busy{color:var(--text)}
.state.busy .dot{background:var(--c);animation:pulse 1s infinite}
@keyframes pulse{50%{opacity:.25}}
.feed{flex:1;overflow-y:auto;padding:14px;display:flex;flex-direction:column;gap:12px;scroll-behavior:smooth}
.feed::-webkit-scrollbar{width:8px}.feed::-webkit-scrollbar-thumb{background:var(--line);border-radius:8px}
.empty{margin:auto;color:var(--faint);font-size:13px;text-align:center;padding:20px}
.q{align-self:flex-end;max-width:88%;background:var(--panel2);border:1px solid var(--line);color:#cfd3dd;
padding:7px 11px;border-radius:12px 12px 4px 12px;font-size:13.5px;white-space:pre-wrap;word-wrap:break-word}
.a{max-width:96%;padding:10px 12px;border-radius:12px 12px 12px 4px;
background:color-mix(in srgb,var(--c) 9%,var(--panel2));border:1px solid color-mix(in srgb,var(--c) 22%,var(--line));
white-space:pre-wrap;word-wrap:break-word;animation:in .25s ease}
@keyframes in{from{opacity:0;transform:translateY(4px)}}
.a.err{border-color:#7a2d3a;background:#2a1519;color:#f3a7b3}
.meta{display:flex;align-items:center;gap:10px;margin-top:8px;font-size:12px;color:var(--dim)}
.bar{flex:1;max-width:90px;height:5px;background:var(--line);border-radius:5px;overflow:hidden}
.bar i{display:block;height:100%;background:var(--c);border-radius:5px}
details{margin-top:7px;font-size:12px;color:var(--dim)}
summary{cursor:pointer;color:var(--faint)}summary:hover{color:var(--dim)}
details div{margin-top:5px;padding:7px 9px;background:var(--bg);border-radius:8px;max-height:140px;overflow:auto}
.typing{display:flex;gap:4px;padding:12px}
.typing i{width:7px;height:7px;border-radius:50%;background:var(--c);opacity:.35;animation:pulse 1.2s infinite}
.typing i:nth-child(2){animation-delay:.2s}.typing i:nth-child(3){animation-delay:.4s}
footer{padding:10px 16px 16px}
.chips{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px}
.chip{background:var(--panel);border:1px solid var(--line);color:var(--dim);padding:5px 11px;border-radius:20px;font-size:12.5px}
.chip:hover{color:var(--text);border-color:#3a4155}
.box{display:flex;gap:10px;align-items:flex-end;background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:8px 8px 8px 14px}
.box:focus-within{border-color:#4b56a0}
textarea{flex:1;background:transparent;border:0;outline:0;color:var(--text);font:inherit;resize:none;max-height:140px;padding:6px 0}
#send{background:#5b6cff;color:#fff;padding:9px 18px;font-weight:600}
#send:disabled{background:var(--line);color:var(--faint);cursor:default}
.hint{color:var(--faint);font-size:11.5px;margin-top:6px;text-align:center}
@media (max-width:1100px){main{grid-template-columns:repeat(2,minmax(0,1fr));overflow-y:auto}.col{min-height:340px}}
@media (max-width:640px){main{grid-template-columns:1fr}.controls{margin-left:0}}
</style></head><body>
<header>
  <h1>Test v1 – v5<span>one message, all five answer at the same time</span></h1>
  <div class="controls">
    <label class="ctl" title="0 = always its single best guess (same answer every time). Higher = more random.">
      Creativity <input type="range" id="temp" min="0" max="1.2" step="0.05" value="0"><b id="tempv">0</b></label>
    <label class="ctl" title="Wikipedia/SCP lookup + calculator"><input type="checkbox" class="tg" id="tools"><span class="switch"></span>Tools</label>
    <label class="ctl" title="Use the things you taught each brain with /teach"><input type="checkbox" class="tg" id="lessons"><span class="switch"></span>Your lessons</label>
    <label class="ctl" title="Off = every message is a fresh start. On = each brain remembers this conversation."><input type="checkbox" class="tg" id="remember"><span class="switch"></span>Remember chat</label>
    <button class="ghost" id="clear">Clear</button>
  </div>
</header>
<main id="cols"></main>
<footer>
  <div class="chips" id="chips"></div>
  <div class="box"><textarea id="msg" rows="1" placeholder="Ask all five something…" autofocus></textarea>
  <button id="send">Send</button></div>
  <div class="hint">Enter to send · Shift+Enter for a new line · runs on the CPU, so the GPU stays free for training</div>
</footer>
<script>
const BR=[["v1","first chat brain"],["v2","more chat practice"],["v3","learned to use facts"],["v4","biggest practice set"],["v5","read 1.5B pieces, newest"]];
const EX=["What is the capital of France?","Who are you?","What color is the sky?","Tell me a joke","What is 12 + 25?","Write me a short poem"];
const $=s=>document.querySelector(s), cols=$("#cols");
const esc=t=>t.replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
for(const [n,d] of BR){cols.insertAdjacentHTML("beforeend",
 `<section class="col" style="--c:var(--${n})"><div class="col-head"><div class="badge">${n}</div>
  <div class="who"><div class="n">${n.toUpperCase()}</div><div class="d" id="d-${n}">${d}</div></div>
  <div class="state" id="s-${n}"><span class="dot"></span><span>loading…</span></div></div>
  <div class="feed" id="f-${n}"><div class="empty">Waiting for your first message</div></div></section>`)}
for(const e of EX){const c=document.createElement("button");c.className="chip";c.textContent=e;
 c.onclick=()=>{$("#msg").value=e;send()};$("#chips").appendChild(c)}
$("#temp").oninput=e=>$("#tempv").textContent=e.target.value;
const msg=$("#msg");msg.oninput=()=>{msg.style.height="auto";msg.style.height=msg.scrollHeight+"px"};
msg.onkeydown=e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();send()}};
$("#send").onclick=send;
$("#clear").onclick=async()=>{await fetch("/reset",{method:"POST"});
 for(const [n] of BR)$("#f-"+n).innerHTML='<div class="empty">Cleared</div>'};
function setState(n,cls,text){const s=$("#s-"+n);s.className="state "+cls;s.lastElementChild.textContent=text}
let ready={};
async function poll(){try{const r=await (await fetch("/status")).json();let all=true;
 for(const [n] of BR){const i=r[n];
  if(i.error){setState(n,"",n=="v5"?"still training":"couldn't load");if(n=="v5")all=false}
  else if(i.ready){ if(!ready[n]){ready[n]=1;setState(n,"ok","ready");
     $("#d-"+n).textContent=(i.params/1e6).toFixed(1)+"M parameters · "+BR.find(b=>b[0]==n)[1]}}
  else all=false}
 if(all)autoAsk();
 if(!all)setTimeout(poll,Object.values(r).some(i=>!i.ready&&!i.error)?700:15000)}catch(e){setTimeout(poll,1500)}}
// ?q=question1|question2 asks those automatically once every brain is ready (handy for screenshots)
const auto=(new URLSearchParams(location.search).get("q")||"").split("|").filter(Boolean);
async function autoAsk(){while(auto.length){msg.value=auto.shift();await send()}}
poll();
let busy=0;
async function send(){const text=msg.value.trim();if(!text||busy)return;
 msg.value="";msg.style.height="auto";
 const body={message:text,temp:+$("#temp").value,tools:$("#tools").checked,lessons:$("#lessons").checked,remember:$("#remember").checked};
 busy=BR.length;$("#send").disabled=true;
 await Promise.all(BR.map(([n])=>askOne(n,body)));
 busy=0;$("#send").disabled=false;msg.focus()}
async function askOne(n,body){const f=$("#f-"+n);f.querySelector(".empty")?.remove();
 f.insertAdjacentHTML("beforeend",`<div class="q">${esc(body.message)}</div>`);
 const t=document.createElement("div");t.className="typing";t.innerHTML="<i></i><i></i><i></i>";f.appendChild(t);
 f.scrollTop=f.scrollHeight;
 const start=Date.now(),tick=setInterval(()=>setState(n,"busy","thinking "+((Date.now()-start)/1000).toFixed(1)+"s"),100);
 let html;
 try{const r=await fetch("/ask",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({...body,brain:n})});
  const j=await r.json();if(j.error)throw new Error(j.error);
  const pct=Math.round(j.sure*100);
  html=`<div class="a">${esc(j.reply||"(empty answer)")}<div class="meta"><span>sure ${pct}%</span>
   <span class="bar"><i style="width:${pct}%"></i></span><span>${j.seconds}s</span></div>`+
   (j.fact?`<details><summary>fact it was given</summary><div>${esc(j.fact)}</div></details>`:"")+`</div>`;
 }catch(e){html=`<div class="a err">Error: ${esc(e.message)}</div>`}
 clearInterval(tick);setState(n,"ok","ready");t.remove();
 f.insertAdjacentHTML("beforeend",html);f.scrollTop=f.scrollHeight}
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def send(self, code, body, kind="application/json"):
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?")[0]           # /?q=... is still the page
        if path == "/":
            self.send(200, PAGE, "text/html")
        elif path == "/status":
            for name, version, file in BRAINS:     # a brain that wasn't there before (v5) -> try again
                if info[name]["error"] and os.path.exists(os.path.join(HERE, file)):
                    workers[name].submit(load, name, version, file)
            self.send(200, json.dumps(info))
        else:
            self.send(404, "{}")

    def do_POST(self):
        size = int(self.headers.get("Content-Length") or 0)
        req = json.loads(self.rfile.read(size) or b"{}")
        if self.path == "/reset":
            reset_all()
            self.send(200, "{}")
            return
        if self.path != "/ask":
            self.send(404, "{}")
            return
        name = req.get("brain")
        try:
            if name not in workers:
                raise ValueError("unknown brain")
            message = str(req.get("message", ""))[:2000]
            temp = min(max(float(req.get("temp", 0)), 0.0), 2.0)
            version, file = next((v, f) for n, v, f in BRAINS if n == name)
            if name not in brains and os.path.exists(os.path.join(HERE, file)):
                workers[name].submit(load, name, version, file)   # it appeared since the start (v5)
            workers[name].submit(lambda: None).result()      # waits until this brain finished loading
            if name not in brains:
                if name == "v5":
                    raise RuntimeError("v5 is still in chat training - it shows up here when it's finished")
                raise RuntimeError(info[name]["error"] or "couldn't load")
            out = workers[name].submit(answer, name, message, temp, bool(req.get("tools")),
                                       bool(req.get("lessons")), bool(req.get("remember"))).result()
            self.send(200, json.dumps(out))
        except Exception as e:
            self.send(200, json.dumps({"error": str(e)}))

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Compare page: http://localhost:{PORT}   (Ctrl+C to stop)")
    print("Loading v1-v5 on the CPU in the background...")
    server.serve_forever()
