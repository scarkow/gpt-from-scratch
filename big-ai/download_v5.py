"""Download v5's reading material into data/raw_v5/ (resumes if stopped). python download_v5.py"""
import os, sys, json, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "raw_v5")
os.makedirs(OUT, exist_ok=True)

def tree(repo, path=""):
    u = f"https://huggingface.co/api/datasets/{repo}/tree/main/{path}"
    return [f for f in json.load(urllib.request.urlopen(u, timeout=60)) if f.get("type") == "file"]

oasst = [f["path"] for f in tree("OpenAssistant/oasst2")]
oasst_pick = [p for p in oasst if "ready.messages" in p] or [p for p in oasst if "all.messages" in p]
FILES = ([("HuggingFaceFW/fineweb-edu", f"sample/10BT/{i:03d}_00000.parquet", f"fineweb_{i}.parquet") for i in range(2)]
         + [("wikimedia/wikipedia", f"20231101.en/train-{i:05d}-of-00041.parquet", f"wiki_{i}.parquet") for i in range(4)]
         + [("OpenAssistant/oasst2", p, os.path.basename(p)) for p in oasst_pick])

def get(repo, path, name):
    dest = os.path.join(OUT, name)
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{path}"
    have = os.path.getsize(dest) if os.path.exists(dest) else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    try:
        r = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as e:
        if e.code == 416:
            print(f"{name}: already complete"); return
        raise
    total = have + int(r.headers.get("Content-Length", 0))
    if have and r.status != 206:          # server ignored the resume: start over
        have = 0; total = int(r.headers.get("Content-Length", 0))
    mode = "ab" if have else "wb"
    t0, last = time.time(), 0
    with open(dest, mode) as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk); have += len(chunk)
            if time.time() - last > 5:
                speed = (have - (total - int(r.headers.get("Content-Length", 0)))) / max(time.time() - t0, 1) / 1e6
                print(f"  {name}: {have/1e9:.2f} / {total/1e9:.2f} GB  ({speed:.1f} MB/s)", flush=True)
                last = time.time()
    print(f"{name}: done ({have/1e9:.2f} GB)", flush=True)

for repo, path, name in FILES:
    for attempt in range(5):
        try:
            get(repo, path, name); break
        except Exception as e:
            print(f"{name}: error {e}, retrying in 10 s", flush=True); time.sleep(10)
    else:
        sys.exit(f"{name}: failed 5 times")
print("ALL DOWNLOADS DONE", flush=True)
