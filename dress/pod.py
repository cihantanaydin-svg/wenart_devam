"""One RunPod GPU for the final pictures. The pod gets only packed scenes, never drawings, never this repository. It stops itself: after its time, or when nothing has asked for it for a while.
    python3 -m dress.pod gpus | status | spent
    python3 -m dress.pod start [--minutes 60] [--gpu "NVIDIA GeForce RTX 4090"] [--volume] [--idle 12] [--cards 2]
    python3 -m dress.pod render <scene.blend> <view:out.png> .. [--width 2560] [--samples 600]
    python3 -m dress.pod sh "command"  |  get <file on the pod> <file here>  |  put <file here> <file on the pod>  |  stop"""
from __future__ import annotations
import base64, datetime as dt, json, os, secrets, sys, time, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "pods.md")
KEEP = os.environ.get("DRESS_POD", "/home/user/work/pod.json")      # address and token of the running pod, outside the repository
API = "https://api.runpod.io"
PER_HOUR, PER_DAY, MAX_MIN, TASK = 5.00, 30.00, 240, 100.00          # the user's limits: USD per GPU hour, USD per day, minutes per pod, USD for the whole task
VOLUME, CENTRE = "h9er811d55", "EU-RO-1"
IMAGE = "runpod/pytorch:1.4.0-cu1281-torch291-ubuntu2404"
CHOICE = ["NVIDIA GeForce RTX 4090", "NVIDIA RTX PRO 4500 Blackwell", "NVIDIA GeForce RTX 5090", "NVIDIA RTX PRO 4000 Blackwell", "NVIDIA RTX 6000 Ada Generation", "NVIDIA L40S"]

# runs on the pod: a small file and command door behind a secret address. Watchdog first, everything else after it
SERVER = r'''
import http.server, json, os, subprocess, threading, time, urllib.request, sys
TOK, END, IDLE = os.environ["DOOR"], time.time() + 60 * float(os.environ["MINUTES"]), 60 * float(os.environ["IDLE"]); last = [time.time()]; jobs = {}
def halt(why):
    print("stopping:", why, flush=True)
    while True:
        for u, m, b in ((f"https://api.runpod.io/v2/pods/{os.environ['RUNPOD_POD_ID']}/action", "POST", b'{"action":"stop"}'),):
            try: urllib.request.urlopen(urllib.request.Request(u, data=b, method=m, headers={"Authorization": "Bearer " + os.environ.get("RUNPOD_API_KEY", ""), "Content-Type": "application/json", "User-Agent": "dress-pod/1.0"}), timeout=30)
            except Exception as e: print(e, flush=True)
        subprocess.run(["runpodctl", "stop", "pod", os.environ["RUNPOD_POD_ID"]], capture_output=True); time.sleep(20)
def watch():
    while True:
        time.sleep(10); busy = any(p.poll() is None for p in jobs.values())
        if busy: last[0] = time.time()
        if time.time() > END: halt("time is up")
        if time.time() - last[0] > IDLE: halt("idle")
threading.Thread(target=watch, daemon=True).start()
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def ok(self):
        if not self.path.startswith("/" + TOK + "/"): self.send_error(404); return None
        last[0] = time.time(); return self.path[len(TOK) + 2:].split("?")[0]
    def say(self, b, code=200): self.send_response(code); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        p = self.ok()
        if p is None: return
        if p == "state": return self.say(json.dumps({"left_min": round((END - time.time()) / 60, 1), "jobs": {k: j.poll() for k, j in jobs.items()}}).encode())
        f = "/" + p
        if not os.path.isfile(f): return self.send_error(404)
        n = os.path.getsize(f); r = self.headers.get("Range"); a, b = 0, n
        if r: a, b = r[6:].split("-"); a = int(a); b = min(int(b) + 1, n) if b else n
        with open(f, "rb") as h: h.seek(a); d = h.read(b - a)
        self.send_response(206 if r else 200); self.send_header("X-Size", str(n)); self.send_header("Content-Length", str(len(d))); self.end_headers(); self.wfile.write(d)
    def do_PUT(self):
        p = self.ok()
        if p is None: return
        f = "/" + p; at = int(self.headers.get("X-At", 0)); d = self.rfile.read(int(self.headers["Content-Length"])); os.makedirs(os.path.dirname(f), exist_ok=True)
        if at == 0: open(f, "wb").close()
        with open(f, "r+b") as h: h.seek(at); h.write(d)
        self.say(b"ok")
    def do_POST(self):
        p = self.ok()
        if p is None: return
        c = self.rfile.read(int(self.headers["Content-Length"])).decode(); jobs[p] = subprocess.Popen(["bash", "-c", c], stdout=open("/tmp/" + p + ".log", "w"), stderr=subprocess.STDOUT); self.say(b"started")
http.server.ThreadingHTTPServer(("0.0.0.0", 8000), H).serve_forever()
'''


def api(method, path, body=None):
    q = urllib.request.Request(API + path, method=method, data=json.dumps(body).encode() if body is not None else None, headers={"Authorization": "Bearer " + os.environ["RUNPOD_API_KEY"], "Content-Type": "application/json", "User-Agent": "dress-kit/1.0"})
    for k in range(3 if method != "POST" or path.endswith("action") else 1):
        try:
            with urllib.request.urlopen(q, timeout=60) as r: b = r.read(); return json.loads(b) if b.strip() else None
        except urllib.error.HTTPError as e:
            t = e.read().decode(errors="replace")[:400]
            if e.code < 500: raise RuntimeError(f"{method} {path}: HTTP {e.code} {t}")
        except OSError as e: t = str(e)
        time.sleep(2 + 3 * k)
    raise RuntimeError(f"{method} {path}: {t}")


def gql(q): return json.loads(urllib.request.urlopen(urllib.request.Request(API + "/graphql", data=json.dumps({"query": q}).encode(), headers={"Authorization": "Bearer " + os.environ["RUNPOD_API_KEY"], "Content-Type": "application/json", "User-Agent": "dress-kit/1.0"}), timeout=60).read())["data"]


def gpus():
    d = gql('query{gpuTypes{id memoryInGb securePrice lowestPrice(input:{gpuCount:1,dataCenterId:"%s"}){stockStatus}}}' % CENTRE)["gpuTypes"]; return {g["id"]: (g["securePrice"], g["memoryInGb"], g["lowestPrice"]["stockStatus"]) for g in d if g["securePrice"]}


def rows():
    if not os.path.exists(LOG): return []
    return [[c.strip() for c in l.strip().strip("|").split("|")] for l in open(LOG) if l.startswith("| 20")]


def spent(day=None): return sum(float(r[4]) for r in rows() if day is None or r[0].startswith(day))


def write(row):
    R = [r for r in rows() if r[1] != row[1]] + [row]
    with open(LOG, "w") as f: f.write("# Pods of the render stage\n\n| start (UTC) | pod | GPU | minutes | USD | what for |\n|---|---|---|---|---|---|\n" + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in R) + f"\nTogether {sum(float(r[4]) for r in R):.2f} USD of {TASK:.0f}.\n")


def live(): return [p for p in api("GET", "/v2/pods")["pods"] if p["status"] not in ("EXITED", "TERMINATED")]


def start(minutes=60, gpu=None, volume=False, idle=12, why="pictures", again=2, cards=1):
    """a host whose container does not start within three minutes is given back and another one taken. cards: two in one pod cost the same per picture and take half the time"""
    if live(): raise SystemExit("a pod is running already: " + str([(p["id"], p.get("name")) for p in live()]))
    if minutes > MAX_MIN: raise SystemExit(f"over {MAX_MIN} minutes: ask the user")
    G = gpus(); today = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d"); tok = secrets.token_hex(24)
    for g in [gpu] if gpu else CHOICE:
        price, mem, stock = G.get(g, (None, 0, None))
        if price is None or stock is None or mem < 24: continue
        price *= cards; worst = price * minutes / 60
        if price / cards > PER_HOUR or price > 2 * PER_HOUR or spent(today) + worst > PER_DAY or spent() + worst > TASK: raise SystemExit(f"{g} at {price} USD/h for {minutes} min would pass a limit (today {spent(today):.2f}, task {spent():.2f} USD): ask the user")
        body = dict(name="wenart-dress", image=IMAGE, cloud="SECURE", gpu=dict(id=g, count=cards), disk=40, ports=["8000/http"], dataCenterIds=[CENTRE], env=dict(DOOR=tok, MINUTES=str(minutes), IDLE=str(idle), ENTRY=base64.b64encode(SERVER.encode()).decode()), cmd=["bash", "-c", "echo $ENTRY | base64 -d > /tmp/door.py && python3 /tmp/door.py"])
        if volume: body["mounts"] = {"network": [{"volumeId": VOLUME, "path": "/workspace"}]}
        try: p = api("POST", "/v2/pods", body)
        except RuntimeError as e: print("  ", g, str(e)[:200]); continue
        t = dt.datetime.now(dt.timezone.utc); json.dump(dict(id=p["id"], door=tok, gpu=(f"{cards} x " if cards > 1 else "") + g, cards=cards, price=price, start=time.time(), most=minutes + 2, why=why), open(KEEP, "w")); os.chmod(KEEP, 0o600); write([t.strftime("%Y-%m-%d %H:%M"), p["id"], (f"{cards} x " if cards > 1 else "") + g.replace("NVIDIA ", ""), minutes, f"{worst:.2f}", why + " (running, worst case)"]); print("pod", p["id"], g, price, "USD/h", flush=True)
        if wait(): return
        stop()
        if again: return start(minutes, gpu, volume, idle, why, again - 1, cards)
        raise SystemExit("three hosts did not start")
    raise SystemExit("no GPU free that fits")


def here(): return json.load(open(KEEP))


def door(path, data=None, method=None, head=None, tries=5, timeout=100):
    h = here(); u = f"https://{h['id']}-8000.proxy.runpod.net/{h['door']}/{path}"
    for k in range(tries):
        try: return urllib.request.urlopen(urllib.request.Request(u, data=data, method=method or ("GET" if data is None else "POST"), headers={"User-Agent": "dress-kit/1.0", **(head or {})}), timeout=timeout)
        except urllib.error.HTTPError as e:
            if e.code == 404 and k > 1: raise
            err = e
        except OSError as e: err = e
        time.sleep(3)
    raise err


def wait(limit=200):
    t = time.time()
    while time.time() - t < limit:
        try: print("  ready after", round(time.time() - t), "s", door("state", tries=1).read().decode(), flush=True); return True
        except Exception: time.sleep(5)
    print("  no answer: a host fault"); return False


def put(a, b, part=48 << 20):
    from concurrent.futures import ThreadPoolExecutor
    n = os.path.getsize(a)
    def one(k):
        with open(a, "rb") as f: f.seek(k); d = f.read(part)
        door(b.lstrip("/"), d, "PUT", {"X-At": str(k)}, timeout=300).read()
    t = time.time(); one(0)
    with ThreadPoolExecutor(4) as ex: list(ex.map(one, range(part, n, part)))
    print(f"  sent {n / 1e6:.0f} MB in {time.time() - t:.0f} s")


def get(a, b, part=48 << 20):
    os.makedirs(os.path.dirname(os.path.abspath(b)), exist_ok=True); k = 0
    with open(b + ".part", "wb") as f:
        while True:
            r = door(a.lstrip("/"), head={"Range": f"bytes={k}-{k + part - 1}"}, timeout=300); d = r.read(); f.write(d); k += len(d)
            if k >= int(r.headers["X-Size"]): break
    os.replace(b + ".part", b)


def sh(cmd, name=None, every=4, limit=3000, quiet=False):
    """runs a command on the pod and shows what it prints"""
    name = name or "j" + secrets.token_hex(3); door(name, cmd.encode()); t = time.time(); seen = 0
    while time.time() - t < limit:
        time.sleep(every); s = json.loads(door("state").read())["jobs"][name]
        try: x = door(f"tmp/{name}.log").read().decode(errors="replace")
        except urllib.error.HTTPError: x = ""
        if not quiet and len(x) > seen: print(x[seen:], end="", flush=True)
        seen = len(x)
        if s is not None: return s, x
    raise RuntimeError("no end in sight: " + name)


def stop():
    if not os.path.exists(KEEP): return print("no pod known")
    h = here(); s = None
    for _ in range(12):
        try:
            s = api("GET", f"/v2/pods/{h['id']}")["status"]
            if s in ("EXITED", "TERMINATED"): break
            api("POST", f"/v2/pods/{h['id']}/action", {"action": "stop"})
        except RuntimeError as e:
            if "404" in str(e): s = "TERMINATED"; break
        time.sleep(5)
    m = min((time.time() - h["start"]) / 60, h.get("most", MAX_MIN) if s in ("EXITED", "TERMINATED") else 1e9); write([dt.datetime.fromtimestamp(h["start"], dt.timezone.utc).strftime("%Y-%m-%d %H:%M"), h["id"], h["gpu"].replace("NVIDIA ", ""), round(m), f"{m / 60 * h['price']:.2f}", h["why"]])
    try: api("DELETE", f"/v2/pods/{h['id']}")          # our own stopped pod; its disk would cost money. The volume is not touched
    except RuntimeError as e: print("  remove:", str(e)[:120])
    os.remove(KEEP); print(f"pod {h['id']} {s}, {m:.0f} min, {m / 60 * h['price']:.2f} USD; live pods now: {len(live())}")


SETUP = """set -e; B=blender-%s-linux-x64; if [ ! -x /opt/$B/blender ]; then (apt-get update -qq; apt-get install -y -qq xz-utils libxi6 libxxf86vm1 libxfixes3 libxrender1 libgl1 libxkbcommon0 libsm6 libice6) >/dev/null 2>&1 & curl -sSL --retry 3 https://download.blender.org/release/Blender%s/$B.tar.xz -o /tmp/b.tar.xz; wait; tar -xJf /tmp/b.tar.xz -C /opt; rm /tmp/b.tar.xz; fi; ln -sfn /opt/$B/blender /usr/local/bin/blender; blender --version | head -1; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"""


def setup():
    """the same Blender as here"""
    import importlib.metadata as im
    v = im.version("bpy"); return sh(SETUP % (v, ".".join(v.split(".")[:2])))


def lend(blend, out, width, samples, views):
    """a picture for whoever asks for one on this machine: when a pod is running it does the work, one job on each of its cards; the next scene travels while they render. False = no pod, do it yourself"""
    import fcntl, hashlib
    if not os.path.exists(KEEP): return False
    d_ = os.path.dirname(KEEP); f = "/tmp/" + hashlib.md5(f"{os.path.abspath(blend)} {os.path.getmtime(blend)}".encode()).hexdigest()[:12] + ".blend"
    with open(f"{d_}/pod.up", "w") as l:
        fcntl.flock(l, fcntl.LOCK_EX)
        try: door("state", tries=2, timeout=15).read()
        except Exception: return False
        if sh(f"ls {f} && ls /opt | grep -q blender && which blender", quiet=True, every=1)[0]: sh("ls -t /tmp/*.blend | tail -n +17 | xargs -r rm", quiet=True, every=1); put(blend, f)
    n = here().get("cards", 1); locks = [open(f"{d_}/pod.card{k}", "w") for k in range(n * int(os.environ.get("DRESS_SLOTS", 1)))]; card = None          # DRESS_SLOTS=2: two jobs on a card, only for scenes under 8 GB; ours take 9 to 17
    try:
        if width <= 1300: card = secrets.randbelow(n)          # a small test does not wait behind eight big pictures: the card has memory for two scenes
        while card is None:
            for k, l in enumerate(locks):
                try: fcntl.flock(l, fcntl.LOCK_EX | fcntl.LOCK_NB); card = k; break
                except BlockingIOError: pass
            else: time.sleep(1)
        if sh(f"touch -c {f}; ls {f}", quiet=True, every=1)[0]: put(blend, f)          # it waited so long that newer scenes pushed it out
        d = "/tmp/out" + secrets.token_hex(3); put(os.path.join(HERE, "shot.py"), f"{d}/shot.py"); sh(f"CUDA_VISIBLE_DEVICES={card % n} blender -b --factory-startup --python {d}/shot.py -- {f} {d} {width} {samples} " + " ".join(views) + f" 2>&1 | tee {d}/log | grep --line-buffered -E '^@|Error|error|Stop|File'", every=2)
        left = [v for v in views if sh(f"ls {d}/{v}.png", quiet=True, every=1)[0]]
        if left: print("  broken off, once more:", " ".join(left), flush=True); sh(f"CUDA_VISIBLE_DEVICES={card % n} blender -b --factory-startup --python {d}/shot.py -- {f} {d} {width} {samples} " + " ".join(left) + f" 2>&1 | tee -a {d}/log | grep --line-buffered -E '^@|Error|error|Stop|File'", every=2)
        for v in views: get(f"{d}/{v}.png", f"{out}/{v}.png")
    finally: [l.close() for l in locks]
    return True


def render(blend, jobs, width=2560, samples=600, sent=False):
    """jobs: [(view, file here)]. The scene holds one scene camera per view (see dress/render.py pack)"""
    if not sent: put(blend, "/tmp/scene.blend")
    put(os.path.join(HERE, "shot.py"), "/tmp/shot.py"); s, x = sh(f"blender -b --factory-startup --python /tmp/shot.py -- /tmp/scene.blend /tmp/out {width} {samples} " + " ".join(v for v, _ in jobs) + " 2>&1 | grep --line-buffered -E '^@|Error|error'", quiet=False)
    for v, f in jobs: get(f"/tmp/out/{v}.png", f)
    return x


if __name__ == "__main__":
    a = sys.argv[1:]; o = {}; r = []
    while a:
        q = a.pop(0)
        if q.startswith("--"): o[q[2:]] = True if q == "--volume" else a.pop(0)
        else: r.append(q)
    c, r = r[0], r[1:]
    if c == "gpus": [print(k, *v) for k, v in sorted(gpus().items(), key=lambda q: q[1][0]) if v[1] >= 24 and v[2]]
    elif c == "status": print("live pods:", [(p["id"], p.get("name"), p["status"]) for p in live()]); print("known here:", {k: v for k, v in here().items() if k != "door"} if os.path.exists(KEEP) else None); print("balance", gql("query{myself{clientBalance}}")["myself"]["clientBalance"])
    elif c == "spent": print(f"today {spent(dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d')):.2f} USD, task {spent():.2f} USD of {TASK}")
    elif c == "start": start(int(o.get("minutes", 60)), o.get("gpu"), o.get("volume", False), float(o.get("idle", 12)), o.get("why", "pictures"), cards=int(o.get("cards", 1))); setup()
    elif c == "render": render(r[0], [tuple(q.split(":")) for q in r[1:]], int(o.get("width", 2560)), int(o.get("samples", 600)))
    elif c == "sh": print("exit", sh(r[0])[0])
    elif c == "get": get(*r)
    elif c == "put": put(*r)
    elif c == "stop": stop()
