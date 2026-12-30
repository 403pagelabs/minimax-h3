#!/usr/bin/env python3
"""Render one MiniMax H3 clip through a running ComfyUI. Example: render.py prompts/fox.txt --turbo --size 864x480"""
import argparse, json, pathlib, time, urllib.error, urllib.request
from h3graph import frames, graph
p = argparse.ArgumentParser()
p.add_argument("prompt_file"); p.add_argument("--size", default="1344x768"); p.add_argument("--seconds", type=float, default=5)
p.add_argument("--steps", type=int); p.add_argument("--turbo", action="store_true"); p.add_argument("--seed", type=int, default=42)
p.add_argument("--sol", action="store_true", help="sparse attention"); p.add_argument("--easy", action="store_true", help="EasyCache step reuse")
p.add_argument("--turbo-v", default="1.0", choices=["1.0", "1.2"]); p.add_argument("--name"); p.add_argument("--url", default="http://127.0.0.1:8188")
a = p.parse_args()
w, h = map(int, a.size.split("x")); steps = a.steps or (8 if a.turbo else 20)
n = frames(a.seconds)
f = pathlib.Path(a.prompt_file); name = a.name or f"{f.stem}_{a.size}_{steps}st{'_turbo' + a.turbo_v if a.turbo else ''}{'_sol' if a.sol else ''}{'_easy' if a.easy else ''}_s{a.seed}"
def call(path, data=None):
    r = urllib.request.Request(a.url + "/api" + path, json.dumps(data).encode() if data else None, {"Content-Type": "application/json"})
    try: return json.load(urllib.request.urlopen(r, timeout=30))
    except urllib.error.HTTPError as e: raise SystemExit(f"HTTP {e.code}: {e.read().decode()[:3000]}")
g = graph(f.read_text(), w, h, a.seconds, steps, a.turbo, a.seed, name, sol=a.sol, easy=a.easy, turbo_v=a.turbo_v)
t = time.time(); pid = call("/prompt", {"prompt": g})["prompt_id"]; print("queued", name, n, "frames", flush=True)
while not (d := call(f"/history/{pid}").get(pid)): time.sleep(1)
s = d["status"]; print(s["status_str"], f"{time.time()-t:.1f}s")
if s["status_str"] != "success": raise SystemExit(json.dumps(s["messages"][-1])[:3000])
print(json.dumps(d["outputs"]))
