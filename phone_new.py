#!/usr/bin/env python3
"""Phone page for MiniMax H3. Listens on 127.0.0.1 only; reach it through `tailscale serve`, which adds the caller's login."""
import asyncio, io, json, math, os, pathlib, random, re, secrets, subprocess, time
import aiohttp
from aiohttp import web
from PIL import Image, ImageOps
import helper, telarun
from h3graph import graph

ROOT = pathlib.Path(__file__).resolve().parent; OUT = ROOT / "output"; PHOTOS = ROOT / "photos"; INPUT = ROOT / "ComfyUI" / "input"; JOBS = pathlib.Path(os.environ.get("JOBS", ROOT / "logs" / "phone-jobs.json"))
LOG = JOBS.with_name("tela-last.log")
PAGE = os.environ.get("PAGE", "phone.html")
COMFY = os.environ.get("COMFY", "http://127.0.0.1:8188") + "/api"
PORT = int(os.environ.get("PORT", 8190))
QUALITY = {"draft": (480, 864, 8, True), "turbo": (768, 1344, 8, True), "best": (768, 1344, 20, False)}
SQUARE = {480: 640, 768: 1024}
st = json.loads(subprocess.check_output(["tailscale", "status", "--json"]))
OWNER = st["User"][str(st["Self"]["UserID"])]["LoginName"]
jobs = json.loads(JOBS.read_text()) if JOBS.exists() else []

def save():
    t = JOBS.with_suffix(".tmp"); t.write_text(json.dumps(jobs)); t.replace(JOBS)

@web.middleware
async def only_owner(req, handler):
    if req.headers.get("Tailscale-User-Login") != OWNER: raise web.HTTPForbidden(text="This page is limited to its owner's Tailscale login.")
    return await handler(req)

async def comfy(app, path, data=None):
    async with app["http"].request("POST" if data is not None else "GET", COMFY + path, json=data) as r:
        body = await r.text()
        if r.status != 200: raise RuntimeError(body[:500])
        return json.loads(body) if body else {}

def canvas(size, short, long):
    """H3 canvas (multiples of 32) matching a photo's proportions, with the same pixel count as the preset."""
    r = min(max(size[0] / size[1], 9 / 21), 21 / 9); a = short * long
    return tuple(max(32, round(x / 32) * 32) for x in (math.sqrt(a * r), math.sqrt(a / r)))

def fit(pid, w, h):
    """Crop a stored photo to the canvas, so H3 never stretches it, and hand it to ComfyUI."""
    name = f"phone_{pid}_{w}x{h}.png"
    with Image.open(PHOTOS / f"{pid}.jpg") as im: ImageOps.fit(im, (w, h), Image.LANCZOS).save(INPUT / name)
    return name

def store(data):
    with Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as im:
        if im.width * im.height > 40_000_000: raise ValueError("too large")
        im = ImageOps.exif_transpose(im).convert("RGB")
    im.thumbnail((2048, 2048)); pid = secrets.token_hex(8); im.save(PHOTOS / f"{pid}.jpg", quality=95); return pid

async def upload(req):
    if req.content_type != "image/jpeg": raise web.HTTPUnsupportedMediaType()
    try: pid = await asyncio.to_thread(store, await req.read())
    except web.HTTPException: raise
    except Exception: raise web.HTTPBadRequest(text="That picture couldn't be read.")
    return web.json_response({"id": pid})

async def photo(req):
    p = PHOTOS / f"{req.match_info['id']}.jpg"
    if not p.is_file(): raise web.HTTPNotFound()
    return web.FileResponse(p)

async def add(req):
    if req.content_type != "application/json": raise web.HTTPUnsupportedMediaType()
    d = await req.json()
    text, sound = str(d.get("prompt", "")).strip()[:12000], str(d.get("sound", "")).strip()[:2000]
    q, shape, secs = d.get("quality"), d.get("shape"), d.get("seconds")
    if not text or q not in QUALITY or shape not in ("portrait", "landscape", "square") or secs not in (5, 8, 10):
        raise web.HTTPBadRequest(text="Please enter a prompt and pick the options.")
    first, last = d.get("first") or None, d.get("last") or None
    for p in (first, last):
        if p and not (isinstance(p, str) and re.fullmatch("[0-9a-f]{16}", p) and (PHOTOS / f"{p}.jpg").is_file()): raise web.HTTPBadRequest(text="That picture is no longer here. Please add it again.")
    if sum(j["state"] in ("queued", "running") for j in jobs) >= 5: raise web.HTTPTooManyRequests(text="Five clips are already queued.")
    refs = d.get("refs") or []
    if not isinstance(refs, list) or len(refs) > 3 or (refs and (first or last)): raise web.HTTPBadRequest(text="Use up to three character pictures, without a start or end picture.")
    for p in refs:
        if not (isinstance(p, str) and re.fullmatch("[0-9a-f]{16}", p) and (PHOTOS / f"{p}.jpg").is_file()): raise web.HTTPBadRequest(text="That picture is no longer here. Please add it again.")
    model = d.get("ref_model") or telarun.REF_DEFAULT
    if model not in telarun.REF_MODELS: raise web.HTTPBadRequest(text="Unknown character model.")
    short, long, steps, turbo = QUALITY[q]
    w, h = {"portrait": (short, long), "landscape": (long, short), "square": (SQUARE[short],) * 2}[shape]
    if first or last:
        with Image.open(PHOTOS / f"{first or last}.jpg") as im: w, h = canvas(im.size, short, long)
    for p in {first, last} - {None}: await asyncio.to_thread(fit, p, w, h)
    j = dict(id=secrets.token_hex(8), prompt=text, sound=sound, quality=q, shape=shape, seconds=secs, seed=random.randrange(2**32), first=first, last=last, refs=refs, ref_model=model, width=w, height=h, state="queued", added=time.time())
    j["stage"] = "helper" if d.get("helper") is True and not any(f in text for f in (helper.FIELDS[0], helper.REF_FIELDS[0])) else None
    jobs.append(j); save(); req.app["s"]["wake"].set(); return web.json_response({"ok": True})

def plain(j):
    """The typed words in the three labelled fields H3 expects. A prompt already written that way keeps its text."""
    if j.get("refs"): return j["prompt"] if helper.REF_FIELDS[0] in j["prompt"] else helper.plain_ref(j["prompt"], j["sound"], len(j["refs"]))
    if helper.FIELDS[0] in j["prompt"]: return helper.clean(j["prompt"], j["first"], j["last"], j["seconds"]) or j["prompt"]
    line = helper.align(j["first"], j["last"], j["seconds"])
    return (line + "\n\n" if line else "") + (f"integrated_multimodal_description: [Shot 1] {j['prompt']}\n\noverall_soundscape: "
            f"{j['sound'] or 'Natural ambient sound that matches the scene.'}\n\nnon_diegetic_music: None.")

async def comfy_run(app, j, g):
    """Run one graph in ComfyUI. Returns its history entry, or None if the job was cancelled."""
    pid = (await comfy(app, "/prompt", {"prompt": g}))["prompt_id"]
    while True:
        await asyncio.sleep(1)
        if j["state"] == "cancelled":
            await comfy(app, "/queue", {"delete": [pid]}); await comfy(app, "/interrupt", {"prompt_id": pid}); return None
        d = (await comfy(app, "/history/" + pid)).get(pid)
        if d: await comfy(app, "/history", {"delete": [pid]}); return d
        q = await comfy(app, "/queue")
        if pid not in {x[1] for k in q for x in q[k]} and not (await comfy(app, "/history/" + pid)): raise RuntimeError("The engine restarted before this finished.")

async def improve(app, j, pics):
    """The helper's prompt, or None to use the typed words."""
    try: d = await comfy_run(app, j, helper.request(j["prompt"] + (f"\nSound: {j['sound']}" if j["sound"] else ""), j["width"], j["height"], j["seconds"], j["seed"], **pics))
    except (aiohttp.ClientError, asyncio.TimeoutError, RuntimeError) as e: print("helper failed:", repr(e), flush=True); return None
    if not d: return None
    raw = d["outputs"].get("text", {}).get("text", [""])[0] if d["status"]["status_str"] == "success" else ""
    idea = j["prompt"] + " " + j["sound"]
    full = helper.clean_ref(raw, len(j["refs"]), idea) if j.get("refs") else helper.clean(raw, j["first"], j["last"], j["seconds"], idea)
    if not full: print("helper unusable:", repr(raw[:1500]), flush=True)
    return full

def small_size(j):
    """Draft-size canvas with the same proportions as the full-size one."""
    short, long = QUALITY["draft"][:2]
    return canvas((j["width"], j["height"]), short, long) if j["first"] or j["last"] else {"portrait": (short, long), "landscape": (long, short), "square": (SQUARE[short],) * 2}[j["shape"]]

async def check(app, j, names):
    """Character mode refuses pictures of lifelike people. If the check can't run, the clip doesn't either."""
    for n in names:
        d = await comfy_run(app, j, helper.look(n))
        if not d: return
        if d["status"]["status_str"] != "success": raise RuntimeError("The picture check couldn't run. Please try again.")
        if not helper.no_person(d["outputs"]["text"]["text"][0]): raise RuntimeError("A character picture seems to show a real or lifelike person. This option is for pets, objects, and drawn or invented characters.")

async def make(app, j):
    """One clip from start to finish: helper (ComfyUI), then Tela, then ComfyUI again only if Tela fails."""
    w, h, q = j["width"], j["height"], j["quality"]; _, _, steps, turbo = QUALITY[q]; gone = lambda: j["state"] == "cancelled"
    pics = {k: f"phone_{j[k]}_{w}x{h}.png" for k in ("first", "last") if j[k]}; j.setdefault("stage", None)
    j.update(state="running", started=time.time()); save(); refs = j.get("refs") or []
    if refs:
        pics = {"refs": [f"phone_{p}_ref.png" for p in refs]}
        for p, n in zip(refs, pics["refs"]):
            with Image.open(PHOTOS / f"{p}.jpg") as im: im.save(INPUT / n)
        step = j["stage"]; j["stage"] = "check"; save()
        try: await check(app, j, pics["refs"])
        finally: j["stage"] = step
        if gone(): return
        save()
    if j["stage"] == "helper" and not j.get("written"): j["written"] = await improve(app, j, pics)
    if gone(): return
    if j["stage"]: j["stage"] = "video"; save()
    full = j.get("written") or plain(j); name = "phone_" + time.strftime("%m%d-%H%M%S") + f"_{j['seed']}"
    if telarun.available() < telarun.NEED:
        try: await comfy(app, "/free", {"unload_models": True, "free_memory": True}); await asyncio.sleep(5)
        except (aiohttp.ClientError, asyncio.TimeoutError, RuntimeError): pass
    if telarun.available() < telarun.NEED: raise RuntimeError("Not enough free memory on the PGX. Is another model running?")
    tmp, txt = OUT / f".{name}.mp4", ROOT / "logs" / f"tela-{j['id']}.txt"; txt.write_text(full)
    small, big = (w, h), None
    if q == "turbo": small, big = small_size(j), (w, h)  # Sharp: draft-size start, then upscale
    cmd = telarun.command(txt, *small, j["seconds"], steps, turbo, j["seed"], tmp, *(INPUT / pics[k] if k in pics else None for k in ("first", "last")), spark=q != "draft", refs=[INPUT / n for n in pics.get("refs", ())], final=big, ref_model=j.get("ref_model", telarun.REF_DEFAULT))
    try:
        why = await telarun.render(cmd, LOG, gone)
        if gone(): return
        if not why and tmp.is_file(): tmp.rename(OUT / f"{name}.mp4"); j.update(state="done", engine="tela", file=f"{name}.mp4"); return
    finally: tmp.unlink(missing_ok=True); txt.unlink(missing_ok=True)
    print("tela failed:", why, LOG.read_text(errors="replace")[-800:], flush=True)
    if refs: raise RuntimeError("The character clip couldn't be rendered. Please try again.")
    d = await comfy_run(app, j, graph(full, w, h, j["seconds"], steps, turbo, j["seed"], name, sol=q != "draft", **pics))
    if gone() or not d: return
    if d["status"]["status_str"] != "success": raise RuntimeError(next((x[1].get("exception_message", "") for x in d["status"]["messages"] if x[0] == "execution_error"), "") or "Rendering failed.")
    j.update(state="done", engine="comfy", file=d["outputs"]["save"]["images"][0]["filename"])
    await comfy(app, "/free", {"unload_models": True, "free_memory": True})

async def worker(app):
    for j in jobs:  # a clip cut off by a restart starts again
        if j["state"] == "running": j["state"] = "queued"
    while True:
        j = next((j for j in jobs if j["state"] == "queued"), None)
        if not j: app["s"]["wake"].clear(); await app["s"]["wake"].wait(); continue
        try: await make(app, j)
        except asyncio.CancelledError: raise
        except (aiohttp.ClientError, asyncio.TimeoutError): j.update(state="failed", error="The video engine stopped responding.")
        except Exception as e: print("make:", repr(e), flush=True); j.update(state="failed", error=str(e)[:300])
        if j["state"] == "running": j.update(state="failed", error="Rendering stopped unexpectedly.")
        if j["state"] == "done": j["took"] = round(time.time() - j["started"])
        save()

async def cancel(req):
    if req.content_type != "application/json": raise web.HTTPUnsupportedMediaType()
    j = next((j for j in jobs if j["id"] == req.match_info["id"]), None)
    if not j or j["state"] not in ("queued", "running"): raise web.HTTPNotFound()
    j["state"] = "cancelled"; save(); return web.json_response({"ok": True})

async def delete(req):
    """Remove a finished clip for good: video, prompt, ComfyUI history, and pictures no other clip uses."""
    if req.content_type != "application/json": raise web.HTTPUnsupportedMediaType()
    j = next((j for j in jobs if j["id"] == req.match_info["id"]), None)
    if not j: raise web.HTTPNotFound(text="That clip is already gone.")
    if j["state"] in ("queued", "running"): raise web.HTTPConflict(text="Cancel this clip before deleting it.")
    if j.get("file") and re.fullmatch(r"phone_[\w-]+\.mp4", j["file"]): (OUT / j["file"]).unlink(missing_ok=True)
    jobs.remove(j); save()
    mine = lambda x: {x.get("first"), x.get("last"), *(x.get("refs") or ())}
    for p in mine(j) - set().union(*map(mine, jobs)) - {None}:
        (PHOTOS / f"{p}.jpg").unlink(missing_ok=True)
        for f in INPUT.glob(f"phone_{p}_*.png"): f.unlink(missing_ok=True)
    try: await comfy(req.app, "/history", {"delete": [x for x in (j["id"], j.get("pid"), j.get("hpid")) if x]})  # older clips were made in ComfyUI
    except (aiohttp.ClientError, asyncio.TimeoutError, RuntimeError): pass
    return web.json_response({"ok": True})

async def listing(req):
    return web.json_response({"engine": req.app["s"]["up"] or (telarun.T / "build/tela").is_file(), "now": time.time(), "jobs": jobs[::-1][:40]})

async def video(req):
    n = req.match_info["name"]
    if not re.fullmatch(r"phone_[\w-]+\.mp4", n) or not (OUT / n).is_file(): raise web.HTTPNotFound()
    return web.FileResponse(OUT / n)

async def watch(app):
    while True:
        try: await comfy(app, "/queue"); app["s"]["up"] = True
        except (aiohttp.ClientError, asyncio.TimeoutError, RuntimeError): app["s"]["up"] = False
        await asyncio.sleep(5)

async def life(app):
    app["s"] = {"up": False, "wake": asyncio.Event()}; app["http"] = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=20)); t = [asyncio.create_task(watch(app)), asyncio.create_task(worker(app))]
    yield
    for x in t: x.cancel()
    await asyncio.gather(*t, return_exceptions=True); await app["http"].close()

async def page(req): return web.FileResponse(ROOT / PAGE, headers={"Cache-Control": "no-store"})
app = web.Application(middlewares=[only_owner], client_max_size=15_000_000); app.cleanup_ctx.append(life)
app.add_routes([web.get("/", page), web.get("/jobs", listing), web.post("/jobs", add), web.post("/photos", upload), web.get("/photos/{id:[0-9a-f]{16}}", photo), web.post("/jobs/{id}/cancel", cancel), web.post("/jobs/{id}/delete", delete), web.get("/video/{name}", video)])
web.run_app(app, host="127.0.0.1", port=PORT)
