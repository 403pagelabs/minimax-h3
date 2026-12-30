"""Run one Tela render for phone.py. Tela is a separate engine in tela/; it uses the same model files as ComfyUI."""
import asyncio, os, pathlib
from h3graph import TURBO, frames
ROOT = pathlib.Path(__file__).resolve().parent; T = ROOT / "tela"
# Character-mode turbo add-ons the page lets you pick between, for A/B comparison. Each: (file, steps). All verified to load on the pruned model (0 adaln parts).
REF_MODELS = {"v1.1": ("minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors", 8),
              "v1.0": ("minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors", 8),
              "pika": ("pika_h3_flex_ref2va_v1_bf16.safetensors", 6)}
REF_DEFAULT = "v1.1"
REF_TURBO = REF_MODELS[REF_DEFAULT][0]  # kept for anything that still names it
NEED, FLOOR = 45, 16  # GiB available before starting; stop the render below the floor

def available(): return next(int(l.split()[1]) / 2**20 for l in open("/proc/meminfo") if l.startswith("MemAvailable"))

def command(prompt_file, w, h, seconds, steps, turbo, seed, out, first=None, last=None, spark=True, refs=(), final=None, ref_model=REF_DEFAULT):
    """w x h is the size rendered; final, if larger, is reached by a learned upscale plus two full-size steps. refs are character pictures; ref_model picks the character add-on (REF_MODELS), which may set its own step count."""
    shift = "12/3"  # 6/3 turns fine texture into netting at the small size
    if not turbo: lora = None
    elif refs: lora, steps = REF_MODELS.get(ref_model, REF_MODELS[REF_DEFAULT])  # steps follows the add-on; the upscaler split below matches it
    else: lora = TURBO["1.0"]
    c = [os.environ.get("TELA_BIN", str(T / "build/tela")), "render", "--checkpoint", f"minimax_h3_{'ref2va' if refs else 'fl2va'}_pruned_int8_convrot.safetensors", "--quant", "dit=int8", "--quant", "text=nvfp4a8", "--quant", "vae-video-dec=int8",
         "--lora", lora + ":1.0:fold" if lora else "none", "--sampler", "euler", "--cfg", "1.0", "--steps", str(steps), "--shift", shift, "--spark", "on" if spark else "off",
         "--size", f"{w}x{h}", "--frames", str(frames(seconds)), "--audio", "generate", "--seed", str(seed), "--vram-budget", "56gb", "--encode-cache", "off", "--prompt", f"@{prompt_file}", "-o", str(out)]
    if final: c += ["--latent-upscaler", f"minimax_h3_latent_upscaler_3d_v1_bf16.safetensors:{steps - 2}+2:size={final[0]}x{final[1]}"]
    for p in refs: c += ["--ref", str(p)]
    for flag, p in (("--first-frame", first), ("--last-frame", last)):
        if p: c += [flag, str(p)]
    return c

async def render(cmd, log, cancelled):
    """Run it, stopping if cancelled() or memory runs low. Returns None on success, else a reason."""
    env = os.environ | {"PATH": f"{T}/bin:{os.environ['PATH']}", "TELA_MODELS": str(ROOT / "weights"), "TELA_CACHE": str(T / "cache"), "COMFYUI_MODELS": "off", "HF_HUB_CACHE": "off",
                        "TELA_FFMPEG": f"{T}/bin/ffmpeg", "TELA_FFPROBE": f"{T}/bin/ffprobe"}
    with open(log, "wb") as f: p = await asyncio.create_subprocess_exec(*cmd, stdout=f, stderr=f, env=env)
    why = None
    try:
        while p.returncode is None:
            try: await asyncio.wait_for(asyncio.shield(p.wait()), .5)
            except asyncio.TimeoutError: pass
            if p.returncode is None and not why and (cancelled() or available() < FLOOR):
                why = "cancelled" if cancelled() else "memory ran low"; p.terminate(); asyncio.get_running_loop().call_later(5, lambda: p.returncode is None and p.kill())
    finally:
        if p.returncode is None: p.kill()
    return why or (None if p.returncode == 0 else f"exit code {p.returncode}")
