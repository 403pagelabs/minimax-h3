"""Build the MiniMax H3 text-to-video graph for ComfyUI. Shared by render.py and phone.py."""
N = lambda t, **i: {"class_type": t, "inputs": i}

TURBO = {"1.0": "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",       # trained at 544p
         "1.2": "minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors"}  # trained at 768p

def frames(seconds):
    n = max(5, round(seconds * 24))
    return n + (5 - n % 17) % 17

def graph(prompt, w, h, seconds, steps, turbo, seed, name, first=None, last=None, sol=False, easy=False, turbo_v="1.0"):
    g = {
     "unet": N("UNETLoader", unet_name="minimax_h3_fl2va_pruned_int8_convrot.safetensors", weight_dtype="default"),
     "clip": N("CLIPLoader", clip_name="qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", type="minimax", device="default"),
     "vae": N("VAELoader", vae_name="minimax_h3_video_vae_int8_convrot.safetensors"),
     "avae": N("VAELoader", vae_name="minimax_h3_audio_vae_fp32.safetensors"),
     "cond": N("MiniMaxH3ImageToVideo", clip=["clip", 0], vae=["vae", 0], prompt=prompt, width=w, height=h, length=frames(seconds)),
     "noise": N("RandomNoise", noise_seed=seed),
     "samp": N("KSamplerSelect", sampler_name="res_multistep"),
    }
    for key, img in (("first_frame", first), ("last_frame", last)):  # file names in ComfyUI/input
        if img:
            g[key] = N("LoadImage", image=img); g["cond"]["inputs"][key] = [key, 0]
    model = ["unet", 0]
    if turbo:
        g["lora"] = N("LoraLoaderModelOnly", model=model, lora_name=TURBO[turbo_v], strength_model=1.0)
        model = ["lora", 0]
        if turbo_v == "1.2":  # the 768p add-on was trained at shifts 6/3; H3 and v1.0 use the default 12/3
            g["shift"] = N("MiniMaxH3SigmaShift", model=model, shift_video=6.0, shift_audio=3.0); model = ["shift", 0]
            g["samp"]["inputs"]["sampler_name"] = "euler"  # res_multistep leaves a tile pattern on fine detail with v1.2
    if easy:
        g["easy"] = N("EasyCache", model=model, reuse_threshold=0.2, start_percent=0.15, end_percent=0.95, verbose=False); model = ["easy", 0]
    if sol:
        g["sol"] = N("BlockSparseAttention", model=model, selection="sol-attn", start_percent=0.2, end_percent=1.0,
                     dense_blocks="", min_tokens=12288, extra_tokens=256, sink_conditioning="exact_kv_and_rows", verbose=False, **{"selection.tau": 1.3})
        model = ["sol", 0]
    g |= {
     "sig": N("BasicScheduler", model=model, scheduler="simple", steps=steps, denoise=1.0),
     "guide": N("BasicGuider", model=model, conditioning=["cond", 0]),
     "run": N("SamplerCustomAdvanced", noise=["noise", 0], guider=["guide", 0], sampler=["samp", 0], sigmas=["sig", 0], latent_image=["cond", 1]),
     "img": N("VAEDecode", samples=["run", 0], vae=["vae", 0]),
     "aud": N("VAEDecodeAudio", samples=["run", 0], vae=["avae", 0]),
     "vid": N("CreateVideo", images=["img", 0], audio=["aud", 0], fps=24.0),
     "save": N("SaveVideo", video=["vid", 0], filename_prefix=name, format="auto", codec="auto"),
    }
    return g
