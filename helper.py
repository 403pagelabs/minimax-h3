#!/usr/bin/env python3
"""Prompt helper: Wuli-art's Gemma 4 12B turns a short idea into the labelled prompt H3 expects.
phone.py uses request() and clean(). By hand: helper.py "a paper boat on a pond" [--seconds 5] [--size 1344x768] [--seed 42]"""
import json, pathlib, re
from h3graph import N, frames

FIELDS = ("integrated_multimodal_description:", "overall_soundscape:", "non_diegetic_music:")
REF_FIELDS = ("subject_definitions:", "summary:", "retention_analysis:", "detailed_description:", "overall_soundscape:", "non_diegetic_music:")
WORKFLOWS = pathlib.Path(__file__).resolve().parent / "weights/text_encoders"

def system(kind="fl2va"):
    """The instructions the helper was trained with, read from its own workflow file."""
    pre = "<|turn>system\n<|think|>\n"
    t = next(n["widgets_values"][0] for n in json.loads((WORKFLOWS / f"minimax_h3_gemma4_pe_{kind}.json").read_text())["nodes"] if n["type"] == "StringFormat" and n["widgets_values"][0].startswith(pre))
    return t[len(pre):].split("<turn|>", 1)[0]

def aspect(w, h):
    r = w / h
    return next(a for lim, a in ((2.04, "21:9"), (1.54, "16:9"), (1.17, "4:3"), (.85, "1:1"), (.66, "3:4"), (0, "9:16")) if r > lim)

def align(first, last, seconds):
    """Line telling H3 where the pictures belong, worded as in MiniMax's prompt guide."""
    end = f"{frames(seconds) / 24:.2f}"
    if first and last: return ("How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; "
                               f"Picture 2 (from Shot 1) aligns with the {end}-second mark of the target video.")
    if first: return "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."
    return f"How the reference pictures align with the target video — <Picture 1> (from [Shot 1]) aligns with the {end}-second mark of the target video." if last else ""

def request(idea, w, h, seconds, seed, first=None, last=None, refs=(), think=False, temp=0.6, rep=1.05):
    """ComfyUI graph for one rewrite. first/last/refs (character pictures) are file names in ComfyUI/input. think=True adds minutes of hidden reasoning."""
    end = f"{frames(seconds) / 24:.2f}"; pics = list(refs) or [p for p in (first, last) if p]; lines = [f"<Picture {i}>: supplied as image {i} above; appearance reference for <Subject 1> only. It is not a frame of the video, and its background and pose are not used." for i in range(1, len(refs) + 1)]
    if first: lines.append("Picture 1: supplied as image 1 above; exact first frame at 0.00 seconds.")
    if last: lines.append(f"Picture {len(pics)}: supplied as image {len(pics)} above; exact final frame at {end} seconds.")
    task = "REF2AV" if refs else "FL2AV" if first and last else "I2AV" if first else "L2AV" if last else "T2AV"
    if refs: idea = "Reference generation: <Subject 1> is the character in " + " and ".join(f"<Picture {i}>" for i in range(1, len(refs) + 1)) + ", placed directly in a new scene from the first moment. " + idea
    idea = idea.replace("<|", "< |").replace("|>", "| >")  # keep typed text from posing as chat markers
    prompt = ("<|turn>system\n" + ("<|think|>\n" if think else "") + system("ref2va" if refs else "fl2va") + "<turn|>\n<|turn>user\n" + "<|image><|image|><image|>" * len(pics)
              + ("Ordered MiniMax-H3 references:\n" + "\n".join(lines) + "\n\n" if lines else "")
              + f"Rewrite request:\ntask: {task}\nresolution: 768P\naspect_ratio: {aspect(w, h)}\neffective_duration: {end}s\nraw_prompt: {idea}<turn|>\n<|turn>model\n" + ("" if think else "<|channel>thought\n<channel|>"))
    return ask(prompt, pics, seed, 8192 if think else 1900 if refs else 1000, think, temp, rep)

def ask(prompt, pics, seed, length, think=False, temp=0.6, rep=1.05):
    s = "sampling_mode"
    g = {"clip": N("CLIPLoader", clip_name="gemma4_12b_h3_pe_fp8_scaled.safetensors", type="stable_diffusion", device="default"),
         "gen": N("TextGenerateV2", clip=["clip", 0], prompt=prompt, max_length=length, thinking=think, use_default_template=False, mtp="auto",
                  **{s: "on", s + ".temperature": temp, s + ".top_k": 64, s + ".top_p": .95, s + ".min_p": 0.0, s + ".repetition_penalty": rep, s + ".presence_penalty": 0.0, s + ".seed": seed}),
         "text": N("PreviewAny", source=["gen", 0])}
    for i, p in enumerate(pics, 1):
        g[f"pic{i}"] = N("LoadImage", image=p); g["gen"]["inputs"][f"images.image{i}"] = [f"pic{i}", 0]
    return g

def look(pic):
    """Ask whether a character picture shows a lifelike human. Character mode is only for pets, objects, and drawn or invented characters."""
    return ask("<|turn>user\n<|image><|image|><image|>Look for human beings in this picture. Is any human in it photographic or lifelike, as in a photo, a film still or a realistic render, even partly visible or seen from behind? "
               "Cartoon, anime, painted, toy or clearly stylised people do not count. Animals and robots do not count. Answer with one word: HUMAN if there is a lifelike human, NONE if there is not.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>", [pic], 1, 12, temp=0.01, rep=1.0)

def no_person(answer): return re.fullmatch(r"\W*NONE\W*", answer.strip(), re.I) is not None  # anything unclear counts as a person

def plain_ref(idea, sound, n):
    """Character prompt built from the typed words alone."""
    where = " and ".join(f"<Picture {i}>" for i in range(1, n + 1))
    return (f"subject_definitions:\n<Subject 1> is the main character or object from {where}, with exactly the same shape, colours, markings, clothing and art style. Only the character is taken from {where}, not the background or pose.\n\n"
            f"summary: [reference generation] {idea} The main character is <Subject 1>, in a new setting that differs from {where}.\n\n"
            f"retention_analysis:\n<Subject 1> (appears in [Shot 1]): fully_preserved - shape, colours, markings, clothing and art style stay identical in every frame.\n\n"
            f"detailed_description: The art style matches <Subject 1>. [Shot 1] From the first moment the shot shows the new setting described here, with the surroundings clearly visible: {idea} The main character is <Subject 1>, already in this setting and taking part in the action.\n\n"
            f"overall_soundscape: {sound or 'Natural ambient sound that matches the scene.'}\n\nnon_diegetic_music: N/A")

def clean_ref(text, n, idea):
    """Character version of clean(): all six sections in order, only the supplied pictures, no unasked speech or music."""
    text = text.strip(); at = [text.find(f) for f in REF_FIELDS]
    if min(at) < 0 or at != sorted(at) or any(text.count(f) != 1 for f in REF_FIELDS) or at[4] - at[3] < 150 or len(text) > 14000: return None
    if re.search(r"<\|?/?(think|turn|channel)|<(Video|Audio) \d", text) or "<Subject 1>" not in text or any(int(i) > n for i in re.findall(r"<Picture (\d+)>", text)): return None
    if re.search(r"keyframe completion|(first|opening|starting|last|final) frame|(begins?|starts?|opens?) (from|with|on) <Picture", text, re.I): return None  # treats the picture as a frame, not a character
    if "<d>" in text and not SPEECH.search(idea): return None
    return text[at[0]:] if MUSIC.search(idea) else text[at[0]:at[5]] + "non_diegetic_music: N/A"

SPEECH = re.compile(r"[\"“”«»「」]|\b(sa(y|id)|speak|spoke|talk|sing|sang|song|tell|told|shout|yell|whisper|voice|narrat|announc|ask|repl(y|ies)|dialog|chat|conversation|lyric|greet)", re.I)
MUSIC = re.compile(r"music|song|soundtrack|melod|orchestr|\b(score|tune|beat|band|jazz|piano|guitar|violin|drum|techno|hip.?hop|rock|synth)", re.I)

def clean(text, first, last, seconds, idea=None):
    """Return a prompt H3 can use, or None. Repairs a dropped first heading and always sets the picture line itself.
    With the typed idea given, drops background music and refuses speech that the idea never mentions."""
    text = text.strip(); i = text.find(FIELDS[0])
    if i < 0:  # the helper sometimes drops this heading
        i = text.find("[Shot 1]", text.find("\n\n") if text.startswith(("How the", "For the target")) else 0)
        if i < 0: return None
        text = FIELDS[0] + " " + text[i:]
    else: text = text[i:]
    at = [text.find(f) for f in FIELDS]
    if at != sorted(at) or min(at) < 0 or any(text.count(f) != 1 for f in FIELDS) or at[1] - at[0] < 80 or len(text) > 12000 or re.search(r"<\|?/?(think|turn|channel)", text): return None
    if idea is not None:
        if "<d>" in text and not SPEECH.search(idea): return None
        if not MUSIC.search(idea): text = text[:text.find(FIELDS[2])] + FIELDS[2] + " N/A"
    line = align(first, last, seconds)
    if first and last: line = line.replace("Picture 2 (from Shot 1)", f"Picture 2 (from Shot {max(map(int, re.findall(r'.Shot (\d+).', text)), default=1)})")
    elif last: line = line.replace("[Shot 1]", f"[Shot {max(map(int, re.findall(r'.Shot (\d+).', text)), default=1)}]")
    return (line + "\n\n" if line else "") + text

if __name__ == "__main__":
    import argparse, time, urllib.request
    p = argparse.ArgumentParser(); p.add_argument("idea"); p.add_argument("--seconds", type=float, default=5); p.add_argument("--size", default="1344x768"); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--first"); p.add_argument("--last"); p.add_argument("--out"); a = p.parse_args(); U = "http://127.0.0.1:8188/api"
    call = lambda path, d=None: json.load(urllib.request.urlopen(urllib.request.Request(U + path, json.dumps(d).encode() if d else None, {"Content-Type": "application/json"}), timeout=30))
    t = time.time(); i = call("/prompt", {"prompt": request(a.idea, *map(int, a.size.split("x")), a.seconds, a.seed, a.first, a.last)})["prompt_id"]
    while not (d := call("/history/" + i).get(i)): time.sleep(.5)
    if d["status"]["status_str"] != "success": raise SystemExit(json.dumps(d["status"]["messages"][-1])[:2000])
    raw = d["outputs"]["text"]["text"][0]; r = clean(raw, a.first, a.last, a.seconds, a.idea); print(f"# {time.time() - t:.1f}s {'ok' if r else 'UNUSABLE'}\n{r or raw}")
    if a.out and r: pathlib.Path(a.out).write_text(r)
