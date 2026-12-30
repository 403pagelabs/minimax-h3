#!/usr/bin/env python3
"""Check a rendered clip and save a contact sheet: check.py clip.mp4 [sheet.jpg]"""
import sys, av, numpy as np
from PIL import Image
src = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else src.rsplit(".", 1)[0] + "_sheet.jpg"
with av.open(src) as c: fr = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
with av.open(src) as c: au = [f.to_ndarray().astype("f4") for f in c.decode(audio=0)] if c.streams.audio else []
v = np.stack([f[::8, ::8] for f in fr]).astype("f4")
print(f"{len(fr)} frames {fr[0].shape[1]}x{fr[0].shape[0]} | brightness {v.mean():.0f} contrast {v.std():.0f} | frame-to-frame change {np.abs(np.diff(v, axis=0)).mean():.2f}")
print(f"audio rms {np.sqrt((np.concatenate(au, 1) ** 2).mean()):.4f}" if au else "NO AUDIO")
if v.std() < 5: print("SUSPECT: nearly blank")
pick = [Image.fromarray(fr[i]) for i in np.linspace(0, len(fr) - 1, 6).astype(int)]
w = 640; h = round(w * pick[0].height / pick[0].width); s = Image.new("RGB", (w * 3, h * 2))
for i, p in enumerate(pick): s.paste(p.resize((w, h)), (i % 3 * w, i // 3 * h))
s.save(out); print(out)
