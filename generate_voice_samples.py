from pathlib import Path
import os
import time

# Keep CPU inference predictable on shared GitHub-hosted runners.
import torch
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from melo.api import TTS

SCRIPT = Path("YouTube script")
OUT = Path("voice-samples")
OUT.mkdir(exist_ok=True)

if not SCRIPT.is_file():
    raise FileNotFoundError(f"Missing source script: {SCRIPT}")

text = SCRIPT.read_text(encoding="utf-8").strip()
if not text:
    raise ValueError("The YouTube script is empty.")

# A 35–50 second audition is enough to judge voice quality without
# spending runner time rendering a long passage.
preview = text[:850]
last_stop = max(preview.rfind("."), preview.rfind("!"), preview.rfind("?"))
if last_stop > 350:
    preview = preview[:last_stop + 1]

print(f"Preparing {len(preview)} characters for MeloTTS audition.", flush=True)
started = time.time()
print("Loading English model on CPU...", flush=True)
model = TTS(language="EN", device="cpu")
print(f"Model loaded in {time.time() - started:.1f}s.", flush=True)
speakers = model.hps.data.spk2id

# These are delivery variations of the same trained American speaker,
# not three different cloned voices.
profiles = [
    ("01_US_Natural", "EN-US", 1.00, 0.20, 0.60, 0.80),
    ("02_US_Brighter", "EN-US", 1.06, 0.15, 0.45, 0.65),
    ("03_US_Cinematic", "EN-US", 0.98, 0.32, 0.70, 0.90),
    ("04_British_Compare", "EN-BR", 1.00, 0.20, 0.60, 0.80),
    ("05_Australian_Compare", "EN-AU", 1.00, 0.20, 0.60, 0.80),
]

generated = 0
for filename, speaker, speed, sdp, noise, noise_w in profiles:
    if speaker not in speakers:
        print(f"Skipping {filename}: {speaker} unavailable.", flush=True)
        continue
    target = OUT / f"{filename}.wav"
    print(f"Rendering {filename} ({speaker})...", flush=True)
    model.tts_to_file(
        preview,
        speakers[speaker],
        str(target),
        speed=speed,
        sdp_ratio=sdp,
        noise_scale=noise,
        noise_scale_w=noise_w,
        quiet=True,
    )
    if not target.exists() or target.stat().st_size < 10000:
        raise RuntimeError(f"Audio output missing or too small: {target}")
    generated += 1
    print(f"Verified {target}: {target.stat().st_size:,} bytes.", flush=True)

if generated == 0:
    raise RuntimeError(f"No audio generated. Available speakers: {list(speakers)}")

print(f"SUCCESS: generated {generated} WAV audition(s).", flush=True)
