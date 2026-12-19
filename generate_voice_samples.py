from pathlib import Path
from melo.api import TTS

SCRIPT = Path("YouTube script")
OUT = Path("voice-samples")
OUT.mkdir(exist_ok=True)

# Keep the preview short so the user can judge the voice before a full render.
text = SCRIPT.read_text(encoding="utf-8").strip()
preview = text[:1250]
last_stop = max(preview.rfind("."), preview.rfind("!"), preview.rfind("?"))
if last_stop > 500:
    preview = preview[:last_stop + 1]

print(f"Rendering {len(preview)} characters across several MeloTTS delivery profiles. (audition workflow trigger)")
model = TTS(language="EN", device="cpu")
speakers = model.hps.data.spk2id

profiles = [
    ("01_US_Natural", "EN-US", 1.00, 0.20, 0.60, 0.80),
    ("02_US_Brighter", "EN-US", 1.06, 0.15, 0.45, 0.65),
    ("03_US_Cinematic", "EN-US", 0.98, 0.32, 0.70, 0.90),
    ("04_British_Compare", "EN-BR", 1.00, 0.20, 0.60, 0.80),
    ("05_Australian_Compare", "EN-AU", 1.00, 0.20, 0.60, 0.80),
]

for filename, speaker, speed, sdp, noise, noise_w in profiles:
    if speaker not in speakers:
        print(f"Skipping {filename}: speaker {speaker} unavailable. Available: {list(speakers)}")
        continue
    target = OUT / f"{filename}.wav"
    print(f"Generating {filename} using {speaker}...")
    model.tts_to_file(
        preview, speakers[speaker], str(target),
        speed=speed, sdp_ratio=sdp, noise_scale=noise,
        noise_scale_w=noise_w, quiet=True
    )
    if not target.exists() or target.stat().st_size < 10000:
        raise RuntimeError(f"Audio output missing or too small: {target}")
    print(f"Saved {target} ({target.stat().st_size:,} bytes)")

if not list(OUT.glob("*.wav")):
    raise RuntimeError("No preview audio was generated.")
