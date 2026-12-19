from pathlib import Path
import numpy as np
import soundfile as sf
from kokoro import KPipeline

SCRIPT = Path("YouTube script")
WAV = Path("Eli-Navarro-Story-Voiceover.wav")
VOICE = "am_michael"

text = SCRIPT.read_text(encoding="utf-8").strip()
if not text:
    raise SystemExit("The script is empty.")

print(f"Generating {len(text):,} characters with Kokoro voice {VOICE}...")
pipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device="cpu")
parts = []
for index, (graphemes, phonemes, audio) in enumerate(
    pipeline(text, voice=VOICE, speed=0.96, split_pattern=r"\\n+"), start=1
):
    if audio is None or len(audio) == 0:
        continue
    parts.append(np.asarray(audio, dtype=np.float32))
    print(f"Rendered chunk {index}: {len(graphemes)} characters")

if not parts:
    raise SystemExit("Kokoro did not return any audio.")

combined = np.concatenate(parts)
sf.write(WAV, combined, 24000, subtype="PCM_16")
print(f"Saved {WAV} ({len(combined) / 24000:.1f} seconds)")
