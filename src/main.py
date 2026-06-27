import os
import json
import torch
import torch.serialization
from pyannote.audio import Pipeline

# Fix for PyTorch 2.6+ weights_only default change
from torch.torch_version import TorchVersion
torch.serialization.add_safe_globals([TorchVersion])

HF_TOKEN = "hf_your_token_here"  # your token here

print("Loading pipeline...")
pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization-3.1",
    use_auth_token=HF_TOKEN
)

AUDIO_FILE = "audio/sample.wav"
print(f"Running diarization on {AUDIO_FILE}...")
diarization = pipeline(AUDIO_FILE)

results = []
print("\n--- Diarization Output ---")
for turn, _, speaker in diarization.itertracks(yield_label=True):
    entry = {
        "speaker": speaker,
        "start": round(turn.start, 2),
        "end": round(turn.end, 2)
    }
    results.append(entry)
    print(f'{speaker}  {turn.start:.2f}s - {turn.end:.2f}s')

os.makedirs("output", exist_ok=True)
with open("output/diarization.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nSaved to output/diarization.json")