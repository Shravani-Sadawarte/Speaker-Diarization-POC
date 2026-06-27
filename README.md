#  Speaker Diarization Proof-of-Concept

## Problem Statement

In real-world interview and meeting recordings, audio contains multiple speakers talking at different times. Transcribing such audio produces a wall of text with no indication of **who said what**.

**Speaker Diarization** solves this by segmenting audio into time intervals and labeling each segment with a speaker identity — for example:

```
SPEAKER_00  0:00 - 4.28s
SPEAKER_01  4.28s - 9.83s
SPEAKER_00  9.83s - 15.64s
```

This POC demonstrates a working speaker diarization pipeline using `pyannote.audio` on a real 2-speaker audio sample, producing speaker-labeled time segments as structured JSON output.

---

## Project Structure

```
T5-Speaker-Diarization-POC/
│
├── audio/
│   └── sample.wav           # 2-speaker audio sample
│
├── src/
│   └── main.py              # Main diarization script
│
├── output/
│   └── diarization.json     # Speaker-labeled output
│
├── requirements.txt
└── README.md
```

---

## Installation Guide

### Prerequisites

- Python 3.11
- FFmpeg installed and added to PATH
- A [Hugging Face](https://huggingface.co) account with a valid access token
- Model access accepted for:
  - [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
  - [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)

### Step 1 — Clone the repository

```bash
git clone https://github.com/your-username/T5-Speaker-Diarization-POC.git
cd T5-Speaker-Diarization-POC
```

### Step 2 — Create and activate a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### Step 3 — Install dependencies

```bash
pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cpu
pip install huggingface_hub==0.23.4
pip install pyannote.audio==3.3.2
pip install soundfile matplotlib
```

### Step 4 — Apply PyTorch 2.6 compatibility patch

PyTorch 2.6 changed the default for `weights_only` in `torch.load`, which breaks `pyannote.audio 3.x`. Apply this one-time patch:

```bash
python -c "
path = 'venv/Lib/site-packages/lightning_fabric/utilities/cloud_io.py'
with open(path, 'r') as f:
    content = f.read()
content = content.replace('weights_only=weights_only', 'weights_only=False')
with open(path, 'w') as f:
    f.write(content)
print('Patch applied.')
"
```

### Step 5 — Add your Hugging Face token

Open `src/main.py` and replace the token placeholder:

```python
HF_TOKEN = "hf_your_token_here"
```

### Step 6 — Add your audio sample

Place a `.wav` file with at least 2 speakers in the `audio/` folder and name it `sample.wav`.

To download and convert a sample from YouTube using `yt-dlp` and `ffmpeg`:

```bash
yt-dlp -f ba -x --audio-format wav "YOUR_YOUTUBE_URL"
ffmpeg -i input.wav -ss 00:00:00 -t 00:00:45 audio/sample.wav
```

### Step 7 — Run the script

```bash
python src/main.py
```

---

## Sample Output

### Console

```
Loading pipeline...
Running diarization on audio/sample.wav...

--- Diarization Output ---
SPEAKER_00  1.23s - 5.11s
SPEAKER_00  6.88s - 7.03s
SPEAKER_01  13.31s - 14.97s
SPEAKER_02  14.97s - 16.03s
SPEAKER_01  16.03s - 16.84s
SPEAKER_02  19.52s - 23.55s

Saved to output/diarization.json
```

### output/diarization.json

```json
[
  {"speaker": "SPEAKER_00", "start": 1.23, "end": 5.11},
  {"speaker": "SPEAKER_00", "start": 6.88, "end": 7.03},
  {"speaker": "SPEAKER_01", "start": 13.31, "end": 14.97},
  {"speaker": "SPEAKER_02", "start": 14.97, "end": 16.03},
  {"speaker": "SPEAKER_01", "start": 16.03, "end": 16.84},
  {"speaker": "SPEAKER_02", "start": 19.52, "end": 23.55}
]
```

---

## How It Works

1. **Audio Loading** — The pipeline reads the input `.wav` file.
2. **Segmentation** — `pyannote/segmentation-3.0` splits audio into short speech segments.
3. **Embedding** — Each segment is converted into a voice embedding (a numerical fingerprint of the speaker's voice).
4. **Clustering** — Segments with similar embeddings are grouped under the same speaker label (`SPEAKER_00`, `SPEAKER_01`, etc.).
5. **Output** — Start/end timestamps for each speaker turn are written to JSON.

---

## Known Limitations

- **Overlapping speech** — The model may misattribute or skip segments where two speakers talk simultaneously.
- **Similar voices** — Speakers with very similar vocal characteristics may be merged into one label.
- **Short utterances** — Very brief segments (under ~1 second) may be dropped or misclassified.
- **CPU only** — This setup runs on CPU; processing is slower than GPU but fully functional for POC purposes.

---

## Dependencies

| Package | Version |
|---|---|
| Python | 3.11 |
| torch | 2.6.0 |
| torchaudio | 2.6.0 |
| pyannote.audio | 3.3.2 |
| huggingface_hub | 0.23.4 |
| soundfile | latest |
| matplotlib | latest |

---

## References

- [pyannote.audio documentation](https://github.com/pyannote/pyannote-audio)
- [pyannote/speaker-diarization-3.1 on Hugging Face](https://huggingface.co/pyannote/speaker-diarization-3.1)
- [Hugging Face token setup](https://huggingface.co/settings/tokens)

## Author : Shravani Sadawarte
