<p align="center">
  <img src="https://raw.githubusercontent.com/Boran-Sert/Turkish-TTS/main/assets/banner.svg" alt="Turkish TTS" width="820">
</p>

<p align="center">
  <a href="https://pypi.org/project/turkish-tts/"><img alt="PyPI" src="https://img.shields.io/pypi/v/turkish-tts?color=3b82f6&label=pypi&cacheSeconds=3600"></a>
  <a href="https://pepy.tech/projects/turkish-tts"><img alt="PyPI Downloads" src="https://static.pepy.tech/personalized-badge/turkish-tts?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads"></a>
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-3b82f6">
  <a href="https://github.com/Boran-Sert/Turkish-TTS/actions/workflows/release.yml"><img alt="CI" src="https://github.com/Boran-Sert/Turkish-TTS/actions/workflows/release.yml/badge.svg"></a>
  <a href="https://github.com/Boran-Sert/Turkish-TTS/blob/main/LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-22d3ee"></a>
</p>

<p align="center"><b>English</b> | <a href="https://github.com/Boran-Sert/Turkish-TTS/blob/main/README.tr.md">Türkçe</a></p>

Turkish text-to-speech with Trendyol's fine-tuned [VoxCPM2](https://github.com/OpenBMB/VoxCPM)
weights: a Python library, a streaming HTTP/WebSocket server, and LoRA fine-tuning.

**First audio in 341 ms on an RTX 4060 Laptop** (p50, single request) · 48 kHz output · Apache-2.0

<table>
<tr>
<td width="50%">

**Plain sentence**

https://github.com/user-attachments/assets/463a4fbb-2686-41eb-a025-70f43d07d2b8

</td>
<td width="50%">

**Question**

https://github.com/user-attachments/assets/e097e137-7a06-4996-9637-97b1cc646330

</td>
</tr>
<tr>
<td width="50%">

**Numbers and date**

https://github.com/user-attachments/assets/4e509289-a5d5-477f-a495-447e88213162

</td>
<td width="50%">

**Voice cloning***

https://github.com/user-attachments/assets/2f586461-df21-4513-a9a4-8e294d085a94

</td>
</tr>
</table>

<sub>Players start muted; click the speaker icon to hear them.<br>
* Made from a 4-second recording in continuation mode, which <code>tts.clone()</code> does not
expose yet: <a href="https://github.com/Boran-Sert/Turkish-TTS/issues/3">#3</a>.</sub>

```bash
uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
uv pip install turkish-tts
turkish-tts-fetch    # weights, ~5 GB, once
```

```python
from turkish_tts import TurkishTTS

TurkishTTS().save("Merhaba dünya.", "out.wav")
```

## Requirements

| Requirement | Value |
|---|---|
| Python | 3.10+ |
| GPU | CUDA is required. The model has 2B parameters; upstream reports ~8 GB VRAM |
| Disk | ~5 GB for the weights (stored in the Hugging Face cache) |

The server does not start without a GPU; `turkish-tts-server` stops with a clear error.

Measured on an RTX 4060 Laptop with one model (`benchmarks/baseline.json`):

| | concurrency 1 | concurrency 2 |
|---|---|---|
| Time to first audio (TTFB p50) | 341 ms | 4829 ms |
| RTF p50 | 1.045 | 1.809 |
| Throughput (audio s / wall s) | 0.96 | 1.01 |

An RTF above 1 means generation is slightly slower than real time on this laptop. Loading takes
14-20 s and generation peaks at ~5.7 GB VRAM. Concurrency is limited by the number of model
instances: a second client waits for the first to finish, which is why p95 jumps.
Upstream reports an RTF of ~0.30 on an RTX 4090, and ~0.13 with accelerated runtimes
([comparison table](https://github.com/Boran-Sert/Turkish-TTS/blob/main/src/turkish_tts/_vendor/voxcpm/README.upstream.md)). Measure your own
hardware with `benchmarks/bench.py`.

## Install from source

```bash
git clone https://github.com/Boran-Sert/Turkish-TTS.git
cd Turkish-TTS

# CUDA build of torch (on Windows, plain pip installs the CPU wheel)
uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121

uv pip install -e .                 # inference only
uv pip install -e ".[finetune]"     # if you also need fine-tuning

export TTS_MODEL_MODEL_PATH=Trendyol/Trendyol-TTS
turkish-tts-fetch                   # download the weights (~5 GB, once)
```

The repo's `tts_config.json` points at the local `./Trendyol-TTS` directory, which does not
contain the weights. Keep the variable above set when you run the server or the library too.
In PowerShell: `$env:TTS_MODEL_MODEL_PATH = "Trendyol/Trendyol-TTS"`.

`pip` works as well; drop the `uv ` prefix from the commands.

### Docker

From a clone of the repo:

```bash
docker compose -f docker/compose.yaml up
```

The weights go to the `hf-cache` volume, so rebuilding the container does not download them
again. GPU access is defined in the compose file; put settings under `environment`.

## Use as a library

```python
from turkish_tts import TurkishTTS

tts = TurkishTTS()

tts.save("Merhaba, bugün nasılsınız?", "out.wav")       # WAV file
pcm = tts.synthesize("Siparişiniz kargoya verildi.")     # raw PCM16-LE bytes

for chunk in tts.stream("Uzun bir metin. İkinci cümle."):  # sentence by sentence
    play(chunk)

print(tts.sample_rate)   # 48000
print(tts.info())        # loaded model, device, active settings
```

The full API:

| Call | What it does |
|---|---|
| `tts.synthesize(text, voice=None)` | Returns raw PCM16-LE bytes |
| `tts.save(text, path, voice=None)` | Writes a WAV file |
| `tts.stream(text, voice=None)` | Yields PCM16 chunks sentence by sentence |
| `tts.clone(text, reference)` | Speaks the text in the voice of a reference recording |
| `tts.clone_to_file(text, reference, path)` | Same, written to a WAV file |
| `TurkishTTS.list_voices()` | Lists the voices available for cloning |
| `TurkishTTS.get_voice(name)` | Returns one voice |
| `TurkishTTS.voices_directory()` | Directory the voices are read from |
| `TurkishTTS.finetune(dataset, out)` | Starts LoRA fine-tuning |
| `TurkishTTS.check_dataset(dataset)` | Validates a dataset |
| `TurkishTTS.settings()` | Returns the active settings |
| `TurkishTTS.reload_settings()` | Reads the settings again |
| `tts.info()` | Loaded model and active settings |
| `tts.sample_rate` | 48000 |

The model loads on the first `TurkishTTS()` call; keep the object and reuse it.

```python
tts = TurkishTTS(model_path="runs/my-voice")   # your own fine-tune
tts = TurkishTTS(device="cuda:1")
```

## Voice cloning

> **Known issue:** the calls below do not reliably reproduce the reference voice right now.
> In our test, a female reference produced a male voice. Details and measurements:
> [#3](https://github.com/Boran-Sert/Turkish-TTS/issues/3).

To speak a text in the voice of a reference recording:

```python
tts.clone_to_file("Merhaba, nasılsınız?", "sample.wav", "clone.wav")

# Pick a voice per call
tts.save("Merhaba.", "out.wav", voice="sample.wav")

# Use the voices in the voices/ directory by name
for voice in TurkishTTS.list_voices():
    print(voice.name, voice.has_transcript)

tts.save("Merhaba.", "out.wav", voice="kadın")

# Set a default voice
tts = TurkishTTS(voice="kadın")
```

The `voices_dir` setting selects the directory (default `voices/`). Drop in a `sample.wav` and
it becomes available as `voice="sample"`. A `sample.txt` next to it is read as the transcript,
but cloning **does not use the transcript by default**; it only imitates the timbre. The
continuation mode, which also uses the transcript, only works when the text really is the
transcript of that recording.

## Use as a server

```bash
turkish-tts-server          # 0.0.0.0:8000
```

Change the address with `TTS_HOST` and `TTS_PORT`. `http://localhost:8000/` opens a simple demo
page.

| Path | What it does |
|---|---|
| `GET /health` | Liveness. Answers immediately, even while the model loads |
| `GET /ready` | Readiness. Returns 503 until the pool is loaded |
| `POST /v1/tts` | Synthesizes the text and returns a complete WAV |
| `POST /v1/tts/stream` | WAV header, then PCM16 as it is generated |
| `WS /v1/tts/stream` | JSON control frames + binary audio frames, many requests per connection |
| `GET /v1/voices` | Lists the voices available for cloning |

```bash
curl -X POST localhost:8000/v1/tts \
  -H "Content-Type: application/json" \
  -d '{"text":"Merhaba dünya."}' -o out.wav
```

The full protocol, event frames, and C#/Java/Python/JavaScript client examples (in Turkish):
[API_INTEGRATION_GUIDE.md](https://github.com/Boran-Sert/Turkish-TTS/blob/main/API_INTEGRATION_GUIDE.md).

When every model in the pool stays busy, the request is rejected: HTTP returns **503** and the
WebSocket closes with **1013**. The threshold is `pool_acquire_timeout_s`.

## Configuration

Precedence: **environment variable > JSON file > default.**

Environment variables follow the pattern `TTS_<SECTION>_<FIELD>`. Lists and numbers are written
as JSON:

```bash
export TTS_MODEL_CFG_VALUE=2.0
export TTS_STREAMING_CHUNK_DURATION_MS=200
export TTS_SYSTEM_VOXCPM_GPU_IDS="[0,1]"
export TTS_LOG_LEVEL=DEBUG
```

The JSON file is `tts_config.json` in the working directory; use `TTS_CONFIG_FILE` for another
path.

| Setting | Default | Purpose |
|---|---|---|
| `model.model_path` | `./Trendyol-TTS` | Local directory or HF repo id. Without the repo's config file: `Trendyol/Trendyol-TTS` |
| `model.inference_timesteps` | `8` | Diffusion steps. More steps raise quality and cost |
| `model.max_length` | `4096` | KV window. Smaller lowers the cost per step; going below the generation limit (4096) is risky |
| `model.cfg_value` | `2.0` | Guidance strength, as recommended by the model card; raising it does not change speed |
| `streaming.chunk_duration_ms` | `200` | Directly sets the time to first audio |
| `text_processing.min_chars` | `30` | Shorter pieces are joined to the next sentence |
| `voices_dir` | `voices` | Directory of reference voices for cloning |
| `system.voxcpm_gpu_ids` | `[0]` | One model instance is loaded per GPU |
| `system.use_torch_compile` | `true` | `torch.compile`. Skipped silently when triton is missing |
| `system.pool_acquire_timeout_s` | `30` | Returns 503 if no GPU frees up in this time |
| `system.ws_idle_timeout_s` | `300` | A WebSocket with no messages closes after this time |
| `api.cors_allowed_origins` | `["*"]` | Narrow this in production |

These are the values in the repo's `tts_config.json`, chosen from the measurements under
`benchmarks/`. Do not change them without measuring on your own hardware with
`benchmarks/bench.py`.

Settings are read at import time; changes require a restart.

## Fine-tuning

Trendyol's weights are **already** fine-tuned for general Turkish (20+ hours of private data,
`Trendyol-TTS/merge_manifest.json`). Your own fine-tune makes sense for a specific **speaker**,
domain vocabulary, or tone; you do not need to repeat it for general Turkish quality.

A dataset has one JSON object per line (`examples/train_data_example.jsonl`):

```json
{"audio": "data/0001.wav", "text": "Merhaba, bugün nasılsınız?"}
{"audio": "data/0002.wav", "text": "Siparişiniz kargoya verildi.", "duration": 2.8}
```

`duration` is optional; if present, the audio file is not opened during filtering.

```python
from turkish_tts import TurkishTTS, check_dataset

check_dataset("data/train.jsonl")        # validate first: missing wavs, empty text, duration

TurkishTTS.finetune(
    "data/train.jsonl",
    "runs/my-voice",
    val_dataset="data/val.jsonl",
    steps=2000,
    lora_rank=64,
)

tts = TurkishTTS(model_path="runs/my-voice")
```

With `dry_run=True` only the dataset is validated and training does not start. All defaults and
their meanings are in `FinetuneConfig`, and each can be passed as a keyword (`learning_rate`,
`batch_size`, `grad_accum_steps`, `lora_alpha`, `lora_target_dit`, ...). The defaults are the
values Trendyol used. When training ends, a `finetune_manifest.json` recording the data and
settings is written to the output directory.

Fine-tuning needs the `turkish-tts[finetune]` extra.

## How it works

```
request -> VoxCPMPool.acquire()              one model instance per GPU, leased with a timeout
        -> sentence_source(text)             spells out numbers and abbreviations, splits sentences
        -> generate_stream_from_text_source  generates sentence by sentence
        -> AudioChunk stream                 PCM16-LE, 48 kHz
```

The **caller** holds the `acquire()` context, not the audio generator. If a client disconnects
mid-stream, the model always returns to the pool. Concurrency is limited by the number of GPUs:
VoxCPM2 does not support batching, so one model serves one request at a time.

Most of the latency comes from two places: `chunk_duration_ms` (audio buffered for the first
packet) and `inference_timesteps` × `cfg_value` (diffusion cost per step).

## Benchmarking

```bash
turkish-tts-server &
python benchmarks/bench.py --concurrency 1,2,4 --out benchmarks/baseline.json
python benchmarks/bench.py --compare benchmarks/baseline.json
```

It reports TTFB (time to first audio), RTF, p50/p95, throughput, and peak VRAM. The active
settings are stored in the report, because numbers cannot be compared without them.

`benchmarks/before_optimization.json` holds the state before tuning; `--compare` shows the
difference (TTFB −88%, RTF −50%).

## Known limits

- **No batching.** Concurrent capacity equals the number of GPUs. For multi-tenant load,
  consider the vLLM-Omni / Nano-vLLM runtimes that upstream points to.
- **No authentication.** Do not expose the server directly to the internet; put a gateway in
  front of it.
- **No quantization.** GGUF/ONNX variants exist only in external projects.
- **Voice cloning** does not reliably follow the reference:
  [#3](https://github.com/Boran-Sert/Turkish-TTS/issues/3).
- **Text reading:** amounts, percentages, dates, times, ordinals, and common abbreviations are
  spelled out (`src/turkish_tts/text.py`). Roman numerals and units of measure are not. The
  period of an unlisted abbreviation counts as a sentence end; so does the period of an ordinal
  before an unlisted capitalized word (`3. Selim`).

## Contributing

Development setup, code rules, commit format, and the release flow (in Turkish):
[CONTRIBUTING.md](https://github.com/Boran-Sert/Turkish-TTS/blob/main/CONTRIBUTING.md). Issues and pull requests in English are welcome.

## License

The project's own code is Apache-2.0 ([LICENSE](https://github.com/Boran-Sert/Turkish-TTS/blob/main/LICENSE)). The vendored VoxCPM is also
Apache-2.0, and Trendyol's weights are labeled MIT. All third-party components, the changes made
to them, and the restrictions to note: [LICENSE-NOTICE.md](https://github.com/Boran-Sert/Turkish-TTS/blob/main/LICENSE-NOTICE.md).

The weights were trained on private data; Trendyol's model card leaves responsibility for use to
the developer. The model card explicitly prohibits impersonation, unauthorized cloning, and
fraud.

---

## A final note

To be open about it: this is not my main project. I wrote it to give Turkish a TTS base that
really works and is easy to build on.

My time is limited and I cannot grow this alone. If you find a bug, spot something missing, or
think a part could be better, I would love your contribution. A small PR, an issue, or even a
suggestion moves the project forward.
