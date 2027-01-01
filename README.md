# RigCompass

Find which local language models your hardware can actually run.

RigCompass reads your CPU cores, system RAM, GPU VRAM and free disk, then ranks a bundled catalog of open models for your machine. Every pick shows the quantization, total memory, placement, estimated speed and a score with the reasons behind it. No account, no API key and no third party packages.

Built by Aryanmouli Cherupalli.

## Quick start

```bash
git clone https://github.com/Aryanch1/RigCompass.git
cd RigCompass
python3 -m rigcompass demo
python3 -m rigcompass recommend
```

Python 3.9 or newer is enough. There is nothing to install.

## What it does

1. Detects hardware on Linux, macOS and Windows, including NVIDIA GPUs through nvidia-smi when present.
2. Simulates other machines with simple RAM, VRAM and core flags, so you can plan a purchase before spending.
3. Estimates weights, key value cache and runtime memory for seven quantization levels from FP16 down to Q2_K.
4. Handles mixture of experts models honestly. All weights must load, while speed follows the active parameters.
5. Scores quality, fit, speed and context together, and prints the reasons for every number.
6. Filters by use case such as coding, reasoning, embedding, vision, audio or search.
7. Plans disk space for keeping several models, including download scratch space.
8. Serves a local dashboard plus JSON endpoints for scripts and agents.
9. Accepts your own models through a small JSON file.

## Commands

```bash
python3 -m rigcompass doctor
python3 -m rigcompass recommend --use-case coding --limit 8
python3 -m rigcompass fit --ram 32 --vram 16 --context 32768
python3 -m rigcompass info "Qwen3 8B"
python3 -m rigcompass compare "Qwen3 8B" "Llama 3.1 8B"
python3 -m rigcompass storage --keep 3
python3 -m rigcompass catalog --search llama
python3 -m rigcompass serve --port 8787
```

Add `--format json` or `--format markdown` to recommend for machine readable output, and `--output report.md` to save a report.

## Simulation examples

```bash
python3 -m rigcompass recommend --ram 16 --vram 0 --use-case coding
python3 -m rigcompass recommend --ram 64 --vram 24 --use-case reasoning
python3 -m rigcompass recommend --ram 8 --vram 0 --use-case embedding
```

## Local dashboard and API

```bash
python3 -m rigcompass serve --port 8787
```

Open the dashboard in your browser, or call the JSON endpoints from a script.

```text
GET /health
GET /api/system
GET /api/models?use_case=coding&limit=5
```

## Custom models

Copy `examples/custom_models.json`, edit the entries, then pass the file on any command.

```bash
python3 -m rigcompass recommend --custom examples/custom_models.json
```

## How the estimate works

Weights come from parameter count times bytes per parameter for the chosen quantization. Cache memory grows with context length and active model size. Runtime overhead adds a fixed base plus a small share of the weights. Usable RAM keeps an operating system reserve, and usable VRAM keeps a small safety margin. Speed follows a memory bandwidth planning curve for GPU, split and CPU placement.

These are planning estimates, not benchmarks. Model cards, runtimes and drivers change real numbers, so verify with a short local run before a long download.

## Project layout

```text
rigcompass/catalog.py    bundled models and custom model loading
rigcompass/hardware.py   detection and simulation
rigcompass/engine.py     fit, speed, scoring and storage planning
rigcompass/cli.py        command line interface
rigcompass/server.py     dashboard and JSON API
tests/                   unit tests
examples/                sample custom models and hardware profiles
```

## Tests

```bash
python3 -m unittest discover -s tests -v
```

## License

MIT. Copyright (c) Aryanmouli Cherupalli. See the LICENSE file.
