---
name: rigcompass
description: Pick a local language model that fits a machine. Use when someone asks which model runs on their RAM or GPU, or how much memory a quantization needs.
---

# RigCompass skill

Run the tool from this repository. It needs only Python 3.9 or newer.

## Workflow

1. Detect the machine first.

```bash
python3 -m rigcompass doctor --json
```

2. Rank models for the job the person named.

```bash
python3 -m rigcompass recommend --use-case coding --format json --limit 5
```

3. For a machine you cannot inspect, simulate it.

```bash
python3 -m rigcompass recommend --ram 16 --vram 0 --use-case chat --format json
```

4. Explain one pick with its reasons before recommending a download.

```bash
python3 -m rigcompass info "Qwen3 8B" --json
```

## Rules

Treat every number as a planning estimate. Say the quantization, total memory, placement and estimated speed. Warn when a verdict is tight. Never promise benchmark speed.
