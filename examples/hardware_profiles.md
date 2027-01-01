# Sample hardware profiles

Try these simulation commands from the project folder.

## Laptop with 16 GB RAM and no GPU

```bash
python3 -m rigcompass recommend --ram 16 --vram 0 --use-case coding
```

## Desktop with 32 GB RAM and a 16 GB GPU

```bash
python3 -m rigcompass recommend --ram 32 --vram 16 --use-case reasoning
```

## Small server with 64 GB RAM

```bash
python3 -m rigcompass fit --ram 64 --vram 24 --context 32768 --limit 15
```
