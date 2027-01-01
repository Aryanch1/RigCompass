"""Bundled model catalog for RigCompass.

Sizes and context windows are rounded public figures used for planning.
Always check the model card before a production download.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Model:
    name: str
    family: str
    params_b: float
    active_b: float
    context_k: int
    quality: float  # 0 to 100 planning score
    tags: tuple
    formats: tuple = ("GGUF", "MLX", "AWQ")
    note: str = ""

    @property
    def is_moe(self):
        return self.active_b < self.params_b


def _m(name, family, params, active, context, quality, tags, note=""):
    return Model(name, family, params, active, context, quality, tuple(tags), note=note)


CATALOG = [
    _m("Qwen3 0.6B", "Qwen", 0.6, 0.6, 32, 52, ["chat", "fast", "edge"], "Tiny helper for classification and drafts."),
    _m("Gemma 3 1B", "Gemma", 1.0, 1.0, 32, 55, ["chat", "edge", "fast"]),
    _m("Llama 3.2 1B", "Llama", 1.2, 1.2, 128, 56, ["chat", "edge", "long context"]),
    _m("Qwen3 1.7B", "Qwen", 1.7, 1.7, 32, 60, ["chat", "coding", "edge"]),
    _m("Phi 4 Mini 3.8B", "Phi", 3.8, 3.8, 128, 68, ["reasoning", "coding", "chat"]),
    _m("Llama 3.2 3B", "Llama", 3.2, 3.2, 128, 64, ["chat", "edge", "long context"]),
    _m("Gemma 3 4B", "Gemma", 4.3, 4.3, 128, 68, ["chat", "vision", "long context"]),
    _m("Qwen3 4B", "Qwen", 4.0, 4.0, 128, 70, ["chat", "coding", "reasoning"]),
    _m("Mistral 7B Instruct", "Mistral", 7.3, 7.3, 32, 68, ["chat", "coding"]),
    _m("Llama 3.1 8B", "Llama", 8.0, 8.0, 128, 72, ["chat", "coding", "long context"]),
    _m("Qwen3 8B", "Qwen", 8.2, 8.2, 128, 76, ["chat", "coding", "reasoning"]),
    _m("Gemma 3 12B", "Gemma", 12.2, 12.2, 128, 76, ["chat", "vision", "long context"]),
    _m("Phi 4 14B", "Phi", 14.7, 14.7, 16, 76, ["reasoning", "coding", "math"]),
    _m("Qwen3 14B", "Qwen", 14.8, 14.8, 128, 80, ["chat", "coding", "reasoning"]),
    _m("Mistral Small 24B", "Mistral", 24.0, 24.0, 128, 80, ["chat", "coding", "long context"]),
    _m("Gemma 3 27B", "Gemma", 27.4, 27.4, 128, 82, ["chat", "vision", "long context"]),
    _m("Qwen3 32B", "Qwen", 32.8, 32.8, 128, 85, ["chat", "coding", "reasoning"]),
    _m("Llama 3.3 70B", "Llama", 70.6, 70.6, 128, 88, ["chat", "coding", "long context"]),
    _m("Qwen3 30B A3B", "Qwen", 30.5, 3.3, 128, 82, ["chat", "coding", "reasoning", "moe"], "Mixture of experts. All weights load, few activate."),
    _m("Mixtral 8x7B", "Mistral", 46.7, 12.9, 32, 78, ["chat", "coding", "moe"]),
    _m("DeepSeek R1 Distill 7B", "DeepSeek", 7.6, 7.6, 128, 74, ["reasoning", "math", "coding"]),
    _m("DeepSeek R1 Distill 14B", "DeepSeek", 14.8, 14.8, 128, 79, ["reasoning", "math", "coding"]),
    _m("DeepSeek R1 Distill 32B", "DeepSeek", 32.8, 32.8, 128, 84, ["reasoning", "math", "coding"]),
    _m("DeepSeek R1 Distill 70B", "DeepSeek", 70.6, 70.6, 128, 87, ["reasoning", "math", "coding"]),
    _m("Qwen2.5 Coder 7B", "Qwen", 7.6, 7.6, 128, 75, ["coding", "chat"]),
    _m("Qwen2.5 Coder 14B", "Qwen", 14.8, 14.8, 128, 80, ["coding", "chat"]),
    _m("Qwen2.5 Coder 32B", "Qwen", 32.5, 32.5, 128, 85, ["coding", "chat"]),
    _m("Codestral 22B", "Mistral", 22.2, 22.2, 256, 79, ["coding", "long context"]),
    _m("StarCoder2 15B", "StarCoder", 15.0, 15.0, 16, 70, ["coding"]),
    _m("Nomic Embed Text", "Nomic", 0.14, 0.14, 8, 58, ["embedding", "search", "edge"]),
    _m("bge m3", "BAAI", 0.57, 0.57, 8, 66, ["embedding", "search"]),
    _m("Qwen3 Embedding 4B", "Qwen", 4.0, 4.0, 32, 76, ["embedding", "search"]),
    _m("Qwen3 Embedding 8B", "Qwen", 8.0, 8.0, 32, 80, ["embedding", "search"]),
    _m("Whisper Large v3", "Whisper", 1.55, 1.55, 1, 78, ["audio", "transcription"]),
    _m("Llama 4 Scout", "Llama", 109.0, 17.0, 1024, 86, ["chat", "vision", "moe", "long context"]),
    _m("Qwen3 235B A22B", "Qwen", 235.0, 22.0, 128, 92, ["chat", "coding", "reasoning", "moe"]),
    _m("DeepSeek V3", "DeepSeek", 671.0, 37.0, 128, 93, ["chat", "coding", "reasoning", "moe"]),
]

USE_CASES = ("chat", "coding", "reasoning", "embedding", "vision", "audio", "search", "math", "edge", "fast")


def load_custom_models(path):
    """Load extra models from a JSON list. Returns a list of Model."""
    import json
    from pathlib import Path

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("models", [])
    models = []
    for row in data:
        params = float(row["params_b"])
        models.append(Model(
            name=str(row["name"]),
            family=str(row.get("family", "Custom")),
            params_b=params,
            active_b=float(row.get("active_b", params)),
            context_k=int(row.get("context_k", 32)),
            quality=float(row.get("quality", 60)),
            tags=tuple(row.get("tags", ["chat"])),
            formats=tuple(row.get("formats", ["GGUF"])),
            note=str(row.get("note", "")),
        ))
    return models


def find_models(query, catalog=None):
    catalog = CATALOG if catalog is None else catalog
    q = (query or "").strip().lower()
    if not q:
        return list(catalog)
    return [m for m in catalog if q in m.name.lower() or q in m.family.lower()
            or any(q in t.lower() for t in m.tags)]
