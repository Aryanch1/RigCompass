"""Fit, speed and ranking engine for RigCompass."""
import math
from dataclasses import asdict, dataclass

from .catalog import CATALOG


@dataclass(frozen=True)
class Quant:
    name: str
    bytes_per_param: float
    quality_factor: float
    note: str


QUANTS = [
    Quant("FP16", 2.00, 1.00, "full precision weights"),
    Quant("Q8_0", 1.06, 0.995, "near lossless, large"),
    Quant("Q6_K", 0.82, 0.985, "very small quality loss"),
    Quant("Q5_K_M", 0.70, 0.97, "balanced quality and size"),
    Quant("Q4_K_M", 0.58, 0.94, "the usual sweet spot"),
    Quant("Q3_K_M", 0.45, 0.88, "noticeable quality loss"),
    Quant("Q2_K", 0.35, 0.78, "last resort for big models"),
]
QUANT_BY_NAME = {q.name.lower(): q for q in QUANTS}


@dataclass
class Estimate:
    model: str
    family: str
    params_b: float
    active_b: float
    quant: str
    context_tokens: int
    weights_gb: float
    kv_cache_gb: float
    overhead_gb: float
    total_gb: float
    placement: str  # gpu, cpu, split or no
    verdict: str  # comfortable, fits, tight or too big
    headroom_gb: float
    tokens_per_second: float
    quality: float
    score: float
    reasons: list
    tags: list
    formats: list

    def to_dict(self):
        return asdict(self)


def weights_gb(model, quant):
    return round(model.params_b * quant.bytes_per_param, 3)


def kv_cache_gb(model, context_tokens):
    # Planning curve. Real cache depends on layers and heads, so this stays
    # labelled as an estimate everywhere it is shown.
    context_k = max(context_tokens, 0) / 1000.0
    return round(context_k * math.sqrt(max(model.active_b, 0.1)) * 0.018, 3)


def _bandwidth_gb_s(hw, placement):
    if placement == "gpu":
        if hw.vram_gb >= 24:
            return 700.0
        if hw.vram_gb >= 16:
            return 450.0
        if hw.vram_gb >= 8:
            return 300.0
        return 180.0
    if placement == "split":
        return 90.0
    return 48.0 if hw.cpu_cores >= 8 else 32.0


def estimate(model, hw, quant, context_tokens=8192, use_case=None):
    context_tokens = int(context_tokens)
    if context_tokens > model.context_k * 1000:
        context_tokens = model.context_k * 1000
    w = weights_gb(model, quant)
    kv = kv_cache_gb(model, context_tokens)
    overhead = round(0.5 + w * 0.03, 3)
    total = round(w + kv + overhead, 3)

    usable_ram = hw.usable_ram_gb
    usable_vram = hw.usable_vram_gb
    if hw.unified_memory:
        usable_ram = max(usable_ram, round(hw.ram_gb * 0.75, 2))

    if usable_vram and total <= usable_vram:
        placement, capacity = "gpu", usable_vram
    elif total <= usable_ram:
        placement, capacity = "cpu", usable_ram
    elif usable_vram and total <= usable_ram + usable_vram:
        placement, capacity = "split", usable_ram + usable_vram
    else:
        placement, capacity = "no", max(usable_ram, usable_vram)

    headroom = round(capacity - total, 3)
    ratio = total / capacity if capacity else 99.0
    if placement == "no":
        verdict = "too big"
    elif ratio <= 0.65:
        verdict = "comfortable"
    elif ratio <= 0.88:
        verdict = "fits"
    else:
        verdict = "tight"

    active_bytes = max(model.active_b * quant.bytes_per_param, 0.05)
    speed = _bandwidth_gb_s(hw, placement) / active_bytes * 0.55
    cap = 200.0 if placement == "gpu" else 70.0 if placement == "split" else 60.0
    speed = round(min(speed, cap), 1)
    if placement == "no":
        speed = 0.0

    quality = round(model.quality * quant.quality_factor, 1)
    fit_points = {"comfortable": 30.0, "fits": 26.0, "tight": 17.0, "too big": 0.0}[verdict]
    if placement == "split":
        fit_points -= 4.0
    speed_points = 20.0 * min(1.0, math.log10(speed + 1) / math.log10(81)) if speed else 0.0
    context_points = 15.0 * min(1.0, (model.context_k / 128.0) ** 0.5)
    quality_points = 35.0 * quality / 100.0
    score = quality_points + fit_points + speed_points + context_points
    if use_case:
        score += 6.0 if use_case in model.tags else -8.0
    if placement == "no":
        score = min(score, 25.0)
    score = round(max(0.0, min(100.0, score)), 1)

    reasons = [
        "%s weights need %.2f GB, cache %.2f GB, runtime %.2f GB" % (quant.name, w, kv, overhead),
        "placement %s with %.2f GB headroom" % (placement, headroom),
        "estimated %.1f tokens per second" % speed,
        "quality planning score %.1f at %s" % (quality, quant.name),
    ]
    if model.is_moe:
        reasons.append("mixture of experts: %.1fB load, %.1fB active" % (model.params_b, model.active_b))
    if use_case and use_case in model.tags:
        reasons.append("tagged for %s work" % use_case)

    return Estimate(
        model=model.name, family=model.family, params_b=model.params_b,
        active_b=model.active_b, quant=quant.name, context_tokens=context_tokens,
        weights_gb=w, kv_cache_gb=kv, overhead_gb=overhead, total_gb=total,
        placement=placement, verdict=verdict, headroom_gb=headroom,
        tokens_per_second=speed, quality=quality, score=score,
        reasons=reasons, tags=list(model.tags), formats=list(model.formats),
    )


def best_estimate(model, hw, context_tokens=8192, use_case=None, quant_name=None):
    """Pick the best quantization for one model on this hardware.

    Prefers the highest quality quant that still fits, then ranks by score.
    """
    if quant_name:
        quant = QUANT_BY_NAME.get(quant_name.lower())
        if quant is None:
            raise ValueError("unknown quantization: %s" % quant_name)
        return estimate(model, hw, quant, context_tokens, use_case)
    options = [estimate(model, hw, q, context_tokens, use_case) for q in QUANTS]
    fitting = [o for o in options if o.placement != "no"]
    if not fitting:
        return options[-1]  # smallest quant, still too big
    # A comfortable Q4 beats a tight FP16 for daily use, so score decides,
    # with a small bonus for keeping more precision.
    def rank(option):
        precision_bonus = {"FP16": 3, "Q8_0": 2.5, "Q6_K": 2, "Q5_K_M": 1.5,
                           "Q4_K_M": 1, "Q3_K_M": 0.5, "Q2_K": 0}[option.quant]
        return option.score + precision_bonus
    return max(fitting, key=rank)


def recommend(hw, context_tokens=8192, use_case=None, limit=10, catalog=None,
              only_fits=True, min_quality=0, search=None, quant_name=None):
    catalog = CATALOG if catalog is None else catalog
    rows = []
    for model in catalog:
        if search and search.lower() not in (model.name + " " + model.family).lower():
            continue
        if use_case and use_case not in model.tags:
            continue
        est = best_estimate(model, hw, context_tokens, use_case, quant_name)
        if only_fits and est.placement == "no":
            continue
        if est.quality < min_quality:
            continue
        rows.append(est)
    rows.sort(key=lambda e: (-e.score, -e.quality, e.total_gb))
    return rows[:limit] if limit else rows


def storage_plan(hw, keep=3, context_tokens=8192, use_case=None, catalog=None):
    picks = recommend(hw, context_tokens, use_case, limit=keep, catalog=catalog)
    weights = round(sum(p.weights_gb for p in picks), 2)
    scratch = round(weights * 0.15, 2)
    reserve = 5.0
    total = round(weights + scratch + reserve, 2)
    return {
        "keep": keep,
        "models": [p.to_dict() for p in picks],
        "weights_gb": weights,
        "download_scratch_gb": scratch,
        "reserve_gb": reserve,
        "total_disk_gb": total,
        "disk_free_gb": hw.disk_free_gb,
        "fits_on_disk": (hw.disk_free_gb >= total) if hw.disk_free_gb else None,
    }
