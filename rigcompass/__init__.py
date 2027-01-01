"""RigCompass by Aryanmouli Cherupalli.

Find which local language models your hardware can actually run.
"""
from .catalog import CATALOG, Model, find_models, load_custom_models
from .engine import QUANTS, best_estimate, estimate, recommend, storage_plan
from .hardware import Hardware, detect_hardware, simulate

__version__ = "1.0.0"
__author__ = "Aryanmouli Cherupalli"
__all__ = ["CATALOG", "Model", "find_models", "load_custom_models", "QUANTS",
           "best_estimate", "estimate", "recommend", "storage_plan",
           "Hardware", "detect_hardware", "simulate", "__version__"]
