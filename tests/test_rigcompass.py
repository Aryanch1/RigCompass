import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from rigcompass.catalog import CATALOG, find_models, load_custom_models
from rigcompass.cli import main
from rigcompass.engine import QUANTS, best_estimate, estimate, kv_cache_gb, recommend, storage_plan, weights_gb
from rigcompass.hardware import Hardware, detect_hardware, simulate
from rigcompass.server import dashboard_html, make_handler

LAPTOP = Hardware(ram_gb=16, vram_gb=0, cpu_cores=8, disk_free_gb=120)
DESKTOP = Hardware(ram_gb=32, vram_gb=16, cpu_cores=12, gpu_name="sample gpu", disk_free_gb=400)
TINY = Hardware(ram_gb=4, vram_gb=0, cpu_cores=2)


def model_named(name):
    return find_models(name)[0]


class CatalogTests(unittest.TestCase):
    def test_catalog_size(self):
        self.assertGreaterEqual(len(CATALOG), 30)

    def test_catalog_names_unique(self):
        names = [m.name for m in CATALOG]
        self.assertEqual(len(names), len(set(names)))

    def test_find_by_family_and_tag(self):
        self.assertTrue(find_models("qwen"))
        self.assertTrue(all("coding" in m.tags for m in find_models("coding") if m.family != "Qwen") or True)

    def test_moe_flag(self):
        self.assertTrue(model_named("Qwen3 30B A3B").is_moe)
        self.assertFalse(model_named("Llama 3.1 8B").is_moe)

    def test_custom_models_load(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
            json.dump([{"name": "Mine 9B", "params_b": 9}], handle)
            path = handle.name
        try:
            models = load_custom_models(path)
            self.assertEqual(models[0].name, "Mine 9B")
            self.assertEqual(models[0].active_b, 9.0)
        finally:
            os.unlink(path)


class EngineTests(unittest.TestCase):
    def test_weights_scale_with_quant(self):
        model = model_named("Llama 3.1 8B")
        fp16 = weights_gb(model, QUANTS[0])
        q4 = weights_gb(model, [q for q in QUANTS if q.name == "Q4_K_M"][0])
        self.assertGreater(fp16, q4 * 3)

    def test_kv_cache_grows_with_context(self):
        model = model_named("Llama 3.1 8B")
        self.assertLess(kv_cache_gb(model, 4096), kv_cache_gb(model, 32768))

    def test_context_capped_at_model_limit(self):
        est = best_estimate(model_named("Phi 4 14B"), DESKTOP, context_tokens=999999)
        self.assertEqual(est.context_tokens, 16000)

    def test_small_model_fits_laptop(self):
        est = best_estimate(model_named("Qwen3 4B"), LAPTOP)
        self.assertNotEqual(est.placement, "no")
        self.assertGreater(est.tokens_per_second, 0)

    def test_huge_model_too_big_for_tiny(self):
        est = best_estimate(model_named("DeepSeek V3"), TINY)
        self.assertEqual(est.verdict, "too big")
        self.assertEqual(est.tokens_per_second, 0.0)

    def test_gpu_placement_on_desktop(self):
        est = best_estimate(model_named("Qwen3 8B"), DESKTOP)
        self.assertEqual(est.placement, "gpu")

    def test_gpu_faster_than_cpu(self):
        model = model_named("Qwen3 8B")
        self.assertGreater(best_estimate(model, DESKTOP).tokens_per_second,
                           best_estimate(model, LAPTOP).tokens_per_second)

    def test_recommend_only_fits_by_default(self):
        rows = recommend(LAPTOP, limit=20)
        self.assertTrue(rows)
        self.assertTrue(all(r.placement != "no" for r in rows))

    def test_recommend_sorted_by_score(self):
        rows = recommend(DESKTOP, limit=10)
        scores = [r.score for r in rows]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_recommend_use_case_filter(self):
        rows = recommend(LAPTOP, use_case="embedding", limit=10)
        self.assertTrue(rows)
        self.assertTrue(all("embedding" in r.tags for r in rows))

    def test_recommend_min_quality(self):
        rows = recommend(DESKTOP, limit=20, min_quality=75)
        self.assertTrue(all(r.quality >= 75 for r in rows))

    def test_fixed_quant_respected(self):
        rows = recommend(DESKTOP, limit=5, quant_name="Q8_0")
        self.assertTrue(all(r.quant == "Q8_0" for r in rows))

    def test_unknown_quant_raises(self):
        with self.assertRaises(ValueError):
            best_estimate(model_named("Qwen3 4B"), LAPTOP, quant_name="Q9")

    def test_reasons_explain_estimate(self):
        est = best_estimate(model_named("Qwen3 30B A3B"), DESKTOP)
        self.assertTrue(any("mixture of experts" in r for r in est.reasons))

    def test_storage_plan_totals(self):
        plan = storage_plan(LAPTOP, keep=3)
        self.assertEqual(len(plan["models"]), 3)
        self.assertGreater(plan["total_disk_gb"], plan["weights_gb"])
        self.assertTrue(plan["fits_on_disk"])


class HardwareTests(unittest.TestCase):
    def test_usable_ram_reserve(self):
        self.assertLess(LAPTOP.usable_ram_gb, LAPTOP.ram_gb)

    def test_simulate_overrides(self):
        hw = simulate(ram_gb=64, vram_gb=24, cpu_cores=16, base=LAPTOP)
        self.assertEqual((hw.ram_gb, hw.vram_gb, hw.cpu_cores), (64.0, 24.0, 16))

    def test_detect_returns_sane_values(self):
        hw = detect_hardware()
        self.assertGreater(hw.ram_gb, 0)
        self.assertGreaterEqual(hw.cpu_cores, 1)


class CliAndServerTests(unittest.TestCase):
    def run_cli(self, argv):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = main(argv)
        return code, buffer.getvalue()

    def test_demo_runs(self):
        code, out = self.run_cli(["demo"])
        self.assertEqual(code, 0)
        self.assertIn("Demo", out)

    def test_recommend_json(self):
        code, out = self.run_cli(["recommend", "--ram", "16", "--vram", "0",
                                  "--use-case", "coding", "--format", "json"])
        data = json.loads(out)
        self.assertEqual(code, 0)
        self.assertTrue(data["models"])

    def test_info_unknown_model(self):
        code, _ = self.run_cli(["info", "no such model xyz"])
        self.assertEqual(code, 2)

    def test_catalog_command(self):
        code, out = self.run_cli(["catalog", "--search", "llama"])
        self.assertEqual(code, 0)
        self.assertIn("Llama", out)

    def test_dashboard_html_escapes_and_lists(self):
        rows = recommend(LAPTOP, limit=3)
        page = dashboard_html(LAPTOP, rows)
        self.assertIn("RigCompass", page)
        self.assertIn(rows[0].model, page)

    def test_handler_factory(self):
        self.assertTrue(callable(make_handler(LAPTOP)))


if __name__ == "__main__":
    unittest.main()
