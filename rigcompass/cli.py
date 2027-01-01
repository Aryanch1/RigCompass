"""Command line interface for RigCompass."""
import argparse
import json
import sys

from .catalog import CATALOG, USE_CASES, find_models, load_custom_models
from .engine import QUANTS, best_estimate, estimate, recommend, storage_plan
from .hardware import Hardware, detect_hardware, simulate
from .server import serve


def _hardware_args(parser):
    parser.add_argument("--ram", type=float, help="simulate system RAM in GB")
    parser.add_argument("--vram", type=float, help="simulate GPU VRAM in GB")
    parser.add_argument("--cores", type=int, help="simulate CPU core count")
    parser.add_argument("--context", type=int, default=8192, help="context tokens to plan for")
    parser.add_argument("--custom", help="JSON file with extra models")


def _resolve(args):
    hw = simulate(ram_gb=getattr(args, "ram", None), vram_gb=getattr(args, "vram", None),
                  cpu_cores=getattr(args, "cores", None))
    catalog = list(CATALOG)
    if getattr(args, "custom", None):
        catalog += load_custom_models(args.custom)
    return hw, catalog


def _print_rows(rows, hw):
    print("Hardware: %.1f GB RAM (%.1f usable), %.1f GB VRAM, %d cores%s" % (
        hw.ram_gb, hw.usable_ram_gb, hw.vram_gb, hw.cpu_cores,
        (" " + hw.gpu_name) if hw.gpu_name else ""))
    print("%-28s %-7s %8s %-12s %8s %6s" % ("Model", "Quant", "Total", "Verdict", "Tok/s", "Score"))
    for row in rows:
        print("%-28s %-7s %7.2fG %-12s %8.1f %6.1f" % (
            row.model[:28], row.quant, row.total_gb, row.verdict,
            row.tokens_per_second, row.score))
    if not rows:
        print("No model fits. Try more RAM, a smaller context, or --show-all.")


def _markdown(rows, hw):
    lines = ["# RigCompass recommendations", "",
             "Hardware: %.1f GB RAM, %.1f GB VRAM, %d cores." % (hw.ram_gb, hw.vram_gb, hw.cpu_cores),
             "", "| Model | Quant | Total GB | Verdict | Tokens per second | Score |",
             "| --- | --- | ---: | --- | ---: | ---: |"]
    for row in rows:
        lines.append("| %s | %s | %.2f | %s | %.1f | %.1f |" % (
            row.model, row.quant, row.total_gb, row.verdict, row.tokens_per_second, row.score))
    lines += ["", "Estimates only. Check the model card before downloading."]
    return "\n".join(lines) + "\n"


def build_parser():
    parser = argparse.ArgumentParser(prog="rigcompass",
                                     description="Find which local models your hardware can run.")
    sub = parser.add_subparsers(dest="command")

    doctor = sub.add_parser("doctor", help="show detected hardware")
    _hardware_args(doctor)
    doctor.add_argument("--json", action="store_true")

    for name, help_text in (("recommend", "top models for this hardware"),
                            ("fit", "ranked fit table")):
        cmd = sub.add_parser(name, help=help_text)
        _hardware_args(cmd)
        cmd.add_argument("--use-case", choices=USE_CASES)
        cmd.add_argument("--limit", type=int, default=10)
        cmd.add_argument("--search")
        cmd.add_argument("--quant", choices=[q.name for q in QUANTS])
        cmd.add_argument("--min-quality", type=float, default=0)
        cmd.add_argument("--show-all", action="store_true", help="include models that do not fit")
        cmd.add_argument("--format", choices=("text", "json", "markdown"), default="text")
        cmd.add_argument("--output", help="write the report to this file")

    info = sub.add_parser("info", help="one model in detail")
    _hardware_args(info)
    info.add_argument("model")
    info.add_argument("--json", action="store_true")

    compare = sub.add_parser("compare", help="compare two or more models")
    _hardware_args(compare)
    compare.add_argument("models", nargs="+")

    storage = sub.add_parser("storage", help="disk needed to keep top models")
    _hardware_args(storage)
    storage.add_argument("--keep", type=int, default=3)
    storage.add_argument("--use-case", choices=USE_CASES)
    storage.add_argument("--json", action="store_true")

    catalog = sub.add_parser("catalog", help="list bundled models")
    catalog.add_argument("--search")
    catalog.add_argument("--json", action="store_true")

    server = sub.add_parser("serve", help="local dashboard and JSON API")
    _hardware_args(server)
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8787)

    sub.add_parser("demo", help="sample run on a 16 GB laptop with no GPU")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        args = parser.parse_args(["recommend"])

    if args.command == "demo":
        hw = Hardware(ram_gb=16, vram_gb=0, cpu_cores=8, cpu_name="sample laptop",
                      system="sample", disk_free_gb=120)
        rows = recommend(hw, use_case="coding", limit=8)
        print("Demo: 16 GB laptop, no GPU, coding picks")
        _print_rows(rows, hw)
        return 0

    if args.command == "catalog":
        models = find_models(args.search)
        if args.json:
            print(json.dumps([{"name": m.name, "family": m.family, "params_b": m.params_b,
                               "active_b": m.active_b, "context_k": m.context_k,
                               "quality": m.quality, "tags": list(m.tags)} for m in models], indent=2))
        else:
            for model in models:
                print("%-28s %7.2fB  %4dK context  %s" % (
                    model.name, model.params_b, model.context_k, ", ".join(model.tags)))
            print("%d models" % len(models))
        return 0

    hw, catalog = _resolve(args)

    if args.command == "doctor":
        if args.json:
            print(json.dumps(hw.to_dict(), indent=2))
        else:
            data = hw.to_dict()
            for key in ("system", "cpu_name", "cpu_cores", "ram_gb", "usable_ram_gb",
                        "gpu_name", "vram_gb", "usable_vram_gb", "disk_free_gb", "unified_memory"):
                print("%s: %s" % (key, data[key]))
        return 0

    if args.command in ("recommend", "fit"):
        rows = recommend(hw, args.context, args.use_case, limit=args.limit, catalog=catalog,
                         only_fits=not args.show_all, min_quality=args.min_quality,
                         search=args.search, quant_name=args.quant)
        if args.format == "json":
            text = json.dumps({"hardware": hw.to_dict(), "models": [r.to_dict() for r in rows]}, indent=2)
        elif args.format == "markdown":
            text = _markdown(rows, hw)
        else:
            text = None
        if args.output:
            with open(args.output, "w", encoding="utf-8") as handle:
                handle.write(text if text is not None else _markdown(rows, hw))
            print("Wrote %s" % args.output)
        elif text is not None:
            print(text)
        else:
            _print_rows(rows, hw)
        return 0

    if args.command == "info":
        matches = find_models(args.model, catalog)
        if not matches:
            print("No model matches %r. Try the catalog command." % args.model, file=sys.stderr)
            return 2
        model = matches[0]
        best = best_estimate(model, hw, args.context)
        options = [estimate(model, hw, q, args.context) for q in QUANTS]
        if args.json:
            print(json.dumps({"model": model.name, "best": best.to_dict(),
                              "quantizations": [o.to_dict() for o in options]}, indent=2))
        else:
            print("%s (%s) %.2fB params, %.2fB active, %dK context" % (
                model.name, model.family, model.params_b, model.active_b, model.context_k))
            if model.note:
                print(model.note)
            _print_rows(options, hw)
            print("Best pick: %s at %s, %s, score %.1f" % (
                model.name, best.quant, best.verdict, best.score))
            for reason in best.reasons:
                print("  " + reason)
        return 0

    if args.command == "compare":
        rows = []
        for query in args.models:
            matches = find_models(query, catalog)
            if not matches:
                print("No model matches %r" % query, file=sys.stderr)
                return 2
            rows.append(best_estimate(matches[0], hw, args.context))
        _print_rows(sorted(rows, key=lambda r: -r.score), hw)
        return 0

    if args.command == "storage":
        plan = storage_plan(hw, keep=args.keep, context_tokens=args.context,
                            use_case=args.use_case, catalog=catalog)
        if args.json:
            print(json.dumps(plan, indent=2))
        else:
            print("Keeping %d models needs %.2f GB on disk" % (args.keep, plan["total_disk_gb"]))
            print("Weights %.2f GB, download scratch %.2f GB, reserve %.2f GB" % (
                plan["weights_gb"], plan["download_scratch_gb"], plan["reserve_gb"]))
            for model in plan["models"]:
                print("  %s %s %.2f GB" % (model["model"], model["quant"], model["weights_gb"]))
            if plan["fits_on_disk"] is not None:
                print("Free disk %.1f GB: %s" % (plan["disk_free_gb"],
                                                 "enough" if plan["fits_on_disk"] else "not enough"))
        return 0

    if args.command == "serve":
        serve(hw, host=args.host, port=args.port, catalog=catalog)
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
