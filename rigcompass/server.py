"""Tiny local dashboard and JSON API. Standard library only."""
import html
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

from .engine import recommend


def dashboard_html(hw, rows):
    body = []
    for row in rows:
        body.append(
            "<tr><td>%s</td><td>%s</td><td>%.2f GB</td><td>%s</td>"
            "<td>%.1f</td><td>%.1f</td></tr>" % (
                html.escape(row.model), html.escape(row.quant), row.total_gb,
                html.escape(row.verdict), row.tokens_per_second, row.score))
    return """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>RigCompass</title>
<style>body{font-family:system-ui,sans-serif;margin:2rem;background:#0f172a;color:#e2e8f0}
table{border-collapse:collapse;width:100%%}td,th{padding:.5rem;border-bottom:1px solid #334155;text-align:left}
h1{margin-bottom:.25rem}.sub{color:#94a3b8}</style></head>
<body><h1>RigCompass</h1>
<p class="sub">%.1f GB RAM, %.1f GB VRAM, %d cores. Estimates only, check the model card before downloading.</p>
<table><tr><th>Model</th><th>Quant</th><th>Total</th><th>Verdict</th><th>Tokens per second</th><th>Score</th></tr>
%s</table></body></html>""" % (hw.ram_gb, hw.vram_gb, hw.cpu_cores, "".join(body))


def make_handler(hw, catalog=None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, body, content_type):
            payload = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            parsed = urlparse(self.path)
            query = parse_qs(parsed.query)
            use_case = query.get("use_case", [None])[0]
            try:
                limit = int(query.get("limit", ["10"])[0])
                context = int(query.get("context", ["8192"])[0])
            except ValueError:
                self._send(400, json.dumps({"error": "limit and context must be numbers"}),
                           "application/json")
                return
            if parsed.path == "/health":
                self._send(200, json.dumps({"status": "ok", "tool": "RigCompass"}),
                           "application/json")
            elif parsed.path == "/api/system":
                self._send(200, json.dumps(hw.to_dict()), "application/json")
            elif parsed.path in ("/api/models", "/api/recommend"):
                rows = recommend(hw, context, use_case, limit=limit, catalog=catalog)
                self._send(200, json.dumps({"hardware": hw.to_dict(),
                                            "models": [r.to_dict() for r in rows]}),
                           "application/json")
            elif parsed.path == "/":
                rows = recommend(hw, context, use_case, limit=limit, catalog=catalog)
                self._send(200, dashboard_html(hw, rows), "text/html; charset=utf-8")
            else:
                self._send(404, json.dumps({"error": "not found"}), "application/json")

    return Handler


def serve(hw, host="127.0.0.1", port=8787, catalog=None):
    server = HTTPServer((host, port), make_handler(hw, catalog))
    print("RigCompass dashboard at http://%s:%d" % (host, port))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
