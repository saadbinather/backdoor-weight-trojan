#!/usr/bin/env python3
"""Run the offline dashboard API: python scripts/local_api.py"""
from __future__ import annotations
import json
from urllib.parse import urlparse, parse_qs
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trojan_neuron_scan.api import AuditService

service = AuditService()

class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, payload: dict):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "http://localhost:3000")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers(); self.wfile.write(body)

    def do_OPTIONS(self): self._send(204, {})
    def do_GET(self):
        try:
            if self.path == "/health": return self._send(200, {"status": "ok", "scope": "offline_defensive_audit"})
            if self.path == "/api/v1/summary": return self._send(200, service.summary())
            if urlparse(self.path).path == "/api/v1/qwen/neurons": return self._send(200, service.qwen_neurons(int(parse_qs(urlparse(self.path).query).get("bins", [128])[0])))
            if self.path == "/api/v1/toy/weights": return self._send(200, service.toy_weights())
            if self.path == "/api/v1/reports": return self._send(200, service.reports())
            if self.path == "/api/v1/forensics": return self._send(200, service.forensics())
            if self.path == "/api/v1/incident/cases": return self._send(200, service.incident_cases())
            self._send(404, {"error": "not_found"})
        except Exception as exc: self._send(500, {"error": str(exc)})

    def do_POST(self):
        try:
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
            if self.path == "/api/v1/toy/mode": return self._send(200, service.set_mode(data.get("mode", "")))
            if self.path == "/api/v1/toy/reset": return self._send(200, service.reset())
            if self.path == "/api/v1/toy/evaluate": return self._send(200, service.evaluate(str(data.get("prompt", ""))))
            if self.path == "/api/v1/qwen/infer": return self._send(200, service.qwen_infer(str(data.get("prompt", ""))))
            if self.path == "/api/v1/incident/investigate": return self._send(200, service.investigate(str(data.get("case_id", "")), bool(data.get("reveal", False))))
            self._send(404, {"error": "not_found"})
        except (ValueError, KeyError) as exc: self._send(400, {"error": str(exc)})
        except Exception as exc: self._send(500, {"error": str(exc)})

    def log_message(self, *_): pass

if __name__ == "__main__":
    print("Lazarus-Lite API listening on http://127.0.0.1:8000")
    ThreadingHTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
