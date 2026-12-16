"""HTTP API & static web server for the AI Smart Rainwater Harvesting Dashboard."""

from __future__ import annotations

import json
import mimetypes
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

from backend.simulator import RainwaterSimulationService

ROOT_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = ROOT_DIR / "frontend"
SERVICE = RainwaterSimulationService()


class RainwaterRequestHandler(BaseHTTPRequestHandler):
    server_version = "SmartRainwaterAI/1.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep console logs clean while preserving request status visibility
        print(f"[HTTP] {self.address_string()} - {format % args}")

    def _send_json(self, status: HTTPStatus, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        if not raw:
            return {}
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]

        if path == "/api/health":
            self._send_json(HTTPStatus.OK, {"status": "ok", "service": "smart-rainwater-ai"})
            return

        if path == "/api/model-metrics":
            climate = "temperate"
            if "?" in self.path:
                query = self.path.split("?", 1)[1]
                for pair in query.split("&"):
                    if pair.startswith("climate="):
                        climate = pair.split("=", 1)[1] or "temperate"
            try:
                metrics = SERVICE.get_metrics(climate=climate)
                self._send_json(HTTPStatus.OK, metrics.to_dict())
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        # Serve static frontend files
        rel_path = "index.html" if path == "/" else path.lstrip("/")
        target = (FRONTEND_DIR / rel_path).resolve()
        if not str(target).startswith(str(FRONTEND_DIR.resolve())) or not target.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return

        content_type, _ = mimetypes.guess_type(str(target))
        data = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        try:
            body = self._read_json_body()
        except json.JSONDecodeError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON payload"})
            return

        if path == "/api/simulate":
            try:
                result = SERVICE.run_simulation(body)
                self._send_json(HTTPStatus.OK, result)
            except (ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        if path == "/api/train":
            climate = str(body.get("climate", "temperate"))
            seed = int(body.get("seed", 42))
            try:
                model = SERVICE.get_or_train_model(climate=climate, force_retrain=True, seed=seed)
                assert model.metrics is not None
                self._send_json(HTTPStatus.OK, model.metrics.to_dict())
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found"})


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    # Pre-warm default temperate model on startup
    SERVICE.get_or_train_model("temperate")
    return ThreadingHTTPServer((host, port), RainwaterRequestHandler)


def main() -> None:
    default_host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    host = os.environ.get("RAINWATER_HOST", default_host)
    port = int(os.environ.get("PORT") or os.environ.get("RAINWATER_PORT", "8765"))
    server = create_server(host=host, port=port)
    print(f"Smart Rainwater AI Dashboard running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
