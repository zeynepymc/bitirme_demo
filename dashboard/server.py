"""Lightweight offline-capable live web demo server for the 50-device FL-IoT Docker mesh.

Uses Python stdlib only (no FastAPI/Flask needed), serves static UI on http://localhost:8500,
loads REAL experiment JSON summaries from docs/demo_data/ & docs/docker_50_stats_summary.json,
and can trigger live 50-container Docker runs when containers are up.
"""
from __future__ import annotations

import json
import mimetypes
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from iot50.adaptive_scheduler import ResourceAwareScheduler

STATIC_DIR = Path(__file__).resolve().parent / "static"
DEMO_DATA_DIR = ROOT / "docs" / "demo_data"
DOCKER_STATS_PATH = ROOT / "docs" / "docker_50_stats_summary.json"
LIVE_PROGRESS_PATH = ROOT / "results" / "dashboard_live_progress.json"
LIVE_OUT_DIR = ROOT / "results" / "dashboard_live_run"

SCENARIO_META = [
    {"id": "clean", "label": "Temiz (%0)", "badge": "Docker 50"},
    {"id": "sign_flip_30", "label": "%30 Sign-Flip", "badge": "Savunma Açık vs Kapalı"},
    {"id": "sleeper_30", "label": "%30 Sleeper", "badge": "Asimetrik Güven + Karantina"},
    {"id": "sybil_30", "label": "%30 Sybil + Bütçe", "badge": "Düşük-Güven %20"},
    {"id": "cold_start_10", "label": "%10 Soğuk Başlangıç", "badge": "5 Yeni Cihaz"},
    {"id": "k_of_n_alarm", "label": "k-of-n Ortak Alarm", "badge": "TTL + Tekilleştirme"},
]

ALLOWED_LIVE_SCENARIOS = {
    "clean": ["--rounds", "5", "--attack-type", "none", "--attacker-ratio", "0.0"],
    "sign_flip_30": ["--rounds", "5", "--attack-type", "sign_flip", "--attacker-ratio", "0.30"],
    "alie_30": ["--rounds", "5", "--attack-type", "alie", "--attacker-ratio", "0.30"],
    "sleeper_30": ["--rounds", "8", "--attack-type", "sleeper", "--attacker-ratio", "0.30", "--sleeper-activate-round", "3"],
    "sybil_30": ["--rounds", "5", "--attack-type", "sybil", "--attacker-ratio", "0.30", "--low-trust-budget"],
}

DEFENSE_FLAGS = [
    "--cos-min", "0.00",
    "--clip-tau", "10.0",
    "--rel-tol", "0.05",
    "--combined-rel-tol", "0.05",
    "--quarantine-enter", "0.22",
    "--quarantine-exit", "0.27",
    "--alarm-k", "3",
]


class LiveRunManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._scenario: Optional[str] = None
        self._started_at: Optional[float] = None
        self._last_error: Optional[str] = None

    def is_running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def start(self, scenario_id: str) -> dict:
        if scenario_id not in ALLOWED_LIVE_SCENARIOS:
            return {"ok": False, "error": f"Desteklenmeyen senaryo: {scenario_id}"}
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return {"ok": False, "error": "Halihazırda çalışan bir canlı koşu var."}
            docker_ok = _query_docker_containers()["active_workers"]
            if docker_ok < 50:
                return {
                    "ok": False,
                    "error": f"Yalnız {docker_ok}/50 iot-dev container aktif. Önce bash scripts/run_jury_demo.sh ile 50 container'ı başlatın veya Replay modunu kullanın.",
                }
            LIVE_PROGRESS_PATH.parent.mkdir(parents=True, exist_ok=True)
            LIVE_OUT_DIR.mkdir(parents=True, exist_ok=True)
            if LIVE_PROGRESS_PATH.exists():
                LIVE_PROGRESS_PATH.unlink()
            cmd = [
                "docker", "compose", "run", "--rm", "--no-deps", "coordinator",
                "python", "-m", "iot50.cli", "run-docker-mesh",
                *ALLOWED_LIVE_SCENARIOS[scenario_id],
                *DEFENSE_FLAGS,
                "--progress-file", "/results/dashboard_live_progress.json",
                "--out", f"/results/dashboard_live_run/{scenario_id}",
            ]
            self._scenario = scenario_id
            self._started_at = time.time()
            self._last_error = None
            self._proc = subprocess.Popen(
                cmd,
                cwd=str(ROOT),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
            return {"ok": True, "scenario": scenario_id, "started_at": round(self._started_at, 2)}

    def state(self) -> dict:
        with self._lock:
            running = self._proc is not None and self._proc.poll() is None
            exit_code = None if (self._proc is None or running) else int(self._proc.returncode or 0)
            if self._proc is not None and not running and exit_code not in (0, None) and self._last_error is None:
                try:
                    err_txt = self._proc.stderr.read() if self._proc.stderr else ""
                    self._last_error = (err_txt or "Bilinmeyen hata")[-400:]
                except Exception:
                    self._last_error = "Çıkış kodu != 0"
            scenario = self._scenario
            started = self._started_at
            err = self._last_error

        progress = None
        if LIVE_PROGRESS_PATH.exists():
            try:
                progress = json.loads(LIVE_PROGRESS_PATH.read_text(encoding="utf-8"))
            except Exception:
                progress = None

        return {
            "running": running,
            "scenario": scenario,
            "started_at": round(started, 2) if started else None,
            "exit_code": exit_code,
            "error": err,
            "progress": progress,
        }


LIVE_MGR = LiveRunManager()
STREAM_SCHED = ResourceAwareScheduler()


def _parse_mib(mem_str: str) -> float:
    raw = (mem_str or "").split("/")[0].strip()
    try:
        if raw.endswith("GiB"):
            return float(raw[:-3].strip()) * 1024.0
        if raw.endswith("MiB"):
            return float(raw[:-3].strip())
        if raw.endswith("KiB"):
            return float(raw[:-3].strip()) / 1024.0
        if raw.endswith("B"):
            return float(raw[:-1].strip()) / (1024.0 * 1024.0)
    except ValueError:
        return 0.0
    return 0.0


def _query_docker_containers() -> dict:
    try:
        ps = subprocess.run(
            ["docker", "ps", "--filter", "name=iot-dev-", "--format", "{{.Names}}"],
            capture_output=True, text=True, timeout=3.0, check=False,
        )
        names = [x.strip() for x in (ps.stdout or "").splitlines() if x.strip().startswith("iot-dev-")]
        if not names:
            return {"online": False, "active_workers": 0, "total_mem_mib": 0.0, "mean_mem_mib": 0.0, "per_container_mib": {}}
        st = subprocess.run(
            ["docker", "stats", "--no-stream", "--format", "{{.Name}}|{{.MemUsage}}|{{.CPUPerc}}"],
            capture_output=True, text=True, timeout=5.0, check=False,
        )
        per_c: Dict[str, dict] = {}
        mems: List[float] = []
        for line in (st.stdout or "").splitlines():
            parts = line.split("|")
            if len(parts) == 3 and parts[0].startswith("iot-dev-"):
                m = round(_parse_mib(parts[1]), 2)
                per_c[parts[0]] = {"mem_mib": m, "cpu": parts[2].strip()}
                mems.append(m)
        return {
            "online": len(names) > 0,
            "active_workers": len(names),
            "total_mem_mib": round(sum(mems), 1),
            "mean_mem_mib": round(sum(mems) / len(mems), 2) if mems else 0.0,
            "per_container_mib": per_c,
        }
    except Exception:
        return {"online": False, "active_workers": 0, "total_mem_mib": 0.0, "mean_mem_mib": 0.0, "per_container_mib": {}}


def _load_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def make_handler():
    class DashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def _send_bytes(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code: int, obj: dict) -> None:
            raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            self._send_bytes(code, raw, "application/json; charset=utf-8")

        def do_GET(self) -> None:
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                fp = STATIC_DIR / "index.html"
                if not fp.exists():
                    self._send_bytes(404, b"index.html not found", "text/plain")
                    return
                self._send_bytes(200, fp.read_bytes(), "text/html; charset=utf-8")
                return

            if path.startswith("/static/"):
                rel = path[len("/static/"):]
                if ".." in rel or rel.startswith("/"):
                    self._send_bytes(403, b"forbidden", "text/plain")
                    return
                fp = STATIC_DIR / rel
                if not fp.is_file():
                    self._send_bytes(404, b"not found", "text/plain")
                    return
                ctype, _ = mimetypes.guess_type(str(fp))
                self._send_bytes(200, fp.read_bytes(), ctype or "application/octet-stream")
                return

            if path == "/api/scenarios":
                docker_summary = _load_json(DOCKER_STATS_PATH)
                overview = _load_json(DEMO_DATA_DIR / "overview.json")
                available = []
                for sm in SCENARIO_META:
                    exists = (DEMO_DATA_DIR / f"{sm['id']}.json").exists()
                    available.append({**sm, "available": exists})
                self._send_json(200, {
                    "scenarios": available,
                    "docker_stats_ref": docker_summary.get("cgroup_stats") if docker_summary else None,
                    "overview": overview,
                })
                return

            if path.startswith("/api/scenario/"):
                sid = path[len("/api/scenario/"):].strip()
                valid = {m["id"] for m in SCENARIO_META}
                if sid not in valid:
                    self._send_json(404, {"error": f"Senaryo bulunamadı: {sid}"})
                    return
                data = _load_json(DEMO_DATA_DIR / f"{sid}.json")
                if data is None:
                    self._send_json(404, {"error": f"Veri dosyası henüz üretilmedi: {sid}.json"})
                    return
                self._send_json(200, data)
                return

            if path == "/api/docker/status":
                live_docker = _query_docker_containers()
                ref = _load_json(DOCKER_STATS_PATH)
                self._send_json(200, {
                    "live": live_docker,
                    "reference": ref.get("cgroup_stats") if ref else None,
                    "live_run": LIVE_MGR.state(),
                })
                return

            if path == "/api/live/state":
                self._send_json(200, LIVE_MGR.state())
                return

            if path == "/api/stream-state":
                self._send_json(200, STREAM_SCHED.snapshot())
                return

            extra_json_routes = {
                "/api/model-comparison": DEMO_DATA_DIR / "model_comparison_6way.json",
                "/api/false-rejection": DEMO_DATA_DIR / "false_rejection_analysis.json",
                "/api/load-matrix": DEMO_DATA_DIR / "load_matrix_30.json",
            }
            if path in extra_json_routes:
                data = _load_json(extra_json_routes[path])
                if data is None:
                    self._send_json(404, {"error": f"Veri dosyası henüz üretilmedi: {extra_json_routes[path].name}"})
                    return
                self._send_json(200, data)
                return

            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            path = self.path.split("?")[0]
            if path == "/api/live/start":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
                except Exception:
                    self._send_json(400, {"ok": False, "error": "Geçersiz JSON"})
                    return
                res = LIVE_MGR.start(str(body.get("scenario", "sleeper_30")))
                self._send_json(200 if res.get("ok") else 409, res)
                return

            if path == "/api/stream-state":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
                except Exception:
                    self._send_json(400, {"ok": False, "error": "Geçersiz JSON"})
                    return
                action = str(body.get("action", "inject_traffic"))
                if action == "pause_to_waiting":
                    self._send_json(200, STREAM_SCHED.pause_to_waiting())
                elif action == "inject_traffic":
                    self._send_json(200, STREAM_SCHED.inject_traffic_batch(
                        n_events=int(body.get("n_events", 8)),
                        n_peers=int(body.get("n_peers", 3)),
                        n_anomalies=int(body.get("n_anomalies", 1)),
                        trigger_stale_gossip=bool(body.get("trigger_stale_gossip", False)),
                    ))
                elif action == "reset":
                    self._send_json(200, STREAM_SCHED.reset())
                else:
                    self._send_json(400, {"ok": False, "error": f"Geçersiz action: {action}"})
                return

            self._send_json(404, {"error": "not_found"})

    return DashboardHandler


def main() -> int:
    host = os.environ.get("DASHBOARD_HOST", "0.0.0.0")
    port = int(os.environ.get("DASHBOARD_PORT", "8500"))
    srv = ThreadingHTTPServer((host, port), make_handler())
    print(f"FL-IoT 50-Device Live Demo Dashboard: http://localhost:{port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
