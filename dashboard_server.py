#!/usr/bin/env python3
"""Serve a small dashboard that contrasts mean drift vs topology drift."""

from __future__ import annotations

import argparse
import json
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from topology_drift_example import (
    block_correlation_samples,
    graph_metrics,
    mean_shift_samples,
    summarize_ks,
)


ROOT = Path(__file__).resolve().parent
DASHBOARD_DIR = ROOT / "dashboard"


def mean_l2_distance(reference: np.ndarray, current: np.ndarray) -> float:
    return float(np.linalg.norm(reference.mean(axis=0) - current.mean(axis=0)))


def per_point_local_overlap(reference: np.ndarray, current: np.ndarray, neighbors: int) -> float:
    combined = np.vstack([reference, current])
    labels = np.concatenate(
        [np.zeros(reference.shape[0], dtype=int), np.ones(current.shape[0], dtype=int)]
    )
    similarity = combined @ combined.T
    norms = np.linalg.norm(combined, axis=1, keepdims=True)
    similarity = similarity / np.clip(norms @ norms.T, 1e-12, None)
    np.fill_diagonal(similarity, -np.inf)
    knn_idx = np.argpartition(similarity, -neighbors, axis=1)[:, -neighbors:]

    overlap = []
    for idx in range(combined.shape[0]):
        neighbor_labels = labels[knn_idx[idx]]
        overlap.append(float(np.mean(neighbor_labels != labels[idx])))
    return float(np.mean(overlap))


def project_points(reference: np.ndarray, current: np.ndarray, max_points: int = 80) -> dict[str, list[list[float]]]:
    ref_sample = reference[: max_points // 2]
    cur_sample = current[: max_points // 2]
    combined = np.vstack([ref_sample, cur_sample])
    centered = combined - combined.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    projection = centered @ vh[:2].T
    ref_coords = projection[: ref_sample.shape[0]]
    cur_coords = projection[ref_sample.shape[0] :]
    return {
        "reference": ref_coords.round(4).tolist(),
        "current": cur_coords.round(4).tolist(),
    }


def compute_snapshot(
    reference: np.ndarray,
    current: np.ndarray,
    alpha: float,
    neighbors: int,
) -> dict[str, float | int]:
    ks = summarize_ks(reference, current, alpha=alpha)
    graph = graph_metrics(reference, current, neighbors=neighbors)

    return {
        "mean_l2": mean_l2_distance(reference, current),
        "ks_reject_ratio": ks.reject_ratio,
        "ks_median_p_value": ks.median_p_value,
        "ks_mean_statistic": ks.mean_statistic,
        "cross_window_edge_ratio": graph.cross_window_edge_ratio,
        "same_window_neighbor_ratio": graph.same_window_neighbor_ratio,
        "component_count": graph.component_count,
        "largest_component_ratio": graph.largest_component_ratio,
        "laplacian_spectral_entropy": graph.laplacian_spectral_entropy,
        "fragmentation_eigengap": graph.fragmentation_eigengap,
        "local_overlap_ratio": per_point_local_overlap(reference, current, neighbors),
    }


def build_series(
    reference_pool: np.ndarray,
    current_pool: np.ndarray,
    alpha: float,
    neighbors: int,
    batch_size: int,
) -> list[dict[str, float | int]]:
    series = []
    total = current_pool.shape[0]
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    for end in range(batch_size, total + 1, batch_size):
        reference = reference_pool[:end]
        current = current_pool[:end]
        snapshot = compute_snapshot(reference, current, alpha=alpha, neighbors=neighbors)
        snapshot["window_size"] = end
        snapshot["traffic"] = end * 24
        series.append(snapshot)
    if not series or series[-1]["window_size"] != total:
        reference = reference_pool[:total]
        current = current_pool[:total]
        snapshot = compute_snapshot(reference, current, alpha=alpha, neighbors=neighbors)
        snapshot["window_size"] = total
        snapshot["traffic"] = total * 24
        series.append(snapshot)
    return series


def narrative(latest: dict[str, float | int], baseline_latest: dict[str, float | int]) -> str:
    if int(latest["component_count"]) > 1 and float(latest["cross_window_edge_ratio"]) < 0.05:
        return (
            "The pooled kNN graph has fragmented. Marginal KS still looks mostly clean, "
            "but the current traffic no longer shares local neighborhoods with the baseline."
        )
    if float(latest["local_overlap_ratio"]) < float(baseline_latest["local_overlap_ratio"]):
        return (
            "Topology is degrading faster than mean drift metrics suggest. "
            "Neighborhood mixing is collapsing before scalar drift alarms fire."
        )
    return (
        "Traffic is still mixing with the reference window. Keep simulating more inference "
        "events to watch topology separate from mean-based monitoring."
    )


class SimulationStore:
    def __init__(self, seed: int, samples: int, dims: int, neighbors: int, alpha: float, batch_size: int):
        rng = np.random.default_rng(seed)
        self.reference_pool = block_correlation_samples(rng, samples, dims, correlation=0.97)
        self.topology_pool = block_correlation_samples(rng, samples, dims, correlation=-0.97)
        self.mean_shift_pool = mean_shift_samples(rng, samples, dims, shift=0.35)
        self.alpha = alpha
        self.neighbors = neighbors
        self.batch_size = batch_size
        self.control_series = build_series(
            self.reference_pool,
            self.mean_shift_pool,
            alpha=self.alpha,
            neighbors=self.neighbors,
            batch_size=self.batch_size,
        )
        self.sessions: dict[str, dict[str, float | int | list[dict[str, float | int]]]] = {}
        self.lock = threading.Lock()

    def start(self) -> str:
        session_id = uuid.uuid4().hex
        with self.lock:
            self.sessions[session_id] = {
                "started_at": time.time(),
                "last_index": -1,
                "history": [],
            }
        return session_id

    def status(self, session_id: str) -> dict[str, object]:
        with self.lock:
            if session_id not in self.sessions:
                raise KeyError(session_id)
            session = self.sessions[session_id]
            elapsed = time.time() - float(session["started_at"])
            latest_index = min(int(elapsed // 0.8), len(self.control_series) - 1)
            history = session["history"]
            while int(session["last_index"]) < latest_index:
                next_index = int(session["last_index"]) + 1
                end = int(self.control_series[next_index]["window_size"])
                reference = self.reference_pool[:end]
                current = self.topology_pool[:end]
                snapshot = compute_snapshot(reference, current, alpha=self.alpha, neighbors=self.neighbors)
                snapshot["window_size"] = end
                snapshot["traffic"] = end * 24
                history.append(snapshot)
                session["last_index"] = next_index

            latest = history[-1]
            projection = project_points(
                self.reference_pool[: int(latest["window_size"])],
                self.topology_pool[: int(latest["window_size"])],
            )

        return {
            "session_id": session_id,
            "done": int(session["last_index"]) >= len(self.control_series) - 1,
            "history": history,
            "control_series": self.control_series,
            "projection": projection,
            "headline": narrative(history[-1], self.control_series[len(history) - 1]),
            "latest": history[-1],
            "control_latest": self.control_series[len(history) - 1],
        }


class DashboardHandler(BaseHTTPRequestHandler):
    store: SimulationStore

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self.serve_file(DASHBOARD_DIR / "index.html", "text/html; charset=utf-8")
            return
        if parsed.path == "/app.js":
            self.serve_file(DASHBOARD_DIR / "app.js", "application/javascript; charset=utf-8")
            return
        if parsed.path == "/styles.css":
            self.serve_file(DASHBOARD_DIR / "styles.css", "text/css; charset=utf-8")
            return
        if parsed.path == "/api/status":
            query = parse_qs(parsed.query)
            session_id = query.get("session", [""])[0]
            if not session_id:
                self.send_error(HTTPStatus.BAD_REQUEST, "Missing session parameter")
                return
            try:
                payload = self.store.status(session_id)
            except KeyError:
                self.send_error(HTTPStatus.NOT_FOUND, "Unknown session")
                return
            self.send_json(payload)
            return

        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/start":
            session_id = self.store.start()
            self.send_json({"session_id": session_id})
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def serve_file(self, path: Path, content_type: str) -> None:
        body = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, payload: object) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args: object) -> None:
        return


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve the topology drift dashboard.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--samples", type=int, default=180)
    parser.add_argument("--dims", type=int, default=768)
    parser.add_argument("--neighbors", type=int, default=12)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=15)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    handler = DashboardHandler
    handler.store = SimulationStore(
        seed=args.seed,
        samples=args.samples,
        dims=args.dims,
        neighbors=args.neighbors,
        alpha=args.alpha,
        batch_size=args.batch_size,
    )
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"Serving topology dashboard on http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
