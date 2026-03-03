#!/usr/bin/env python3
"""Demonstrate why per-dimension KS misses topology drift in embeddings."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class KsSummary:
    reject_ratio: float
    min_p_value: float
    median_p_value: float
    mean_statistic: float
    max_statistic: float


@dataclass
class GraphSummary:
    cross_window_edge_ratio: float
    same_window_neighbor_ratio: float
    component_count: int
    largest_component_ratio: float
    laplacian_spectral_entropy: float
    fragmentation_eigengap: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Show that univariate KS can miss high-dimensional embedding drift "
            "while graph topology metrics detect it."
        )
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--samples", type=int, default=180)
    parser.add_argument("--dims", type=int, default=768)
    parser.add_argument("--neighbors", type=int, default=12)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument(
        "--scenario",
        choices=("all", "mean_shift", "topology_drift"),
        default="all",
        help="Run only one drift scenario or both.",
    )
    return parser.parse_args()


def two_sample_ks(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Return two-sample KS statistic with an asymptotic p-value approximation."""
    x_sorted = np.sort(x)
    y_sorted = np.sort(y)
    values = np.concatenate([x_sorted, y_sorted])
    cdf_x = np.searchsorted(x_sorted, values, side="right") / x_sorted.size
    cdf_y = np.searchsorted(y_sorted, values, side="right") / y_sorted.size
    statistic = float(np.max(np.abs(cdf_x - cdf_y)))

    n = x_sorted.size
    m = y_sorted.size
    en = math.sqrt(n * m / (n + m))
    lam = (en + 0.12 + 0.11 / en) * statistic
    if lam <= 0.0:
        return statistic, 1.0

    total = 0.0
    for k in range(1, 101):
        total += (-1) ** (k - 1) * math.exp(-2.0 * (lam**2) * (k**2))
    p_value = max(0.0, min(1.0, 2.0 * total))
    return statistic, p_value


def summarize_ks(reference: np.ndarray, current: np.ndarray, alpha: float) -> KsSummary:
    stats = np.empty(reference.shape[1], dtype=float)
    p_values = np.empty(reference.shape[1], dtype=float)
    for dim in range(reference.shape[1]):
        stat, p_value = two_sample_ks(reference[:, dim], current[:, dim])
        stats[dim] = stat
        p_values[dim] = p_value

    return KsSummary(
        reject_ratio=float(np.mean(p_values < alpha)),
        min_p_value=float(np.min(p_values)),
        median_p_value=float(np.median(p_values)),
        mean_statistic=float(np.mean(stats)),
        max_statistic=float(np.max(stats)),
    )


def block_correlation_samples(
    rng: np.random.Generator,
    n_samples: int,
    dims: int,
    correlation: float,
) -> np.ndarray:
    """Generate high-dimensional samples with identical marginals and tuned dependence."""
    if dims % 2 != 0:
        raise ValueError("dims must be even for the paired-correlation generator")

    pairs = dims // 2
    base = rng.normal(size=(n_samples, pairs, 2))
    x = base[:, :, 0]
    noise = base[:, :, 1]
    y = correlation * x + math.sqrt(1.0 - correlation**2) * noise

    samples = np.empty((n_samples, dims), dtype=float)
    samples[:, 0::2] = x
    samples[:, 1::2] = y
    return samples


def mean_shift_samples(
    rng: np.random.Generator,
    n_samples: int,
    dims: int,
    shift: float = 0.35,
) -> np.ndarray:
    return rng.normal(loc=shift, scale=1.0, size=(n_samples, dims))


def knn_adjacency(points: np.ndarray, neighbors: int) -> np.ndarray:
    similarity = points @ points.T
    norms = np.linalg.norm(points, axis=1, keepdims=True)
    similarity = similarity / np.clip(norms @ norms.T, 1e-12, None)
    np.fill_diagonal(similarity, -np.inf)
    knn_idx = np.argpartition(similarity, -neighbors, axis=1)[:, -neighbors:]

    adjacency = np.zeros((points.shape[0], points.shape[0]), dtype=float)
    rows = np.repeat(np.arange(points.shape[0]), neighbors)
    adjacency[rows, knn_idx.reshape(-1)] = 1.0
    adjacency = np.maximum(adjacency, adjacency.T)
    return adjacency


def connected_components(adjacency: np.ndarray) -> list[int]:
    n = adjacency.shape[0]
    seen = np.zeros(n, dtype=bool)
    sizes: list[int] = []

    for start in range(n):
        if seen[start]:
            continue
        stack = [start]
        seen[start] = True
        size = 0
        while stack:
            node = stack.pop()
            size += 1
            neighbors = np.flatnonzero(adjacency[node] > 0)
            for nxt in neighbors:
                if not seen[nxt]:
                    seen[nxt] = True
                    stack.append(int(nxt))
        sizes.append(size)
    return sizes


def graph_metrics(reference: np.ndarray, current: np.ndarray, neighbors: int) -> GraphSummary:
    combined = np.vstack([reference, current])
    labels = np.concatenate(
        [np.zeros(reference.shape[0], dtype=int), np.ones(current.shape[0], dtype=int)]
    )
    adjacency = knn_adjacency(combined, neighbors=neighbors)
    degree = adjacency.sum(axis=1)
    edges = np.transpose(np.nonzero(np.triu(adjacency, k=1)))
    same_window = labels[edges[:, 0]] == labels[edges[:, 1]]
    cross_window_edge_ratio = float(np.mean(~same_window))

    same_window_neighbor_ratio = float(
        np.mean(
            [
                np.mean(labels[np.flatnonzero(adjacency[i] > 0)] == labels[i])
                for i in range(adjacency.shape[0])
            ]
        )
    )

    components = connected_components(adjacency)
    laplacian = np.diag(degree) - adjacency
    eigenvalues = np.linalg.eigvalsh(laplacian)
    nonzero = np.clip(eigenvalues[eigenvalues > 1e-12], 1e-12, None)
    normalized = nonzero / np.sum(nonzero)
    spectral_entropy = float(-np.sum(normalized * np.log(normalized)) / np.log(nonzero.size))
    zero_count = int(np.sum(eigenvalues <= 1e-9))
    fragmentation_eigengap = (
        float(eigenvalues[zero_count] - eigenvalues[zero_count - 1])
        if zero_count < eigenvalues.size
        else 0.0
    )

    return GraphSummary(
        cross_window_edge_ratio=cross_window_edge_ratio,
        same_window_neighbor_ratio=same_window_neighbor_ratio,
        component_count=len(components),
        largest_component_ratio=float(max(components) / adjacency.shape[0]),
        laplacian_spectral_entropy=spectral_entropy,
        fragmentation_eigengap=fragmentation_eigengap,
    )


def print_report(name: str, ks: KsSummary, graph: GraphSummary) -> None:
    print(f"\n== {name} ==")
    print("[ks]")
    print(json.dumps(asdict(ks), indent=2, sort_keys=True))
    print("[graph]")
    print(json.dumps(asdict(graph), indent=2, sort_keys=True))


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    reference = block_correlation_samples(rng, args.samples, args.dims, correlation=0.97)

    scenarios: list[tuple[str, np.ndarray]] = []
    if args.scenario in ("all", "mean_shift"):
        scenarios.append(
            (
                "mean_shift",
                mean_shift_samples(
                    rng,
                    n_samples=args.samples,
                    dims=args.dims,
                    shift=0.35,
                ),
            )
        )
    if args.scenario in ("all", "topology_drift"):
        scenarios.append(
            (
                "topology_drift",
                block_correlation_samples(
                    rng,
                    args.samples,
                    args.dims,
                    correlation=-0.97,
                ),
            )
        )

    print(
        "Reference embeddings use paired dimensions with strong positive dependence. "
        "The topology-drift window flips that dependence while preserving every "
        "individual dimension's marginal N(0, 1) distribution."
    )
    print(
        f"seed={args.seed} samples={args.samples} dims={args.dims} "
        f"neighbors={args.neighbors} alpha={args.alpha}"
    )

    for name, current in scenarios:
        ks = summarize_ks(reference, current, alpha=args.alpha)
        graph = graph_metrics(reference, current, neighbors=args.neighbors)
        print_report(name, ks, graph)

    if args.scenario == "all":
        print(
            "\nInterpretation: mean shift trips both detectors. "
            "Topology drift keeps KS mostly silent because marginals are unchanged, "
            "but the pooled kNN graph becomes label-assortative and less integrated."
        )


if __name__ == "__main__":
    main()
