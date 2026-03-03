# Topology-first drift detection example

This example demonstrates the specific failure mode behind "Your KS test is lying to you."

It constructs two 768-dimensional embedding windows:

- `reference`: paired dimensions have strong positive dependence
- `topology_drift`: paired dimensions flip to strong negative dependence

Every individual coordinate still has the same marginal `N(0, 1)` distribution in both windows, so running a separate Kolmogorov-Smirnov test on each dimension mostly sees nothing. The drift lives in the geometry, not in the marginals.

The script then builds a pooled cosine `k`-nearest-neighbor graph over `reference + current` and reports topology metrics:

- `cross_window_edge_ratio`: how often edges connect reference to current
- `same_window_neighbor_ratio`: how label-assortative local neighborhoods are
- `component_count`: whether the graph splits
- `largest_component_ratio`: how much of the graph stays mutually reachable
- `laplacian_spectral_entropy`: how spread the graph spectrum is
- `fragmentation_eigengap`: the gap immediately after the zero-eigenvalue multiplicity

## Setup

```bash
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt
```

## Run the CLI example

```bash
./.venv/bin/python topology_drift_example.py
```

## Run the dashboard app

```bash
./.venv/bin/python dashboard_server.py --port 8091
```

Open `http://127.0.0.1:8091`.

Click `Simulate Inference Traffic` to stream batches from the topology-drifted window. The dashboard overlays that live stream against a mean-shift control:

- the live traffic comes from the topology-drifted window
- the amber control lines come from a classic mean-shift window
- scalar metrics stay relatively quiet for topology drift
- graph metrics show the pooled embedding manifold fragmenting

The key visual is the mismatch:

- `KS reject ratio` remains near the false-positive floor
- `mean L2 distance` is much smaller than the mean-shift control
- `cross-window edge ratio` collapses
- `connected components` jumps above `1`
- the 2D pooled projection separates into baseline/current regions

## Typical result

You should see a contrast like this:

- `mean_shift`: KS rejects many dimensions and the graph also becomes assortative
- `topology_drift`: KS reject ratio stays near the nominal false-positive rate, but the pooled graph splits into two components and cross-window edges collapse toward zero

On the default seed used here, the topology-drift case produces numbers in this range:

- `reject_ratio`: about `0.008`
- `component_count`: `2`
- `largest_component_ratio`: `0.5`
- `cross_window_edge_ratio`: `0.0`
- `same_window_neighbor_ratio`: `1.0`

That is the point: marginal monitoring says "all clear" while the neighborhood structure says the two windows no longer inhabit the same semantic manifold.

## Notes

- This is a synthetic demonstration, not a claim that raw kNN topology is sufficient by itself in production.
- The example uses a pooled graph because drift is about how the current window relates to the baseline, not just about internal structure inside one window.
- If you want a closer RAG analogy, replace the synthetic generator with real sentence embeddings and compute the same graph statistics on a rolling baseline/current split.
