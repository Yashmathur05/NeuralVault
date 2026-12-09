# NeuralVault — Search Algorithms & Distance Metrics

NeuralVault implements three nearest-neighbor search indices and three distance metrics directly in Python.

---

## Distance Metrics (`app/core/distance_metrics.py`)

All metrics convert inputs to `numpy.float64` arrays:

1. **Euclidean Distance ($L_2$)** — `euclidean(a, b)`
   $$d_{\text{euclidean}}(a, b) = \sqrt{\sum_{i=1}^{d} (a_i - b_i)^2}$$
   Implemented via `np.sqrt(np.dot(diff, diff))`.

2. **Cosine Distance** — `cosine(a, b)`
   $$d_{\text{cosine}}(a, b) = 1 - \frac{a \cdot b}{\|a\|_2 \|b\|_2}$$
   - Guards against near-zero vectors: returns `1.0` if $\|a\|_2^2 < 10^{-9}$ or $\|b\|_2^2 < 10^{-9}$.
   - Clamps similarity to `[-1.0, 1.0]` before subtracting from `1.0` to prevent floating-point overshoot.

3. **Manhattan Distance ($L_1$)** — `manhattan(a, b)`
   $$d_{\text{manhattan}}(a, b) = \sum_{i=1}^{d} |a_i - b_i|$$
   Implemented via `np.sum(np.abs(va - vb))`.

---

## 1. Brute Force (`app/algorithms/brute_force.py`)

### Implementation Details
- Maintains an in-memory list `self.items: list[VectorItem]`.
- `knn(query, k, dist_fn)` computes `dist_fn(query, item.emb)` for every item, sorts by `(distance, id)`, and returns the first `k` tuples.
- `remove(item_id)` filters out the matching ID.

### Complexity
- **Insert**: $O(1)$
- **Delete**: $O(N)$
- **Search**: $O(N \cdot d + N \log N)$ where $N$ is vector count and $d$ is dimensionality.
- **Guarantee**: 100% exact nearest neighbors for any metric.

---

## 2. KD-Tree (`app/algorithms/kd_tree.py`)

### Implementation Details
- Binary space-partitioning tree where each `KDNode` splits along `axis = depth % dims`.
- `insert(item)` traverses left if `item.emb[axis] < node.item.emb[axis]` else right.
- `knn(query, k, dist_fn)` maintains a bounded max-heap of size `k` (using `(-dist, -id, id)` tuples):
  1. Evaluates the current node and updates the max-heap.
  2. Recurses into the `closer` branch first based on `diff = query[axis] - node.item.emb[axis]`.
  3. Recurses into the `farther` branch only if `len(heap) < k` or `abs(diff) < worst_distance`.
- `remove` in `VectorStore` triggers `KDTree.rebuild(items)` from the remaining items (preserving the original C++ deletion strategy).

### Complexity
- **Insert**: $O(\log N)$ average, $O(N)$ worst-case on skewed insertion order.
- **Delete (via rebuild)**: $O(N \log N)$ average.
- **Search**: $O(\log N)$ average in low dimensions; degrades toward $O(N)$ as dimensionality increases (curse of dimensionality).
- **Metric Note**: Coordinate slab pruning (`abs(diff) < worst_distance`) is an exact lower bound for Euclidean and Manhattan distances; for Cosine distance on unnormalized vectors, it acts as a heuristic matching the original C++ implementation.

---

## 3. HNSW — Hierarchical Navigable Small World (`app/algorithms/hnsw.py`)

### Configuration Defaults (`app/config.py`)
- `M = 16` (max neighbors per node on upper layers)
- `M0 = 2 * M = 32` (max neighbors per node on layer 0)
- `ef_construction = 200` (beam width during insertion)
- `ef_search = 50` (minimum beam width during query search)
- `seed = 42` (`random.Random(42)` for reproducible layer assignment)

### Implementation Details
- **Random Level Assignment (`_rand_level`)**:
  $$\text{level} = \left\lfloor -\ln(u) \cdot \frac{1}{\ln(M)} \right\rfloor, \quad u \sim \text{Uniform}(10^{-12}, 1.0)$$
- **Single-Layer Beam Search (`_search_layer`)**:
  - Uses a min-heap `cands` for closest unexplored candidates and a max-heap `found` (capped at `ef`) for best discovered nodes, tracked with a `visited` set.
  - Stops early when the closest remaining candidate distance exceeds the worst distance in `found` (once `len(found) >= ef`).
- **Node Insertion (`insert`)**:
  1. **Phase 1 (Greedy Upper-Layer Descent)**: Starting from `entry_pt` at `top_layer` down to `level + 1`, runs `_search_layer(..., ef=1)` to locate the closest entry point.
  2. **Phase 2 (Layer-by-Layer Construction)**: From `min(top_layer, level)` down to `0`, runs `_search_layer(..., ef=ef_construction)`, selects up to `max_m` (`M0` on layer 0, `M` above) neighbors via `_select_neighbors`, adds bidirectional links, and invokes `_prune_neighbors` whenever a neighbor's degree exceeds `max_m`.
  3. Promotes `top_layer` and `entry_pt` if `level > top_layer`.
- **Query Search (`knn`)**:
  - Greedily descends from `top_layer` down to layer `1` (`ef = 1`), then runs `_search_layer` on layer `0` with `max(ef, k)` and returns the top `k` results.
- **Node Deletion (`remove`)**:
  - Removes the node from `self.graph` and strips its ID from every neighbor's adjacency lists across all layers.
  - If the deleted `entry_pt` was removed, promotes the remaining node with the highest `max_layer` (or resets `entry_pt = -1, top_layer = -1` if empty).
- **Graph Telemetry (`get_info`)**:
  - Computes `topLayer`, `nodeCount`, `m`, `efConstruction`, `efSearch`, `nodesPerLayer`, `edgesPerLayer`, `nodes`, and unique undirected `edges` (`src < dst`).

### Complexity
- **Insert**: $O(\log N)$ expected graph traversal per insertion.
- **Search**: $O(\log N)$ expected query complexity; approximate nearest neighbors with high recall controlled by `ef_construction` and `ef_search`.
- **Delete**: $O(N \cdot L)$ in the current adjacency scan across graph nodes.

---

## Comparison Summary

| Algorithm | Search Type | Avg. Search Complexity | Exactness | Best Use Case |
|---|---|---|---|---|
| **Brute Force** | Linear scan | $O(N \cdot d)$ | Exact | Small datasets or ground-truth baseline |
| **KD-Tree** | Axis-aligned tree | $O(\log N)$ (low $d$) | Exact ($L_1, L_2$) | Low-dimensional spatial data |
| **HNSW** | Multilayer proximity graph | $O(\log N)$ | Approximate | High-dimensional embeddings (e.g., 768D RAG chunks) |
