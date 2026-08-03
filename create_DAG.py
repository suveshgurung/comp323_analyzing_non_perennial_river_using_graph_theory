"""
Phase C — Graph Theory Framework (Durighetto et al. 2023, Equations 1-5)
==========================================================================
Builds the activation hierarchy DAG from the Xw/Xd matrices produced in
Phase B, reconstructs node states, and renders a paper-style hierarchy
diagram using a SERPENTINE GRID LAYOUT — spacing between nodes is
explicitly controlled (not left to a physics simulation), so bubbles
never overlap or "hug" each other regardless of how chain-like the
derived hierarchy turns out to be.

Pipeline
--------
  O  = Xw . Xd^T                      observation matrix        (Eq 1)
  A  = O / (O + O^T)                  normalized observation     (Eq 2)
  H  = break_cycles(A)                hierarchy DAG              (Eq 3)
  R  = transitive_closure(H)          reachability matrix
  Y  = R.Xw - R^T.Xd                  reconstructed states       (Eq 4)
  acc = sum(upper-tri O) / sum(O)     hierarchy accuracy         (Eq 5)

Input
-----
  mohana_matrices.npz   (from Phase B): Xw, Xd, node_ids, dates

Outputs
-------
  mohana_hierarchy.npz        H, R, Y, node_order, node_ids, dates, accuracy
  mohana_hierarchy_edges.csv  edge list of the DAG (for external tools)
  mohana_hierarchy_dag.png    hierarchy diagram (serpentine layout)
"""

import numpy as np
import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize

# ──────────────────────────────────────────────────────────────────────────
# 0. CONFIG
# ──────────────────────────────────────────────────────────────────────────
IN_NPZ  = './outputs/mohana_matrices.npz'
OUT_NPZ = './outputs/mohana_hierarchy.npz'
OUT_EDGES_CSV = './outputs/mohana_hierarchy_edges.csv'
OUT_PLOT = './outputs/mohana_hierarchy_dag.png'

# Layout spacing — increase these if bubbles still look tight for your data
ROW_LEN = 14     # clusters per row before wrapping to the next row
DX = 2.4         # horizontal spacing between adjacent clusters
DY = -3.2        # vertical spacing between rows


# ──────────────────────────────────────────────────────────────────────────
# 1. LOAD Xw / Xd FROM PHASE B
# ──────────────────────────────────────────────────────────────────────────
print('Loading matrices from Phase B...')
data = np.load(IN_NPZ, allow_pickle=True)
Xw = data['Xw'].astype(float)
Xd = data['Xd'].astype(float)
node_ids = list(data['node_ids'])
dates    = list(data['dates'])
n, nT = Xw.shape
print(f'  {n} nodes x {nT} dates loaded')
print(f'  Wet cells: {int(Xw.sum())} | Dry cells: {int(Xd.sum())}')


# ──────────────────────────────────────────────────────────────────────────
# 2. EQUATION 1 — Observation matrix O
# ──────────────────────────────────────────────────────────────────────────
O = Xw @ Xd.T
np.fill_diagonal(O, 0)
print(f'\nObservation matrix O built. Total informative pairs: {int(O.sum())}')


# ──────────────────────────────────────────────────────────────────────────
# 3. EQUATION 2 — Normalized observation matrix A
# ──────────────────────────────────────────────────────────────────────────
denom = O + O.T
with np.errstate(invalid='ignore', divide='ignore'):
    A = np.divide(O, denom, out=np.zeros_like(O, dtype=float), where=denom > 0)

n_pairs_observed = int((denom > 0).sum() / 2)
print(f'Node pairs with at least one informative observation: {n_pairs_observed} '
      f'out of {n*(n-1)//2} possible pairs')


# ──────────────────────────────────────────────────────────────────────────
# 4. EQUATION 3 — Break cycles to build the hierarchy DAG H
#    Eades-Lin-Smyth (1993) greedy heuristic for minimum weighted
#    feedback arc set.
# ──────────────────────────────────────────────────────────────────────────
print('\nBuilding hierarchy DAG (breaking cycles)...')

G = nx.DiGraph()
G.add_nodes_from(range(n))
for i in range(n):
    for j in range(n):
        if A[i, j] > 0:
            G.add_edge(i, j, weight=A[i, j])

def eades_ordering(graph):
    g = graph.copy()
    s1, s2 = [], []
    while g.number_of_nodes() > 0:
        sinks = [v for v in g.nodes if g.out_degree(v) == 0]
        while sinks:
            s2.insert(0, sinks[0])
            g.remove_node(sinks[0])
            sinks = [v for v in g.nodes if g.out_degree(v) == 0]
        sources = [v for v in g.nodes if g.in_degree(v) == 0]
        while sources:
            s1.append(sources[0])
            g.remove_node(sources[0])
            sources = [v for v in g.nodes if g.in_degree(v) == 0]
        if g.number_of_nodes() > 0:
            best_v, best_score = None, -np.inf
            for v in g.nodes:
                out_w = sum(d['weight'] for _, _, d in g.out_edges(v, data=True))
                in_w  = sum(d['weight'] for _, _, d in g.in_edges(v, data=True))
                score = out_w - in_w
                if score > best_score:
                    best_score, best_v = score, v
            s1.append(best_v)
            g.remove_node(best_v)
    return s1 + s2

order = eades_ordering(G)
position = {v: idx for idx, v in enumerate(order)}

H = np.zeros_like(A)
n_removed, weight_removed = 0, 0.0
for i, j, d in G.edges(data=True):
    if position[i] < position[j]:
        H[i, j] = d['weight']
    else:
        n_removed += 1
        weight_removed += d['weight']

n_kept = int((H > 0).sum())
print(f'  Edges kept: {n_kept} | Edges removed (cycle-breaking): {n_removed}')

Hg = nx.DiGraph()
Hg.add_nodes_from(range(n))
for i in range(n):
    for j in range(n):
        if H[i, j] > 0:
            Hg.add_edge(i, j)
assert nx.is_directed_acyclic_graph(Hg), 'H should be acyclic by construction'
print('  Verified: H is a valid DAG.')


# ──────────────────────────────────────────────────────────────────────────
# 5. REACHABILITY MATRIX R
# ──────────────────────────────────────────────────────────────────────────
print('\nComputing reachability matrix R (transitive closure)...')
Hg_closure = nx.transitive_closure(Hg, reflexive=False)
R = nx.to_numpy_array(Hg_closure, nodelist=range(n))
print(f'  R has {int(R.sum())} reachable (i -> j) pairs')


# ──────────────────────────────────────────────────────────────────────────
# 6. EQUATION 4 — Reconstructed states Y
# ──────────────────────────────────────────────────────────────────────────
Y = R @ Xw - R.T @ Xd
n_est_wet = int((Y > 0).sum())
n_est_dry = int((Y < 0).sum())
n_no_info = int((Y == 0).sum())
print(f'\nReconstructed state matrix Y ({n} x {nT}):')
print(f'  Estimated WET : {n_est_wet:,} | Estimated DRY: {n_est_dry:,} | '
      f'No info: {n_no_info:,} ({100*n_no_info/(n*nT):.1f}%)')

directly_observed = int((Xw + Xd).sum())
filled_in = n_est_wet + n_est_dry - directly_observed
print(f'  Directly observed cells: {directly_observed:,} | '
      f'Additional cells filled in by hierarchy: {max(filled_in,0):,}')


# ──────────────────────────────────────────────────────────────────────────
# 7. EQUATION 5 — Hierarchy accuracy
# ──────────────────────────────────────────────────────────────────────────
topo_order = list(nx.topological_sort(Hg))
O_reordered = O[np.ix_(topo_order, topo_order)]
upper_sum = np.triu(O_reordered, k=1).sum()
total_sum = O.sum()
accuracy = upper_sum / total_sum if total_sum > 0 else np.nan
print(f'\nHierarchy accuracy (Eq. 5): {accuracy:.4f} ({100*accuracy:.2f}%)')


# ──────────────────────────────────────────────────────────────────────────
# 8. ISOLATED NODES
# ──────────────────────────────────────────────────────────────────────────
degree_total = (H > 0).sum(axis=1) + (H > 0).sum(axis=0)
isolated = [node_ids[i] for i in range(n) if degree_total[i] == 0]
print(f'\nIsolated nodes (no hierarchy edges): {len(isolated)} / {n}')
if isolated:
    print('  ->', isolated[:15], '...' if len(isolated) > 15 else '')


# ──────────────────────────────────────────────────────────────────────────
# 9. SAVE RESULTS
# ──────────────────────────────────────────────────────────────────────────
rank = {node: i for i, node in enumerate(topo_order)}
node_order_ids = [node_ids[i] for i in topo_order]

np.savez(OUT_NPZ,
         H=H, R=R, Y=Y,
         node_ids=np.array(node_ids),
         node_order=np.array(node_order_ids),
         dates=np.array(dates),
         accuracy=accuracy,
         isolated_nodes=np.array(isolated))
print(f'\nSaved H, R, Y, hierarchy order, accuracy -> {OUT_NPZ}')

edge_rows = []
for i in range(n):
    for j in range(n):
        if H[i, j] > 0:
            edge_rows.append({'from_node': node_ids[i], 'to_node': node_ids[j],
                               'weight': H[i, j], 'from_rank': position[i],
                               'to_rank': position[j]})
pd.DataFrame(edge_rows).sort_values('from_rank').to_csv(OUT_EDGES_CSV, index=False)
print(f'Saved DAG edge list -> {OUT_EDGES_CSV}')


# ══════════════════════════════════════════════════════════════════════════
# 10. VISUALIZATION — paper-style bubbles on a SERPENTINE GRID
#     Spacing is set explicitly via DX/DY/ROW_LEN (config at top of file),
#     never left to a physics simulation — this guarantees bubbles stay
#     visibly separated regardless of how chain-like the DAG is.
# ══════════════════════════════════════════════════════════════════════════
print('\nBuilding hierarchy visualization...')

# 10a. Cluster genuinely tied nodes (paper: "nodes with similar properties
#      have been merged together to simplify visualization"). Two nodes are
#      tied if neither is reachable from the other in R.
clusters = []
current = [topo_order[0]]
for node in topo_order[1:]:
    if all(R[m, node] == 0 and R[node, m] == 0 for m in current):
        current.append(node)
    else:
        clusters.append(current)
        current = [node]
clusters.append(current)
print(f'  {n} nodes -> {len(clusters)} clusters '
      f'(largest tied group: {max(len(c) for c in clusters)} nodes)')

node_to_cluster = {}
for ci, members in enumerate(clusters):
    for m in members:
        node_to_cluster[m] = ci

Cg = nx.DiGraph()
Cg.add_nodes_from(range(len(clusters)))
for i, j in Hg.edges():
    ci, cj = node_to_cluster[i], node_to_cluster[j]
    if ci != cj:
        Cg.add_edge(ci, cj)
Cg_reduced = nx.transitive_reduction(Cg) if nx.is_directed_acyclic_graph(Cg) else Cg

cluster_order = list(nx.topological_sort(Cg_reduced))
cluster_index = {cid: idx for idx, cid in enumerate(cluster_order)}
m = len(cluster_order)
cluster_rank = {ci: np.mean([rank[mm] for mm in clusters[ci]])
                for ci in range(len(clusters))}

# 10b. Serpentine grid positions — FIXED spacing, guaranteed no overlap
pos = {}
for idx, cid in enumerate(cluster_order):
    row = idx // ROW_LEN
    col = idx % ROW_LEN
    if row % 2 == 1:
        col = ROW_LEN - 1 - col   # snake back on odd rows
    pos[cid] = (col * DX, row * DY)

# 10c. Bubble sizes — bounded range so a big tied-cluster doesn't dominate
sizes = [len(clusters[ci]) for ci in Cg_reduced.nodes]
max_size = max(sizes)
node_area = [700 + 900 * np.sqrt(s / max_size) for s in sizes]

blue_orange = LinearSegmentedColormap.from_list(
    'blue_orange', ['#2E75B6', '#D9D9D6', '#C55A11'])
norm = Normalize(vmin=0, vmax=n - 1)

fig, ax = plt.subplots(figsize=(26, max(10, 3.2 * (m // ROW_LEN + 1))))
fig.patch.set_facecolor('#F5F4F0')
ax.set_facecolor('#F5F4F0')

# Edges: straight if adjacent in the serpentine sequence, curved otherwise
# (curved = a real branch/merge jump, so it stays visually distinct)
for u, v in Cg_reduced.edges():
    x1, y1 = pos[u]
    x2, y2 = pos[v]
    rad = 0.0 if abs(cluster_index[u] - cluster_index[v]) == 1 else 0.3
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='-', color='#B0AFA8', lw=1.2,
                                 connectionstyle=f'arc3,rad={rad}'))

colors = [blue_orange(norm(cluster_rank[ci])) for ci in Cg_reduced.nodes]
xs = [pos[ci][0] for ci in Cg_reduced.nodes]
ys = [pos[ci][1] for ci in Cg_reduced.nodes]
ax.scatter(xs, ys, s=node_area, c=colors, edgecolors='white',
           linewidths=1.3, zorder=5)

for ci in Cg_reduced.nodes:
    members = clusters[ci]
    labels = [str(int(''.join(filter(str.isdigit, node_ids[mm])) or 0))
              for mm in members]
    x, y = pos[ci]
    text = ('\n'.join(labels) if len(labels) <= 3 else
            '\n'.join(' '.join(labels[k:k+3]) for k in range(0, len(labels), 3)))
    fontsize = 7.5 if len(labels) <= 3 else 6.5
    ax.text(x, y, text, ha='center', va='center', fontsize=fontsize,
            color='white', fontweight='bold', zorder=6)

# FIRST / LAST annotations
fx, fy = pos[cluster_order[0]]
lx, ly = pos[cluster_order[-1]]
ax.annotate('FIRST IN\nHIERARCHY', xy=(fx, fy), xytext=(fx - DX, fy + DY*0.4),
            fontsize=13, fontweight='bold', color='#333333', ha='center')
ax.annotate('LAST IN\nHIERARCHY', xy=(lx, ly), xytext=(lx + DX, ly - DY*0.4),
            fontsize=13, fontweight='bold', color='#333333', ha='center')

ax.set_title(f'Mohana River activation hierarchy — {n} nodes -> {m} clusters '
             f'(accuracy: {accuracy:.1%})', fontsize=13)
ax.axis('off')
ax.set_aspect('equal')
plt.tight_layout()
plt.savefig(OUT_PLOT, dpi=150, facecolor=fig.get_facecolor())
print(f'Saved -> {OUT_PLOT}')
