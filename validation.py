"""
Phase D — Validation
=====================
Phase C's accuracy (Eq. 5, ~96%) measures how well the hierarchy agrees
with the SAME data used to build it — a goodness-of-fit check, not proof
of predictive power. This script runs the real test: hide a random subset
of actual observations, rebuild the hierarchy WITHOUT them, then check
whether the framework correctly predicts the hidden values from the
observations it was still allowed to see.

This directly tests the paper's core claim: that a hierarchy built from
partial data can reconstruct the state of unobserved nodes.

Method
------
  1. Randomly select HOLDOUT_FRACTION of all real (node, date) observations
  2. Remove them from Xw/Xd -> Xw_train, Xd_train
  3. Rebuild O, A, H, R from scratch using ONLY the training observations
  4. Compute Y_train = R_train.Xw_train - R_train^T.Xd_train
  5. For every held-out cell, compare sign(Y_train) against the true,
     hidden state -> TP / TN / FP / FN
  6. Repeat N_REPEATS times with different random holdouts, report mean +/- std

Input : mohana_matrices.npz  (Xw, Xd, node_ids, dates — from Phase B)
Output: console report + mohana_validation_results.csv
"""

import numpy as np
import networkx as nx
import pandas as pd

IN_NPZ = './outputs/mohana_matrices.npz'
OUT_CSV = './outputs/mohana_validation_results.csv'

HOLDOUT_FRACTION = 0.30   # fraction of real observations to hide per run
N_REPEATS = 5             # repeat with different random holdouts for robustness
RANDOM_SEED = 42


# ──────────────────────────────────────────────────────────────────────────
# Reusable: build the full hierarchy pipeline from a given Xw/Xd
# ──────────────────────────────────────────────────────────────────────────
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


def build_hierarchy(Xw, Xd, n):
    """Runs Equations 1-4 on a given Xw/Xd pair. Returns R (reachability)."""
    O = Xw @ Xd.T
    np.fill_diagonal(O, 0)

    denom = O + O.T
    with np.errstate(invalid='ignore', divide='ignore'):
        A = np.divide(O, denom, out=np.zeros_like(O, dtype=float), where=denom > 0)

    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    for i in range(n):
        for j in range(n):
            if A[i, j] > 0:
                G.add_edge(i, j, weight=A[i, j])

    order = eades_ordering(G)
    position = {v: idx for idx, v in enumerate(order)}

    H = np.zeros_like(A)
    for i, j, d in G.edges(data=True):
        if position[i] < position[j]:
            H[i, j] = d['weight']

    Hg = nx.DiGraph()
    Hg.add_nodes_from(range(n))
    for i in range(n):
        for j in range(n):
            if H[i, j] > 0:
                Hg.add_edge(i, j)

    Hg_closure = nx.transitive_closure(Hg, reflexive=False)
    R = nx.to_numpy_array(Hg_closure, nodelist=range(n))
    return R


# ──────────────────────────────────────────────────────────────────────────
# 1. LOAD
# ──────────────────────────────────────────────────────────────────────────
print('Loading Phase B matrices...')
data = np.load(IN_NPZ, allow_pickle=True)
Xw_full = data['Xw'].astype(float)
Xd_full = data['Xd'].astype(float)
node_ids = list(data['node_ids'])
n, nT = Xw_full.shape
print(f'  {n} nodes x {nT} dates')

# All (node, date) cells that have a REAL observation (wet or dry)
observed_mask = (Xw_full + Xd_full) > 0
observed_cells = np.argwhere(observed_mask)
n_observed = len(observed_cells)
print(f'  Total real observations available: {n_observed:,}')


# ──────────────────────────────────────────────────────────────────────────
# 2. REPEATED HOLDOUT VALIDATION
# ──────────────────────────────────────────────────────────────────────────
rng = np.random.default_rng(RANDOM_SEED)
all_results = []

print(f'\nRunning {N_REPEATS} holdout trials '
      f'(hiding {HOLDOUT_FRACTION:.0%} of real observations each time)...\n')

for trial in range(N_REPEATS):
    # ── Randomly select cells to hide ──
    n_holdout = int(n_observed * HOLDOUT_FRACTION)
    idx = rng.choice(n_observed, size=n_holdout, replace=False)
    holdout_cells = observed_cells[idx]

    # ── Build training matrices with those cells removed ──
    Xw_train = Xw_full.copy()
    Xd_train = Xd_full.copy()
    truth = []   # 'wet' or 'dry' — the real, hidden value
    for (i, t) in holdout_cells:
        truth.append('wet' if Xw_full[i, t] == 1 else 'dry')
        Xw_train[i, t] = 0
        Xd_train[i, t] = 0

    # ── Rebuild the hierarchy from scratch, WITHOUT the held-out cells ──
    R_train = build_hierarchy(Xw_train, Xd_train, n)
    Y_train = R_train @ Xw_train - R_train.T @ Xd_train

    # ── Predict each held-out cell, compare to the truth ──
    TP = TN = FP = FN = unresolved = 0
    for (i, t), true_state in zip(holdout_cells, truth):
        y = Y_train[i, t]
        if y > 0:
            pred = 'wet'
        elif y < 0:
            pred = 'dry'
        else:
            unresolved += 1
            continue

        if true_state == 'wet' and pred == 'wet': TP += 1
        elif true_state == 'dry' and pred == 'dry': TN += 1
        elif true_state == 'dry' and pred == 'wet': FP += 1
        elif true_state == 'wet' and pred == 'dry': FN += 1

    resolved = TP + TN + FP + FN
    accuracy  = (TP + TN) / resolved if resolved > 0 else np.nan
    precision = TP / (TP + FP) if (TP + FP) > 0 else np.nan
    recall    = TP / (TP + FN) if (TP + FN) > 0 else np.nan
    f1 = (2 * precision * recall / (precision + recall)
          if precision and recall and (precision + recall) > 0 else np.nan)

    all_results.append({
        'trial': trial, 'n_holdout': n_holdout,
        'TP': TP, 'TN': TN, 'FP': FP, 'FN': FN, 'unresolved': unresolved,
        'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1': f1
    })

    print(f'  Trial {trial+1}/{N_REPEATS}: '
          f'accuracy={accuracy:.4f}  precision={precision:.4f}  '
          f'recall={recall:.4f}  unresolved={unresolved}/{n_holdout} '
          f'({100*unresolved/n_holdout:.1f}%)')


# ──────────────────────────────────────────────────────────────────────────
# 3. SUMMARY
# ──────────────────────────────────────────────────────────────────────────
results_df = pd.DataFrame(all_results)
results_df.to_csv(OUT_CSV, index=False)

print('\n' + '='*60)
print('HOLDOUT VALIDATION SUMMARY')
print('='*60)
print(f'  Mean accuracy : {results_df.accuracy.mean():.4f} '
      f'+/- {results_df.accuracy.std():.4f}')
print(f'  Mean precision: {results_df.precision.mean():.4f} '
      f'+/- {results_df.precision.std():.4f}')
print(f'  Mean recall   : {results_df.recall.mean():.4f} '
      f'+/- {results_df.recall.std():.4f}')
print(f'  Mean F1       : {results_df.f1.mean():.4f} '
      f'+/- {results_df.f1.std():.4f}')
print(f'  Mean unresolved fraction: '
      f'{(results_df.unresolved / results_df.n_holdout).mean():.2%}')

print(f'\nAggregate confusion matrix (summed across all {N_REPEATS} trials):')
print(f'  TP (correctly predicted wet): {results_df.TP.sum()}')
print(f'  TN (correctly predicted dry): {results_df.TN.sum()}')
print(f'  FP (predicted wet, was dry) : {results_df.FP.sum()}')
print(f'  FN (predicted dry, was wet) : {results_df.FN.sum()}')

print(f'\nSaved per-trial results -> {OUT_CSV}')

print('\nInterpretation:')
print('  - accuracy close to Phase C\'s in-sample 96% suggests the hierarchy')
print('    genuinely generalizes to unseen observations, not just fitting')
print('    the data it was built from.')
print('  - a much lower holdout accuracy would indicate overfitting: the')
print('    DAG structure is sensitive to exactly which observations it saw.')
print('  - a high "unresolved" fraction means many held-out cells fall in')
print('    hierarchy positions the remaining training data could not pin')
print('    down — expected for nodes near the sparse Chure/Bhabar zone.')
