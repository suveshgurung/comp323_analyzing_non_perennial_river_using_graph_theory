"""
Phase E — Results Visualization
=================================
Produces the paper's final result figures from everything built in
Phases B-D:

  Figure 1 (this script's Part A) — Temporal state matrix
      Rows = nodes ordered by hierarchy rank, columns = dates.
      Reproduces the paper's Figure 6: TP/TN/FP/FN/P/N/N-A color coding.
      Needs only mohana_matrices.npz + mohana_hierarchy.npz.

  Figure 2 (Part B) — Hierarchy map overlay
      Node locations colored by hierarchy rank on the real river geometry.
      Needs your node geometry file (the .gpkg/.shp built in QGIS).

  Figure 3 (Part C) — Active network configuration at selected dates
      Shows the spatial pattern of wet/dry nodes on 4-6 chosen dates,
      spanning dry season -> monsoon -> recession.
      Needs the same node geometry file as Part B.

Part A is verified to run end-to-end on your actual data.
Parts B and C require NODE_GEOMETRY_PATH below to point at your node
file — they will print a clear warning and skip (not crash) if that
file isn't found, so Part A always completes regardless.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import os

# ──────────────────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────────────────
MATRICES_NPZ  = './outputs/mohana_matrices.npz'
HIERARCHY_NPZ = './outputs/mohana_hierarchy.npz'

# Point this at whichever node file you exported from QGIS
# (the one you uploaded to GEE as an asset back in the node-delineation step)
NODE_GEOMETRY_PATH = '/home/subbu/KU/CS/3rd year 6th sem/COMP323/Mini-Project/mohana_nodes.gpkg'

# Part C (network snapshots) only: restrict candidate dates to this window.
# 2000-2018 is JRC-only and sparse, so almost every date reads as dry —
# picking "driest/wettest/evenly-spaced" dates from the full record tends
# to just pick pre-2019 dates. Post-2019 has denser Sentinel-2 coverage,
# so snapshots from that window are more representative of real dynamics.
SNAPSHOT_DATE_START = '2016-01-01'

OUT_HEATMAP = './outputs/mohana_temporal_heatmap.png'
OUT_MAP     = './outputs/mohana_hierarchy_map.png'
OUT_NETWORK_MAPS = './outputs/mohana_network_configs.png'


# ──────────────────────────────────────────────────────────────────────────
# LOAD SHARED DATA
# ──────────────────────────────────────────────────────────────────────────
print('Loading Phase B and C outputs...')
mb = np.load(MATRICES_NPZ, allow_pickle=True)
mc = np.load(HIERARCHY_NPZ, allow_pickle=True)

Xw = mb['Xw'].astype(float)
Xd = mb['Xd'].astype(float)
node_ids = list(mb['node_ids'])
dates_raw = list(mb['dates'])
dates = pd.to_datetime(dates_raw)

Y = mc['Y']
node_order = list(mc['node_order'])   # node_ids sorted by hierarchy rank
accuracy = float(mc['accuracy'])
n, nT = Xw.shape
print(f'  {n} nodes x {nT} dates | hierarchy accuracy: {accuracy:.2%}')

# Map node_order (hierarchy-ranked node_ids) back to row indices in Xw/Xd/Y
id_to_idx = {nid: i for i, nid in enumerate(node_ids)}
rank_order_idx = [id_to_idx[nid] for nid in node_order]


# ══════════════════════════════════════════════════════════════════════════
# PART A — TEMPORAL STATE MATRIX (paper's Figure 6)
# ══════════════════════════════════════════════════════════════════════════
print('\n[Part A] Building temporal state heatmap...')

# Category codes, matching the paper's TP/TN/FP/FN/P/N/N-A legend:
#   observed wet & estimated wet -> TP   (0)
#   observed dry & estimated dry -> TN   (1)
#   observed dry & estimated wet -> FP   (2)
#   observed wet & estimated dry -> FN   (3)
#   not observed & estimated wet -> P    (4)
#   not observed & estimated dry -> N    (5)
#   not observed & no estimate   -> N/A  (6)
CAT_TP, CAT_TN, CAT_FP, CAT_FN, CAT_P, CAT_N, CAT_NA = range(7)

cat_matrix = np.full((n, nT), CAT_NA, dtype=int)

is_obs_wet = Xw == 1
is_obs_dry = Xd == 1
is_obs     = is_obs_wet | is_obs_dry
est_wet = Y > 0
est_dry = Y < 0

cat_matrix[is_obs_wet & est_wet] = CAT_TP
cat_matrix[is_obs_dry & est_dry] = CAT_TN
cat_matrix[is_obs_dry & est_wet] = CAT_FP
cat_matrix[is_obs_wet & est_dry] = CAT_FN
cat_matrix[~is_obs & est_wet]    = CAT_P
cat_matrix[~is_obs & est_dry]    = CAT_N
# remaining cells (not observed, no estimate) stay CAT_NA

# Reorder rows by hierarchy rank (rank 0 = wets first, at the TOP)
cat_matrix_ordered = cat_matrix[rank_order_idx, :]

colors = ['#1f6091',   # TP  - dark blue
          '#c55a11',   # TN  - dark orange
          '#e41a1c',   # FP  - red
          '#6a3d9a',   # FN  - purple
          '#a8c8e0',   # P   - light blue
          '#f4b183',   # N   - light orange
          '#e8e8e8']   # N/A - light gray
cmap = ListedColormap(colors)

fig, ax = plt.subplots(figsize=(16, 9))
ax.imshow(cat_matrix_ordered, aspect='auto', cmap=cmap, vmin=0, vmax=6,
          interpolation='nearest')

# X-axis: show a manageable number of date ticks
tick_step = max(1, nT // 15)
tick_positions = list(range(0, nT, tick_step))
ax.set_xticks(tick_positions)
ax.set_xticklabels([dates[i].strftime('%Y-%m') for i in tick_positions],
                    rotation=45, ha='right', fontsize=8)

ax.set_ylabel('Node (ranked: first-to-wet at top, last-to-wet at bottom)')
ax.set_xlabel('Date')
ax.set_title(f'Mohana River — observed and estimated node states over time\n'
             f'({n} nodes, {nT} dates, hierarchy accuracy {accuracy:.1%})')

legend_elements = [
    Patch(facecolor=colors[0], label='TP — correctly estimated WET'),
    Patch(facecolor=colors[1], label='TN — correctly estimated DRY'),
    Patch(facecolor=colors[2], label='FP — estimated WET, actually DRY'),
    Patch(facecolor=colors[3], label='FN — estimated DRY, actually WET'),
    Patch(facecolor=colors[4], label='P — estimated WET, unobserved'),
    Patch(facecolor=colors[5], label='N — estimated DRY, unobserved'),
    Patch(facecolor=colors[6], label='N/A — no data available'),
]
ax.legend(handles=legend_elements, loc='upper center',
          bbox_to_anchor=(0.5, -0.18), ncol=4, fontsize=8, frameon=False)

plt.tight_layout()
plt.savefig(OUT_HEATMAP, dpi=150, bbox_inches='tight')
print(f'  Saved -> {OUT_HEATMAP}')

# Print a quick numeric summary alongside the figure
counts = {name: int((cat_matrix == code).sum()) for name, code in
          zip(['TP','TN','FP','FN','P','N','N/A'], range(7))}
print('  Cell counts:', counts)
resolved = counts['TP']+counts['TN']+counts['FP']+counts['FN']
if resolved > 0:
    print(f'  Observed-cell accuracy (TP+TN)/(all observed & estimated): '
          f'{(counts["TP"]+counts["TN"])/resolved:.2%}')


# ══════════════════════════════════════════════════════════════════════════
# PART B — HIERARCHY MAP OVERLAY
# ══════════════════════════════════════════════════════════════════════════
print(f'\n[Part B] Hierarchy map overlay...')

if not os.path.exists(NODE_GEOMETRY_PATH):
    print(f'  SKIPPED: "{NODE_GEOMETRY_PATH}" not found.')
    print(f'  To generate this figure, set NODE_GEOMETRY_PATH at the top of')
    print(f'  this script to your node .gpkg/.shp file (the one you built')
    print(f'  in QGIS and uploaded to GEE), then re-run.')
else:
    import geopandas as gpd
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    nodes_gdf = gpd.read_file(NODE_GEOMETRY_PATH)
    if nodes_gdf.crs is None or nodes_gdf.crs.to_epsg() != 4326:
        nodes_gdf = nodes_gdf.to_crs(epsg=4326)

    rank_lookup = {nid: i for i, nid in enumerate(node_order)}
    nodes_gdf['rank'] = nodes_gdf['node_id'].map(rank_lookup)
    missing = nodes_gdf['rank'].isna().sum()
    if missing:
        print(f'  Warning: {missing} geometry features had no matching '
              f'node_id in the hierarchy data — check that node_id values '
              f'match exactly between your QGIS export and Phase B/C.')
    nodes_gdf = nodes_gdf.dropna(subset=['rank'])

    blue_orange = LinearSegmentedColormap.from_list(
        'blue_orange', ['#2E75B6', '#D9D9D6', '#C55A11'])
    norm = Normalize(vmin=0, vmax=n - 1)

    fig, ax = plt.subplots(figsize=(10, 14))
    nodes_gdf.plot(ax=ax, column='rank', cmap=blue_orange, linewidth=2.5,
                    legend=False)
    sm = ScalarMappable(cmap=blue_orange, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label('Hierarchy rank (0 = wets first, most persistent)')
    ax.set_title('Mohana River — activation hierarchy mapped to channel geometry')
    ax.set_axis_off()
    plt.tight_layout()
    plt.savefig(OUT_MAP, dpi=150)
    print(f'  Saved -> {OUT_MAP}')


# ══════════════════════════════════════════════════════════════════════════
# PART C — ACTIVE NETWORK CONFIGURATION AT SELECTED DATES
# ══════════════════════════════════════════════════════════════════════════
print(f'\n[Part C] Network configuration snapshots...')

if not os.path.exists(NODE_GEOMETRY_PATH):
    print(f'  SKIPPED: "{NODE_GEOMETRY_PATH}" not found (same as Part B).')
else:
    import geopandas as gpd

    nodes_gdf = gpd.read_file(NODE_GEOMETRY_PATH)
    if nodes_gdf.crs is None or nodes_gdf.crs.to_epsg() != 4326:
        nodes_gdf = nodes_gdf.to_crs(epsg=4326)

    # Restrict candidate dates to the dense, post-SNAPSHOT_DATE_START window.
    # Pre-2019 is JRC-only and sparse -> nearly every date reads as dry,
    # which would dominate a naive "driest/wettest" pick across the full
    # record. Limiting to the dense window gives snapshots that actually
    # reflect real seasonal dynamics rather than data sparsity.
    dense_mask = dates >= pd.Timestamp(SNAPSHOT_DATE_START)
    dense_idx_pool = np.where(dense_mask)[0]
    print(f'  Restricting snapshot candidates to {SNAPSHOT_DATE_START} onward: '
          f'{len(dense_idx_pool)} / {nT} dates available')

    # Pick dates spanning that window: driest, wettest, and evenly-spaced
    # in between, based on total estimated wet node count per date
    est_wet_per_date = (Y > 0).sum(axis=0)
    est_wet_dense = est_wet_per_date[dense_idx_pool]
    driest_idx  = int(dense_idx_pool[np.argmin(est_wet_dense)])
    wettest_idx = int(dense_idx_pool[np.argmax(est_wet_dense)])
    mid_candidates = dense_idx_pool[
        np.linspace(0, len(dense_idx_pool) - 1, 6).astype(int)]
    selected_idx = sorted(set([driest_idx] + list(mid_candidates) + [wettest_idx]))[:6]

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()

    for ax_i, t in enumerate(selected_idx):
        ax = axes[ax_i]
        state_col = []
        for nid in nodes_gdf['node_id']:
            i = id_to_idx.get(nid)
            if i is None:
                state_col.append('na')
            elif Y[i, t] > 0:
                state_col.append('wet')
            elif Y[i, t] < 0:
                state_col.append('dry')
            else:
                state_col.append('na')
        nodes_gdf['state'] = state_col

        color_map = {'wet': '#2E75B6', 'dry': '#C55A11', 'na': '#CCCCCC'}
        nodes_gdf.plot(ax=ax, color=nodes_gdf['state'].map(color_map), linewidth=2)
        ax.set_title(dates[t].strftime('%Y-%m-%d'), fontsize=10)
        ax.set_axis_off()

    for ax_i in range(len(selected_idx), 6):
        axes[ax_i].set_visible(False)

    legend_elements = [Patch(facecolor='#2E75B6', label='Wet'),
                        Patch(facecolor='#C55A11', label='Dry'),
                        Patch(facecolor='#CCCCCC', label='No info')]
    fig.legend(handles=legend_elements, loc='lower center', ncol=3, fontsize=10)
    fig.suptitle('Mohana River — reconstructed active network at selected dates',
                 fontsize=13)
    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    plt.savefig(OUT_NETWORK_MAPS, dpi=150)
    print(f'  Saved -> {OUT_NETWORK_MAPS}')
