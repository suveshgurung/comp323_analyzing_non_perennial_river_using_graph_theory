"""
Build Xw and Xd Observation Matrices
================================================
Combines JRC Global Surface Water (monthly, 2000-2021) and Sentinel-2 MNDWI
(near-daily, 2016-2024) node-level observations into the binary Xw / Xd
matrices used in Durighetto et al. (2023), Equations 1-4.

Xw[i, t] = 1  if node i was observed WET at time t
Xd[i, t] = 1  if node i was observed DRY at time t
(both 0 = no observation / ambiguous at that node-date)

Inputs
------
  mohana_jrc_water_nodes.csv   columns: node_id, date, year, month,
                                         is_wet, is_dry, is_na
  mohana_s2_mndwi_nodes.csv    columns: node_id, date, mndwi

Outputs
-------
  mohana_matrices.npz          Xw, Xd, node_ids, dates  (for Phase C)
  mohana_combined_states.csv   long-format table for manual inspection
  Console summary + a quick sanity plot
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ──────────────────────────────────────────────────────────────────────────
# 0. CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────
JRC_CSV = '../GEE_Exports/mohana_jrc_water_nodes.csv'
S2_CSV  = '../GEE_Exports/mohana_s2_mndwi_nodes.csv'

# JRC classification: is_wet / is_dry are fractions of pixels in the node
# buffer classified as water / land by the JRC monthly composite.
JRC_WET_THRESHOLD = 0.5   # >=50% of pixels wet -> node is WET
JRC_DRY_THRESHOLD = 0.5   # >=50% of pixels dry -> node is DRY
# (anything else, e.g. mostly cloud/no-data, is left as N/A)

# Sentinel-2 MNDWI classification.
# Chure rivers carry heavy sediment loads, so a slightly negative cutoff
# for "dry" is safer than 0 (turbid water can read as mildly negative).
S2_WET_THRESHOLD = -0.05   # mndwi >  -0.05  -> WET
S2_DRY_THRESHOLD = -0.15  # mndwi < -0.15  -> DRY
# values between -0.15 and -0.05 are ambiguous -> N/A

OUT_NPZ = './outputs/mohana_matrices.npz'
OUT_CSV = './outputs/mohana_combined_states.csv'


# ──────────────────────────────────────────────────────────────────────────
# 1. LOAD
# ──────────────────────────────────────────────────────────────────────────
print('Loading CSVs...')
jrc = pd.read_csv(JRC_CSV)
s2  = pd.read_csv(S2_CSV)

jrc['date'] = pd.to_datetime(jrc['date'])
s2['date']  = pd.to_datetime(s2['date'])

print(f'  JRC : {len(jrc):,} rows | {jrc.node_id.nunique()} nodes | '
      f'{jrc.date.nunique()} dates')
print(f'  S2  : {len(s2):,} rows | {s2.node_id.nunique()} nodes | '
      f'{s2.date.nunique()} dates')


# ──────────────────────────────────────────────────────────────────────────
# 2. CLASSIFY EACH SOURCE INTO wet / dry / na
# ──────────────────────────────────────────────────────────────────────────
def classify_jrc(df):
    state = np.full(len(df), 'na', dtype=object)
    state[df['is_wet'] >= JRC_WET_THRESHOLD] = 'wet'
    state[(df['is_dry'] >= JRC_DRY_THRESHOLD) &
          (df['is_wet'] <  JRC_WET_THRESHOLD)] = 'dry'
    out = df[['node_id', 'date']].copy()
    out['state']  = state
    out['source'] = 'jrc'
    return out


def classify_s2(df):
    d = df.dropna(subset=['mndwi']).copy()
    state = np.full(len(d), 'na', dtype=object)
    state[d['mndwi'] >  S2_WET_THRESHOLD] = 'wet'
    state[d['mndwi'] <  S2_DRY_THRESHOLD] = 'dry'
    out = d[['node_id', 'date']].copy()
    out['state']  = state
    out['source'] = 's2'
    return out


jrc_classified = classify_jrc(jrc)
s2_classified  = classify_s2(s2)

print('\nJRC classification breakdown:')
print(jrc_classified['state'].value_counts())
print('\nSentinel-2 classification breakdown:')
print(s2_classified['state'].value_counts())


# ──────────────────────────────────────────────────────────────────────────
# 3. COMBINE BOTH SOURCES, RESOLVE CONFLICTS
# ──────────────────────────────────────────────────────────────────────────
# Two sources rarely share the *exact* same date (JRC = monthly composite
# dates, S2 = individual scene dates), but where they do coincide for the
# same node, resolve conflicting wet/dry calls conservatively.
combined = pd.concat([jrc_classified, s2_classified], ignore_index=True)

def resolve_group(states):
    states = set(states)
    if 'wet' in states and 'dry' in states:
        return 'conflict'          # sources disagree -> treat as N/A
    if 'wet' in states:
        return 'wet'
    if 'dry' in states:
        return 'dry'
    return 'na'

resolved = (combined
            .groupby(['node_id', 'date'])['state']
            .apply(resolve_group)
            .reset_index())

n_conflicts = (resolved['state'] == 'conflict').sum()
print(f'\nNode-dates with source disagreement (treated as N/A): {n_conflicts}')
resolved.loc[resolved['state'] == 'conflict', 'state'] = 'na'

resolved.to_csv(OUT_CSV, index=False)
print(f'Saved combined long-format table -> {OUT_CSV}')


# ──────────────────────────────────────────────────────────────────────────
# 4. PIVOT TO WIDE FORMAT AND BUILD Xw / Xd
# ──────────────────────────────────────────────────────────────────────────
print('\nPivoting to node x date matrices...')

pivot = resolved.pivot_table(index='node_id', columns='date',
                              values='state', aggfunc='first')

# Sort nodes naturally (N001, N002, ...) and dates chronologically
node_ids = sorted(pivot.index.tolist(),
                   key=lambda s: int(''.join(filter(str.isdigit, s)) or 0))
pivot = pivot.reindex(node_ids)
pivot = pivot.reindex(sorted(pivot.columns), axis=1)

dates = pivot.columns.tolist()
n, nT = len(node_ids), len(dates)

Xw = (pivot == 'wet').astype(int).values
Xd = (pivot == 'dry').astype(int).values

print(f'\nFinal matrix shape: {n} nodes x {nT} dates')
print(f'  Total wet observations: {Xw.sum():,}')
print(f'  Total dry observations: {Xd.sum():,}')
print(f'  Total N/A cells:        {n*nT - Xw.sum() - Xd.sum():,} '
      f'({100*(n*nT - Xw.sum() - Xd.sum())/(n*nT):.1f}%)')


# ──────────────────────────────────────────────────────────────────────────
# 5. PER-NODE SANITY CHECK — flag nodes with almost no usable data
# ──────────────────────────────────────────────────────────────────────────
obs_per_node = Xw.sum(axis=1) + Xd.sum(axis=1)
sparse_nodes = [node_ids[i] for i in range(n) if obs_per_node[i] < 10]

print(f'\nNodes with fewer than 10 total wet+dry observations: '
      f'{len(sparse_nodes)} / {n}')
if sparse_nodes:
    print('  ->', sparse_nodes[:15],
          '...' if len(sparse_nodes) > 15 else '')
    print('  These nodes will contribute little to the hierarchy and may')
    print('  end up isolated in the DAG (paper Section on limitations).')


# ──────────────────────────────────────────────────────────────────────────
# 6. SAVE MATRICES FOR PHASE C
# ──────────────────────────────────────────────────────────────────────────
np.savez(OUT_NPZ,
         Xw=Xw, Xd=Xd,
         node_ids=np.array(node_ids),
         dates=np.array([str(d.date()) for d in dates]))
print(f'\nSaved Xw, Xd, node_ids, dates -> {OUT_NPZ}')


# ──────────────────────────────────────────────────────────────────────────
# 7. QUICK VISUAL SANITY CHECK
# ──────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)

# (a) Total wet nodes observed per date, over time
wet_per_date = Xw.sum(axis=0)
dry_per_date = Xd.sum(axis=0)
axes[0].plot(dates, wet_per_date, color='#2E75B6', lw=0.8, label='Nodes observed WET')
axes[0].plot(dates, dry_per_date, color='#C55A11', lw=0.8, label='Nodes observed DRY')
axes[0].set_ylabel('Node count')
axes[0].set_title('Observed wet/dry node counts through time — Mohana River')
axes[0].legend(loc='upper right', fontsize=8)

# (b) Data density: how many total observations (wet+dry) per date
obs_per_date = wet_per_date + dry_per_date
axes[1].bar(dates, obs_per_date, width=2, color='#7F7F7F')
axes[1].set_ylabel('Total observations')
axes[1].set_xlabel('Date')
axes[1].set_title('Observation density per date (JRC + Sentinel-2 combined)')

plt.tight_layout()
plt.savefig('outputs/mohana_phase_b_sanity_check.png', dpi=150)
print('\nSaved sanity-check plot -> mohana_phase_b_sanity_check.png')
