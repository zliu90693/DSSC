# %%
# 算每个样本的“因子效应”，这并不是对第二步的“7 个组合 vs None”做简单汇总
# 按 seed（10），样本（12），空间重复对（6），供体（3）的层级逐层平均，再看3个供体是否同方向
# %%
import os
import numpy as np
import pandas as pd
from scipy.stats import t as t_dist
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
# %%
INPUT_PATH = './metadata/long_table_base.csv'
OUT_DIR = './figures/effects_by_donor_n_rep'
os.makedirs(OUT_DIR, exist_ok=True)
# %%
METRICS = ['ACC', 'NMI', 'ARI']
EFFECT_ORDER = ['K', 'ML', 'CL', 'KxML', 'KxCL', 'MLxCL', 'KxMLxCL']

COND_NAME = {
    (1, 1, 1): 'K-CL-ML',
    (1, 0, 1): 'K-CL',
    (1, 1, 0): 'K-ML',
    (1, 0, 0): 'K',
    (0, 1, 1): 'CL-ML',
    (0, 0, 1): 'CL',
    (0, 1, 0): 'ML',
    (0, 0, 0): 'None',
}
COND_ORDER = ['K-CL-ML', 'K-CL', 'K-ML', 'K', 'CL-ML', 'CL', 'ML', 'None']
# %%
def compute_effects(w):
    e = pd.DataFrame(index=w.index)
    e['K'] = 0.25 * (
        (w['K-CL-ML'] - w['CL-ML'])
        + (w['K-CL'] - w['CL'])
        + (w['K-ML'] - w['ML'])
        + (w['K'] - w['None'])
    )
    e['ML'] = 0.25 * (
        (w['K-CL-ML'] - w['K-CL'])
        + (w['K-ML'] - w['K'])
        + (w['CL-ML'] - w['CL'])
        + (w['ML'] - w['None'])
    )
    e['CL'] = 0.25 * (
        (w['K-CL-ML'] - w['K-ML'])
        + (w['K-CL'] - w['K'])
        + (w['CL-ML'] - w['ML'])
        + (w['CL'] - w['None'])
    )
    e['KxML'] = 0.5 * (
        ((w['K-CL-ML'] - w['K-CL']) - (w['CL-ML'] - w['CL']))
        + ((w['K-ML'] - w['K']) - (w['ML'] - w['None']))
    )
    e['KxCL'] = 0.5 * (
        ((w['K-CL-ML'] - w['K-ML']) - (w['CL-ML'] - w['ML']))
        + ((w['K-CL'] - w['K']) - (w['CL'] - w['None']))
    )
    e['MLxCL'] = 0.5 * (
        ((w['K-CL-ML'] - w['K-ML']) - (w['K-CL'] - w['K']))
        + ((w['CL-ML'] - w['ML']) - (w['CL'] - w['None']))
    )
    e['KxMLxCL'] = (
        (w['K-CL-ML'] - w['K-CL'] - w['CL-ML'] + w['CL'])
        - (w['K-ML'] - w['K'] - w['ML'] + w['None'])
    )
    return e[EFFECT_ORDER]

# %%
df = pd.read_csv(INPUT_PATH)
df['condition'] = [COND_NAME[(k, ml, cl)] for k, ml, cl in zip(df['K'], df['ML'], df['CL'])]
assert set(df['condition']) == set(COND_NAME.values())

frames = []
for m in METRICS:
    w = (df.pivot_table(index=['donor', 'pair', 'sample', 'seed'],
                        columns='condition', values=m)
         .reset_index())
    assert set(COND_ORDER).issubset(set(w.columns))
    e = compute_effects(w)
    e.insert(0, 'seed', w['seed'].values)
    e.insert(0, 'sample', w['sample'].values)
    e.insert(0, 'pair', w['pair'].values)
    e.insert(0, 'donor', w['donor'].values)
    e['metric'] = m
    frames.append(e.melt(id_vars=['donor', 'pair', 'sample', 'seed', 'metric'],
                         value_vars=EFFECT_ORDER,
                         var_name='effect', value_name='value'))

effects_by_seed = pd.concat(frames, ignore_index=True)
effects_by_seed = effects_by_seed.sort_values(
    ['donor', 'pair', 'sample', 'metric', 'seed', 'effect']
).reset_index(drop=True)
effects_by_seed.to_csv('./metadata/effects_by_seed.csv', index=False)

assert len(effects_by_seed) == 12 * 10 * 3 * 7
assert effects_by_seed['value'].notna().all()
print(effects_by_seed.shape)

# %%
sample_summary = (effects_by_seed
                  .groupby(['donor', 'pair', 'sample', 'metric', 'effect'])['value']
                  .agg(n_seeds='count', mean='mean', std='std', min='min', max='max')
                  .reset_index())
sample_summary['se'] = sample_summary['std'] / np.sqrt(sample_summary['n_seeds'])
tcrit = t_dist.ppf(0.975, sample_summary['n_seeds'] - 1)
sample_summary['ci95_low'] = sample_summary['mean'] - tcrit * sample_summary['se']
sample_summary['ci95_high'] = sample_summary['mean'] + tcrit * sample_summary['se']
sample_summary = sample_summary.sort_values(
    ['donor', 'pair', 'sample', 'metric', 'effect']
).reset_index(drop=True)
sample_summary.to_csv('./metadata/effects_by_sample.csv', index=False)

assert len(sample_summary) == 12 * 3 * 7
assert (sample_summary['n_seeds'] == 10).all()
print(sample_summary.shape)

# %%
pair_summary = (sample_summary
                .groupby(['donor', 'pair', 'metric', 'effect'])['mean']
                .agg(n_samples='count', mean='mean', std='std', min='min', max='max')
                .reset_index())
pair_summary = pair_summary.sort_values(
    ['donor', 'pair', 'metric', 'effect']
).reset_index(drop=True)
pair_summary.to_csv('./metadata/effects_by_pair.csv', index=False)

assert len(pair_summary) == 6 * 3 * 7
assert (pair_summary['n_samples'] == 2).all()
print(pair_summary.shape)

# %%
donor_summary = (sample_summary
                 .groupby(['donor', 'metric', 'effect'])
                 .agg(n_samples=('mean', 'count'),
                      n_pairs=('pair', 'nunique'),
                      mean=('mean', 'mean'),
                      std=('mean', 'std'),
                      min=('mean', 'min'),
                      max=('mean', 'max'),
                      n_positive=('mean', lambda x: int((x > 0).sum())))
                 .reset_index())
donor_summary = donor_summary.sort_values(
    ['donor', 'metric', 'effect']
).reset_index(drop=True)
donor_summary.to_csv('./metadata/effects_by_donor.csv', index=False)

assert len(donor_summary) == 3 * 3 * 7
assert (donor_summary['n_samples'] == 4).all()
assert (donor_summary['n_pairs'] == 2).all()
print(donor_summary.shape)

# %%
DONOR_ORDER = (sample_summary[['donor', 'pair', 'sample']]
               .drop_duplicates()
               .sort_values(['donor', 'pair', 'sample'])['donor']
               .drop_duplicates().tolist())
donor_wide = (donor_summary
              .pivot_table(index=['metric', 'effect'], columns='donor', values='mean')
              .reset_index())
donor_wide = donor_wide[['metric', 'effect'] + DONOR_ORDER]
donor_wide['min_donor_mean'] = donor_wide[DONOR_ORDER].min(axis=1)
donor_wide['max_donor_mean'] = donor_wide[DONOR_ORDER].max(axis=1)
donor_wide['n_positive_donors'] = (donor_wide[DONOR_ORDER] > 0).sum(axis=1)
donor_wide['n_negative_donors'] = (donor_wide[DONOR_ORDER] < 0).sum(axis=1)

def sign_pattern(row):
    vals = row[DONOR_ORDER].values
    if np.all(vals > 0):
        return 'all_positive'
    if np.all(vals < 0):
        return 'all_negative'
    return 'mixed'

donor_wide['sign_pattern'] = donor_wide.apply(sign_pattern, axis=1)
donor_wide = donor_wide.sort_values(['metric', 'effect']).reset_index(drop=True)
donor_wide.to_csv('./metadata/effects_by_donor_wide.csv', index=False)

print(donor_wide[donor_wide['metric'] == 'ARI'].to_string(index=False))

# %%
sample_wide = (sample_summary
               .pivot_table(index=['donor', 'pair', 'sample'],
                            columns=['metric', 'effect'], values='mean')
               .reset_index())
sample_wide.columns = (['donor', 'pair', 'sample']
                       + ['%s_%s' % (m, e) for m, e in sample_wide.columns[3:]])
sample_wide.to_csv('./metadata/effects_by_sample_wide.csv', index=False)
print(sample_wide.shape)

# %%
DONOR_COLORS = dict(zip(DONOR_ORDER,
                        sns.color_palette('Set2', n_colors=len(DONOR_ORDER))))
PAIR_MARKERS = {1: 'o', 2: 's'}
DONOR_OFFSETS = {d: off for d, off in zip(DONOR_ORDER, np.linspace(-0.22, 0.22, len(DONOR_ORDER)))}
sns.set_theme(style='whitegrid', context='notebook')

for m in METRICS:
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sub_all = sample_summary[sample_summary['metric'] == m]
    for donor in DONOR_ORDER:
        sub_donor = sub_all[sub_all['donor'] == donor]
        for ei, effect in enumerate(EFFECT_ORDER):
            sub_eff = sub_donor[sub_donor['effect'] == effect]
            y = ei + DONOR_OFFSETS[donor]
            for pair in [1, 2]:
                sub_pair = sub_eff[sub_eff['pair'] == pair]
                ax.scatter(sub_pair['mean'], np.full(len(sub_pair), y),
                           marker=PAIR_MARKERS[pair], color=DONOR_COLORS[donor],
                           s=30, alpha=0.85, edgecolor='white', linewidth=0.4)
            ax.scatter(sub_eff['mean'].mean(), y, marker='D', s=55,
                       color=DONOR_COLORS[donor], edgecolor='black', zorder=5)
    ax.axvline(0, color='black', lw=1, ls='--')
    ax.set_yticks(np.arange(len(EFFECT_ORDER)))
    ax.set_yticklabels(EFFECT_ORDER)
    ax.set_xlabel('%s effect' % m)
    ax.set_title('%s: sample effects by donor (diamond = donor mean)' % m)

    handles = [plt.Line2D([0], [0], marker='o', color='w',
                          markerfacecolor=DONOR_COLORS[d], markersize=7, label=d)
               for d in DONOR_ORDER]
    handles += [plt.Line2D([0], [0], marker=PAIR_MARKERS[p], color='w',
                           markerfacecolor='0.5', markersize=7, label='pair %d' % p)
                for p in [1, 2]]
    ax.legend(handles=handles, loc='best', fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'fig1_effect_by_donor_%s.png' % m),
                dpi=150, bbox_inches='tight')
    plt.close(fig)

# %%
fig, axes = plt.subplots(1, len(METRICS), figsize=(5.5 * len(METRICS), 6.5))
for i, (ax, m) in enumerate(zip(axes, METRICS)):
    mat = (donor_wide[donor_wide['metric'] == m]
           .set_index('effect')
           .reindex(EFFECT_ORDER)[DONOR_ORDER])
    lim = float(np.nanmax(np.abs(mat.values)))
    sns.heatmap(mat, ax=ax, cmap='RdBu_r', center=0, vmin=-lim, vmax=lim,
                annot=True, fmt='.2f', annot_kws={'size': 8},
                cbar_kws={'label': '%s effect' % m})
    ax.set_title(m)
    ax.set_xlabel('donor')
    ax.set_ylabel('effect' if i == 0 else '')

fig.suptitle('Donor-level effect sign consistency')
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, 'fig2_effect_by_donor_heatmap.png'),
            dpi=150, bbox_inches='tight')
plt.close(fig)
# %%

