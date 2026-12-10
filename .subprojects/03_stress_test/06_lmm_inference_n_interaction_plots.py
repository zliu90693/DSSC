# %%
# 在 05 的因子效应基础上，补充：
# 1) 线性混合模型（LMM）推断：metric ~ K*ML*CL + (1|sample)，样本数 n=12
# 2) 交互图：K×ML、K×CL、ML×CL 以及三阶 K×ML×CL
# 3) 森林图：7 个效应（主效应 + 交互）的 LMM 95%CI，并叠加样本级均值
# 4) 样本级（n=12）配对检验作为稳健性交叉验证
# %%
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.formula.api as smf

# %%
INPUT_PATH = './metadata/long_table_base.csv'
EFFECTS_PATH = './metadata/effects_by_sample.csv'
OUT_META = './metadata'
OUT_DIR = './figures/lmm_n_interaction'
os.makedirs(OUT_DIR, exist_ok=True)

METRICS = ['ACC', 'NMI', 'ARI']
# 05 中的 effect 名称 -> LMM 公式项名称
EFFECT_ORDER = ['K', 'ML', 'CL', 'KxML', 'KxCL', 'MLxCL', 'KxMLxCL']
EFFECT_TO_TERM = {
    'K': 'Kc', 'ML': 'MLc', 'CL': 'CLc',
    'KxML': 'Kc:MLc', 'KxCL': 'Kc:CLc', 'MLxCL': 'MLc:CLc',
    'KxMLxCL': 'Kc:MLc:CLc',
}
TERM_TO_EFFECT = {v: k for k, v in EFFECT_TO_TERM.items()}
EFFECT_LABELS = {
    'K': 'K', 'ML': 'ML', 'CL': 'CL',
    'KxML': 'K×ML', 'KxCL': 'K×CL', 'MLxCL': 'ML×CL', 'KxMLxCL': 'K×ML×CL',
}

df = pd.read_csv(INPUT_PATH)
for c in ['K', 'ML', 'CL']:
    df[c] = df[c].astype(int)

# 关键：因子编码为 ±0.5（effect coding）。若用 0/1 哑变量，带交互项时
# 低阶系数会退化成“其余因子全关时的简单效应”（即 K vs None），而不是平均主效应。
# 编码 ±0.5 后：Kc 系数 = K 主效应，Kc:MLc = K×ML 交互（差值之差），依此类推。
for c in ['K', 'ML', 'CL']:
    df[c + 'c'] = df[c].astype(float) - 0.5

# %%
# ---------- 1) LMM 推断 ----------
# 公式 Kc*MLc*CLc 的系数在平衡设计下恰好等于因子主效应 / 交互效应。
# sample 是实验单位（每个样本接受全部 8 种处理），因此对处理效应做推断时
# 必须允许“处理效应在样本间变化”-> 随机斜率（maximum random-effects structure）。
# 只放随机截距会把 seed 当独立重复、严重低估 SE（反保守），故不作为主模型。
lmm_rows = []
for m in METRICS:
    formula = '%s ~ Kc * MLc * CLc' % m
    res = None
    used_re = None
    last_err = None
    for re_formula in ['~Kc*MLc*CLc', '~Kc+MLc+CLc', None]:
        for method in ['lbfgs', 'bfgs', 'powell']:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    kw = {} if re_formula is None else {'re_formula': re_formula}
                    model = smf.mixedlm(formula, data=df, groups=df['sample'], **kw)
                    res = model.fit(reml=True, method=method)
                used_re = 'random_intercept' if re_formula is None else re_formula
                break
            except Exception as e:  # noqa: BLE001
                last_err = e
        if res is not None:
            break
    if res is None:
        raise RuntimeError('LMM failed for %s: %s' % (m, last_err))
    print('LMM %s: random effects = %s' % (m, used_re))
    ci = res.conf_int()
    for effect in EFFECT_ORDER:
        term = EFFECT_TO_TERM[effect]
        lmm_rows.append({
            'metric': m,
            'effect': effect,
            'term': term,
            'beta': float(res.params[term]),
            'se': float(res.bse[term]),
            'z': float(res.tvalues[term]),
            'p': float(res.pvalues[term]),
            'ci95_low': float(ci.loc[term, 0]),
            'ci95_high': float(ci.loc[term, 1]),
            're_structure': used_re,
        })

lmm = pd.DataFrame(lmm_rows)
lmm.to_csv(os.path.join(OUT_META, 'lmm_effects.csv'), index=False)
print('=== LMM effects (random slopes: sample, n=12) ===')
print(lmm.to_string(index=False))

# %%
# ---------- 2) 样本级（n=12）检验作为稳健性交叉验证 ----------
eff = pd.read_csv(EFFECTS_PATH)
sample_rows = []
for m in METRICS:
    for effect in EFFECT_ORDER:
        vals = eff[(eff['metric'] == m) & (eff['effect'] == effect)]['mean'].values
        n = len(vals)
        t_stat, p_t = stats.ttest_1samp(vals, 0.0)
        try:
            _, p_w = stats.wilcoxon(vals)
        except Exception:  # noqa: BLE001
            p_w = np.nan
        sample_rows.append({
            'metric': m,
            'effect': effect,
            'n_samples': n,
            'mean': float(vals.mean()),
            'sd': float(vals.std(ddof=1)),
            'n_positive': int((vals > 0).sum()),
            't': float(t_stat),
            'p_t': float(p_t),
            'p_wilcoxon': float(p_w),
        })
sample_tests = pd.DataFrame(sample_rows)
sample_tests.to_csv(os.path.join(OUT_META, 'sample_level_tests.csv'), index=False)
print('\n=== Sample-level tests (n=12) ===')
print(sample_tests.to_string(index=False))

# %%
# ---------- 3) 交互图数据：样本级 cell mean -> 跨样本均值 ± 95%CI ----------
def sample_cell_means(metric):
    return (df.groupby(['sample', 'K', 'ML', 'CL'])[metric]
            .mean().reset_index())


def agg_across_samples(g):
    v = g.values
    n = len(v)
    se = v.std(ddof=1) / np.sqrt(n)
    tcrit = stats.t.ppf(0.975, n - 1)
    return pd.Series({'mean': v.mean(), 'ci': tcrit * se, 'n': n})


def collapsed_curve(cell, metric, x, line, collapse):
    # 先在每个样本内把 collapse 因子两水平平均掉，再跨样本汇总
    tmp = (cell.groupby(['sample', x, line])[metric].mean().reset_index())
    stats_df = (tmp.groupby([x, line])[metric]
                .apply(agg_across_samples).unstack())
    return stats_df.reset_index()


def cell_curve(cell, metric, keys):
    return (cell.groupby(keys)[metric]
            .apply(agg_across_samples).unstack()
            .reset_index())

# %%
# 每个指标一张：3 个两两交互 + 1 个三阶交互
for m in METRICS:
    cell = sample_cell_means(m)
    fig, axes = plt.subplots(1, 4, figsize=(21, 4.8))

    specs = [
        ('K', 'ML', 'CL', 'K × ML (collapse CL)'),
        ('K', 'CL', 'ML', 'K × CL (collapse ML)'),
        ('ML', 'CL', 'K', 'ML × CL (collapse K)'),
    ]
    for ax, (x, line, collapse, title) in zip(axes[:3], specs):
        cur = collapsed_curve(cell, m, x, line, collapse)
        for lv, g in cur.groupby(line):
            g = g.sort_values(x)
            ax.errorbar(g[x], g['mean'], yerr=g['ci'], marker='o',
                        capsize=4, lw=1.8, label='%s=%d' % (line, lv))
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['%s=off' % x, '%s=on' % x])
        ax.set_xlabel(x)
        ax.set_ylabel(m)
        ax.set_title(title)
        ax.axhline(0, color='grey', ls='--', lw=0.8)
        ax.legend(title=line, fontsize=8)

    # 三阶：x=K，四条线对应 (ML,CL) 的 4 种组合
    ax = axes[3]
    cur3 = cell_curve(cell, m, ['K', 'ML', 'CL'])
    for (ml, cl), g in cur3.groupby(['ML', 'CL']):
        g = g.sort_values('K')
        ax.errorbar(g['K'], g['mean'], yerr=g['ci'], marker='o', capsize=4,
                    lw=1.8, label='ML=%d, CL=%d' % (ml, cl))
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['K=off', 'K=on'])
    ax.set_xlabel('K')
    ax.set_ylabel(m)
    ax.set_title('K × ML × CL')
    ax.axhline(0, color='grey', ls='--', lw=0.8)
    ax.legend(title='(ML, CL)', fontsize=8)

    fig.suptitle('%s: interaction plots (mean ± 95%% CI across 12 samples)' % m)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'interaction_%s.png' % m),
                dpi=150, bbox_inches='tight')
    plt.close(fig)

# %%
# 单独主图：ARI 两两交互（论文常用主指标）
cell = sample_cell_means('ARI')
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
specs = [
    ('K', 'ML', 'CL', 'K × ML (collapse CL)'),
    ('K', 'CL', 'ML', 'K × CL (collapse ML)'),
    ('ML', 'CL', 'K', 'ML × CL (collapse K)'),
]
for ax, (x, line, collapse, title) in zip(axes, specs):
    cur = collapsed_curve(cell, 'ARI', x, line, collapse)
    for lv, g in cur.groupby(line):
        g = g.sort_values(x)
        ax.errorbar(g[x], g['mean'], yerr=g['ci'], marker='o', capsize=4,
                    lw=1.8, label='%s=%d' % (line, lv))
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['%s=off' % x, '%s=on' % x])
    ax.set_xlabel(x)
    ax.set_ylabel('ARI')
    ax.set_title(title)
    ax.axhline(0, color='grey', ls='--', lw=0.8)
    ax.legend(title=line, fontsize=8)
fig.suptitle('ARI: pairwise interaction plots (mean ± 95% CI across 12 samples)')
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, 'interaction_ARI_pairwise.png'),
            dpi=150, bbox_inches='tight')
plt.close(fig)

# %%
# ---------- 4) 森林图 ----------
for m in METRICS:
    sub = lmm[lmm['metric'] == m].set_index('effect').reindex(EFFECT_ORDER)
    smeans = (sample_tests[sample_tests['metric'] == m]
              .set_index('effect').reindex(EFFECT_ORDER)['mean'])
    y = np.arange(len(EFFECT_ORDER))
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    xerr = np.vstack([sub['beta'] - sub['ci95_low'],
                      sub['ci95_high'] - sub['beta']])
    ax.errorbar(sub['beta'], y, xerr=xerr, fmt='o', color='C0',
                capsize=4, label='LMM (random slopes: sample)')
    ax.scatter(smeans, y, marker='x', color='C1', s=45,
               label='sample mean (n=12)')
    ax.axvline(0, color='grey', ls='--', lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([EFFECT_LABELS[e] for e in EFFECT_ORDER])
    ax.set_xlabel('%s effect' % m)
    ax.set_title('%s: main effects & interactions (95%% CI)' % m)
    ax.legend(fontsize=8, loc='best')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'forest_%s.png' % m),
                dpi=150, bbox_inches='tight')
    plt.close(fig)

# 合并森林图（3 指标并排）
fig, axes = plt.subplots(1, len(METRICS), figsize=(18, 4.8), sharey=True)
y = np.arange(len(EFFECT_ORDER))
for i, (ax, m) in enumerate(zip(axes, METRICS)):
    sub = lmm[lmm['metric'] == m].set_index('effect').reindex(EFFECT_ORDER)
    xerr = np.vstack([sub['beta'] - sub['ci95_low'],
                      sub['ci95_high'] - sub['beta']])
    ax.errorbar(sub['beta'], y, xerr=xerr, fmt='o', color='C0',
                capsize=4, label='LMM 95% CI')
    ax.axvline(0, color='grey', ls='--', lw=1)
    ax.set_title(m)
    ax.set_xlabel('%s effect' % m)
    if i == 0:
        ax.set_yticks(y)
        ax.set_yticklabels([EFFECT_LABELS[e] for e in EFFECT_ORDER])
    ax.legend(fontsize=8, loc='best')
fig.suptitle('Main effects & interactions across metrics (LMM, 95% CI)')
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, 'forest_all_metrics.png'),
            dpi=150, bbox_inches='tight')
plt.close(fig)

# %%
# ---------- 5) 汇总表：LMM + 样本级检验 ----------
summary = lmm.merge(
    sample_tests[['metric', 'effect', 'mean', 'sd', 'n_positive',
                  'p_t', 'p_wilcoxon']],
    on=['metric', 'effect'], how='left')
summary['lmm_sig'] = summary['p'] < 0.05
summary['sample_t_sig'] = summary['p_t'] < 0.05
summary = summary.sort_values(['metric', 'effect']).reset_index(drop=True)
summary.to_csv(os.path.join(OUT_META, 'lmm_n_sample_summary.csv'), index=False)
print('\n=== Combined summary ===')
print(summary.to_string(index=False))
print('\nSaved LMM/sample tables and interaction/forest figures to:')
print(' ', OUT_META, '(lmm_effects.csv, sample_level_tests.csv, lmm_n_sample_summary.csv)')
print(' ', OUT_DIR, '(interaction_*.png, forest_*.png)')
# %%
