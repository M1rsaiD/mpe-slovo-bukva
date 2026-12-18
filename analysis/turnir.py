#!/usr/bin/env python3
"""Numbers of the pre-registered tournament (Tables 9, 10, S14): out/turnir.json.

python3 -I analysis/turnir.py results/tournament results/tournament/stand out
Inputs: correctness vectors (vectors/summary/), bootstrap.json and the stand outputs turnir_summary.csv and pairs.md.
Pairs: paired bootstrap over signers, as the stand; the main pairs, E3 and P30 are asserted against pairs.md.
Signers worse are counted exactly (an exact tie d_s = 0 is not a loss).
"""
import csv, gzip, json, sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import numpy as np

EX, OFF, OUT = (Path(a) for a in sys.argv[1:4])
BJ = json.load(open(EX / 'bootstrap.json', encoding='utf-8'))
BOOT, BMAIN, ORDER = BJ['BOOT'], BJ['B_MAIN'], BJ['signer_order']
MAIN_LEVEL = 1 - 0.01 / 8  # П6: m = 8 главных пар
SHIFT = 2.71               # П18: недобор порта Sohn в Э0 (среднее сырых разностей эпох 20–83)
SUM = list(csv.DictReader(open(OFF / 'turnir_summary.csv', encoding='utf-8')))
COND = {'Slovo': 'scratch', 'Bukva': 'scratch', 'UzSL': 'transfer'}
MAIN_RECIPE = lambda m: 'shared' if m in ('SL-GCN', 'ST-GCN') else 'native'

def per_signer(ds, model, kind='single', members=1, recipe=None, cond=None):
    p = EX / 'vectors/summary' / ds / model / kind / str(members) / (recipe or MAIN_RECIPE(model)) / f'{cond or COND[ds]}.csv.gz'
    num, den, recs = defaultdict(Fraction), defaultdict(int), []
    for r in csv.DictReader(gzip.open(p, 'rt', encoding='utf-8')):
        recs.append(r['rec'])
        if r['signer'] == 'other': continue
        f = Fraction(r['value']).limit_denominator(10)
        assert abs(float(f) - float(r['value'])) < 1e-12
        num[r['signer']] += f; den[r['signer']] += 1
    return num, den, recs

def pair(ds, a, b, level):
    na, den, ra = per_signer(ds, **a); nb, _, rb = per_signer(ds, **b)
    assert ra == rb, (a, b)
    o = ORDER[ds]
    d = np.array([float((na[s] - nb[s]) / den[s]) for s in o])
    n = np.array([float(na[s] - nb[s]) for s in o]); w = np.array([den[s] for s in o], float)
    B = BMAIN if level > 0.99 else BOOT[ds]['B']
    idx = np.random.default_rng(BOOT[ds]['seed']).integers(0, len(o), (B, len(o)))
    q = [(1 - level) / 2, (1 + level) / 2]
    lo, hi = 100 * np.quantile(d[idx].mean(1), q)
    mlo, mhi = 100 * np.quantile(n[idx].sum(1) / w[idx].sum(1), q)
    worse = sum(1 for s in o if na[s] < nb[s])
    return {'delta': 100 * d.mean(), 'ci': [lo, hi], 'level': level, 'micro': 100 * n.sum() / w.sum(), 'micro_ci': [mlo, mhi],
            'worse': worse, 'n_signers': len(o), 'better_signers': sum(1 for s in o if na[s] > nb[s])}

def verdict(p): return 'better' if p['ci'][0] > 0 else 'worse' if p['ci'][1] < 0 else 'not established'
S = lambda **k: k

N = {'source': {'vectors': str(EX), 'summary': str(OFF / 'turnir_summary.csv'), 'stand_commit': BJ['stand']['commit']}}
# 1. Одиночки и ансамбли из сводки (top-1 macro [99 % ДИ], цена)
N['summary'] = [{k: r[k] for k in ('dataset', 'model', 'kind', 'members', 'recipe', 'condition', 'top1', 'top1_lo', 'top1_hi', 'gflops', 'params_m', 'latency_ms', 'n_seeds')} for r in SUM]
# 2. Главные пары (99,875 %)
N['main'] = {}
for ds in ('Slovo', 'UzSL'):
    for other in ('A1', 'SL-GCN'):
        p = pair(ds, S(model='Sohn'), S(model=other), MAIN_LEVEL)
        p['verdict'] = verdict(p); p['shifted'] = {'delta': p['delta'] + SHIFT, 'ci': [c + SHIFT for c in p['ci']]}
        p['shifted']['verdict'] = verdict(p['shifted'])
        N['main'][f'{ds}: Sohn - {other}'] = p
# 3. Справочные пары (95 %)
ref = {}
for ds in ('Slovo', 'UzSL', 'Bukva'):
    for other in ('SL-GCN', 'ST-GCN', 'A2', 'MPK_large'):
        ref[f'{ds}: A1 - {other}'] = pair(ds, S(model='A1'), S(model=other), 0.95)
for other in ('A1', 'SL-GCN'):
    ref[f'Bukva: Sohn - {other}'] = pair('Bukva', S(model='Sohn'), S(model=other), 0.95)
for ds in ('Slovo', 'Bukva', 'UzSL'):  # группа 3: рецепт авторов против общего
    ref[f'{ds}: Sohn native - Sohn shared'] = pair(ds, S(model='Sohn', recipe='native'), S(model='Sohn', recipe='shared'), 0.95)
ref['UzSL scratch: Sohn native - Sohn shared'] = pair('UzSL', S(model='Sohn', recipe='native', cond='scratch'), S(model='Sohn', recipe='shared', cond='scratch'), 0.95)  # П30
for m in ('Sohn', 'A1', 'SL-GCN', 'A2', 'MPK_large', 'ST-GCN'):  # перенос − с нуля на корпусе, все шесть
    ref[f'UzSL: {m} transfer - scratch'] = pair('UzSL', S(model=m, cond='transfer'), S(model=m, cond='scratch'), 0.95)
ref['UzSL: Sohnx5 - Sohn'] = pair('UzSL', S(model='Sohn', kind='ens_homo', members=5), S(model='Sohn'), 0.95)
ref['Slovo: Sohnx5 - Sohn'] = pair('Slovo', S(model='Sohn', kind='ens_homo', members=5), S(model='Sohn'), 0.95)
for ds, comp in (('Slovo', 'A2+MPK_large+ST-GCN+SL-GCN×2'), ('UzSL', 'MPK_large×2+ST-GCN+SL-GCN×2*')):
    ref[f'{ds}: mixed5 - Sohnx5'] = pair(ds, S(model=comp, kind='ens_mixed', members=5, recipe='native'), S(model='Sohn×5', kind='ens_mixed', members=5, recipe='native'), 0.95)
    ref[f'{ds}: mixed5 - Sohnx5']['composition'] = comp
for k, p in ref.items(): p['verdict'] = verdict(p)
# +2,71 к каждому сравнению переноса с другой моделью (П18): знак — по стороне, где стоит перенос
for k, sgn in (('Bukva: Sohn - A1', 1), ('Bukva: Sohn - SL-GCN', 1), ('Slovo: mixed5 - Sohnx5', -1), ('UzSL: mixed5 - Sohnx5', -1)):
    p = ref[k]; p['shifted'] = {'delta': p['delta'] + sgn * SHIFT, 'ci': [c + sgn * SHIFT for c in p['ci']]}
    p['shifted']['verdict'] = verdict(p['shifted'])
N['reference'] = ref
# Э3 (П25): Sohn×3 − Sohn, 99 % перцентильный и t, нужны оба
from scipy import stats
N['e3'] = {}
for ds in ('Slovo', 'UzSL'):
    na, den, _ = per_signer(ds, 'Sohn', 'ens_homo', 3); nb, _, _ = per_signer(ds, 'Sohn')
    d = 100 * np.array([float((na[s] - nb[s]) / den[s]) for s in ORDER[ds]])
    idx = np.random.default_rng(BOOT[ds]['seed']).integers(0, len(d), (BMAIN, len(d)))
    lo, hi = np.quantile(d[idx].mean(1), [0.005, 0.995]); h = stats.t.ppf(0.995, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    N['e3'][f'{ds}: Sohnx3 - Sohn'] = {'delta': d.mean(), 'ci': [lo, hi], 't_ci': [d.mean() - h, d.mean() + h],
                                       'established': bool((lo > 0 and d.mean() - h > 0) or (hi < 0 and d.mean() + h < 0))}

# самопроверка: главные пары = печать официального pairs.md (Δ, ДИ, micro)
txt = open(OFF / 'pairs.md', encoding='utf-8').read()
f2 = lambda x: f'{x:+.2f}'
for key, p in N['main'].items():
    ds, rest = key.split(': '); other = rest.split(' - ')[1]
    line = f"| {ds} | наша реализация Sohn − {other} | {f2(p['delta'])} | [{f2(p['ci'][0])}; {f2(p['ci'][1])}] |"
    assert line in txt, line
    assert f"{f2(p['micro'])} [{f2(p['micro_ci'][0])}; {f2(p['micro_ci'][1])}]" in txt, key
for key, p in N['e3'].items():  # Э3 = печать pairs.md
    assert f"| {f2(p['delta'])} | [{f2(p['ci'][0])}; {f2(p['ci'][1])}] | [{f2(p['t_ci'][0])}; {f2(p['t_ci'][1])}] |" in txt, key
p = ref['UzSL scratch: Sohn native - Sohn shared']  # П30, корпус с нуля
assert f"| {f2(p['delta'])} | [{f2(p['ci'][0])}; {f2(p['ci'][1])}] |" in txt.split('Корпус с нуля:')[1]
OUT.mkdir(parents=True, exist_ok=True)
json.dump(N, open(OUT / 'turnir.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
for k, p in {**N['main'], **ref}.items():
    print(f"{k:45s} {f2(p['delta'])} [{f2(p['ci'][0])}; {f2(p['ci'][1])}] {p['verdict']:16s} хуже {p['worse']}/{p['n_signers']} лучше {p['better_signers']}")
print('самопроверка против pairs.md: главные пары совпали')
