import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
L = lambda n: json.load(open(f'synth_{n}.json'))
ms = lambda v: (np.mean(v), np.std(v) / np.sqrt(len(v)))
COL = {'oracle': '#444', 'mice': '#8a8a8a', 'lwd': '#bbb', 'cmi': '#1f77b4', 'literal': '#d62728',
       'plugin_y:K1': '#ff7f0e', 'plugin_y:bic': '#ff7f0e', 'exp_y:K1': '#2ca02c', 'exp_y:bic': '#2ca02c'}
LAB = {'oracle': 'oracle (sem falta)', 'mice': 'MICE', 'lwd': 'LWD', 'cmi': 'GMM-CMI (só X)', 'literal': 'esperado só X (artigo)',
       'plugin_y:K1': 'plugin + y', 'plugin_y:bic': 'plugin + y', 'exp_y:K1': 'esperado + y (nosso)', 'exp_y:bic': 'esperado + y (nosso)'}
fig, ax = plt.subplots(3, 3, figsize=(16, 13)); ax = ax.ravel()

A = L('A'); xs = sorted(A, key=float)
for k in ['oracle', 'cmi', 'literal', 'plugin_y:K1', 'exp_y:K1']:
    m = [ms(A[x][k]) for x in xs]
    ax[0].errorbar([float(x) for x in xs], [a for a, _ in m], [b for _, b in m], marker='o', color=COL[k], label=LAB[k], capsize=2)
ax[0].set(title='A. Termo de covariância × correlação entre features\n(1 gaussiana, 40% MCAR)', xlabel='correlação ρ', ylabel='NMSE de teste', yscale='log'); ax[0].legend(fontsize=8)

B = L('B'); xs = sorted(B, key=float)
for k in ['cmi', 'literal', 'plugin_y:K1', 'exp_y:K1']:
    m = [ms(B[x][k]) for x in xs]
    ax[1].errorbar([float(x) * 100 for x in xs], [a for a, _ in m], [b for _, b in m], marker='o', color=COL[k], label=LAB[k], capsize=2)
ax[1].axhline(1, color='k', ls=':'); ax[1].set(title='B. Atenuação dos coeficientes\n(fator de escala (θ̂·θ)/(θ·θ); 1 = sem viés)', xlabel='% de falta (MCAR)', ylabel='fator de encolhimento'); ax[1].legend(fontsize=8)

C = L('C'); Ks = sorted(C, key=int)
for k, c, lab in [('MICE', '#8a8a8a', 'MICE'), ('plugin_y K=1', '#ff7f0e', 'plugin + y, K=1'), ('exp_y K=1', '#98df8a', 'esperado + y, K=1'),
                  ('exp_y BIC', '#2ca02c', 'esperado + y, BIC'), ('exp_y AIC', '#17becf', 'esperado + y, AIC'), ('exp_y K=verdadeiro', '#006400', 'esperado + y, K verdadeiro')]:
    m = [ms(C[x][k]) for x in Ks]
    ax[2].errorbar([int(x) for x in Ks], [a for a, _ in m], [b for _, b in m], marker='o', color=c, label=lab, capsize=2)
ax[2].set(title='C. Nº de gaussianas × estrutura de clusters\n(40% MCAR, clusters separados)', xlabel='K verdadeiro', ylabel='NMSE de teste', yscale='log'); ax[2].legend(fontsize=7)

for k, c, lab in [('K_bic', '#2ca02c', 'BIC'), ('K_aic', '#17becf', 'AIC')]:
    m = [ms(C[x][k]) for x in Ks]
    ax[3].errorbar([int(x) + (0.04 if k == 'K_aic' else -0.04) for x in Ks], [a for a, _ in m], [b for _, b in m], marker='s', color=c, label=lab, capsize=2)
ax[3].plot([1, 4], [1, 4], 'k:', label='ideal'); ax[3].set(title='C′. K escolhido por AIC/BIC', xlabel='K verdadeiro', ylabel='K selecionado (média ± ep)'); ax[3].legend()

D = L('D'); mech = ['MCAR', 'MAR', 'MNAR']; w = 0.16
for i, k in enumerate(['lwd', 'mice', 'cmi', 'plugin_y:bic', 'exp_y:bic']):
    m = [ms(D[x][k]) if k in D[x] else (np.nan, 0) for x in mech]
    ax[4].bar(np.arange(3) + (i - 2) * w, [a for a, _ in m], w, yerr=[b for _, b in m], color=COL[k], label=LAB[k], capsize=2)
ax[4].set(title='D. Mecanismo de falta (40%)', xticks=range(3), xticklabels=mech, ylabel='NMSE de teste', yscale='log'); ax[4].legend(fontsize=8)

E = L('E'); Ps = sorted(E, key=int)
for k in ['oracle', 'mice', 'cmi', 'exp_y:bic']:
    m = [ms([v[0] for v in E[x][k]]) for x in Ps]
    ax[5].errorbar([int(x) for x in Ps], [a for a, _ in m], [b for _, b in m], marker='o', color=COL[k], label=LAB[k], capsize=2)
ax[5].set(title='E. Dimensão (N=100, 30% MCAR, 5 coef. ≠ 0)', xlabel='nº de features P', ylabel='NMSE de teste', xscale='log', yscale='log'); ax[5].legend(fontsize=8)
F = L('F'); ps = sorted(F, key=float)
for k, c, lab in [('MICE', '#8a8a8a', 'MICE'), ('plugin_y K=1', '#ff7f0e', 'plugin + y, K=1'), ('exp_y K=1', '#98df8a', 'esperado + y, K=1'),
                  ('exp_y K=2', '#006400', 'esperado + y, K=2 (verdadeiro)'), ('exp_y BIC', '#2ca02c', 'esperado + y, BIC'), ('exp_y AIC', '#17becf', 'esperado + y, AIC')]:
    m = [ms(F[x][k]) for x in ps]
    ax[6].errorbar([float(x) * 100 for x in ps], [a for a, _ in m], [b for _, b in m], marker='o', color=c, label=lab, capsize=2)
ax[6].set(title='F. 2 clusters, mesma média, correlações de sinal oposto', xlabel='% de falta (MCAR)', ylabel='NMSE de teste', yscale='log'); ax[6].legend(fontsize=7)
for k, c, lab in [('K_bic', '#2ca02c', 'BIC'), ('K_aic', '#17becf', 'AIC')]:
    m = [ms(F[x][k]) for x in ps]
    ax[7].errorbar([float(x) * 100 for x in ps], [a for a, _ in m], [b for _, b in m], marker='s', color=c, label=lab, capsize=2)
ax[7].axhline(2, color='k', ls=':'); ax[7].set(title='F′. K escolhido (verdadeiro = 2)', xlabel='% de falta (MCAR)', ylabel='K selecionado'); ax[7].legend()
ax[8].axis('off')
plt.tight_layout(); plt.savefig('synth_summary.png', dpi=130)

# tabelas em texto
def tab(name, d, f=lambda v: ms(v), keys=None):
    print(f'\n== {name}')
    for x in sorted(d, key=lambda z: (float(z) if z.replace('.', '').isdigit() else z)):
        ks = keys or [k for k in d[x] if not k.startswith('K_')]
        print(f'{x:>6}: ' + ' | '.join(f'{k}={f(d[x][k])[0]:.3f}±{f(d[x][k])[1]:.3f}' for k in ks if k in d[x]))
tab('A (NMSE)', A); tab('B (fator de escala)', B); tab('C (NMSE)', C)
print('\n== C: K escolhido (média)'); [print(x, 'BIC', round(np.mean(C[x]['K_bic']), 2), 'AIC', round(np.mean(C[x]['K_aic']), 2),
      'acerto BIC', np.mean(np.array(C[x]['K_bic']) == int(x)).round(2), 'acerto AIC', np.mean(np.array(C[x]['K_aic']) == int(x)).round(2)) for x in Ks]
tab('D (NMSE)', D)
print('\n== E (NMSE, F1)')
for x in Ps: print(x, ' | '.join(f"{k}: nmse={np.mean([v[0] for v in E[x][k]]):.3f} F1={np.mean([v[1] for v in E[x][k]]):.2f}" for k in E[x]))

tab('F (NMSE)', F)
print('\n== F: K escolhido'); [print(x, 'BIC', round(np.mean(F[x]['K_bic']), 2), 'AIC', round(np.mean(F[x]['K_aic']), 2), 'acerto BIC', np.mean(np.array(F[x]['K_bic']) == 2).round(2), 'acerto AIC', np.mean(np.array(F[x]['K_aic']) == 2).round(2)) for x in ps]
