# Regressão esparsa com covariáveis incompletas (GMM)

Códigos de dois estudos relacionados ao artigo de Veras et al. (FSIG, *Pattern Analysis and Applications*, 2019).

## `lars-elasticnet-gmm/`
LARS e elastic net rodando sobre estatísticas suficientes **esperadas** sob um GMM conjunto de (X, y) ajustado por EM com dados faltantes.
- `fsig_lars.py`: implementação (EM com NaN, solver LARS/lasso em forma de Gram, elastic net, seleção de K por AIC/BIC).
- `test_fsig_lars.py`: testes (validado contra o `lars_path` do scikit-learn).
- `benchmark_fsig_lars.py`, `real_benchmark.py`, `real_benchmark2.py`: experimentos com dados reais.
- `synth_experiments.py`, `plot_synth.py`: experimentos sintéticos A–F e figura-resumo.
- `main.tex`: texto do artigo (classe `elsarticle`).

## `rbf-stagewise-reproduction/`
Reimplementação, a partir da descrição do manuscrito, do stagewise aditivo com features RBF condicionais (FSIG, RBF-Imp, RBF-Mean, RBF-Cov, Imp+Mask, GAM com group lasso, HistGB).
O código original não estava disponível, então os números são próximos aos do manuscrito, mas não idênticos.
- `code/rbfsw.py`: GMM com dados faltantes, ativações RBF esperadas (Eq. 1), covariâncias por Monte Carlo, stagewise por grupos, group lasso, máscaras e simulações.
- `code/tasks.py`: tarefas executadas em paralelo.
- `results/`: tabelas CSV, figura e relatório.

## Dados
Os conjuntos (UCI) não são incluídos; baixe Concrete, Airfoil, Glass e Statlog Vehicle do repositório UCI.
