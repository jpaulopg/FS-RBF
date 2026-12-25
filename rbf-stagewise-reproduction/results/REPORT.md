# Reimplementação dos experimentos do artigo RBF stagewise

O código original foi perdido; tudo abaixo é uma **reimplementação a partir do texto do artigo**, não o código original. Os números ficam próximos dos publicados, não idênticos.

## O que foi rodado
- Bases reais (12 divisões pareadas 60/20/20, MCAR/MAR a 10/30/50 %, máscara em blocos a 30 %, tetos de 1 a 4 grupos e caminho livre, ablação de suporte fixo com γ em 0, 0,25, 0,5, 1): Concrete, Airfoil, Auto MPG, Automobile (alvo preço, 15 variáveis numéricas, faltantes naturais mantidos; condição "Natural" extra) e Red Wine (vermelho, qualidade).
- Simulações: linear, não linear aditiva e spreads desiguais, 20 réplicas, seis condições de máscara.
- Métodos: FSIG, RBF-Imp, RBF-Mean, RBF-Cov, Imp+Mask, GAM (group lasso), HistGB.

## Fidelidade à tabela principal
Em 72 células (Concrete, Airfoil, Auto MPG; FSIG/Imp/Mean/Cov; 10/30/50 %) a diferença absoluta entre o RMSE reproduzido e o publicado tem mediana 0.098 e máximo 0.518 (`table_real_stagewise_variants.csv`). Na tabela sintética as diferenças ficam abaixo de 0,03 (`table_synthetic.csv`). Para Automobile e Red Wine não tenho os valores publicados à mão; só os reproduzidos são mostrados.

## Tabela expandida (RMSE, caminho livre, 30 %)
| data       | setting   |     fsig |      imp |     mean |      cov |     mask |      gam |   histgb |
|:-----------|:----------|---------:|---------:|---------:|---------:|---------:|---------:|---------:|
| Airfoil    | Block     |    5.74  |    5.542 |    5.581 |    5.705 |    5.549 |    5.572 |    4.705 |
| Airfoil    | MCAR/MAR  |    5.772 |    5.588 |    5.611 |    5.716 |    5.605 |    5.586 |    4.591 |
| AutoMPG    | Block     |    4.319 |    3.867 |    3.828 |    3.867 |    3.869 |    3.848 |    4.033 |
| AutoMPG    | MCAR/MAR  |    3.84  |    3.427 |    3.355 |    3.383 |    3.42  |    3.332 |    3.692 |
| Automobile | Block     | 4319.7   | 4099.8   | 4137.6   | 3994     | 4345.5   | 4154.7   | 4238     |
| Automobile | MCAR/MAR  | 4149.1   | 4113.6   | 4039.1   | 3974.6   | 4187.6   | 3953.3   | 4363     |
| Automobile | Natural   | 3506.7   | 2837.2   | 2853.4   | 2841.6   | 2765.8   | 2671.3   | 3414.4   |
| Concrete   | Block     |   12.344 |   10.891 |   10.306 |   11.002 |   10.646 |   10.169 |    9.834 |
| Concrete   | MCAR/MAR  |   11.994 |   10.53  |    9.847 |   10.424 |   10.414 |    9.711 |    9.758 |
| RedWine    | Block     |    0.686 |    0.681 |    0.676 |    0.68  |    0.68  |    0.676 |    0.676 |
| RedWine    | MCAR/MAR  |    0.685 |    0.678 |    0.675 |    0.678 |    0.678 |    0.675 |    0.682 |
| linear     | MCAR/MAR  |    0.966 |    0.998 |    0.989 |    1.033 |    1.007 |    0.967 |    1.043 |
| nonlinear  | MCAR/MAR  |    1.835 |    1.135 |    1.071 |    1.112 |    1.142 |    1.066 |    1.139 |
| unequal    | MCAR/MAR  |    1.255 |    1.02  |    0.82  |    0.887 |    0.909 |    0.809 |    0.819 |

`table_expanded_comparators.csv` traz erro padrão e os valores publicados onde existem.

## Melhor método por linha, com e sem o GAM
Com o GAM (14 linhas): GAM 6, HistGB 3, RBF-Mean 3, RBF-Cov 1, FSIG 1. Sem o GAM: HistGB 5, RBF-Mean 5, RBF-Cov 2, Imp+Mask 1, FSIG 1. O GAM só vence no caminho livre; com teto de grupos ele fica atrás dos demais (figura). Detalhe por linha em `table_winners_with_without_gam.csv`.

![RMSE contra o teto de grupos](fig_rmse_vs_group_cap.png)

Em todas as cinco bases, com teto de 1 a 3 grupos o GAM tem o maior RMSE ou perto disso. Em Concrete o RBF-Mean tem o menor RMSE entre os métodos com teto nos tetos 2 a 4; nas demais bases as curvas dos métodos RBF se sobrepõem dentro dos intervalos.

## Ganho do RBF-Mean sobre o RBF-Imp (MCAR e MAR, média das divisões)
Intervalo de 95 % por bootstrap sobre as 12 divisões (`table_gain_mean_vs_imp.csv`):

| dataset    |   gain |   gain_pct |   ci_lo |   ci_hi |   splits |
|:-----------|-------:|-----------:|--------:|--------:|---------:|
| Concrete   |  0.521 |      5.007 |   0.4   |   0.657 |       12 |
| Airfoil    | -0.007 |     -0.129 |  -0.02  |   0.005 |       12 |
| AutoMPG    |  0.042 |      1.219 |   0.016 |   0.065 |       12 |
| Automobile | 48.674 |      1.199 | -13.233 | 109.326 |       12 |
| RedWine    |  0.001 |      0.146 |  -0     |   0.002 |       12 |

## Ablação de suporte fixo
`table_fixed_support_ablation.csv`: com o suporte fixo, a variância condicional cai com γ em todas as bases. O RMSE sobe com γ em Concrete (todas as 12 divisões), em Airfoil (10 de 12) e, por margem pequena, em Red Wine (9 a 10 de 12); em Auto MPG e Automobile ele não sobe de forma consistente (queda média em Auto MPG MCAR e em Automobile; subida em só 25 a 50 % das divisões).

## Escolhas assumidas (a regra exata não está no texto)
Regra do passo em bloco (bloco de maior norma do gradiente), tratamento do teto de grupos, solver do group lasso (22 penalidades, modelo nulo incluído), calibração do intercepto MAR, máscaras MCAR/MAR também no teste, definição do FSIG, seleção do HistGB por validação. Automobile: preço como alvo, variáveis categóricas excluídas, linhas sem preço removidas (201 de 205).

## Fora do escopo
Experimento de mudança de implantação (10 % → 50 %), varredura de γ em largura fixa e métricas de F1 de suporte, que não estavam no plano aprovado.
