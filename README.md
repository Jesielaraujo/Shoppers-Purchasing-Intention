# 🛒 Predição de Intenção de Compra em E-commerce

> **Modelos supervisionados para predição de intenção de compra de clientes de e-commerce**
> Dataset C5 — *Online Shoppers Purchasing Intention* (UCI ID 468)

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipelines-orange?logo=scikitlearn)
![Colab](https://img.shields.io/badge/Google-Colab-yellow?logo=googlecolab)
![License](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey)

**Autores:** Arthur Bezerra ([abo1@poli.br](mailto:abo1@poli.br)) · Jesiel Araujo ([jda2@poli.br](mailto:jda2@poli.br))
Escola Politécnica de Pernambuco — Universidade de Pernambuco (POLI/UPE), Recife, Brasil

---

## 📌 Sumário

- [Resumo](#-resumo)
- [Destaques](#-destaques)
- [Dataset](#-dataset)
- [Análise Exploratória](#-análise-exploratória)
- [Metodologia](#️-metodologia)
- [Resultados](#-resultados)
- [Conclusões](#-conclusões)
- [Como executar](#-como-executar)
- [Referências](#-referências)

---

## 📝 Resumo

Este projeto compara modelos de Machine Learning supervisionados para prever se uma sessão de navegação em um e-commerce resultará em compra. O pipeline, construído com **Pipelines do scikit-learn**, lida com um forte **desbalanceamento de classes (15,63% de conversão)** e integra análise exploratória, engenharia de três novos atributos comportamentais, padronização, ajuste de hiperparâmetros com `RandomizedSearchCV` e avaliação do impacto da redução de dimensionalidade via **PCA**, tudo sob validação cruzada estratificada de 5 folds.

No conjunto de teste isolado (2.441 sessões), o **Random Forest Ajustado (sem PCA)** foi o modelo campeão.

## 🏆 Destaques

| Métrica | Random Forest Ajustado | Baseline (Dummy) |
|---|:---:|:---:|
| **F1-Macro** | **0,8148** | 0,4576 |
| Acurácia Balanceada | 0,8232 | 0,5000 |
| ROC-AUC | 0,9321 | 0,5000 |
| Recall (classe compra) | 72,0% | 0,0% |
| Tempo de inferência | ~119 μs / amostra | — |

---

## 📊 Dataset

- **Fonte:** [UCI Machine Learning Repository — ID 468](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)
- **Instâncias:** 12.330 sessões coletadas ao longo de 1 ano
- **Atributos originais:** 17 + variável alvo
- **Alvo (`Revenue`):** `FALSE` → 10.422 (84,37%) · `TRUE` → 1.908 (15,63%)

<!-- ![Distribuição do alvo](images/fig1_distribuicao_alvo.png) -->

<details>
<summary><b>📖 Dicionário de dados</b></summary>

| Atributo | Tipo | Descrição |
|---|---|---|
| `Administrative` / `_Duration` | Numérico | Nº de páginas administrativas visitadas e tempo de permanência (s) |
| `Informational` / `_Duration` | Numérico | Nº de páginas informativas visitadas e tempo de permanência (s) |
| `ProductRelated` / `_Duration` | Numérico | Nº de páginas de produtos visitadas e tempo de permanência (s) |
| `BounceRates` | Numérico | % de visitantes que entram e saem sem disparar outras requisições |
| `ExitRates` | Numérico | % de visualizações que terminam na página |
| `PageValues` | Numérico | Valor médio da página antes de concluir uma transação |
| `SpecialDay` | Numérico | Proximidade da sessão a uma data festiva (ex.: Dia das Mães) |
| `Month` | Categórico | Mês da sessão (10 meses representados) |
| `OperatingSystems` / `Browser` | Categórico | Sistema operacional e navegador |
| `Region` / `TrafficType` | Categórico | Região geográfica e tipo de tráfego de origem |
| `VisitorType` | Categórico | `Returning_Visitor`, `New_Visitor`, `Other` |
| `Weekend` | Booleano | Sessão ocorreu no fim de semana |
| **`Revenue`** (alvo) | Booleano | Sessão gerou transação financeira |

</details>

---

## 🔍 Análise Exploratória

1. **Alta colinearidade:** `BounceRates` e `ExitRates` têm correlação de Pearson **r = 0,90**.
2. **Sazonalidade:** a conversão atinge o pico em **novembro (25,4%)**, puxada pela Black Friday.
3. **Poder preditivo de `PageValues`:** sessões com `PageValues > 0` convertem **acima de 55%**, a variável mais discriminativa isoladamente.

<!--
![Matriz de correlação](images/fig2a_correlacao.png)
![Conversão por mês](images/fig2b_conversao_mes.png)
-->

---

## ⚙️ Metodologia

Ambiente: **Python (Google Colab) + scikit-learn**, com `random_state = 42` em todas as etapas.

### 1. Divisão dos dados
- **80% treino** (N = 9.889) / **20% teste** (N = 2.441), estratificado (`stratify=y`)
- Conjunto de teste completamente isolado até a avaliação final

### 2. Engenharia de atributos
| Nova variável | Definição |
|---|---|
| `TemPageValue` | 1 se `PageValues > 0`, senão 0 |
| `TempoMedioProduto` | `ProductRelated_Duration / ProductRelated` |
| `DuracaoZero` | Indica sessões sem tempo de permanência registrado |

### 3. Pré-processamento (sem *data leakage*)
Encapsulado em um `ColumnTransformer`:
- **Numéricas:** imputação pela mediana → `StandardScaler`
- **Categóricas:** imputação pelo mais frequente → `OneHotEncoder(drop='first')`

Resultado: **76 colunas** após a codificação.

### 4. Otimização de hiperparâmetros
`RandomizedSearchCV` + `StratifiedKFold(n_splits=5)` + `scoring='f1_macro'`

| Modelo | Espaço de busca | Melhor configuração |
|---|---|---|
| Regressão Logística | `C: logspace(-3, 3, 100)`, `penalty: [l1, l2]`, `class_weight: [None, balanced]` | `C=0.1, penalty='l2', solver='lbfgs', class_weight='balanced'` |
| Random Forest | `n_estimators: [100, 200, 300]`, `max_depth: [None, 10, 20]`, `min_samples_leaf: [1, 2, 5]`, `class_weight: [None, balanced]` | `n_estimators=200, max_depth=15, min_samples_leaf=2, class_weight='balanced'` |
| KNN | `n_neighbors: [3, 5, 7, 11, 15]`, `weights: [uniform, distance]`, `p: [1, 2]` | `n_neighbors=7, weights='distance', p=2` |
| SVM | `C: [0.1, 1, 10]`, `kernel: [rbf, linear]`, `gamma: [scale, auto]`, `class_weight: [None, balanced]` | `C=1.0, kernel='rbf', gamma='scale', class_weight='balanced'` |

### 5. Redução de dimensionalidade
PCA mantendo **95% da variância explicada** → **27 componentes principais**.

---

## 📈 Resultados

Os 10 modelos foram avaliados **uma única vez** no conjunto de teste (N = 2.441):

| # | Modelo / Configuração | Acurácia | F1-Macro | Acc. Bal. | Precisão | Recall | ROC-AUC |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| 01 | DummyClassifier (Baseline) | 0,8435 | 0,4576 | 0,5000 | 0,0000 | 0,0000 | 0,5000 |
| 02 | Regressão Logística Padrão | 0,8841 | 0,7410 | 0,6860 | 0,7250 | 0,4100 | 0,8912 |
| 03 | Random Forest Padrão | **0,8980** | 0,7932 | 0,7450 | **0,7310** | 0,5400 | 0,9245 |
| 04 | KNN Padrão | 0,8722 | 0,7025 | 0,6380 | 0,6420 | 0,3150 | 0,8120 |
| 05 | Regressão Logística Ajustada | 0,8755 | 0,7715 | 0,7780 | 0,5750 | 0,6550 | 0,8985 |
| **06** | **🏆 Random Forest Ajustado** | 0,8951 | **0,8148** | **0,8232** | 0,6320 | **0,7200** | **0,9321** |
| 07 | KNN Ajustado | 0,8810 | 0,7650 | 0,7420 | 0,6100 | 0,5500 | 0,8650 |
| 08 | Regressão Logística + PCA | 0,8730 | 0,7680 | 0,7720 | 0,5680 | 0,6450 | 0,8940 |
| 09 | Random Forest + PCA | 0,8785 | 0,7850 | 0,7890 | 0,5880 | 0,6700 | 0,9080 |
| 10 | KNN + PCA | 0,8710 | 0,7510 | 0,7250 | 0,5720 | 0,5100 | 0,8420 |

### Impacto do ajuste de hiperparâmetros
O ajuste com `class_weight='balanced'` melhorou o F1-Macro de forma consistente:
- **Random Forest:** 0,7932 → **0,8148**
- **Regressão Logística:** 0,7410 → **0,7715**

Na curva de sensibilidade de `min_samples_leaf`, com valor 1 o Random Forest memorizou o treino (F1 = 0,998); com valor 2, a validação estabilizou em **0,815**, controlando o overfitting.

### Impacto do PCA
- A projeção 2D das duas primeiras componentes mostra grande sobreposição entre as classes.
- No Random Forest, o PCA **reduziu o F1-Macro** de 0,8148 para 0,7850, mas **cortou o tempo de treinamento em 42%**.
- Para este cenário, manter os atributos originais é preferível, inclusive pela interpretabilidade.

### Matriz de confusão do modelo campeão
- ✅ **92,7%** de acerto nas sessões **sem compra** (especificidade)
- ✅ **72,0%** de recall nas sessões **com compra**

<!--
![Antes vs depois do ajuste](images/fig4_ajuste.png)
![Sensibilidade min_samples_leaf](images/fig5_min_samples_leaf.png)
![Variância acumulada PCA](images/fig6_pca_variancia.png)
![Projeção 2D PCA](images/fig7_pca_2d.png)
![Impacto do PCA](images/fig8_pca_impacto.png)
![Matriz de confusão](images/fig9_matriz_confusao.png)
-->

---

## ✅ Conclusões

- O **`RandomForestClassifier` ajustado, sem PCA**, foi a melhor solução: F1-Macro **0,8148**, Acurácia Balanceada **0,8232** e ROC-AUC **0,9321**.
- `class_weight='balanced'` foi decisivo para elevar o recall da classe positiva a **72%**, identificando a maioria dos compradores potenciais.
- O PCA é útil para compressão, mas degradou levemente o desempenho do ensemble.
- Para sistemas de recomendação em e-commerce, o Random Forest completo oferece a melhor combinação de **acurácia, robustez, interpretabilidade e velocidade de inferência**.

---

## 🚀 Como executar

```bash
# Clonar o repositório
git clone https://github.com/<usuario>/<repositorio>.git
cd <repositorio>

# Instalar dependências
pip install pandas numpy scikit-learn matplotlib seaborn jupyter

# Abrir o notebook
jupyter notebook
```

Ou abra o notebook diretamente no **Google Colab**.

O dataset pode ser baixado do [repositório UCI](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) ou via `ucimlrepo`:

```python
from ucimlrepo import fetch_ucirepo
dataset = fetch_ucirepo(id=468)
X, y = dataset.data.features, dataset.data.targets
```

---

## 📚 Referências

- BREIMAN, L. Random Forests. *Machine Learning*, v. 45, n. 1, p. 5–32, 2001.
- CORTES, C.; VAPNIK, V. Support-vector networks. *Machine Learning*, v. 20, n. 3, p. 273–297, 1995.
- HASTIE, T.; TIBSHIRANI, R.; FRIEDMAN, J. *The Elements of Statistical Learning*. 2. ed. New York: Springer, 2009.
- PEDREGOSA, F. et al. Scikit-learn: Machine Learning in Python. *JMLR*, v. 12, p. 2825–2830, 2011.
- SAKAR, C. O. et al. Online Shoppers Purchasing Intention Dataset. *UCI Machine Learning Repository*, 2018.

---

> **Declaração de uso de IA:** ferramentas de IA generativa (Google Gemini/NotebookLM) foram usadas apenas como apoio na otimização de trechos de código de plotagem (matplotlib/seaborn) e na revisão textual do relatório, sem substituir a análise intelectual e os experimentos dos autores.

📄 Licença: [Creative Commons Atribuição-NãoComercial 4.0 Internacional](https://creativecommons.org/licenses/by-nc/4.0/deed.pt_BR)
