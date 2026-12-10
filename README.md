<p align="center">
<img src="assets/capa.svg" alt="Detecção de Fraude em Transações" width="100%">
</p>

<h1 align="center">Detecção de Anomalias em Transações</h1>
<p align="center"><i>Modelos que encontram a fraude rara em cartões de crédito, avaliados pelo recall, pela precisão e pelo F1 da classe de fraude</i></p>

<p align="center">
<img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
<img src="https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white" alt="pandas">
<img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="scikit-learn">
<img src="https://img.shields.io/badge/XGBoost-1D4ED8?style=flat-square" alt="XGBoost">
<img src="https://img.shields.io/badge/SHAP-64748B?style=flat-square" alt="SHAP">
<img src="https://img.shields.io/badge/Google%20Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white" alt="Google Colab">
<img src="https://img.shields.io/badge/Lab-DIO-2563EB?style=flat-square" alt="Lab DIO">
</p>

<p align="center">
<a href="https://colab.research.google.com/github/sauloprado/deteccao-de-anomalias-em-transacoes/blob/main/deteccao_de_anomalias_em_transacoes.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Abrir no Colab"></a>
</p>

## Sumário

- [O problema](#o-problema)
- [Preparação dos dados](#preparação-dos-dados)
- [Comparação entre os modelos](#comparação-entre-os-modelos)
- [Limiar de decisão](#limiar-de-decisão)
- [O que o SHAP mostrou](#o-que-o-shap-mostrou)
- [O que mudei em relação à Expert](#o-que-mudei-em-relação-à-expert)
- [Como executar](#como-executar)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Créditos](#créditos)
- [Autor](#autor)

## O problema

Detectar fraude em transações reais de cartão de crédito. A base tem **284.807 transações** de cartões europeus, das quais só **492 são fraude (0,17%)**. `Time` marca o momento, `Amount` o valor, `Class` a resposta (1 = fraude) e `V1` a `V28` são variáveis transformadas por PCA para proteger a privacidade.

**Por que o desbalanceamento muda a avaliação:** um modelo que responde "não é fraude" para tudo acertou **99,83%** do conjunto de teste e não encontrou **nenhuma** das 95 fraudes. Por isso a acurácia sai de cena e todo o projeto é avaliado pela classe de fraude:

| Métrica | O que responde |
| --- | --- |
| **Recall** | Das fraudes reais, quantas o modelo encontrou |
| **Precisão** | Das transações marcadas como fraude, quantas eram fraude mesmo |
| **F1** | Equilíbrio entre recall e precisão |
| **PR-AUC** | Área sob a curva de precisão × recall, a mais útil em base desbalanceada |

## Preparação dos dados

| Etapa | Por quê |
| --- | --- |
| Remoção de **1.081 linhas duplicadas** antes da separação | Evita que a mesma transação caia no treino e no teste (vazamento) |
| `Amount_log = np.log1p(Amount)` | Reduz a cauda longa do valor |
| `Hour = (Time // 3600) % 24` | Variável de comportamento no tempo: a taxa de fraude chega a 1,7% em certas horas, contra menos de 0,2% na maior parte do dia |
| Treino/teste 80/20 com `stratify` | Mantém 0,17% de fraude nos dois (378 fraudes no treino, 95 no teste) |
| `StandardScaler` dentro de `Pipeline` | Padronização ajustada só no treino |

## Comparação entre os modelos

Resultados no conjunto de teste (56.746 transações, 95 fraudes), classe de fraude:

| Modelo | Limiar | Recall | Precisão | F1 | PR-AUC | Fraudes pegas | Alarmes falsos |
| --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Regressão logística (baseline) | 0,5 | 0,59 | 0,85 | 0,70 | 0,70 | 56/95 | 10 |
| Regressão logística balanceada | 0,5 | 0,87 | 0,05 | 0,10 | 0,68 | 83/95 | 1.432 |
| Regressão logística + undersampling | 0,5 | 0,87 | 0,07 | 0,13 | 0,49 | 83/95 | 1.150 |
| Random Forest (`balanced`) | 0,5 | 0,73 | 0,96 | 0,83 | 0,81 | 69/95 | 3 |
| Random Forest (limiar ajustado) | 0,2 | 0,79 | 0,88 | 0,83 | 0,81 | 75/95 | 10 |
| XGBoost (`scale_pos_weight`) | 0,5 | 0,78 | 0,88 | 0,83 | 0,81 | 74/95 | 10 |
| XGBoost + oversampling | 0,5 | 0,78 | 0,91 | 0,84 | 0,81 | 74/95 | 7 |
| **XGBoost ajustado (GridSearchCV)** | **0,1** | **0,80** | **0,90** | **0,85** | **0,84** | **76/95** | **8** |

**Leitura:** recall alto sozinho engana tanto quanto a acurácia. Peso `balanced` e reamostragem na regressão logística pegam 83 fraudes, mas geram mais de mil alarmes falsos (precisão de 5% a 7%), volume que nenhuma equipe de análise absorve. Os modelos de árvore separam bem melhor as classes, e o XGBoost ajustado entregou o melhor equilíbrio: **recall de 0,59 para 0,80 e F1 de 0,70 para 0,85** em relação ao baseline, com só 8 alarmes falsos.

O notebook traz ainda o relatório de classificação de cada modelo, as matrizes de confusão, a curva ROC e a curva de precisão × recall.

## Limiar de decisão

O roteiro da Expert baixa o limiar de 0,5 para 0,3. Aqui o limiar foi **escolhido, e não fixado**:

1. Probabilidades **fora da dobra** (`cross_val_predict`, 3 dobras) no treino, para não escolher o limiar olhando o teste;
2. Varredura de 0,05 a 0,95, escolhendo o **maior F2** (o recall pesa o dobro da precisão, porque deixar passar uma fraude custa mais do que revisar um alarme);
3. Aplicação única no teste.

**Limiar escolhido: 0,1.** No XGBoost ajustado, o limiar 0,5 pegava 72/95 fraudes com 2 alarmes falsos. Com 0,1, passou a pegar 76/95 com 8. O 0,3 do roteiro não mudou o recall nesse modelo (72/95).

Um achado curioso: o GridSearchCV preferiu `scale_pos_weight=1`. Com o limiar ajustado depois do treino, o balanceamento passa a ser feito na decisão, e o peso de classe deixa de ser necessário.

## O que o SHAP mostrou

SHAP (`TreeExplainer`) no XGBoost ajustado, sobre todas as fraudes do teste e mais 3.000 transações normais:

- **V4, V14, V12, V10 e V11** concentram a decisão (maiores |SHAP| médios: 1,22 · 0,96 · 0,87 · 0,87 · 0,36);
- Valores **baixos** de V14, V12 e V10 e valores **altos** de V4 e V11 empurram a transação para fraude;
- `Hour` e `Amount_log`, as variáveis criadas na preparação, aparecem entre as 15 mais importantes;
- O gráfico em cascata (*waterfall*) explica uma fraude real detectada com probabilidade 0,987, variável por variável.

## O que mudei em relação à Expert

| No roteiro da Expert | O que fiz a mais |
| --- | --- |
| Separação treino/teste | Remoção das 1.081 duplicadas **antes** da separação, para evitar vazamento |
| `log1p` do valor e padronização | Nova variável `Hour`, de comportamento no tempo |
| Limiar fixo em 0,3 | Limiar escolhido pelo maior F2 em probabilidades fora da dobra, sem tocar no teste |
| GridSearchCV escolhendo pelo recall | Mantido para a regressão logística, mostrando o custo em precisão, e nova busca no XGBoost pela **PR-AUC** |
| Random Forest com `class_weight` | Random Forest no `Pipeline` com ajuste de limiar (sugestão da própria Expert) |
| Sugestão de testar under e oversampling | Os dois testados na regressão logística e no XGBoost, só no treino |
| Comparação dos modelos | Tabela única com recall, precisão, F1, PR-AUC, fraudes pegas e alarmes falsos |

**Limitação:** o teste tem 95 fraudes, então cada fraude a mais ou a menos muda o recall em cerca de 1 ponto. Diferenças pequenas entre os melhores modelos devem ser lidas com cautela.

## Como executar

**No Colab (recomendado):** clique no botão **Abrir no Colab** acima e use **Ambiente de execução → Executar tudo**. A base é lida direto pelo link, nada para baixar.

**Localmente:**

```bash
git clone https://github.com/sauloprado/deteccao-de-anomalias-em-transacoes.git
cd deteccao-de-anomalias-em-transacoes
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt jupyter
jupyter notebook deteccao_de_anomalias_em_transacoes.ipynb
```

A base (`creditcard.csv`, cerca de 150 MB) **não fica no repositório**, porque passa do limite de 100 MB do GitHub. O notebook lê o arquivo pelo link público:

```python
DATA_URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
df = pd.read_csv(DATA_URL)
```

## Estrutura do repositório

```text
deteccao-de-anomalias-em-transacoes/
├── deteccao_de_anomalias_em_transacoes.ipynb # notebook completo, com tabelas e gráficos salvos
├── assets/
│   └── capa.svg
├── requirements.txt
├── .gitignore                                # impede que a base (.csv) entre no repositório
├── LICENSE
└── README.md
```

## Créditos

Base de dados: *Credit Card Fraud Detection* (transações de cartões europeus em setembro de 2013), disponibilizada pelo Machine Learning Group da Université Libre de Bruxelles e espelhada pelo TensorFlow no link acima. Roteiro do desafio: Lab **Detecção de Anomalias em Transações em Python** da [DIO](https://www.dio.me).

## Autor

**Saulo Prado** · Analista de Sistemas · Gestão de Ativos de TI, orçamento, automação e dashboards

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Saulo%20Prado-0A66C2?style=flat-square&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/saulo-prado-ab4a0b96/)
[![GitHub](https://img.shields.io/badge/GitHub-sauloprado-181717?style=flat-square&logo=github&logoColor=white)](https://github.com/sauloprado)
