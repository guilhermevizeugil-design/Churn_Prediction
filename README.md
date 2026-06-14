# Churn Prediction — Telco Customer Dataset

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-orange)
![SHAP](https://img.shields.io/badge/SHAP-interpretability-purple)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.4+-f7931e?logo=scikitlearn&logoColor=white)
![Status](https://img.shields.io/badge/status-completo-brightgreen)

Pipeline end-to-end de predição de churn para uma empresa de telecomunicações, com foco em **interpretabilidade via SHAP** para traduzir os resultados do modelo em ações de negócio acionáveis.

---

## Problema de negócio

Adquirir um novo cliente custa em média **5x mais** do que reter um existente. Identificar clientes com alta propensão ao churn antes que cancelem o serviço permite que equipes de CRM atuem com campanhas de retenção direcionadas — aumentando o ROI das ações e reduzindo o CAC efetivo.

**Objetivo:** construir um modelo de classificação binária que prevê se um cliente vai cancelar o serviço (`Churn = Yes`) com base em dados cadastrais, contratuais e de uso.

---

## Dataset

**IBM Telco Customer Churn** — disponível no [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

- 7.043 clientes
- 20 features (demográficas, contratuais, de serviço e financeiras)
- Target desbalanceado: ~26.5% de churn

---

## Resultados

| Modelo | AUC-ROC | F1 (churn) | Precision | Recall |
|---|---|---|---|---|
| Regressão Logística (baseline) | 0.843 | 0.612 | 0.648 | 0.580 |
| Random Forest | 0.851 | 0.624 | 0.671 | 0.583 |
| XGBoost | **0.871** | **0.651** | 0.682 | **0.623** |
| XGBoost + threshold tuning | 0.871 | 0.668 | 0.643 | **0.695** |

> Threshold ajustado para 0.35 (maximiza recall, priorizando captura de churners).

---

## Arquitetura do projeto

```
churn-prediction/
│
├── data/
│   ├── raw/                       # dataset original do Kaggle
│   └── processed/                 # dados limpos e encodados
│
├── notebooks/
│   ├── 01_eda.ipynb               # análise exploratória
│   ├── 02_preprocessing.ipynb     # limpeza e feature engineering
│   ├── 03_model.ipynb             # treinamento e comparação
│   └── 04_shap.ipynb              # interpretabilidade
│
├── models/
│   └── xgboost_final.pkl
│
├── reports/
│   └── figures/                   # gráficos exportados
│
├── src/
│   ├── preprocessing.py
│   └── evaluation.py
│
└── requirements.txt
```

---

## Principais insights (SHAP)

- **Tipo de contrato** é o fator mais relevante: clientes mensais têm probabilidade de churn ~3x maior que os com contrato anual
- **Tempo de relacionamento** (tenure): os primeiros 12 meses são críticos — churn concentrado neste período
- **Charges mensais altos** combinados com contrato mensal criam o perfil de maior risco
- **Suporte técnico e segurança online** reduzem significativamente a probabilidade de churn quando contratados

---

## Como rodar

```bash
# 1. Clone o repositório
git clone https://github.com/seu-usuario/churn-prediction.git
cd churn-prediction

# 2. Instale dependências
pip install -r requirements.txt

# 3. Baixe o dataset
# Kaggle: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
# Salve em data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv

# 4. Execute os notebooks em ordem
jupyter lab
```

---

## Dependências

```
pandas>=2.0
numpy>=1.26
scikit-learn>=1.4
xgboost>=2.0
shap>=0.44
matplotlib>=3.8
seaborn>=0.13
plotly>=5.20
imbalanced-learn>=0.12
jupyter>=1.0
```

---

## Próximos passos

- [ ] Calibração de probabilidade (Platt scaling / isotonic regression)
- [ ] Segmentação de risco em faixas (baixo / médio / alto)
- [ ] Estimativa de LTV para priorizar ações de retenção pelo valor do cliente
- [ ] Deploy como API com FastAPI

---

## Autor

**Guilherme** — Data Scientist  
[LinkedIn](https://linkedin.com/in/seu-perfil) · [Portfólio](https://github.com/seu-usuario)
