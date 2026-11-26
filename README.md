# Detecção de Anomalias em Transações de Cartão de Crédito

Projeto do desafio DIO *Detecção de Anomalias em Transações em Python* (Santander · Bradesco). Notebook que carrega transações reais de cartão de crédito, trata o desbalanceamento, compara modelos pela **classe de fraude** e explica as decisões com SHAP.

- Notebook: [`deteccao_anomalias.ipynb`](deteccao_anomalias.ipynb) (**saídas salvas**: tabelas e curvas)
- Imagens: [`imagens/`](imagens) (curvas ROC e PR, importância de variáveis, SHAP)
- Dataset (público, lido pelo link; **não** está no repositório, o arquivo passa do limite de 100 MB do GitHub):
  <https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv>

## Como rodar
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook deteccao_anomalias.ipynb           # ou abra no Google Colab
```
Precisa de internet (o `pd.read_csv` lê a URL) e leva alguns minutos (o GridSearch é a parte mais lenta). Também roda no Colab (instale `xgboost` e `shap` se faltarem).

## O problema e por que o desbalanceamento muda a avaliação
A base tem **284.807 transações e só 492 fraudes (0,173%)**. Um modelo que responde "não é fraude" para tudo tem **99,83% de acurácia e recall de fraude 0**: acerta quase sempre e não serve para nada. Por isso a avaliação olha a classe de fraude:
- **Recall:** das fraudes reais, quantas o modelo encontrou;
- **Precisão:** das marcadas como fraude, quantas eram mesmo;
- **F1:** equilíbrio entre as duas; e a curva de **precisão × recall**, mais informativa que a ROC aqui.

## Preparação dos dados
- `Amount` → `np.log1p` (distribuição muito assimétrica); `Time` descartada.
- `StandardScaler` dentro de um `Pipeline` (ajustado só no treino, sem vazamento).
- Split 80/20 com `stratify=y` (treino: 394 fraudes; teste: 98 fraudes, ambos ~0,17%).
- Variáveis `V1`–`V28` já vêm transformadas por PCA (anonimizadas).

## Comparação dos modelos (teste, limiar 0,5, classe fraude)

| Modelo | Precisão | Recall | F1 | PR AUC |
|---|---|---|---|---|
| Baseline "sempre normal" | – | 0,0000 | – | – |
| Regressão Logística (`class_weight='balanced'`) | 0,0577 | 0,9184 | 0,1086 | 0,7078 |
| Random Forest (`class_weight='balanced'`) | **0,9195** | 0,8163 | **0,8649** | **0,8665** |
| XGBoost (`scale_pos_weight`) | 0,6143 | **0,8776** | 0,7227 | 0,8582 |

A regressão logística acha quase todas as fraudes, mas gera **1.470 falsos alarmes** para 90 acertos (precisão de 5,8%): na prática, inviável. O Random Forest foi o melhor equilíbrio.

## Limiar de decisão e ajuste
Efeito do limiar no Random Forest:

| Limiar | Precisão | Recall | F1 | Falsos positivos | Fraudes perdidas |
|---|---|---|---|---|---|
| 0,5 | 0,9195 | 0,8163 | 0,8649 | 7 | 18 |
| 0,4 | 0,8632 | 0,8367 | 0,8497 | 13 | 16 |
| **0,3** | 0,7981 | 0,8469 | 0,8218 | 21 | 15 |
| 0,2 | 0,7565 | 0,8878 | 0,8169 | 28 | 11 |

**Limiar escolhido: 0,3.** Em fraude, perder uma fraude costuma custar mais que revisar uma transação honesta, então troco um pouco de precisão por recall (83 fraudes encontradas, 21 alarmes falsos, 15 fraudes perdidas no teste).

**GridSearchCV por recall (cuidado):** o melhor modelo do grid (`max_depth=8`) teve recall maior (0,898 em 0,3), mas a **precisão caiu para 0,2465** (F1 0,3868 vs 0,8218 do RF padrão). Escolher só por recall favorece modelos que "marcam tudo". Por isso o modelo final é o Random Forest padrão balanceado em limiar 0,3, e não o do grid. (O grid rodou numa subamostra de 40% do treino para economizar tempo.)

## O que o SHAP mostrou
No XGBoost, o gráfico global do SHAP mostra como mais influentes **V14** (de longe a mais forte), **V4, V10, V12 e V11**; no Random Forest, as mais importantes por impureza foram V14, V10, V4 e V12. Como são componentes PCA, não dá para dizer o que significam no mundo real, só que carregam sinal de fraude. O gráfico `imagens/shap_summary.png` mostra o sentido do efeito (valores baixos de V14 empurram para fraude).

## O que mudei em relação ao que a Expert fez
- Adicionei o **baseline "sempre normal"** para provar que a acurácia engana.
- Comparei **limiares** (0,5 a 0,1) com contagem de falsos positivos e fraudes perdidas, e **questionei o GridSearch por recall**, mostrando o custo em precisão.
- Testei **undersampling × oversampling × `class_weight`** (ideia de evolução do enunciado), com o mesmo Random Forest:

| Estratégia (limiar 0,5 / 0,3) | Precisão | Recall | F1 |
|---|---|---|---|
| `class_weight='balanced'` | 0,9195 / 0,7981 | 0,8163 / 0,8469 | 0,8649 / 0,8218 |
| Undersampling (10:1) | 0,5404 / 0,1606 | 0,8878 / 0,8980 | 0,6718 / 0,2724 |
| Oversampling (fraude = 10% dos normais) | 0,9412 / 0,8673 | 0,8163 / 0,8673 | 0,8743 / 0,8673 |

O undersampling joga fora muita informação e derruba a precisão; o oversampling simples ficou equivalente (ou ligeiramente melhor, no limiar 0,3) ao `class_weight`. **Ressalva:** são só 98 fraudes no teste e uma única divisão, então diferenças pequenas podem ser acaso; o ideal seria validação cruzada repetida.

## Imagens
![Curvas ROC e PR](imagens/curvas_roc_pr.png)
![Importância](imagens/importancia_variaveis.png)
![SHAP](imagens/shap_summary.png)

## Limitações
- Uma divisão treino/teste; sem validação cruzada na avaliação final.
- Dados de 2013 (cartões europeus); variáveis anonimizadas por PCA.
- Não houve engenharia de variáveis de comportamento ao longo do tempo (ideia para evolução).
