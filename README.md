# Previsão de Churn: identificando clientes com risco de cancelamento

Projeto de recuperação do Módulo 1 (Desenvolvimento de IA para Análise Preditiva). É um pipeline completo de ciência de dados, da análise exploratória até a escolha do modelo final.

## Qual problema isso resolve

Uma empresa de internet e telefonia quer saber **com antecedência** quais clientes têm maior risco de cancelar o contrato (churn), para que o marketing aja antes, com ofertas ou contato de retenção. A variável a prever é a `cancelou`: 1 quando o cliente encerrou o contrato e 0 quando continua ativo.

A base (`data/dataset_recuperacao_telecom.csv`) tem 7.068 linhas e 21 colunas: dados do cliente (gênero, idoso, parceiro, dependentes), os serviços contratados (telefone, internet, segurança, backup, streaming etc.), o tipo de contrato, a forma de pagamento, os meses de contrato e os valores mensal e total. Cerca de **26,5%** dos clientes cancelaram, então a base é desbalanceada.

## O que o projeto faz

O notebook `churn_telecom.ipynb` segue as 7 fases do enunciado. O código fica em `src/`; o notebook chama essas funções e explica as decisões.

1. **EDA:** dimensões, tipos, `describe()` e três gráficos (barras da variável alvo, histogramas e mapa de calor da correlação de Pearson).
2. **Limpeza:** remove os duplicados, preenche os nulos com a mediana e usa boxplots para analisar os outliers.
3. **Feature engineering:** cria a coluna `gasto_medio_mensal = valor_total / meses_contrato`.
4. **Divisão e balanceamento:** separa X e y, divide em 80% treino e 20% teste com `stratify=y` e aplica o **SMOTE só no treino**.
5. **Escalonamento:** `StandardScaler` só para o KNN. A árvore fica sem escala.
6. **Overfitting:** KNN com K = 3, 5 e 7 e árvore com `max_depth` = 3, 5 e `None`, comparando a acurácia de treino e de teste.
7. **Veredito:** compara o melhor KNN com a melhor árvore na base de teste.

## Estrutura do projeto

```
Recuperacao/
├── churn_telecom.ipynb   # notebook principal, com as 7 fases e as explicações
├── main.py               # roda o pipeline pelo terminal
├── requirements.txt      # bibliotecas e versões usadas
├── data/
│   └── dataset_recuperacao_telecom.csv
├── outputs/              # gráficos gerados (.png)
└── src/
    ├── data.py           # carga, inspeção e limpeza
    ├── graphs.py         # gráficos da EDA e boxplots
    └── training.py       # feature engineering, divisão, escala e modelos
```

### O que cada arquivo em `src/` faz

**`src/data.py`: carga, inspeção e limpeza (Fases 1 e 2)**

| Função | O que faz |
|---|---|
| `carregar_dados()` | Lê o CSV de `data/` usando um caminho relativo à pasta do projeto. |
| `explorar(df)` | Mostra as primeiras linhas, o formato, os tipos, o `describe()` e a contagem de nulos. |
| `remover_duplicados(df)` | Remove as linhas que são cópias exatas de outra. |
| `imputar_nulos(df)` | Coloca 0 no `valor_total` de quem tem 0 meses de contrato e preenche os demais nulos com a mediana. |
| `limpar_dados(df)` | Executa as etapas acima, em ordem, e devolve os dados limpos e um relatório. |

**`src/graphs.py`: gráficos (Fases 1 e 2)**

| Função | O que faz |
|---|---|
| `plotar_grafico_barras(df)` | Quantidade e porcentagem de clientes ativos e cancelados. |
| `plotar_histogramas(df)` | Distribuição de cada variável numérica, separando ativos e cancelados. |
| `plotar_heatmap(df)` | Mapa de calor da correlação de Pearson entre as variáveis numéricas e a `cancelou`. |
| `plotar_boxplots(df)` | Um boxplot por variável numérica, para identificar outliers. |

**`src/training.py`: preparação e modelos (Fases 3 a 7)**

| Função | Fase | O que faz |
|---|---|---|
| `gasto_medio_mensal(df)` | 3 | Cria `gasto_medio_mensal = valor_total / meses_contrato`; quem tem 0 meses fica com 0. |
| `dividir_e_balancear(df)` | 4 | Tira `id_cliente` e `cancelou` do X, transforma as colunas de texto em 0/1 (`get_dummies`), divide 80/20 com `stratify=y` e aplica o SMOTE só no treino. |
| `escalar_para_knn(X_treino, X_teste)` | 5 | `StandardScaler` nas colunas contínuas: `fit_transform` no treino e `transform` no teste. |
| `treinar_knn(...)` | 6 | Treina o KNN com K = 3, 5 e 7 e devolve a acurácia de treino, a de teste e a diferença (`gap`). |
| `treinar_arvore(...)` | 6 | Faz o mesmo com a árvore, usando `max_depth` = 3, 5 e `None`. |
| `veredito(tabela_knn, tabela_arvore)` | 7 | Escolhe a melhor configuração de cada modelo pela acurácia no teste e compara as duas. |

## Resultados

Os números abaixo podem ser reproduzidos, porque a divisão, o SMOTE e a árvore usam `random_state=42`.

### O que a EDA mostrou

- **Desbalanceamento:** 5.174 clientes ativos (73,5%) e 1.869 que cancelaram (26,5%), depois da remoção dos duplicados.
- **Correlação com o cancelamento:** fraca em todas as variáveis numéricas. A mais forte é `meses_contrato` (−0,35): quem está há menos tempo cancela mais. `valor_total` tem −0,20 e `valor_mensal`, 0,14.
- **Outliers:** `valor_mensal` tem 12 valores entre 170 e 921, enquanto os demais vão até 118,75. Eles foram mantidos na base.

### Limpeza e preparação

| Etapa | Resultado |
|---|---|
| Duplicados | 25 linhas removidas (7.068 → 7.043). |
| Nulos | `meses_contrato`: 282, `valor_mensal`: 352 e `valor_total`: 11. A mediana foi usada porque é pouco afetada pelos outliers e pela assimetria. Os 11 nulos de `valor_total` eram de clientes com 0 meses, que receberam 0. |
| Nova coluna | `gasto_medio_mensal`, sem nenhum nulo. Média de 65,26. |
| Divisão 80/20 | 5.634 no treino e 1.409 no teste, os dois com cerca de 26,5% de cancelamentos. |
| SMOTE (só no treino) | De 4.139 ativos e 1.495 cancelados para 4.139 e 4.139 (8.278 linhas). |
| Teste | 1.035 ativos e 374 cancelados (dados reais, sem reamostragem). |

### KNN (dados escalados)

| K | Acurácia no treino | Acurácia no teste | Gap |
|---|---|---|---|
| **3** | 89,31% | **74,02%** | 15,28 p.p. |
| 5 | 87,06% | 72,82% | 14,24 p.p. |
| 7 | 85,55% | 73,95% | 11,60 p.p. |

### Árvore de Decisão (dados sem escala)

| `max_depth` | Acurácia no treino | Acurácia no teste | Gap |
|---|---|---|---|
| 3 | 77,49% | 68,70% | 8,79 p.p. |
| **5** | 80,41% | **74,66%** | 5,74 p.p. |
| None | 99,87% | 72,32% | 27,55 p.p. |

A árvore sem limite de profundidade decora o treino (99,87%) e cai para 72,32% no teste: é o caso mais claro de overfitting. O KNN também tem gap alto em todos os K.

### Veredito

| Modelo | Melhor configuração | Acurácia no teste |
|---|---|---|
| KNN | K = 3 | 74,02% |
| Árvore de Decisão | `max_depth=5` | **74,66%** |

**O modelo indicado é a Árvore de Decisão com `max_depth=5`:** teve a maior acurácia no teste e o menor gap entre treino e teste.

**Limitação:** um modelo que sempre respondesse "não cancela" acertaria 73,46% no teste. Os dois modelos ficam pouco acima disso, então a acurácia sozinha não mostra quantos cancelamentos o modelo realmente encontra.

## Tecnologias

- Python 3 (testado com a versão 3.14)
- pandas e numpy para os dados
- matplotlib e seaborn para os gráficos
- scikit-learn para os modelos (KNN e Árvore de Decisão), a divisão e o `StandardScaler`
- imbalanced-learn para o SMOTE

## Como executar

```bash
git clone https://github.com/Kunhah/Recuperacao.git
cd Recuperacao

python -m venv .venv
source .venv/bin/activate        # no Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install ipykernel            # para abrir o notebook no VS Code ou no Jupyter
```

Depois, abra o `churn_telecom.ipynb` e rode todas as células, na ordem. Os dados são lidos com caminho relativo (`data/dataset_recuperacao_telecom.csv`), então não é preciso configurar nada.

## Organização do Git

| Branch | Objetivo |
|---|---|
| `main` | Versão final do projeto. |
| `develop` | Recebe os merges das branches de cada tarefa durante o desenvolvimento. |
| `data` | Carga, inspeção e limpeza dos dados (`src/data.py`). |
| `graph` | Gráficos da EDA e boxplots (`src/graphs.py`). |
| `training` | Nova coluna, divisão com SMOTE, escala e modelos (`src/training.py`). |

## Melhorias possíveis

- **Outras métricas:** usar precisão, recall, F1 e matriz de confusão. Para churn, encontrar quem vai cancelar (recall) importa mais que a acurácia.
- **Outliers de `valor_mensal`:** investigar os 12 valores entre 170 e 921, que parecem erro de digitação ou de escala.
- **SMOTE e a nova coluna:** o SMOTE interpola cada coluna separadamente, então nos clientes sintéticos `gasto_medio_mensal` não bate com `valor_total / meses_contrato`.
- **Mais hiperparâmetros:** usar validação cruzada (`GridSearchCV`) em vez de testar só três valores de cada.
- **Outros modelos:** testar Random Forest ou Regressão Logística.

## Vídeo de demonstração



## Uso de IA

Para a realização do projeto foi utilizado IA para auxiliar no arquivo ipynb e no README, não foi utilizado diretamente IA no código
