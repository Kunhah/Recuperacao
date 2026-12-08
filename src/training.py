"""Fases 3 a 7: feature engineering, divisão, escala e modelos."""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from imblearn.over_sampling import SMOTE

COLUNAS_EXCLUIR = ['id_cliente', 'cancelou']
COLUNAS_CONTINUAS = ['meses_contrato', 'valor_mensal', 'valor_total', 'gasto_medio_mensal'] 

def gasto_medio_mensal(df: pd.DataFrame):
    """Cria a coluna gasto_medio_mensal = valor_total / meses_contrato, trata nulos e divisão por zero."""
    df = df.copy()
    df['gasto_medio_mensal'] = df['valor_total'] / df['meses_contrato']
    df['gasto_medio_mensal'] = df['gasto_medio_mensal'].fillna(0)  # O cálculo 0/0 gera NaN, então substituímos por 0, até porque isso daria problema na hora do SMOTE
    return df


def dividir_e_balancear(df: pd.DataFrame):
    """Separa X/y, divide 80/20 com stratify e aplica SMOTE só no treino."""
    y = df['cancelou']
    X = df.drop(columns=COLUNAS_EXCLUIR)

    # Uma sugestão dada pela IA foi usar valores númericos (0 e 1) para as colunas de texto
    X = pd.get_dummies(X, drop_first=True, dtype=int)

    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    print('\nDistribuição do alvo antes do SMOTE')
    print(y_treino.value_counts().to_string())
    print(f'Tamanho do treino antes do SMOTE: {len(X_treino)}')

    # SMOTE, uma forma de balancear as colunas de treino por meio da criação de novos exemplos sintéticos, não é aplicado no teste para que o modelo seja avaliado com dados reais
    X_treino, y_treino = SMOTE(random_state=42).fit_resample(X_treino, y_treino)

    print('\nDistribuição do alvo após o SMOTE')
    print(y_treino.value_counts().to_string())
    print(f'Tamanho do treino após o SMOTE: {len(X_treino)}')

    return X_treino, X_teste, y_treino, y_teste


def escalar_para_knn(X_treino, X_teste):
    """Realiza o escalonamento das colunas contínuas para o KNN, é basicamente outra forma de normalização usando desvio padrões."""
    X_treino_esc = X_treino.copy()
    X_teste_esc  = X_teste.copy()

    # É preciso criar uma variável para que os dados fiquem guardados para poderem ser aplicados no teste
    escalador = StandardScaler()

    # fit_transform no treino, aqui o escalador aprende a média/desvio do treino e aplica a transformação
    X_treino_esc[COLUNAS_CONTINUAS] = escalador.fit_transform(
        X_treino[COLUNAS_CONTINUAS]
    )
    # transform no teste, aqui o escalador aplica a média/desvio aprendido no treino
    X_teste_esc[COLUNAS_CONTINUAS] = escalador.transform(
        X_teste[COLUNAS_CONTINUAS]
    )

    # A Árvore de decisão não está incluída no escalonamento porque é imune à escala dos atributos,
    # é apenas comparado o valor se é maior ou menor, então não importa a escala, o resultado será o mesmo.

    print(f'Média no treino escalado: {X_treino_esc[COLUNAS_CONTINUAS].mean().round(4).to_dict()}')
    print(f'Média no teste escalado:  {X_teste_esc[COLUNAS_CONTINUAS].mean().round(4).to_dict()}')

    return X_treino_esc, X_teste_esc


def treinar_knn(X_treino_esc, X_teste_esc, y_treino, y_teste):
    """Acurácia de treino e teste para cada K (KNN)."""
    # List vazia para armazenar os resultados de cada K
    resultados = []
    #Utilizando os valores 3, 5, e 7 como foi pedido, roda o treino do knn para cada
    ks = [3, 5, 7]
    for k in ks:
        # Eu sinceramente não sei a matemática por trás do algoritmo
        modelo = KNeighborsClassifier(n_neighbors=k).fit(X_treino_esc, y_treino)
        # Armazena o resultado dessa iteração na lista de resultados, junto com a acurácia de treino e teste
        resultados.append({
            'k':          k,
            # Calcula a acurácia de treino e teste usando o método score do modelo, que retorna a proporção de acertos
            'acc_treino': modelo.score(X_treino_esc, y_treino),
            'acc_teste':  modelo.score(X_teste_esc,  y_teste),
        })
    # Cria um DataFrame com a lista de resultados com uma coluna extra para a diferença entre acurácia de treino e teste
    tabela = pd.DataFrame(resultados)
    tabela['gap'] = tabela['acc_treino'] - tabela['acc_teste']

    print('\n KNN')
    print(tabela.to_string(index=False, float_format='{:.4f}'.format))
    return tabela

def treinar_arvore(X_treino, X_teste, y_treino, y_teste):
    """Acurácia de treino e teste para cada max_depth. SEM escala (árvore é imune)."""
    # Lista vazia para armazenar os resultados de cada max_depth
    resultados = []
    # Utilizando os valores 3, 5, e None como foi pedido, roda o treino da árvore de decisão para cada
    profundidades = [3, 5, None]
    for p in profundidades:
        # Eu sinceramente não sei a matemática por trás do algoritmo
        modelo = DecisionTreeClassifier(max_depth=p, random_state=42).fit(X_treino, y_treino)
        # Armazena o resultado dessa iteração na lista de resultados, junto com a acurácia de treino e teste
        resultados.append({
            'max_depth':  str(p),
            # Calcula a acurácia de treino e teste usando o método score do modelo, que retorna a proporção de acertos
            'acc_treino': modelo.score(X_treino, y_treino),
            'acc_teste':  modelo.score(X_teste,  y_teste),
        })
    # Cria um DataFrame com a lista de resultados com uma coluna extra para a diferença entre acurácia de treino e teste
    tabela = pd.DataFrame(resultados)
    tabela['gap'] = tabela['acc_treino'] - tabela['acc_teste']

    print('\n Árvore de decisão')
    print(tabela.to_string(index=False, float_format='{:.4f}'.format))
    return tabela


def veredito(tabela_knn, tabela_arvore):
    """Seleciona a melhor linha de cada tabela pela acurácia de TESTE e compara."""

    # Seleciona a linha com maior acurácia de teste de cada tabela
    melhor_knn    = tabela_knn.loc[tabela_knn['acc_teste'].idxmax()]
    melhor_arvore = tabela_arvore.loc[tabela_arvore['acc_teste'].idxmax()]

    # Mostra o melhor de cada algoritmo
    print('\n Veredito')
    print(f"  Melhor KNN:    K={int(melhor_knn['k'])}   "
          f"acc_treino={melhor_knn['acc_treino']:.4f} | acc_teste={melhor_knn['acc_teste']:.4f}")
    print(f"  Melhor Árvore: max_depth={melhor_arvore['max_depth']} "
          f"acc_treino={melhor_arvore['acc_treino']:.4f} | acc_teste={melhor_arvore['acc_teste']:.4f}")

    # Compara as duas acurácias de teste para decidir o vencedor
    if melhor_knn['acc_teste'] > melhor_arvore['acc_teste']:
        # KNN teve acerto maior no teste
        vencedor = f"KNN (K={int(melhor_knn['k'])})"
    elif melhor_arvore['acc_teste'] > melhor_knn['acc_teste']:
        # Árvore teve acerto maior no teste (max_depth é texto, pois None foi convertido com str())
        vencedor = f"Árvore (max_depth={melhor_arvore['max_depth']})"
    else:
        # Acurácias idênticas: não há como desempatar só por este critério
        vencedor = "Empate técnico"

    print(f'\n  Modelo com maior acurácia no TESTE: {vencedor}')
