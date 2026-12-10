"""Fases 1 e 2: gráficos (salvos em outputs/)."""


import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path
from matplotlib.patches import Patch

PASTA_SAIDA = Path('outputs')
CORES = {'Ativo': '#1f77b4', 'Cancelado': '#d62728'}
COLUNAS = ['meses_contrato', 'valor_mensal', 'valor_total']

def salvar(nome):
    """Salva a figura atual em outputs/<nome>.png e a fecha."""
    PASTA_SAIDA.mkdir(exist_ok=True)
    plt.savefig(PASTA_SAIDA / f'{nome}.png', dpi=150)
    plt.close()


def plotar_grafico_barras(df):
    """Plota a quantidade e a porcentagem de clientes ativos e cancelados."""
    # Conta a quantidade de clientes ativos e cancelados
    contagem = df['cancelou'].value_counts().sort_index()
    # Cria a figura e o eixo do gráfico
    _, ax = plt.subplots(figsize=(6, 4))
    # Plota o gráfico de barras com as cores definidas (azul para ativo e vermelho para cancelado)
    barras = ax.bar(CORES.keys(), contagem, color=CORES.values())
    # Adiciona os rótulos de contagem e porcentagem acima das barras, funciona da seguinte forma: para cada barra, pega o valor da contagem e calcula a porcentagem em relação ao total de registros no DataFrame, formatando como "n (x%)"
    ax.bar_label(barras, labels=[f'{n} ({n / len(df):.1%})' for n in contagem])
    # Define o título
    ax.set_title('Clientes ativos x cancelados')
    # Define o rótulo do eixo y
    ax.set_ylabel('Quantidade de clientes')

    plt.tight_layout()
    salvar('grafico_barras')

def plotar_histogramas(df):
    """Plota histogramas empilhados: a parte vermelha são os clientes que cancelaram."""
    # Cria uma figura com 2 linhas e 3 colunas de subplots (gráfico), com tamanho total de 15x8
    _, axes = plt.subplots(2, 3, figsize=(15, 8))
    # Achata a matriz de eixos para que retorne uma lista de eixos, facilitando a iteração sobre eles
    axes = axes.flatten()
    # Para cada eixo (gráfico) e coluna na lista de COLUNAS, plota dois histogramas usando seaborn, 
    # com a coluna atual do DataFrame no eixo x, o cancelamento como hue 
    # (isso indica para a função que esta coluna deve ser usada para diferenciar as cores),
    # cores definidas no dicionário CORES, e o método o qual os histogramas vão ser mostrados juntos
    for ax, col in zip(axes, COLUNAS):
        sns.histplot(data=df, x=col, hue='cancelou',
                     palette=list(CORES.values()), multiple='dodge', bins=30,
                     alpha=0.8, legend=False, ax=ax)
        ax.set_title(col)
        ax.set_ylabel('Quantidade de clientes')
    # Realiza a contagem de clientes ativos e cancelados, ordenando pelo índice (Ativo, Cancelado) 
    contagem = df['cancelou'].value_counts().sort_index()
    # Cria uma legenda personalizada para o último eixo (gráfico) com as cores e a contagem de cada categoria
    legenda = [Patch(color=cor, label=f'{nome} ({n} clientes)')
               for (nome, cor), n in zip(CORES.items(), contagem)]
    # Desliga o eixo do último gráfico (ele é reservado para a legenda)
    axes[-1].axis('off')
    axes[-1].legend(handles=legenda, loc='center', fontsize=12)

    plt.tight_layout()
    salvar('histogramas')

def plotar_heatmap(df):
    """Plota um heatmap de correlação entre as COLUNAS e o cancelamento."""
    # Calcula a correlação de Pearson entre as COLUNAS e a coluna 'cancelou' do DataFrame, criando uma matriz de correlação
    corr = df[COLUNAS + ['cancelou']].corr(method='pearson')
    # Cria uma figura e um eixo para o heatmap, com tamanho de 9x7
    _, ax = plt.subplots(figsize=(9, 7))
    # Plota o heatmap usando seaborn, com a matriz de correlação, anotando os valores dentro das células
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r',
                center=0, vmin=-1, vmax=1,
                square=True, linewidths=0.5, ax=ax)
    ax.set_title('Correlação de Pearson: variáveis numéricas × cancelou')
    plt.tight_layout()
    salvar('heatmap_correlacao')

def plotar_boxplots(df):
    """Plota o boxplot para cada coluna informada do DataFrame."""
    # Para cada coluna na lista de colunas fornecida, cria um boxplot
    # Eu poderia por todos os boxplots em uma única figura da mesma forma que fiz com os histogramas, 
    # porém, preferi mostrar um por vez para melhor visualização
    for coluna in COLUNAS:
        # Cria uma figura para o boxplot da coluna atual
        plt.figure(figsize=(8, 3))
        # Plota o boxplot usando seaborn, com a coluna atual do DataFrame
        sns.boxplot(x=df[coluna])
        # Define o título do boxplot com o nome da coluna
        plt.title(f'Boxplot - {coluna}')

        plt.tight_layout()
        salvar(f'boxplot_{coluna}')
