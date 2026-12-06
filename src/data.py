"""Fases 1 e 2: carga, inspeção e limpeza dos dados."""

from pathlib import Path
import pandas as pd

COLUNAS_NULOS = ['meses_contrato', 'valor_mensal', 'valor_total']

def carregar_dados() -> pd.DataFrame:
    """Lê o arquivo CSV de churn de clientes e retorna um DataFrame do Pandas."""
    return pd.read_csv(Path(__file__).resolve().parent.parent / 'data' / 'dataset_recuperacao_telecom.csv')

def explorar(df: pd.DataFrame) -> None:
    """Explora o DataFrame, exibindo informações básicas, colunas, resumo estatístico e nulos."""
    print('\n INSPECAO INICIAL DO DATASET')
    print(df.head())
    print('\nFormato:', df.shape)
    print('\nColunas:', list(df.columns))
    df.info()
    print('\nDescrição:\n')
    print(df.describe())
    print('\nValores nulos por coluna:')
    print(df.isnull().sum().sort_values(ascending=False))

def remover_duplicados(df: pd.DataFrame) -> pd.DataFrame:
    """Remove linhas duplicadas, ou seja, cópias exatas de outra linha do DataFrame."""
    print(f'\n[Duplicados] Registros antes: {len(df)}')
    print(f'[Duplicados] Linhas duplicadas encontradas: {df.duplicated().sum()}')
    df_limpo = df.drop_duplicates()
    print(f'[Duplicados] Registros depois: {len(df_limpo)}')
    return df_limpo

def imputar_nulos(df: pd.DataFrame) -> pd.DataFrame:
    """Preenche os nulos de cada coluna com a mediana dessa coluna (valor_total é 0 sem meses de contrato)."""
    df = df.copy()

    print(f'\n[Nulos] Registros antes: {len(df)}')
    print('[Nulos] Ausentes antes:')
    print(df[COLUNAS_NULOS].isnull().sum())
    print('\n')

    # Quem tem 0 meses de contrato ainda não foi cobrado, então o total é 0
    sem_cobranca = (df['meses_contrato'] == 0) & df['valor_total'].isna()
    df.loc[sem_cobranca, 'valor_total'] = 0

    # Mediana nas demais lacunas: é pouco afetada por outliers e assimetria
    # (valor_mensal tem valores extremos e valor_total é assimétrico)
    medianas = df[COLUNAS_NULOS].median()
    df[COLUNAS_NULOS] = df[COLUNAS_NULOS].fillna(medianas)
    print('[Nulos] Mediana usada no preenchimento:')
    print(medianas.round(2))
    print('\n')

    print('[Nulos] Ausentes depois:')
    print(df[COLUNAS_NULOS].isnull().sum())
    print(f'[Nulos] Registros depois: {len(df)}')
    return df


def limpar_dados(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Aplica todas as etapas de limpeza no DataFrame e retorna os dados limpos junto a um relatório."""
    print('\n LIMPEZA DOS DADOS')
    relatorio = {'iniciais': len(df)}

    df = remover_duplicados(df)
    relatorio['duplicados_removidos'] = relatorio['iniciais'] - len(df)

    relatorio['nulos_preenchidos'] = df[COLUNAS_NULOS].isnull().sum().to_dict()
    df = imputar_nulos(df)
    relatorio['finais'] = len(df)

    return df, relatorio
