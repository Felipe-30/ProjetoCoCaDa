import sys
from pathlib import Path

RAIZ_PROJETO = Path (__file__).resolve ().parents[1]

if str (RAIZ_PROJETO) not in sys.path:

    sys.path.insert (0, str (RAIZ_PROJETO))

import networkx as nx
import numpy as np
import pandas as pd

from src.modelagem_grafo import (
    construir_matriz_modelo_elaborado,
    construir_matriz_modelo_simples,
)
from src.motor_pagerank import (
    FATOR_AMORTECIMENTO_PADRAO,
    calcular_pagerank_metodo_potencias,
)
from src.tratamento_dados import (
    calcular_tabela_oficial,
    carregar_e_processar_2024,
)


TOLERANCIA_VALIDACAO_NUMERICA = 1e-8
TOLERANCIA_NETWORKX           = 1e-12
MAX_ITERACOES_NETWORKX        = 1000


# Calcula o vetor de PageRank de referência de forma independente utilizando a biblioteca NetworkX:
# 1. Constrói um grafo direcionado ponderado a partir da matriz de adjacência informada.
# 2. Executa o PageRank do NetworkX com o mesmo fator de amortecimento e extrai o vetor ordenado.
def calcular_pagerank_referencia_networkx (

        matriz_adjacencia:   np.ndarray,
        clubes:              list[str],
        fator_amortecimento: float = FATOR_AMORTECIMENTO_PADRAO,

) -> np.ndarray:

    # 1. Constrói um grafo direcionado ponderado a partir da matriz de adjacência informada.
    grafo_direcionado = nx.DiGraph ()
    quantidade_clubes = len (clubes)

    for indice, clube in enumerate (clubes):

        grafo_direcionado.add_node (indice, name = clube)

    for origem in range (quantidade_clubes):

        for destino in range (quantidade_clubes):

            peso = float (matriz_adjacencia[origem, destino])

            if peso > 0.0:

                grafo_direcionado.add_edge (origem, destino, weight = peso)

    # 2. Executa o PageRank do NetworkX com o mesmo fator de amortecimento e extrai o vetor ordenado.
    pontuacoes_nx = nx.pagerank (

        grafo_direcionado,
        alpha    = fator_amortecimento,
        tol      = TOLERANCIA_NETWORKX,
        max_iter = MAX_ITERACOES_NETWORKX,
        weight   = "weight",
    )

    return np.array ([pontuacoes_nx[indice] for indice in range (quantidade_clubes)], dtype = float)


# Valida a implementação própria do Método das Potências contra o NetworkX para uma matriz:
# 1. Executa o motor NumPy do projeto e obtém o vetor de referência independente via NetworkX.
# 2. Verifica se a diferença absoluta máxima entre os vetores respeita a tolerância estabelecida.
def validar_modelo_contra_networkx (

        nome_modelo:         str,
        matriz_adjacencia:   np.ndarray,
        clubes:              list[str],
        fator_amortecimento: float = FATOR_AMORTECIMENTO_PADRAO,

) -> tuple[np.ndarray, int, float]:

    # 1. Executa o motor NumPy do projeto e obtém o vetor de referência independente via NetworkX.
    pontuacoes_numpy, iteracoes, _, _ = calcular_pagerank_metodo_potencias (

        matriz_adjacencia,
        fator_amortecimento = fator_amortecimento,
    )

    pontuacoes_nx = calcular_pagerank_referencia_networkx (

        matriz_adjacencia   = matriz_adjacencia,
        clubes              = clubes,
        fator_amortecimento = fator_amortecimento,
    )

    # 2. Verifica se a diferença absoluta máxima entre os vetores respeita a tolerância estabelecida.
    diferenca_maxima = float (np.max (np.abs (pontuacoes_numpy - pontuacoes_nx)))

    assert np.allclose (

        pontuacoes_numpy,
        pontuacoes_nx,
        atol = TOLERANCIA_VALIDACAO_NUMERICA,

    ), f"Divergência NumPy vs NetworkX no {nome_modelo}: {diferenca_maxima:.2e}"

    return pontuacoes_numpy, iteracoes, diferenca_maxima


# Consolida o quadro comparativo entre o ranking gerado pelo modelo e a classificação oficial CBF:
# 1. Ordena os clubes pelas pontuações do PageRank e atribui as posições previstas.
# 2. Cruza com a tabela oficial e calcula o deslocamento de posição de cada clube.
def montar_tabela_comparativa_validacao (

        clubes:         list[str],
        pontuacoes:     np.ndarray,
        tabela_oficial: pd.DataFrame,

) -> pd.DataFrame:

    # 1. Ordena os clubes pelas pontuações do PageRank e atribui as posições previstas.
    ranking_modelo = (

        pd.DataFrame ({
            "Clube":      clubes,
            "PR_Simples": pontuacoes,
        })
        .sort_values (by = "PR_Simples", ascending = False)
        .reset_index (drop = True)
    )
    ranking_modelo.insert (0, "Pos_PR_Simples", ranking_modelo.index + 1)

    # 2. Cruza com a tabela oficial e calcula o deslocamento de posição de cada clube.
    colunas_oficiais = ["Clube", "Pos_Oficial", "Pts", "V", "E"]
    comparativo      = ranking_modelo.merge (tabela_oficial[colunas_oficiais], on = "Clube")

    comparativo["Delta_Pos"] = comparativo["Pos_Oficial"] - comparativo["Pos_PR_Simples"]

    return comparativo


# Executa a suíte completa de validação numérica para os Modelos 1 e 2 e exibe o relatório:
# 1. Carrega os dados tratados da temporada 2024 e constrói as matrizes dos Modelos 1 e 2.
# 2. Valida ambos os modelos contra o NetworkX e imprime o resumo comparativo do Modelo 1.
def test_validacao_modelos_pagerank () -> None:

    # 1. Carrega os dados tratados da temporada 2024 e constrói as matrizes dos Modelos 1 e 2.
    partidas       = carregar_e_processar_2024 ()
    tabela_oficial = calcular_tabela_oficial (partidas)
    clubes         = sorted (tabela_oficial["Clube"].tolist ())

    matriz_modelo_1 = construir_matriz_modelo_simples   (partidas, clubes)
    matriz_modelo_2 = construir_matriz_modelo_elaborado (partidas, clubes)

    # 2. Valida ambos os modelos contra o NetworkX e imprime o resumo comparativo do Modelo 1.
    pontuacoes_m1, iteracoes_m1, erro_m1 = validar_modelo_contra_networkx (

        nome_modelo       = "Modelo 1 (Simples)",
        matriz_adjacencia = matriz_modelo_1,
        clubes            = clubes,
    )

    _, iteracoes_m2, erro_m2 = validar_modelo_contra_networkx (

        nome_modelo       = "Modelo 2 (Elaborado)",
        matriz_adjacencia = matriz_modelo_2,
        clubes            = clubes,
    )

    comparativo = montar_tabela_comparativa_validacao (clubes, pontuacoes_m1, tabela_oficial)

    print (
        f"Validação Modelo 1 aprovada! Diferença máxima: {erro_m1:.2e} "
        f"(convergiu em {iteracoes_m1} iterações)"
    )
    print (
        f"Validação Modelo 2 aprovada! Diferença máxima: {erro_m2:.2e} "
        f"(convergiu em {iteracoes_m2} iterações)"
    )
    print ("\n--- RANKING MODELO 1 (PAGERANK SIMPLES - SÓ VITÓRIAS) ---")
    print (comparativo.to_string (index = False))


if __name__ == "__main__":

    test_validacao_modelos_pagerank ()