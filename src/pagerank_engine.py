import numpy as np


def calcular_pagerank_power_iteration(
    matriz_adjacencia: np.ndarray,
    damping_factor: float = 0.85,
    tolerancia: float = 1e-10,
    max_iteracoes: int = 1000,
) -> tuple[np.ndarray, int, list[float], np.ndarray]:
    """
    Calcula o vetor estacionario do PageRank via Metodo das Potencias.

    Convencao da matriz_adjacencia A:
      A[u, v] = peso da aresta direcionada de u (perdedor/doador) para v (vencedor/receptor).
    """
    num_clubes = matriz_adjacencia.shape[0]
    assert matriz_adjacencia.shape == (num_clubes, num_clubes), "A matriz deve ser quadrada."
    assert np.all(matriz_adjacencia >= 0), "Pesos negativos nao sao permitidos no PageRank."

    # Matriz estocastica por colunas M: M[v, u] = A[u, v] / soma_saida(u)
    matriz_transicao = np.zeros((num_clubes, num_clubes), dtype=np.float64)
    somas_saida = matriz_adjacencia.sum(axis=1)

    for u in range(num_clubes):
        if somas_saida[u] > 0:
            matriz_transicao[:, u] = matriz_adjacencia[u, :] / somas_saida[u]
        else:
            # Tratamento de no sumidouro (dangling node): distribui igualmente
            matriz_transicao[:, u] = 1.0 / num_clubes

    vetor_rank = np.full(num_clubes, 1.0 / num_clubes, dtype=np.float64)
    vetor_teleporte = np.full(num_clubes, (1.0 - damping_factor) / num_clubes, dtype=np.float64)
    historico_erro_l1: list[float] = []

    for iteracao in range(1, max_iteracoes + 1):
        proximo_rank = damping_factor * (matriz_transicao @ vetor_rank) + vetor_teleporte
        proximo_rank = proximo_rank / proximo_rank.sum()

        erro_l1 = float(np.linalg.norm(proximo_rank - vetor_rank, ord=1))
        historico_erro_l1.append(erro_l1)
        vetor_rank = proximo_rank

        if erro_l1 < tolerancia:
            return vetor_rank, iteracao, historico_erro_l1, matriz_transicao

    return vetor_rank, max_iteracoes, historico_erro_l1, matriz_transicao
