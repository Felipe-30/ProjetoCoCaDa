import numpy as np


FATOR_AMORTECIMENTO_PADRAO = 0.85
TOLERANCIA_PADRAO          = 1e-10
MAX_ITERACOES_PADRAO       = 1000


# Calcula o vetor estacionário do PageRank via Método das Potências:
# 1. Valida se a matriz de adjacência é quadrada e possui apenas pesos não negativos.
# 2. Constrói a matriz estocástica de transição por colunas tratando nós sumidouros.
# 3. Inicializa o vetor uniforme de rank e o vetor base de teleporte.
# 4. Executa as iterações até que o erro L1 fique abaixo da tolerância de convergência.
def calcular_pagerank_metodo_potencias (

        matriz_adjacencia:   np.ndarray,
        fator_amortecimento: float = FATOR_AMORTECIMENTO_PADRAO,
        tolerancia:          float = TOLERANCIA_PADRAO,
        max_iteracoes:       int   = MAX_ITERACOES_PADRAO,

) -> tuple[np.ndarray, int, list[float], np.ndarray]:

  # 1. Valida se a matriz de adjacência é quadrada e possui apenas pesos não negativos.
  total_clubes = matriz_adjacencia.shape[0]

  assert matriz_adjacencia.shape == (total_clubes, total_clubes), "A matriz deve ser quadrada."
  assert np.all (matriz_adjacencia >= 0), "Pesos negativos não são permitidos no PageRank."

  # 2. Constrói a matriz estocástica de transição por colunas tratando nós sumidouros.
  matriz_transicao = _construir_matriz_transicao (matriz_adjacencia)

  # 3. Inicializa o vetor uniforme de rank e o vetor base de teleporte.
  distribuicao_uniforme = 1.0 / total_clubes
  peso_teleporte        = (1.0 - fator_amortecimento) / total_clubes

  vetor_rank        = np.full (total_clubes, distribuicao_uniforme, dtype = np.float64)
  vetor_teleporte   = np.full (total_clubes, peso_teleporte,        dtype = np.float64)
  historico_erro_l1 = []

  # 4. Executa as iterações até que o erro L1 fique abaixo da tolerância de convergência.
  for iteracao in range (1, max_iteracoes + 1):

    proximo_rank = fator_amortecimento * (matriz_transicao @ vetor_rank) + vetor_teleporte
    proximo_rank = proximo_rank / proximo_rank.sum()

    erro_l1 = float (np.linalg.norm (proximo_rank - vetor_rank, ord = 1))
    historico_erro_l1.append (erro_l1)
    vetor_rank = proximo_rank

    if erro_l1 < tolerancia:

      return vetor_rank, iteracao, historico_erro_l1, matriz_transicao

  return vetor_rank, max_iteracoes, historico_erro_l1, matriz_transicao


# Constrói a matriz estocástica por colunas M a partir da matriz de adjacência A:
# 1. Calcula o grau de saída (soma das linhas) de cada clube doador de prestígio.
# 2. Normaliza cada coluna pelo total de saída ou aplica distribuição uniforme em nós sumidouros.
def _construir_matriz_transicao (matriz_adjacencia: np.ndarray) -> np.ndarray:

  # 1. Calcula o grau de saída (soma das linhas) de cada clube doador de prestígio.
  total_clubes          = matriz_adjacencia.shape[0]
  matriz_transicao      = np.zeros ((total_clubes, total_clubes), dtype = np.float64)
  somas_saida           = matriz_adjacencia.sum (axis = 1)
  distribuicao_uniforme = 1.0 / total_clubes

  # 2. Normaliza cada coluna pelo total de saída ou aplica distribuição uniforme em nós sumidouros.
  for indice_origem in range (total_clubes):

    if somas_saida[indice_origem] > 0:

      matriz_transicao[:, indice_origem] = matriz_adjacencia[indice_origem, :] / somas_saida[indice_origem]

    else:

      matriz_transicao[:, indice_origem] = distribuicao_uniforme

  return matriz_transicao