import numpy as np
import pandas as pd


PESO_VITORIA_SIMPLES   = 1.0
MULTIPLICADOR_MANDANTE = 1.0
PISO_FATOR_DISCIPLINAR = 0.5

PESO_GOLS_PADRAO               = 0.25
MULTIPLICADOR_VISITANTE_PADRAO = 1.25
PESO_EMPATE_PADRAO             = 0.35
PENALIDADE_AMARELO_PADRAO      = 0.02
PENALIDADE_VERMELHO_PADRAO     = 0.08


# Constrói a matriz de adjacência do modelo simples (vitória gera aresta de peso fixo do perdedor ao vencedor):
# 1. Mapeia cada clube para seu índice e inicializa a matriz de adjacência zerada.
# 2. Percorre as partidas registrando aresta direcionada de peso 1.0 para cada vitória (empates são ignorados).
def construir_matriz_modelo_simples (

    partidas: pd.DataFrame,
    clubes:   list[str],

) -> np.ndarray:

  # 1. Mapeia cada clube para seu índice e inicializa a matriz de adjacência zerada.
  indice_por_clube  = _mapear_indices_clubes (clubes)
  total_clubes      = len (clubes)
  matriz_adjacencia = np.zeros ((total_clubes, total_clubes), dtype = np.float64)

  # 2. Percorre as partidas registrando aresta direcionada de peso 1.0 para cada vitória (empates são ignorados).
  for partida in partidas.to_dict (orient = "records"):

    indice_mandante  = indice_por_clube[partida["mandante"]]
    indice_visitante = indice_por_clube[partida["visitante"]]
    gols_mandante    = int (partida["gols_mandante"])
    gols_visitante   = int (partida["gols_visitante"])

    if gols_mandante > gols_visitante:

      matriz_adjacencia[indice_visitante, indice_mandante] += PESO_VITORIA_SIMPLES

    elif gols_visitante > gols_mandante:

      matriz_adjacencia[indice_mandante, indice_visitante] += PESO_VITORIA_SIMPLES

  return matriz_adjacencia


# Constrói a matriz de adjacência ponderada por saldo de gols, mando de campo, empates e disciplina:
# 1. Mapeia cada clube para seu índice e inicializa a matriz de adjacência zerada.
# 2. Extrai os dados de cada partida e calcula o fator disciplinar de mandante e visitante.
# 3. Pondera e acumula as arestas direcionadas conforme vitória mandante, vitória visitante ou empate.
def construir_matriz_modelo_elaborado (

    partidas:                pd.DataFrame,
    clubes:                  list[str],
    peso_gols:               float = PESO_GOLS_PADRAO,
    multiplicador_visitante: float = MULTIPLICADOR_VISITANTE_PADRAO,
    peso_empate:             float = PESO_EMPATE_PADRAO,
    penalidade_amarelo:      float = PENALIDADE_AMARELO_PADRAO,
    penalidade_vermelho:     float = PENALIDADE_VERMELHO_PADRAO,

) -> np.ndarray:

  # 1. Mapeia cada clube para seu índice e inicializa a matriz de adjacência zerada.
  indice_por_clube  = _mapear_indices_clubes (clubes)
  total_clubes      = len (clubes)
  matriz_adjacencia = np.zeros ((total_clubes, total_clubes), dtype = np.float64)

  for partida in partidas.to_dict (orient = "records"):

    # 2. Extrai os dados de cada partida e calcula o fator disciplinar de mandante e visitante.
    indice_mandante     = indice_por_clube[partida["mandante"]]
    indice_visitante    = indice_por_clube[partida["visitante"]]
    gols_mandante       = int (partida["gols_mandante"])
    gols_visitante      = int (partida["gols_visitante"])
    amarelos_mandante   = int (partida["amarelos_mandante"])
    vermelhos_mandante  = int (partida["vermelhos_mandante"])
    amarelos_visitante  = int (partida["amarelos_visitante"])
    vermelhos_visitante = int (partida["vermelhos_visitante"])

    fator_disciplinar_mandante = _calcular_fator_disciplinar (

      amarelos_mandante,
      vermelhos_mandante,
      penalidade_amarelo,
      penalidade_vermelho,
    )

    fator_disciplinar_visitante = _calcular_fator_disciplinar (

      amarelos_visitante,
      vermelhos_visitante,
      penalidade_amarelo,
      penalidade_vermelho,
    )

    # 3. Pondera e acumula as arestas direcionadas conforme vitória mandante, vitória visitante ou empate.
    if gols_mandante > gols_visitante:

      diferenca_gols = gols_mandante - gols_visitante
      fator_gols     = 1.0 + peso_gols * np.log1p (diferenca_gols)
      peso_aresta    = fator_gols * MULTIPLICADOR_MANDANTE * fator_disciplinar_mandante

      matriz_adjacencia[indice_visitante, indice_mandante] += peso_aresta

    elif gols_visitante > gols_mandante:

      diferenca_gols = gols_visitante - gols_mandante
      fator_gols     = 1.0 + peso_gols * np.log1p (diferenca_gols)
      peso_aresta    = fator_gols * multiplicador_visitante * fator_disciplinar_visitante

      matriz_adjacencia[indice_mandante, indice_visitante] += peso_aresta

    else:

      peso_para_visitante = peso_empate * multiplicador_visitante * fator_disciplinar_visitante
      peso_para_mandante  = peso_empate * MULTIPLICADOR_MANDANTE  * fator_disciplinar_mandante

      matriz_adjacencia[indice_mandante,  indice_visitante] += peso_para_visitante
      matriz_adjacencia[indice_visitante, indice_mandante]  += peso_para_mandante

  return matriz_adjacencia


# Mapeia cada clube para seu índice numérico correspondente na matriz de adjacência:
# 1. Percorre a lista de clubes atribuindo um índice sequencial a cada equipe.
def _mapear_indices_clubes (clubes: list[str]) -> dict[str, int]:

  # 1. Percorre a lista de clubes atribuindo um índice sequencial a cada equipe.
  indice_por_clube = {}

  for indice, clube in enumerate (clubes):

    indice_por_clube[clube] = indice

  return indice_por_clube


# Calcula o multiplicador de eficiência disciplinar de um clube na partida:
# 1. Soma as penalidades proporcionais aos cartões amarelos e vermelhos recebidos.
# 2. Aplica o desconto sobre 1.0 respeitando o piso mínimo disciplinar (0.5).
def _calcular_fator_disciplinar (

    amarelos:            int,
    vermelhos:           int,
    penalidade_amarelo:  float,
    penalidade_vermelho: float,

) -> float:

  # 1. Soma as penalidades proporcionais aos cartões amarelos e vermelhos recebidos.
  penalidade_total = (penalidade_amarelo * amarelos) + (penalidade_vermelho * vermelhos)

  # 2. Aplica o desconto sobre 1.0 respeitando o piso mínimo disciplinar (0.5).
  fator_ajustado = max (PISO_FATOR_DISCIPLINAR, 1.0 - penalidade_total)

  return float (fator_ajustado)