import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from src.modelagem_grafo import (
  MULTIPLICADOR_VISITANTE_PADRAO,
  PENALIDADE_AMARELO_PADRAO,
  PENALIDADE_VERMELHO_PADRAO,
  PESO_EMPATE_PADRAO,
  PESO_GOLS_PADRAO,
  construir_matriz_modelo_elaborado,
  construir_matriz_modelo_simples,
)
from src.motor_pagerank import (
  FATOR_AMORTECIMENTO_PADRAO,
  calcular_pagerank_metodo_potencias,
)
from src.tratamento_dados import calcular_tabela_oficial


VALORES_AMORTECIMENTO_PADRAO = [0.50, 0.70, 0.85, 0.90, 0.95]
TOTAL_RODADAS_CAMPEONATO     = 38
TAMANHO_G5                   = 5
TAMANHO_Z4                   = 4


# Executa e consolida a comparação completa entre a tabela oficial e os dois modelos de PageRank:
# 1. Calcula a tabela oficial da CBF e extrai a lista ordenada dos 20 clubes participantes.
# 2. Constrói as matrizes de adjacência e executa o PageRank para o Modelo 1 e o Modelo 2.
# 3. Calcula os postos, as variações de posição e os coeficientes de correlação (Spearman e Kendall).
# 4. Retorna o dicionário estruturado com rankings, matrizes, histórico de convergência e métricas.
def gerar_comparativo_completo (

    partidas:                pd.DataFrame,
    fator_amortecimento:     float = FATOR_AMORTECIMENTO_PADRAO,
    peso_gols:               float = PESO_GOLS_PADRAO,
    multiplicador_visitante: float = MULTIPLICADOR_VISITANTE_PADRAO,
    peso_empate:             float = PESO_EMPATE_PADRAO,
    penalidade_amarelo:      float = PENALIDADE_AMARELO_PADRAO,
    penalidade_vermelho:     float = PENALIDADE_VERMELHO_PADRAO,

) -> dict:

  # 1. Calcula a tabela oficial da CBF e extrai a lista ordenada dos 20 clubes participantes.
  tabela_oficial = calcular_tabela_oficial (partidas)
  clubes         = sorted (tabela_oficial["Clube"].tolist())

  # 2. Constrói as matrizes de adjacência e executa o PageRank para o Modelo 1 e o Modelo 2.
  matriz_modelo_1 = construir_matriz_modelo_simples (partidas, clubes)

  pontuacoes_m1, iteracoes_m1, historico_m1, transicao_m1 = calcular_pagerank_metodo_potencias (

    matriz_modelo_1,
    fator_amortecimento = fator_amortecimento,
  )

  matriz_modelo_2 = construir_matriz_modelo_elaborado (

    partidas,
    clubes,
    peso_gols               = peso_gols,
    multiplicador_visitante = multiplicador_visitante,
    peso_empate             = peso_empate,
    penalidade_amarelo      = penalidade_amarelo,
    penalidade_vermelho     = penalidade_vermelho,
  )

  pontuacoes_m2, iteracoes_m2, historico_m2, transicao_m2 = calcular_pagerank_metodo_potencias (

    matriz_modelo_2,
    fator_amortecimento = fator_amortecimento,
  )

  # 3. Calcula os postos, as variações de posição e os coeficientes de correlação (Spearman e Kendall).
  tabela_ranks = pd.DataFrame ({

    "Clube":        clubes,
    "PR_Simples":   pontuacoes_m1,
    "PR_Elaborado": pontuacoes_m2,
  })

  tabela_ranks["Pos_M1_Simples"]   = tabela_ranks["PR_Simples"].rank   (ascending = False, method = "min").astype (int)
  tabela_ranks["Pos_M2_Elaborado"] = tabela_ranks["PR_Elaborado"].rank (ascending = False, method = "min").astype (int)

  comparativo = tabela_oficial.merge (tabela_ranks, on = "Clube")

  comparativo["Delta_Oficial_M1"] = comparativo["Pos_Oficial"]    - comparativo["Pos_M1_Simples"]
  comparativo["Delta_Oficial_M2"] = comparativo["Pos_Oficial"]    - comparativo["Pos_M2_Elaborado"]
  comparativo["Delta_M1_para_M2"] = comparativo["Pos_M1_Simples"] - comparativo["Pos_M2_Elaborado"]

  spearman_m1, _ = spearmanr  (comparativo["Pos_Oficial"], comparativo["Pos_M1_Simples"])
  spearman_m2, _ = spearmanr  (comparativo["Pos_Oficial"], comparativo["Pos_M2_Elaborado"])
  kendall_m1,  _ = kendalltau (comparativo["Pos_Oficial"], comparativo["Pos_M1_Simples"])
  kendall_m2,  _ = kendalltau (comparativo["Pos_Oficial"], comparativo["Pos_M2_Elaborado"])

  # 4. Retorna o dicionário estruturado com rankings, matrizes, histórico de convergência e métricas.
  return {

    "clubes":       clubes,
    "comparativo":  comparativo,
    "matriz_m1":    matriz_modelo_1,
    "matriz_m2":    matriz_modelo_2,
    "transicao_m1": transicao_m1,
    "transicao_m2": transicao_m2,
    "iteracoes_m1": iteracoes_m1,
    "iteracoes_m2": iteracoes_m2,
    "historico_m1": historico_m1,
    "historico_m2": historico_m2,
    "correlacoes":  {
      "spearman_oficial_m1": float (spearman_m1),
      "spearman_oficial_m2": float (spearman_m2),
      "kendall_oficial_m1":  float (kendall_m1),
      "kendall_oficial_m2":  float (kendall_m2),
    },
  }


# Monta a tabela de classificação individual conforme a visão escolhida pelo usuário (Oficial, Modelo 1 ou Modelo 2):
# 1. Retorna a classificação oficial pura caso o modo selecionado seja "oficial".
# 2. Ordena os clubes pelo ranking do modelo escolhido e calcula a variação frente à tabela oficial.
def gerar_tabela_classificacao_modelo (

        comparativo: pd.DataFrame,
        modo_visao:  str,

) -> pd.DataFrame:

  # 1. Retorna a classificação oficial pura caso o modo selecionado seja "oficial".
  if modo_visao == "oficial":

    colunas_oficiais = ["Pos_Oficial", "Clube", "Pts", "J", "V", "E", "D", "GP", "GC", "SG"]
    tabela_limpa     = comparativo[colunas_oficiais].sort_values ("Pos_Oficial").reset_index (drop = True)

    return tabela_limpa.rename (columns = {"Pos_Oficial": "Posição"})

  # 2. Ordena os clubes pelo ranking do modelo escolhido e calcula a variação frente à tabela oficial.
  if modo_visao == "modelo_1":

    coluna_posicao = "Pos_M1_Simples"
    coluna_score   = "PR_Simples"
    coluna_delta   = "Delta_Oficial_M1"

  else:

    coluna_posicao = "Pos_M2_Elaborado"
    coluna_score   = "PR_Elaborado"
    coluna_delta   = "Delta_Oficial_M2"

  tabela_ordenada = (

    comparativo.sort_values (by        = [coluna_posicao, coluna_score],
                             ascending = [True, False])
    .reset_index (drop = True)
  )

  tabela_exibicao = pd.DataFrame ({

    "Posição":              tabela_ordenada[coluna_posicao],
    "Clube":                tabela_ordenada["Clube"],
    "Força_PageRank_%":     (tabela_ordenada[coluna_score] * 100.0).round (2),
    "Posição_Oficial":      tabela_ordenada["Pos_Oficial"],
    "Variação_vs_Oficial":  tabela_ordenada[coluna_delta],
    "Pts_Reais":            tabela_ordenada["Pts"],
    "SG_Real":              tabela_ordenada["SG"],
  })

  return tabela_exibicao


# Simula a evolução do ranking rodada a rodada (1 a 38) e extrai os grupos G5 e Z4 previstos:
# 1. Reconstrói a classificação final oficial como referência para medir a precisão acumulada.
# 2. Filtra as partidas até cada rodada, executa o modelo escolhido e calcula a aderência ao desfecho final.
# 3. Registra o G5 (5 primeiros) e o Z4 (4 últimos) previstos em cada rodada.
def simular_evolucao_por_rodada (

    partidas:                pd.DataFrame,
    modelo:                  str   = "modelo_2",
    fator_amortecimento:     float = FATOR_AMORTECIMENTO_PADRAO,
    peso_gols:               float = PESO_GOLS_PADRAO,
    multiplicador_visitante: float = MULTIPLICADOR_VISITANTE_PADRAO,
    peso_empate:             float = PESO_EMPATE_PADRAO,
    penalidade_amarelo:      float = PENALIDADE_AMARELO_PADRAO,
    penalidade_vermelho:     float = PENALIDADE_VERMELHO_PADRAO,

) -> tuple[pd.DataFrame, dict[int, dict[str, pd.DataFrame]]]:

  # 1. Reconstrói a classificação final oficial como referência para medir a precisão acumulada.
  tabela_final_oficial = calcular_tabela_oficial (partidas)
  clubes               = sorted (tabela_final_oficial["Clube"].tolist())
  referencia_final     = tabela_final_oficial[["Clube", "Pos_Oficial"]]

  resumo_rodadas    = []
  zonas_por_rodada  = {}

  # 2. Filtra as partidas até cada rodada, executa o modelo escolhido e calcula a aderência ao desfecho final.
  for rodada in range (1, TOTAL_RODADAS_CAMPEONATO + 1):

    partidas_acumuladas = partidas[partidas["rodada"] <= rodada]

    if modelo == "modelo_1":

      matriz_rodada = construir_matriz_modelo_simples (partidas_acumuladas, clubes)

    else:

      matriz_rodada = construir_matriz_modelo_elaborado (

        partidas_acumuladas,
        clubes,
        peso_gols               = peso_gols,
        multiplicador_visitante = multiplicador_visitante,
        peso_empate             = peso_empate,
        penalidade_amarelo      = penalidade_amarelo,
        penalidade_vermelho     = penalidade_vermelho,
      )

    pontuacoes, iteracoes, _, _ = calcular_pagerank_metodo_potencias (

      matriz_rodada,
      fator_amortecimento = fator_amortecimento,
    )

    ranking_rodada = pd.DataFrame ({

      "Clube":            clubes,
      "Força_PageRank_%": np.round (pontuacoes * 100.0, 2),
      "Score_Bruto":      pontuacoes,
    })

    ranking_rodada = (

      ranking_rodada.sort_values (by = "Score_Bruto", ascending = False)
      .reset_index (drop = True)
    )
    ranking_rodada["Posição_Prevista"] = ranking_rodada.index + 1

    cruzamento = ranking_rodada.merge (referencia_final, on = "Clube")
    correlacao_spearman, _ = spearmanr (cruzamento["Pos_Oficial"], cruzamento["Posição_Prevista"])

    aderencia_percentual = max (0.0, float (correlacao_spearman) * 100.0)

    resumo_rodadas.append ({

      "Rodada":               rodada,
      "Aderência_Final_%":    round (aderencia_percentual, 2),
      "Spearman_rho":         round (float (correlacao_spearman), 4),
      "Iterações":            iteracoes,
    })

    # 3. Registra o G5 (5 primeiros) e o Z4 (4 últimos) previstos em cada rodada.
    colunas_zona = ["Posição_Prevista", "Clube", "Força_PageRank_%", "Pos_Oficial"]
    tabela_zonas = cruzamento[colunas_zona].rename (columns = {"Pos_Oficial": "Posição_Final_Real"})

    zonas_por_rodada[rodada] = {

      "G5": tabela_zonas.head (TAMANHO_G5).reset_index (drop = True),
      "Z4": tabela_zonas.tail (TAMANHO_Z4).reset_index (drop = True),
    }

  return pd.DataFrame (resumo_rodadas), zonas_por_rodada


# Avalia a estabilidade do ranking do Modelo 2 variando o fator de amortecimento:
# 1. Constrói a matriz ponderada completa da temporada e testa cada valor de amortecimento informado.
# 2. Consolida o número de iterações, correlações com a tabela oficial e o pódio (Top 3) resultante.
def analisar_sensibilidade_amortecimento (

    partidas:                pd.DataFrame,
    valores_amortecimento:   list[float] | None = None,

) -> pd.DataFrame:

  # 1. Constrói a matriz ponderada completa da temporada e testa cada valor de amortecimento informado.
  if valores_amortecimento is None:

    valores_amortecimento = VALORES_AMORTECIMENTO_PADRAO

  tabela_oficial = calcular_tabela_oficial (partidas)
  clubes         = sorted (tabela_oficial["Clube"].tolist())
  matriz_m2      = construir_matriz_modelo_elaborado (partidas, clubes)
  resultados     = []

  # 2. Consolida o número de iterações, correlações com a tabela oficial e o pódio (Top 3) resultante.
  for fator in valores_amortecimento:

    pontuacoes, iteracoes, _, _ = calcular_pagerank_metodo_potencias (

      matriz_m2,
      fator_amortecimento = fator,
    )

    tabela_temporaria        = pd.DataFrame ({"Clube": clubes, "Score": pontuacoes})
    tabela_temporaria["Pos"] = tabela_temporaria["Score"].rank (ascending = False, method = "min").astype (int)

    cruzamento = tabela_oficial[["Clube", "Pos_Oficial"]].merge (tabela_temporaria, on = "Clube")

    spearman_atual, _ = spearmanr  (cruzamento["Pos_Oficial"], cruzamento["Pos"])
    kendall_atual,  _ = kendalltau (cruzamento["Pos_Oficial"], cruzamento["Pos"])
    podio             = cruzamento.sort_values ("Pos")["Clube"].head (3).tolist()

    resultados.append ({

      "Fator_Amortecimento": fator,
      "Iterações":           iteracoes,
      "Spearman_rho":        round (float (spearman_atual), 4),
      "Kendall_tau":         round (float (kendall_atual),  4),
      "Top_3":               " > ".join (podio),
    })

  return pd.DataFrame (resultados)