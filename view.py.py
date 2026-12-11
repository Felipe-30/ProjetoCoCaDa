from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.analise_ranking import (
  analisar_sensibilidade_amortecimento,
  gerar_comparativo_completo,
  gerar_tabela_classificacao_modelo,
  simular_evolucao_por_rodada,
)
from src.modelagem_grafo import (
  MULTIPLICADOR_VISITANTE_PADRAO,
  PENALIDADE_AMARELO_PADRAO,
  PENALIDADE_VERMELHO_PADRAO,
  PESO_EMPATE_PADRAO,
  PESO_GOLS_PADRAO,
)
from src.motor_pagerank import FATOR_AMORTECIMENTO_PADRAO
from src.tratamento_dados import carregar_e_processar_2024


CAMINHO_CSV_PROCESSADO = Path ("data/processed/partidas_2024.csv")
CAMINHO_GUIA_PUBLICO   = Path ("docs/GUIA_PARA_O_PUBLICO.md")
URL_ESCUDO_BOTAFOGO    = "https://upload.wikimedia.org/wikipedia/commons/5/52/Botafogo_de_Futebol_e_Regatas_logo.svg"

OPCOES_VISAO_TABELA = {
  "Tabela Oficial (CBF)":       "oficial",
  "Modelo 1 — Simples":         "modelo_1",
  "Modelo 2 — Elaborado":       "modelo_2",
}

OPCOES_MODELO_RODADA = {
  "Modelo 1 — Simples":   "modelo_1",
  "Modelo 2 — Elaborado": "modelo_2",
}

ESCUDO_BOTAFOGO_SVG = """
<svg width="42" height="48" viewBox="0 0 100 115" xmlns="http://www.w3.org/2000/svg" style="vertical-align: middle; margin-right: 12px;">
  <path d="M50 4 L94 20 L86 76 C82 96 66 107 50 112 C34 107 18 96 14 76 L6 20 Z"
        fill="#000000" stroke="#FFFFFF" stroke-width="5"/>
  <path d="M50 11 L87 25 L80 74 C76 91 63 100 50 105 C37 100 24 91 20 74 L13 25 Z"
        fill="none" stroke="#FFFFFF" stroke-width="2.5"/>
  <polygon points="50,30 56,48 75,48 60,59 65,77 50,66 35,77 40,59 25,48 44,48"
           fill="#FFFFFF"/>
</svg>
"""


# Carrega a base tratada do Campeonato Brasileiro 2024 utilizando cache do Streamlit:
# 1. Verifica se o arquivo CSV processado já existe em disco para leitura imediata.
# 2. Caso não exista, executa o pipeline de tratamento sobre os dados brutos.
@st.cache_data
def obter_dados_campeonato () -> pd.DataFrame:

  # 1. Verifica se o arquivo CSV processado já existe em disco para leitura imediata.
  if CAMINHO_CSV_PROCESSADO.exists ():

    return pd.read_csv (CAMINHO_CSV_PROCESSADO)

  # 2. Caso não exista, executa o pipeline de tratamento sobre os dados brutos.
  return carregar_e_processar_2024 ()


# Executa e armazena em cache a simulação rodada a rodada (1 a 38) para os dois modelos:
# 1. Simula a evolução temporal do Modelo 1 (Simples) e do Modelo 2 (Elaborado).
# 2. Consolida as curvas de aderência ao resultado final e os dicionários de G5 e Z4.
@st.cache_data
def obter_evolucao_rodadas (

        partidas:                pd.DataFrame,
        peso_gols:               float,
        multiplicador_visitante: float,
        peso_empate:             float,
        penalidade_amarelo:      float,
        penalidade_vermelho:     float,

) -> tuple[pd.DataFrame, dict, dict]:

  # 1. Simula a evolução temporal do Modelo 1 (Simples) e do Modelo 2 (Elaborado).
  resumo_m1, zonas_m1 = simular_evolucao_por_rodada (

    partidas            = partidas,
    modelo              = "modelo_1",
    fator_amortecimento = FATOR_AMORTECIMENTO_PADRAO,
  )

  resumo_m2, zonas_m2 = simular_evolucao_por_rodada (

    partidas                = partidas,
    modelo                  = "modelo_2",
    fator_amortecimento     = FATOR_AMORTECIMENTO_PADRAO,
    peso_gols               = peso_gols,
    multiplicador_visitante = multiplicador_visitante,
    peso_empate             = peso_empate,
    penalidade_amarelo      = penalidade_amarelo,
    penalidade_vermelho     = penalidade_vermelho,
  )

  # 2. Consolida as curvas de aderência ao resultado final e os dicionários de G5 e Z4.
  resumo_m1["Modelo"] = "Modelo 1 (Simples)"
  resumo_m2["Modelo"] = "Modelo 2 (Elaborado)"

  curvas_consolidadas = pd.concat ([resumo_m1, resumo_m2], ignore_index = True)

  return curvas_consolidadas, zonas_m1, zonas_m2


# Renderiza o cabeçalho principal da aplicação com o escudo do Botafogo e subtítulo:
# 1. Injeta o título principal acompanhado do escudo vetorial do Botafogo.
# 2. Exibe a legenda institucional do projeto de Computação Científica e Análise de Dados.
def renderizar_cabecalho () -> None:

  # 1. Injeta o título principal acompanhado do escudo vetorial do Botafogo.
  titulo_html = f"""
  <div style="display: flex; align-items: center; margin-bottom: 0.25rem;">
    {ESCUDO_BOTAFOGO_SVG}
    <h1 style="margin: 0; font-size: 2.1rem;">PageRank Aplicado ao Campeonato Brasileiro 2024</h1>
  </div>
  """
  st.markdown (titulo_html, unsafe_allow_html = True)

  # 2. Exibe a legenda institucional do projeto de Computação Científica e Análise de Dados.
  st.caption (
    "Projeto de Computação Científica e Análise de Dados • "
    "Classificação Oficial CBF, PageRank Simples e PageRank Elaborado"
  )


# Renderiza a barra lateral com seletor de visão, parâmetros do Modelo 2 e botão de atualização:
# 1. Agrupa os controles dentro de um formulário para evitar recálculos a cada arraste.
# 2. Retorna o modo de visão selecionado e os pesos configurados para o Modelo 2.
def renderizar_barra_lateral () -> tuple[str, float, float, float, float, float]:

  # 1. Agrupa os controles dentro de um formulário para evitar recálculos a cada arraste.
  with st.sidebar.form (key = "formulario_simulacao"):

    st.header ("Configuração da Tabela")

    rotulo_visao = st.radio (
      "Classificação exibida",
      options = list (OPCOES_VISAO_TABELA.keys ()),
      index   = 2,
    )

    st.divider ()
    st.subheader ("Ajustes do Modelo 2")
    st.caption ("Alterações abaixo afetam apenas o Modelo 2 (Elaborado).")

    peso_gols = st.slider (
      "Peso da Margem de Gols",
      min_value = 0.0,
      max_value = 1.0,
      value     = PESO_GOLS_PADRAO,
      step      = 0.05,
    )

    multiplicador_visitante = st.slider (
      "Bônus de Desempenho como Visitante",
      min_value = 1.0,
      max_value = 2.0,
      value     = MULTIPLICADOR_VISITANTE_PADRAO,
      step      = 0.05,
    )

    peso_empate = st.slider (
      "Peso do Empate",
      min_value = 0.0,
      max_value = 1.0,
      value     = PESO_EMPATE_PADRAO,
      step      = 0.05,
    )

    penalidade_amarelo = st.slider (
      "Penalidade por Cartão Amarelo",
      min_value = 0.0,
      max_value = 0.10,
      value     = PENALIDADE_AMARELO_PADRAO,
      step      = 0.01,
    )

    penalidade_vermelho = st.slider (
      "Penalidade por Cartão Vermelho",
      min_value = 0.0,
      max_value = 0.30,
      value     = PENALIDADE_VERMELHO_PADRAO,
      step      = 0.02,
    )

    st.form_submit_button (
      "Atualizar Classificação",
      use_container_width = True,
      type                = "primary",
    )

  # 2. Retorna o modo de visão selecionado e os pesos configurados para o Modelo 2.
  modo_visao = OPCOES_VISAO_TABELA[rotulo_visao]

  return (
    modo_visao,
    peso_gols,
    multiplicador_visitante,
    peso_empate,
    penalidade_amarelo,
    penalidade_vermelho,
  )


# Renderiza os quatro indicadores sintéticos de aderência e convergência no topo da página:
# 1. Extrai as correlações de Spearman e Kendall e o total de iterações de cada modelo.
# 2. Exibe os cartões comparativos sem jargão matemático excessivo.
def renderizar_metricas_principais (resultado: dict) -> None:

  # 1. Extrai as correlações de Spearman e Kendall e o total de iterações de cada modelo.
  correlacoes = resultado["correlacoes"]

  spearman_m1 = correlacoes["spearman_oficial_m1"]
  spearman_m2 = correlacoes["spearman_oficial_m2"]
  kendall_m1  = correlacoes["kendall_oficial_m1"]
  kendall_m2  = correlacoes["kendall_oficial_m2"]

  # 2. Exibe os cartões comparativos sem jargão matemático excessivo.
  col_1, col_2, col_3, col_4 = st.columns (4)

  col_1.metric (
    "Aderência Spearman — Modelo 1",
    f"{spearman_m1:.4f}",
  )

  col_2.metric (
    "Aderência Spearman — Modelo 2",
    f"{spearman_m2:.4f}",
    delta = f"{spearman_m2 - spearman_m1:+.4f}",
  )

  col_3.metric (
    "Concordância Kendall — Modelo 2",
    f"{kendall_m2:.4f}",
    delta = f"{kendall_m2 - kendall_m1:+.4f}",
  )

  col_4.metric (
    "Iterações até Convergência (M1 / M2)",
    f"{resultado['iteracoes_m1']} / {resultado['iteracoes_m2']}",
  )


# Renderiza a aba principal com a tabela reordenada pelo modelo escolhido e o gráfico de força:
# 1. Gera e exibe a tabela específica da visão ativa (Oficial, Modelo 1 ou Modelo 2).
# 2. Plota a distribuição percentual de prestígio (PageRank %) entre os clubes.
def renderizar_aba_classificacao (comparativo: pd.DataFrame, modo_visao: str) -> None:

  # 1. Gera e exibe a tabela específica da visão ativa (Oficial, Modelo 1 ou Modelo 2).
  titulos_visao = {
    "oficial":  "Classificação Oficial CBF (380 Partidas)",
    "modelo_1": "Classificação Simulada — Modelo 1 (Simples)",
    "modelo_2": "Classificação Simulada — Modelo 2 (Elaborado)",
  }

  st.subheader (titulos_visao[modo_visao])

  if modo_visao != "oficial":

    st.caption (
      "Variação positiva (+) indica quantas posições o clube subiu em relação à tabela oficial; "
      "negativa (-) indica quantas posições caiu."
    )

  tabela_exibicao = gerar_tabela_classificacao_modelo (comparativo, modo_visao)
  st.dataframe (tabela_exibicao, use_container_width = True, hide_index = True)

  # 2. Plota a distribuição percentual de prestígio (PageRank %) entre os clubes.
  st.subheader ("Distribuição de Força Competitiva (PageRank %)")

  dados_barras = comparativo.melt (
    id_vars    = ["Clube", "Pos_Oficial"],
    value_vars = ["PR_Simples", "PR_Elaborado"],
    var_name   = "Modelo",
    value_name = "PageRank",
  )

  dados_barras["Modelo"] = dados_barras["Modelo"].replace ({
    "PR_Simples":   "Modelo 1 (Simples — Só Vitórias)",
    "PR_Elaborado": "Modelo 2 (Elaborado — Ponderado)",
  })
  dados_barras["Força (%)"] = dados_barras["PageRank"] * 100.0

  grafico_barras = px.bar (
    dados_barras,
    x       = "Clube",
    y       = "Força (%)",
    color   = "Modelo",
    barmode = "group",
    title   = "Força PageRank (%) por Clube — Ordenado pela Classificação Oficial",
  )
  grafico_barras.update_layout (xaxis_tickangle = -45)
  st.plotly_chart (grafico_barras, use_container_width = True)


# Renderiza a aba de evolução temporal rodada a rodada com destaque para G5 e Z4:
# 1. Permite escolher o modelo e a rodada de inspeção (1 a 38).
# 2. Exibe lado a lado os clubes apontados no G5 e no Z4 naquela rodada.
# 3. Plota a curva de aderência acumulada ao desfecho final ao longo das 38 rodadas.
def renderizar_aba_evolucao_rodada (

        curvas_rodadas: pd.DataFrame,
        zonas_m1:       dict,
        zonas_m2:       dict,

) -> None:

  # 1. Permite escolher o modelo e a rodada de inspeção (1 a 38).
  st.subheader ("Previsão de G5 e Z4 por Rodada")

  col_modelo, col_rodada = st.columns ([1, 2])

  with col_modelo:

    rotulo_modelo = st.selectbox (
      "Modelo analisado",
      options = list (OPCOES_MODELO_RODADA.keys ()),
      index   = 1,
    )

  with col_rodada:

    rodada_selecionada = st.slider (
      "Rodada acumulada",
      min_value = 1,
      max_value = 38,
      value     = 10,
      step      = 1,
    )

  chave_modelo    = OPCOES_MODELO_RODADA[rotulo_modelo]
  zonas_escolhida = zonas_m1 if chave_modelo == "modelo_1" else zonas_m2
  recorte_rodada  = zonas_escolhida[rodada_selecionada]

  # 2. Exibe lado a lado os clubes apontados no G5 e no Z4 naquela rodada.
  col_g5, col_z4 = st.columns (2)

  with col_g5:

    st.markdown (f"**G5 Previsto na Rodada {rodada_selecionada} ({rotulo_modelo})**")
    st.dataframe (recorte_rodada["G5"], use_container_width = True, hide_index = True)

  with col_z4:

    st.markdown (f"**Z4 Previsto na Rodada {rodada_selecionada} ({rotulo_modelo})**")
    st.dataframe (recorte_rodada["Z4"], use_container_width = True, hide_index = True)

  # 3. Plota a curva de aderência acumulada ao desfecho final ao longo das 38 rodadas.
  st.subheader ("Evolução da Aderência ao Resultado Final (Rodadas 1 a 38)")

  grafico_evolucao = px.line (
    curvas_rodadas,
    x       = "Rodada",
    y       = "Aderência_Final_%",
    color   = "Modelo",
    markers = True,
    labels  = {
      "Rodada":            "Rodada Disputada",
      "Aderência_Final_%": "Aderência à Tabela Final (%)",
    },
    title   = "Aproximação Progressiva do Ranking PageRank em Relação à 38ª Rodada",
  )
  grafico_evolucao.add_vline (
    x          = rodada_selecionada,
    line_dash  = "dash",
    line_color = "#7f8c8d",
  )
  grafico_evolucao.update_yaxes (range = [0, 105])
  st.plotly_chart (grafico_evolucao, use_container_width = True)


# Renderiza a aba de deslocamento de posições entre o Modelo 1 e o Modelo 2:
# 1. Calcula a direção da mudança de cada clube ao adicionar pesos de contexto.
# 2. Exibe o gráfico horizontal e as tabelas das maiores altas e quedas.
def renderizar_aba_diferencas (comparativo: pd.DataFrame) -> None:

  # 1. Calcula a direção da mudança de cada clube ao adicionar pesos de contexto.
  st.subheader ("Impacto dos Critérios de Jogo (Modelo 1 vs Modelo 2)")

  dados_delta = comparativo.sort_values ("Delta_M1_para_M2", ascending = True).copy ()
  dados_delta["Direção"] = np.where (
    dados_delta["Delta_M1_para_M2"] > 0,
    "Subiu no Modelo 2",
    np.where (dados_delta["Delta_M1_para_M2"] < 0, "Caiu no Modelo 2", "Manteve Posição"),
    )

  # 2. Exibe o gráfico horizontal e as tabelas das maiores altas e quedas.
  grafico_delta = px.bar (
    dados_delta,
    x                  = "Delta_M1_para_M2",
    y                  = "Clube",
    orientation        = "h",
    color              = "Direção",
    color_discrete_map = {
      "Subiu no Modelo 2": "#2ecc71",
      "Caiu no Modelo 2":  "#e74c3c",
      "Manteve Posição":   "#95a5a6",
    },
    labels             = {"Delta_M1_para_M2": "Variação de Posições (Modelo 1 para Modelo 2)"},
    title              = "Deslocamento de Posições entre o Modelo Simples e o Elaborado",
  )
  st.plotly_chart (grafico_delta, use_container_width = True)

  col_altas, col_quedas = st.columns (2)

  colunas_resumo = [
    
    "Clube",
    "Pos_M1_Simples",
    "Pos_M2_Elaborado",
    "Delta_M1_para_M2",
    "E",
    "CA",
    "CV",
  ]

  with col_altas:

    st.markdown ("**Maiores altas no Modelo 2 (empates, gols fora e disciplina):**")
    altas = comparativo.sort_values ("Delta_M1_para_M2", ascending = False).head (5)[colunas_resumo]
    st.dataframe (altas, use_container_width = True, hide_index = True)

  with col_quedas:

    st.markdown ("**Maiores quedas no Modelo 2 (perda de peso relativo):**")
    quedas = comparativo.sort_values ("Delta_M1_para_M2", ascending = True).head (5)[colunas_resumo]
    st.dataframe (quedas, use_container_width = True, hide_index = True)


# Renderiza a aba técnica com convergência numérica, sensibilidade e matriz de transição:
# 1. Plota o decaimento geométrico do erro L1 até a tolerância de parada.
# 2. Exibe a tabela de sensibilidade do fator de amortecimento e o mapa de calor da matriz.
def renderizar_aba_tecnica (partidas: pd.DataFrame, resultado: dict) -> None:

  # 1. Plota o decaimento geométrico do erro L1 até a tolerância de parada.
  col_convergencia, col_sensibilidade = st.columns (2)

  with col_convergencia:

    st.subheader ("Convergência do Algoritmo das Potências")

    grafico_convergencia = go.Figure ()
    grafico_convergencia.add_trace (
      go.Scatter (
        x    = list (range (1, len (resultado["historico_m1"]) + 1)),
        y    = resultado["historico_m1"],
        mode = "lines+markers",
        name = "Modelo 1 (Simples)",
      )
    )
    grafico_convergencia.add_trace (
      go.Scatter (
        x    = list (range (1, len (resultado["historico_m2"]) + 1)),
        y    = resultado["historico_m2"],
        mode = "lines+markers",
        name = "Modelo 2 (Elaborado)",
      )
    )
    grafico_convergencia.update_yaxes (type = "log", title = "Erro Norma L1 (escala log)")
    grafico_convergencia.update_xaxes (title = "Iteração")
    grafico_convergencia.update_layout (title = "Decaimento do Erro até Tolerância 1e-10")
    st.plotly_chart (grafico_convergencia, use_container_width = True)

  # 2. Exibe a tabela de sensibilidade do fator de amortecimento e o mapa de calor da matriz.
  with col_sensibilidade:

    st.subheader ("Estabilidade por Fator de Amortecimento")
    tabela_sensibilidade = analisar_sensibilidade_amortecimento (partidas)
    st.dataframe (tabela_sensibilidade, use_container_width = True, hide_index = True)
    st.info (
      "O pódio (Top 3) mantém-se estável na faixa padrão de amortecimento entre 0.70 e 0.90."
    )

  st.subheader ("Mapa de Calor da Matriz Estocástica de Transição — Modelo 2")
  clubes = resultado["clubes"]

  grafico_matriz = px.imshow (
    resultado["transicao_m2"],
    x                       = clubes,
    y                       = clubes,
    color_continuous_scale  = "Blues",
    labels                  = {
      "x":     "Clube Doador (Perdedor/Empate)",
      "y":     "Clube Receptor (Vencedor/Empate)",
      "color": "Probabilidade",
    },
    title                   = "Matriz Estocástica de Transição (Colunas somam 1.0)",
  )
  grafico_matriz.update_layout (height = 650)
  st.plotly_chart (grafico_matriz, use_container_width = True)


# Orquestra a configuração da página e a renderização completa do painel interativo:
# 1. Configura os metadados da página e carrega os dados tratados do campeonato.
# 2. Coleta as seleções da barra lateral e executa os cálculos comparativos e temporais.
# 3. Renderiza as abas de navegação do aplicativo.
def executar_aplicacao () -> None:

  # 1. Configura os metadados da página e carrega os dados tratados do campeonato.
  st.set_page_config (
    page_title = "PageRank Brasileirão 2024",
    page_icon  = URL_ESCUDO_BOTAFOGO,
    layout     = "wide",
  )

  partidas = obter_dados_campeonato ()
  renderizar_cabecalho ()

  # 2. Coleta as seleções da barra lateral e executa os cálculos comparativos e temporais.
  (
    modo_visao,
    peso_gols,
    multiplicador_visitante,
    peso_empate,
    penalidade_amarelo,
    penalidade_vermelho,
  ) = renderizar_barra_lateral ()

  resultado = gerar_comparativo_completo (

    partidas                = partidas,
    fator_amortecimento     = FATOR_AMORTECIMENTO_PADRAO,
    peso_gols               = peso_gols,
    multiplicador_visitante = multiplicador_visitante,
    peso_empate             = peso_empate,
    penalidade_amarelo      = penalidade_amarelo,
    penalidade_vermelho     = penalidade_vermelho,
  )

  curvas_rodadas, zonas_m1, zonas_m2 = obter_evolucao_rodadas (

    partidas                = partidas,
    peso_gols               = peso_gols,
    multiplicador_visitante = multiplicador_visitante,
    peso_empate             = peso_empate,
    penalidade_amarelo      = penalidade_amarelo,
    penalidade_vermelho     = penalidade_vermelho,
  )

  renderizar_metricas_principais (resultado)

  # 3. Renderiza as abas de navegação do aplicativo.
  aba_classificacao, aba_evolucao, aba_diferencas, aba_tecnica, aba_guia = st.tabs ([

    "Classificação & Simulação",
    "Evolução por Rodada (G5 e Z4)",
    "Comparativo M1 vs M2",
    "Matriz & Convergência",
    "Guia para o Público",
  ])

  with aba_classificacao:

    renderizar_aba_classificacao (resultado["comparativo"], modo_visao)

  with aba_evolucao:

    renderizar_aba_evolucao_rodada (curvas_rodadas, zonas_m1, zonas_m2)

  with aba_diferencas:

    renderizar_aba_diferencas (resultado["comparativo"])

  with aba_tecnica:

    renderizar_aba_tecnica (partidas, resultado)

  with aba_guia:

    if CAMINHO_GUIA_PUBLICO.exists ():

      st.markdown (CAMINHO_GUIA_PUBLICO.read_text (encoding = "utf-8"))

    else:

      st.warning ("Arquivo docs/GUIA_PARA_O_PUBLICO.md não encontrado.")


if __name__ == "__main__":

  executar_aplicacao ()