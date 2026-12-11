from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

from src.analise_ranking import (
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


CAMINHO_CSV_PROCESSADO      = Path ("data/processed/partidas_2024.csv")
CAMINHO_EXPLICACAO_PAGERANK = Path ("docs/COMO_FUNCIONA_O_PAGERANK.md")
URL_ESCUDO_BOTAFOGO         = "https://upload.wikimedia.org/wikipedia/commons/5/52/Botafogo_de_Futebol_e_Regatas_logo.svg"
ALTURA_TABELA_COMPLETA      = 738
ALTURA_GRAFICO_DELTA        = 650

OPCOES_VISAO_TABELA = {
  "Tabela Oficial (CBF)":            "oficial",
  "Modelo 1 (Apenas Vitórias)":      "modelo_1",
  "Modelo 2 (Critérios Ponderados)": "modelo_2",
}

OPCOES_MODELO_RODADA = {
  "Modelo 1 (Apenas Vitórias)":      "modelo_1",
  "Modelo 2 (Critérios Ponderados)": "modelo_2",
}

PARAMETROS_PADRAO_MODELO_2 = {
  "peso_gols":               PESO_GOLS_PADRAO,
  "multiplicador_visitante": MULTIPLICADOR_VISITANTE_PADRAO,
  "peso_empate":             PESO_EMPATE_PADRAO,
  "penalidade_amarelo":      PENALIDADE_AMARELO_PADRAO,
  "penalidade_vermelho":     PENALIDADE_VERMELHO_PADRAO,
}

COLUNAS_TABELA_MODELO = [
  "Posição",
  "Clube",
  "Força_PageRank_%",
  "Posição_Oficial",
  "Variação_vs_Oficial",
]

MAPA_COLUNAS_TABELA_MODELO = {
  "Força_PageRank_%":    "Força PageRank (%)",
  "Posição_Oficial":     "Posição Oficial",
  "Variação_vs_Oficial": "Variação vs Oficial",
}


# Garante que os pesos do Modelo 2 existam na sessão do Streamlit:
# 1. Inicializa cada parâmetro com seu valor padrão caso ainda não tenha sido definido.
def inicializar_parametros_modelo_2():

  # 1. Inicializa cada parâmetro com seu valor padrão caso ainda não tenha sido definido.
  for chave, valor_padrao in PARAMETROS_PADRAO_MODELO_2.items():

    if chave not in st.session_state:

      st.session_state[chave] = valor_padrao


# Armazena e reutiliza resultados pesados na sessão conforme a assinatura de entrada:
# 1. Devolve o valor em memória se a assinatura não mudou.
# 2. Caso contrário, executa o cálculo uma única vez e guarda na sessão.
def obter_cache_sessao (chave, assinatura, produtor):

  # 1. Devolve o valor em memória se a assinatura não mudou.
  registro = st.session_state.get (chave)

  if registro is not None and registro["assinatura"] == assinatura:

    return registro["valor"]

  # 2. Caso contrário, executa o cálculo uma única vez e guarda na sessão.
  valor = produtor()
  st.session_state[chave] = {
    "assinatura": assinatura,
    "valor":      valor,
  }

  return valor


# Formata o resumo em linha única dos pesos ativos do Modelo 2 em linguagem percentual:
# 1. Converte os coeficientes decimais em porcentagens legíveis para exibição acima da tabela.
def formatar_resumo_pesos_modelo_2 (

        peso_gols,
        multiplicador_visitante,
        peso_empate,
        penalidade_amarelo,
        penalidade_vermelho,

):

  # 1. Converte os coeficientes decimais em porcentagens legíveis para exibição acima da tabela.
  pct_gols      = round (peso_gols * 100)
  pct_visitante = round ((multiplicador_visitante - 1.0) * 100)
  pct_empate    = round (peso_empate * 100)
  pct_amarelo   = round (penalidade_amarelo * 100)
  pct_vermelho  = round (penalidade_vermelho * 100)

  return (
    f"Pesos ativos: Saldo de Gols {pct_gols}% | "
    f"Visitante +{pct_visitante}% | "
    f"Empate {pct_empate}% | "
    f"Amarelo -{pct_amarelo}% | "
    f"Vermelho -{pct_vermelho}%"
  )


# Carrega a base tratada do Campeonato Brasileiro 2024 com cache de sessão:
# 1. Lê o CSV processado em disco ou executa o pipeline de tratamento sobre os dados brutos.
# 2. Normaliza o nome de exibição do Botafogo para remover o sufixo estadual desnecessário.
def obter_dados_campeonato():

  def carregar():

    # 1. Lê o CSV processado em disco ou executa o pipeline de tratamento sobre os dados brutos.
    if CAMINHO_CSV_PROCESSADO.exists():

      partidas = pd.read_csv (CAMINHO_CSV_PROCESSADO)

    else:

      partidas = carregar_e_processar_2024()

    # 2. Normaliza o nome de exibição do Botafogo para remover o sufixo estadual desnecessário.
    return partidas.replace ("Botafogo-RJ", "Botafogo")

  return obter_cache_sessao ("_cache_partidas_2024", "partidas_2024", carregar)


# Localiza o nome real de uma coluna na tabela sem depender de maiúsculas ou convenção única:
# 1. Tenta correspondência exata em minúsculas contra uma lista de nomes esperados.
# 2. Caso não encontre, procura uma coluna que combine o papel do clube com termos de placar.
def buscar_coluna_existente (colunas, nomes_exatos, termo_papel = None):

  # 1. Tenta correspondência exata em minúsculas contra uma lista de nomes esperados.
  mapa_minusculas = {}

  for coluna in colunas:

    mapa_minusculas[str (coluna).lower()] = coluna

  for candidato in nomes_exatos:

    chave = candidato.lower()

    if chave in mapa_minusculas:

      return mapa_minusculas[chave]

  # 2. Caso não encontre, procura uma coluna que combine o papel do clube com termos de placar.
  if termo_papel is not None:

    for coluna in colunas:

      nome_baixo = str (coluna).lower()

      if termo_papel in nome_baixo and ("gol" in nome_baixo or "placar" in nome_baixo):

        return coluna

  return None


# Calcula o total de vitórias fora de casa de cada clube a partir da base de partidas:
# 1. Identifica dinamicamente as colunas de visitante, gols ou vencedor na tabela tratada.
# 2. Contabiliza as vitórias como visitante para cada clube participante.
def obter_vitorias_como_visitante (partidas):

  def calcular():

    # 1. Identifica dinamicamente as colunas de visitante, gols ou vencedor na tabela tratada.
    colunas       = list (partidas.columns)
    col_visitante = buscar_coluna_existente (
      colunas,
      ["visitante", "clube_visitante", "time_visitante"],
    )
    col_gols_mand = buscar_coluna_existente (
      colunas,
      ["gols_mandante", "mandante_placar", "placar_mandante", "mandante_gols", "gols_casa"],
      termo_papel = "mand",
    )
    col_gols_vis  = buscar_coluna_existente (
      colunas,
      ["gols_visitante", "visitante_placar", "placar_visitante", "visitante_gols", "gols_fora"],
      termo_papel = "vis",
    )
    col_vencedor  = buscar_coluna_existente (colunas, ["vencedor", "ganhador"])

    if col_visitante is None:

      return pd.DataFrame (columns = ["Clube", "Vit_Fora"])

    # 2. Contabiliza as vitórias como visitante para cada clube participante.
    clubes_unicos = sorted (partidas[col_visitante].unique())

    if col_gols_mand is not None and col_gols_vis is not None:

      filtro_fora      = partidas[col_gols_vis] > partidas[col_gols_mand]
      vitorias_fora_df = partidas[filtro_fora]

    elif col_vencedor is not None:

      filtro_fora      = partidas[col_vencedor] == partidas[col_visitante]
      vitorias_fora_df = partidas[filtro_fora]

    else:

      return pd.DataFrame (columns = ["Clube", "Vit_Fora"])

    contagem_fora = vitorias_fora_df[col_visitante].value_counts()
    valores_fora  = [int (contagem_fora.get (clube, 0)) for clube in clubes_unicos]

    return pd.DataFrame ({
      "Clube":    clubes_unicos,
      "Vit_Fora": valores_fora,
    })

  return obter_cache_sessao ("_cache_vitorias_fora", "vitorias_fora_2024", calcular)


# Executa e armazena em sessão o comparativo completo entre Tabela Oficial, Modelo 1 e Modelo 2:
# 1. Evita recalcular matrizes e o Método das Potências ao navegar entre abas ou rodadas.
def obter_comparativo_modelos (

        partidas,
        peso_gols,
        multiplicador_visitante,
        peso_empate,
        penalidade_amarelo,
        penalidade_vermelho,

):

  # 1. Evita recalcular matrizes e o Método das Potências ao navegar entre abas ou rodadas.
  assinatura = (
    peso_gols,
    multiplicador_visitante,
    peso_empate,
    penalidade_amarelo,
    penalidade_vermelho,
  )

  def calcular():

    return gerar_comparativo_completo (
      partidas                = partidas,
      fator_amortecimento     = FATOR_AMORTECIMENTO_PADRAO,
      peso_gols               = peso_gols,
      multiplicador_visitante = multiplicador_visitante,
      peso_empate             = peso_empate,
      penalidade_amarelo      = penalidade_amarelo,
      penalidade_vermelho     = penalidade_vermelho,
    )

  return obter_cache_sessao ("_cache_comparativo", assinatura, calcular)


# Executa e armazena em sessão a simulação rodada a rodada do Modelo 1:
# 1. Calcula a evolução das 38 rodadas apenas uma vez, sem depender dos pesos do Modelo 2.
def obter_evolucao_modelo_1 (partidas):

  def calcular():

    # 1. Calcula a evolução das 38 rodadas apenas uma vez, sem depender dos pesos do Modelo 2.
    resumo_m1, zonas_m1 = simular_evolucao_por_rodada (
      partidas            = partidas,
      modelo              = "modelo_1",
      fator_amortecimento = FATOR_AMORTECIMENTO_PADRAO,
    )
    resumo_m1["Modelo"] = "Modelo 1 (Apenas Vitórias)"

    return resumo_m1, zonas_m1

  return obter_cache_sessao ("_cache_evolucao_m1", "evolucao_m1_2024", calcular)


# Executa e armazena em sessão a simulação rodada a rodada do Modelo 2 conforme seus pesos:
# 1. Recalcula apenas a trajetória do Modelo 2 quando seus parâmetros forem alterados.
def obter_evolucao_modelo_2 (

        partidas,
        peso_gols,
        multiplicador_visitante,
        peso_empate,
        penalidade_amarelo,
        penalidade_vermelho,

):

  # 1. Recalcula apenas a trajetória do Modelo 2 quando seus parâmetros forem alterados.
  assinatura = (
    peso_gols,
    multiplicador_visitante,
    peso_empate,
    penalidade_amarelo,
    penalidade_vermelho,
  )

  def calcular():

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
    resumo_m2["Modelo"] = "Modelo 2 (Critérios Ponderados)"

    return resumo_m2, zonas_m2

  return obter_cache_sessao ("_cache_evolucao_m2", assinatura, calcular)


# Define a cor da célula de variação de posição conforme ganho ou perda frente à tabela oficial:
# 1. Destaca variações positivas em verde, negativas em vermelho e neutras em cinza.
def colorir_variacao_posicao (valor):

  # 1. Destaca variações positivas em verde, negativas em vermelho e neutras em cinza.
  if valor > 0:

    return "color: #2ecc71; font-weight: 600;"

  if valor < 0:

    return "color: #e74c3c; font-weight: 600;"

  return "color: #95a5a6;"


# Formata a variação de posição exibindo sinal positivo explícito para ganhos:
# 1. Adiciona o prefixo "+" para valores positivos e mantém os demais no formato padrão.
def formatar_variacao_posicao (valor):

  # 1. Adiciona o prefixo "+" para valores positivos e mantém os demais no formato padrão.
  if valor > 0:

    return f"+{valor}"

  return str (valor)


# Classifica o sentido do deslocamento entre Modelo 1 e Modelo 2:
# 1. Retorna o rótulo correspondente ao sinal da variação de posições.
def classificar_direcao_delta (valor):

  # 1. Retorna o rótulo correspondente ao sinal da variação de posições.
  if valor > 0:

    return "Subiu no Modelo 2"

  if valor < 0:

    return "Caiu no Modelo 2"

  return "Manteve Posição"


# Aplica estilo de cor e formatação textual em tabelas com coluna de variação de posição:
# 1. Configura os formatos numéricos e aplica cores apenas na coluna de variação.
def estilizar_tabela_variacao (tabela, coluna_variacao, incluir_forca = False):

  # 1. Configura os formatos numéricos e aplica cores apenas na coluna de variação.
  formatos = {coluna_variacao: formatar_variacao_posicao}

  if incluir_forca:

    formatos["Força PageRank (%)"] = "{:.2f}%"

  estilo = tabela.style
  estilo = estilo.map (colorir_variacao_posicao, subset = [coluna_variacao])
  estilo = estilo.format (formatos)

  return estilo


# Renderiza o cabeçalho principal da aplicação com o escudo oficial do Botafogo:
# 1. Exibe o escudo oficial e o título em linha única HTML para evitar conflito com Markdown.
# 2. Exibe a legenda institucional do projeto logo abaixo do cabeçalho.
def renderizar_cabecalho():

  # 1. Exibe o escudo oficial e o título em linha única HTML para evitar conflito com Markdown.
  titulo_html = (
    '<div style="display: flex; align-items: center; gap: 14px; margin-bottom: 0.35rem;">'
    f'<img src="{URL_ESCUDO_BOTAFOGO}" width="44" alt="Escudo do Botafogo" />'
    '<h1 style="margin: 0; padding: 0; font-size: 2.1rem; line-height: 1.2;">'
    'PageRank Aplicado ao Campeonato Brasileiro 2024'
    '</h1>'
    '</div>'
  )
  st.markdown (titulo_html, unsafe_allow_html = True)

  # 2. Exibe a legenda institucional do projeto logo abaixo do cabeçalho.
  st.caption (
    "Projeto de Computação Científica e Análise de Dados • "
    "Classificação Oficial CBF, PageRank Simples e PageRank Ponderado"
  )


# Renderiza a barra lateral com seletor imediato e controles em porcentagem para o Modelo 2:
# 1. Exibe o seletor de classificação fora do formulário para alternância instantânea.
# 2. Exibe os sliders percentuais do Modelo 2 e mantém o botão de restauração sempre acessível.
# 3. Retorna o modo de visão selecionado e os coeficientes matemáticos vigentes na sessão.
def renderizar_barra_lateral():

  # 1. Exibe o seletor de classificação fora do formulário para alternância instantânea.
  st.sidebar.header ("Configuração da Tabela")

  rotulo_visao = st.sidebar.radio (
    "Classificação exibida",
    options = list (OPCOES_VISAO_TABELA.keys()),
    index   = 2,
  )

  modo_visao = OPCOES_VISAO_TABELA[rotulo_visao]

  # 2. Exibe os sliders percentuais do Modelo 2 e mantém o botão de restauração sempre acessível.
  if modo_visao == "modelo_2":

    st.sidebar.divider()

    with st.sidebar.form (key = "formulario_modelo_2"):

      st.subheader ("Ajustes do Modelo 2")
      st.caption ("Ajuste os critérios abaixo e clique em atualizar para recalcular.")

      novo_pct_gols = st.slider (
        "Peso do Saldo de Gols",
        min_value = 0,
        max_value = 100,
        value     = round (st.session_state["peso_gols"] * 100),
        step      = 5,
        format    = "%d%%",
        key       = "slider_pct_gols",
        help      = "Peso aplicado à diferença de gols em cada partida.",
      )

      novo_pct_visitante = st.slider (
        "Bônus como Visitante",
        min_value = 0,
        max_value = 100,
        value     = round ((st.session_state["multiplicador_visitante"] - 1.0) * 100),
        step      = 5,
        format    = "+%d%%",
        key       = "slider_pct_visitante",
        help      = "Acréscimo percentual aplicado aos resultados conquistados fora de casa.",
      )

      novo_pct_empate = st.slider (
        "Peso do Empate",
        min_value = 0,
        max_value = 100,
        value     = round (st.session_state["peso_empate"] * 100),
        step      = 5,
        format    = "%d%%",
        key       = "slider_pct_empate",
        help      = "Fração do peso de uma vitória atribuída aos empates.",
      )

      novo_pct_amarelo = st.slider (
        "Penalidade por Cartão Amarelo",
        min_value = 0,
        max_value = 10,
        value     = round (st.session_state["penalidade_amarelo"] * 100),
        step      = 1,
        format    = "-%d%%",
        key       = "slider_pct_amarelo",
        help      = "Redução percentual no peso do jogo para cada cartão amarelo recebido.",
      )

      novo_pct_vermelho = st.slider (
        "Penalidade por Cartão Vermelho",
        min_value = 0,
        max_value = 30,
        value     = round (st.session_state["penalidade_vermelho"] * 100),
        step      = 2,
        format    = "-%d%%",
        key       = "slider_pct_vermelho",
        help      = "Redução percentual no peso do jogo para cada cartão vermelho recebido.",
      )

      clicou_atualizar = st.form_submit_button (
        "Atualizar Classificação",
        use_container_width = True,
        type                = "primary",
      )

      if clicou_atualizar:

        st.session_state["peso_gols"]               = novo_pct_gols / 100.0
        st.session_state["multiplicador_visitante"] = 1.0 + (novo_pct_visitante / 100.0)
        st.session_state["peso_empate"]             = novo_pct_empate / 100.0
        st.session_state["penalidade_amarelo"]      = novo_pct_amarelo / 100.0
        st.session_state["penalidade_vermelho"]     = novo_pct_vermelho / 100.0

    if st.sidebar.button ("Restaurar Pesos Padrão", use_container_width = True):

      for chave, valor_padrao in PARAMETROS_PADRAO_MODELO_2.items():

        st.session_state[chave] = valor_padrao

      chaves_sliders = [
        "slider_pct_gols",
        "slider_pct_visitante",
        "slider_pct_empate",
        "slider_pct_amarelo",
        "slider_pct_vermelho",
      ]

      for chave_slider in chaves_sliders:

        st.session_state.pop (chave_slider, None)

      st.rerun()

  # 3. Retorna o modo de visão selecionado e os coeficientes matemáticos vigentes na sessão.
  return (
    modo_visao,
    st.session_state["peso_gols"],
    st.session_state["multiplicador_visitante"],
    st.session_state["peso_empate"],
    st.session_state["penalidade_amarelo"],
    st.session_state["penalidade_vermelho"],
  )


# Renderiza o bloco simétrico de coeficientes estatísticos de correlação de rankings:
# 1. Exibe o subtítulo com tooltip explicando o papel da validação externa frente à tabela CBF.
# 2. Exibe os 4 cartões simétricos (Spearman M1/M2 e Kendall M1/M2) com o ganho relativo.
def renderizar_metricas_tecnicas (resultado):

  # 1. Exibe o subtítulo com tooltip explicando o papel da validação externa frente à tabela CBF.
  st.subheader (
    "Coeficientes Estatísticos de Correlação de Rankings",
    help = (
      "Métricas externas de validação (escala de -1 a 1) que medem o grau de concordância "
      "entre o ranking obtido pelo autovetor do PageRank e a classificação oficial da CBF, "
      "sem interferir no cálculo do modelo."
    ),
  )
  st.caption (
    "Auditoria externa dos rankings gerados frente à tabela oficial da CBF "
    "(Spearman avalia diferença de posições; Kendall avalia pares ordenados no mesmo sentido)."
  )

  # 2. Exibe os 4 cartões simétricos (Spearman M1/M2 e Kendall M1/M2) com o ganho relativo.
  correlacoes = resultado["correlacoes"]

  spearman_m1 = correlacoes["spearman_oficial_m1"]
  spearman_m2 = correlacoes["spearman_oficial_m2"]
  kendall_m1  = correlacoes["kendall_oficial_m1"]
  kendall_m2  = correlacoes["kendall_oficial_m2"]

  col_1, col_2, col_3, col_4 = st.columns (4)

  col_1.metric (
    "Correlação de Spearman (Modelo 1)",
    f"{spearman_m1:.4f}",
    help = "Correlação de postos entre o Modelo 1 e a classificação oficial CBF (escala de -1 a 1).",
  )

  col_2.metric (
    "Correlação de Spearman (Modelo 2)",
    f"{spearman_m2:.4f}",
    delta = f"{spearman_m2 - spearman_m1:+.4f}",
    help  = "Correlação de postos entre o Modelo 2 e a classificação oficial CBF (escala de -1 a 1).",
  )

  col_3.metric (
    "Correlação de Kendall (Modelo 1)",
    f"{kendall_m1:.4f}",
    help = "Proporção de pares de clubes ordenados da mesma forma que na tabela oficial CBF (escala de -1 a 1).",
  )

  col_4.metric (
    "Correlação de Kendall (Modelo 2)",
    f"{kendall_m2:.4f}",
    delta = f"{kendall_m2 - kendall_m1:+.4f}",
    help  = "Proporção de pares de clubes ordenados da mesma forma que na tabela oficial CBF (escala de -1 a 1).",
  )


# Renderiza a aba principal exclusivamente com a tabela completa dos 20 clubes:
# 1. Exibe o título descritivo do critério e, no Modelo 2, o resumo dos pesos ativos.
# 2. Renderiza a classificação oficial da CBF ou a projeção enxuta de 5 colunas do modelo ativo.
def renderizar_aba_classificacao (comparativo, modo_visao, resumo_pesos_m2):

  # 1. Exibe o título descritivo do critério e, no Modelo 2, o resumo dos pesos ativos.
  titulos_visao = {
    "oficial":  "Classificação Oficial (CBF): Pontos Corridos",
    "modelo_1": "Modelo 1: Apenas Vitórias",
    "modelo_2": "Modelo 2: Critérios Ponderados",
  }

  st.subheader (titulos_visao[modo_visao])
  tabela_exibicao = gerar_tabela_classificacao_modelo (comparativo, modo_visao)

  # 2. Renderiza a classificação oficial da CBF ou a projeção enxuta de 5 colunas do modelo ativo.
  if modo_visao == "oficial":

    st.dataframe (
      tabela_exibicao,
      use_container_width = True,
      hide_index          = True,
      height              = ALTURA_TABELA_COMPLETA,
    )

    return

  if modo_visao == "modelo_2":

    st.caption (resumo_pesos_m2)

  st.caption (
    "Variação positiva (+) indica quantas posições o clube subiu frente à tabela oficial; "
    "negativa (-) indica quantas posições caiu."
  )

  tabela_enxuta     = tabela_exibicao[COLUNAS_TABELA_MODELO]
  tabela_enxuta     = tabela_enxuta.rename (columns = MAPA_COLUNAS_TABELA_MODELO)
  tabela_estilizada = estilizar_tabela_variacao (
    tabela_enxuta,
    "Variação vs Oficial",
    incluir_forca = True,
  )

  st.dataframe (
    tabela_estilizada,
    use_container_width = True,
    hide_index          = True,
    height              = ALTURA_TABELA_COMPLETA,
  )


# Renderiza a aba de evolução temporal com projeção de G5 e Z4 após cada rodada:
# 1. Permite escolher o modelo e a rodada até a qual os jogos foram acumulados (1 a 38).
# 2. Exibe lado a lado o G5 e o Z4 previstos com base nos resultados já disputados.
# 3. Plota a curva de aderência acumulada ao desfecho final ao longo das 38 rodadas.
def renderizar_aba_evolucao_rodada (curvas_rodadas, zonas_m1, zonas_m2):

  # 1. Permite escolher o modelo e a rodada até a qual os jogos foram acumulados (1 a 38).
  st.subheader ("Previsão de G5 e Z4 após cada Rodada")
  st.caption (
    "Análise a posteriori: considerando os jogos já disputados até a rodada escolhida, "
    "exibe quem cada modelo aponta para o topo (G5) e o rebaixamento (Z4)."
  )

  col_modelo, col_rodada = st.columns ([1, 2])

  with col_modelo:

    rotulo_modelo = st.selectbox (
      "Modelo analisado",
      options = list (OPCOES_MODELO_RODADA.keys()),
      index   = 1,
    )

  with col_rodada:

    rodada_selecionada = st.slider (
      "Resultados acumulados até a rodada",
      min_value = 1,
      max_value = 38,
      value     = 10,
      step      = 1,
    )

  chave_modelo    = OPCOES_MODELO_RODADA[rotulo_modelo]
  zonas_escolhida = zonas_m1 if chave_modelo == "modelo_1" else zonas_m2
  recorte_rodada  = zonas_escolhida[rodada_selecionada]

  mapa_colunas_zona = {
    "Posição_Prevista":   "Posição Prevista",
    "Força_PageRank_%":   "Força PageRank (%)",
    "Posição_Final_Real": "Posição Final Real",
  }

  tabela_g5 = recorte_rodada["G5"].rename (columns = mapa_colunas_zona)
  tabela_z4 = recorte_rodada["Z4"].rename (columns = mapa_colunas_zona)

  config_forca = {
    "Força PageRank (%)": st.column_config.NumberColumn (format = "%.2f%%"),
  }

  # 2. Exibe lado a lado o G5 e o Z4 previstos com base nos resultados já disputados.
  col_g5, col_z4 = st.columns (2)

  with col_g5:

    st.markdown (f"**G5 Previsto após a Rodada {rodada_selecionada} ({rotulo_modelo})**")
    st.dataframe (
      tabela_g5,
      column_config       = config_forca,
      use_container_width = True,
      hide_index          = True,
    )

  with col_z4:

    st.markdown (f"**Z4 Previsto após a Rodada {rodada_selecionada} ({rotulo_modelo})**")
    st.dataframe (
      tabela_z4,
      column_config       = config_forca,
      use_container_width = True,
      hide_index          = True,
    )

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


# Renderiza a aba comparativa entre Modelo 1 e Modelo 2 com deslocamento e força competitiva:
# 1. Exibe o gráfico horizontal completo dos 20 clubes sem truncamento de eixos.
# 2. Exibe as tabelas de maiores altas e quedas com todos os critérios disponíveis.
# 3. Plota o gráfico de barras agrupadas comparando a Força PageRank (%) dos dois modelos.
def renderizar_aba_diferencas (comparativo, partidas):

  # 1. Exibe o gráfico horizontal completo dos 20 clubes sem truncamento de eixos.
  st.subheader ("Impacto dos Critérios de Jogo (Modelo 1 vs Modelo 2)")

  vitorias_visitante      = obter_vitorias_como_visitante (partidas)
  comparativo_enriquecido = comparativo.merge (vitorias_visitante, on = "Clube", how = "left")

  dados_delta            = comparativo_enriquecido.sort_values ("Delta_M1_para_M2", ascending = True)
  dados_delta            = dados_delta.copy()
  dados_delta["Direção"] = [
    classificar_direcao_delta (valor)
    for valor in dados_delta["Delta_M1_para_M2"]
  ]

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
    title              = "Deslocamento de Posições entre o Modelo Simples e o Ponderado",
  )
  grafico_delta.update_layout (height = ALTURA_GRAFICO_DELTA)
  grafico_delta.update_yaxes (dtick = 1)
  st.plotly_chart (grafico_delta, use_container_width = True)

  # 2. Exibe as tabelas de maiores altas e quedas com todos os critérios disponíveis.
  colunas_resumo = [
    "Clube",
    "Pos_M1_Simples",
    "Pos_M2_Elaborado",
    "Delta_M1_para_M2",
    "SG",
    "Vit_Fora",
    "E",
    "CA",
    "CV",
  ]

  mapa_colunas_resumo = {
    "Pos_M1_Simples":   "Pos. M1",
    "Pos_M2_Elaborado": "Pos. M2",
    "Delta_M1_para_M2": "Variação",
    "SG":               "Saldo",
    "Vit_Fora":         "Vit. Fora",
    "E":                "Empates",
    "CA":               "Amarelos",
    "CV":               "Vermelhos",
  }

  colunas_disponiveis = [
    coluna for coluna in colunas_resumo
    if coluna in comparativo_enriquecido.columns
  ]

  st.markdown ("**Maiores altas no Modelo 2 (saldo, vitórias fora, empates e disciplina):**")
  altas = comparativo_enriquecido.sort_values ("Delta_M1_para_M2", ascending = False)
  altas = altas.head (5)
  altas = altas[colunas_disponiveis]
  altas = altas.rename (columns = mapa_colunas_resumo)

  st.dataframe (
    estilizar_tabela_variacao (altas, "Variação"),
    use_container_width = True,
    hide_index          = True,
  )

  st.markdown ("**Maiores quedas no Modelo 2 (perda de peso relativo):**")
  quedas = comparativo_enriquecido.sort_values ("Delta_M1_para_M2", ascending = True)
  quedas = quedas.head (5)
  quedas = quedas[colunas_disponiveis]
  quedas = quedas.rename (columns = mapa_colunas_resumo)

  st.dataframe (
    estilizar_tabela_variacao (quedas, "Variação"),
    use_container_width = True,
    hide_index          = True,
  )

  # 3. Plota o gráfico de barras agrupadas comparando a Força PageRank (%) dos dois modelos.
  st.divider()
  st.subheader ("Distribuição de Força Competitiva (PageRank %)")

  dados_barras = comparativo.melt (
    id_vars    = ["Clube", "Pos_Oficial"],
    value_vars = ["PR_Simples", "PR_Elaborado"],
    var_name   = "Modelo",
    value_name = "PageRank",
  )

  dados_barras["Modelo"] = dados_barras["Modelo"].replace ({
    "PR_Simples":   "Modelo 1 (Apenas Vitórias)",
    "PR_Elaborado": "Modelo 2 (Critérios Ponderados)",
  })
  dados_barras["Força (%)"] = dados_barras["PageRank"] * 100.0

  grafico_barras = px.bar (
    dados_barras,
    x       = "Clube",
    y       = "Força (%)",
    color   = "Modelo",
    barmode = "group",
    title   = "Força PageRank (%) por Clube (Ordenado pela Classificação Oficial)",
  )
  grafico_barras.update_layout (xaxis_tickangle = -45)
  st.plotly_chart (grafico_barras, use_container_width = True)


# Renderiza a aba dedicada à explicação do funcionamento do PageRank para o público:
# 1. Lê o documento Markdown revisado em disco e o exibe diretamente na aba.
def renderizar_aba_como_funciona():

  # 1. Lê o documento Markdown revisado em disco e o exibe diretamente na aba.
  if CAMINHO_EXPLICACAO_PAGERANK.exists():

    st.markdown (CAMINHO_EXPLICACAO_PAGERANK.read_text (encoding = "utf-8"))

  else:

    st.warning ("Arquivo docs/COMO_FUNCIONA_O_PAGERANK.md não encontrado no repositório.")


# Monta a tabela de histórico de erro do Método das Potências para plotagem direta com Plotly Express:
# 1. Combina os históricos de erro L1 do Modelo 1 e do Modelo 2 em um único DataFrame.
def montar_dados_convergencia (resultado):

  # 1. Combina os históricos de erro L1 do Modelo 1 e do Modelo 2 em um único DataFrame.
  linhas = []

  for iteracao, erro in enumerate (resultado["historico_m1"], start = 1):

    linhas.append ({
      "Iteração": iteracao,
      "Erro":     erro,
      "Modelo":   "Modelo 1 (Apenas Vitórias)",
    })

  for iteracao, erro in enumerate (resultado["historico_m2"], start = 1):

    linhas.append ({
      "Iteração": iteracao,
      "Erro":     erro,
      "Modelo":   "Modelo 2 (Critérios Ponderados)",
    })

  return pd.DataFrame (linhas)


# Renderiza a aba técnica focada no Método das Potências, na matriz e nas métricas de validação:
# 1. Exibe o bloco simétrico de coeficientes estatísticos de correlação de rankings.
# 2. Plota a curva de decaimento do erro L1 e o mapa de calor da matriz de transição.
def renderizar_aba_metodo_potencias (resultado):

  # 1. Exibe o bloco simétrico de coeficientes estatísticos de correlação de rankings.
  renderizar_metricas_tecnicas (resultado)
  st.divider()

  # 2. Plota a curva de decaimento do erro L1 e o mapa de calor da matriz de transição.
  iteracoes_m1 = resultado["iteracoes_m1"]
  iteracoes_m2 = resultado["iteracoes_m2"]

  st.subheader ("Convergência do Método das Potências")
  st.caption (
    "A cada iteração, o vetor de força dos clubes é multiplicado pela matriz de transição "
    f"até a diferença L1 entre dois passos consecutivos ficar abaixo de 10⁻¹⁰ "
    f"({iteracoes_m1} iterações no Modelo 1 e {iteracoes_m2} no Modelo 2)."
  )

  dados_convergencia   = montar_dados_convergencia (resultado)
  grafico_convergencia = px.line (
    dados_convergencia,
    x       = "Iteração",
    y       = "Erro",
    color   = "Modelo",
    markers = True,
    log_y   = True,
    labels  = {
      "Iteração": "Iteração",
      "Erro":     "Erro Norma L1 (escala log)",
    },
    title   = "Queda Geométrica do Erro até a Estabilização",
  )
  st.plotly_chart (grafico_convergencia, use_container_width = True)

  st.subheader ("Matriz Estocástica de Transição (Modelo 2)")
  st.caption (
    "Cada coluna representa um clube transferindo prestígio aos adversários que o venceram "
    "ou empataram (soma de cada coluna = 1.0)."
  )
  clubes = resultado["clubes"]

  grafico_matriz = px.imshow (
    resultado["transicao_m2"],
    x                      = clubes,
    y                      = clubes,
    color_continuous_scale = "Blues",
    labels                 = {
      "x":     "Clube que Cede Prestígio",
      "y":     "Clube que Recebe Prestígio",
      "color": "Probabilidade",
    },
    title                  = "Fluxo de Prestígio entre os 20 Clubes",
  )
  grafico_matriz.update_layout (height = 650)
  st.plotly_chart (grafico_matriz, use_container_width = True)


# Orquestra a configuração da página e a renderização completa do painel interativo:
# 1. Configura os metadados da página, inicializa a sessão e carrega os dados tratados.
# 2. Coleta as seleções da barra lateral e executa os cálculos comparativos e temporais.
# 3. Renderiza as cinco abas principais do aplicativo.
def executar_aplicacao():

  # 1. Configura os metadados da página, inicializa a sessão e carrega os dados tratados.
  st.set_page_config (
    page_title = "PageRank Brasileirão 2024",
    page_icon  = URL_ESCUDO_BOTAFOGO,
    layout     = "wide",
  )

  inicializar_parametros_modelo_2()
  partidas = obter_dados_campeonato()
  renderizar_cabecalho()

  # 2. Coleta as seleções da barra lateral e executa os cálculos comparativos e temporais.
  (
    modo_visao,
    peso_gols,
    multiplicador_visitante,
    peso_empate,
    penalidade_amarelo,
    penalidade_vermelho,
  ) = renderizar_barra_lateral()

  resultado = obter_comparativo_modelos (
    partidas                = partidas,
    peso_gols               = peso_gols,
    multiplicador_visitante = multiplicador_visitante,
    peso_empate             = peso_empate,
    penalidade_amarelo      = penalidade_amarelo,
    penalidade_vermelho     = penalidade_vermelho,
  )

  resumo_m1, zonas_m1 = obter_evolucao_modelo_1 (partidas)

  resumo_m2, zonas_m2 = obter_evolucao_modelo_2 (
    partidas                = partidas,
    peso_gols               = peso_gols,
    multiplicador_visitante = multiplicador_visitante,
    peso_empate             = peso_empate,
    penalidade_amarelo      = penalidade_amarelo,
    penalidade_vermelho     = penalidade_vermelho,
  )

  curvas_rodadas = pd.concat ([resumo_m1, resumo_m2], ignore_index = True)

  resumo_pesos_m2 = formatar_resumo_pesos_modelo_2 (
    peso_gols               = peso_gols,
    multiplicador_visitante = multiplicador_visitante,
    peso_empate             = peso_empate,
    penalidade_amarelo      = penalidade_amarelo,
    penalidade_vermelho     = penalidade_vermelho,
  )

  # 3. Renderiza as cinco abas principais do aplicativo.
  aba_classificacao, aba_evolucao, aba_diferencas, aba_explicacao, aba_metodo = st.tabs ([
    "Classificação Geral",
    "Rodada a Rodada (G5 e Z4)",
    "Efeito dos Critérios (M1 vs M2)",
    "Como Funciona o PageRank",
    "Método das Potências & Matriz Estocástica",
  ])

  with aba_classificacao:

    renderizar_aba_classificacao (resultado["comparativo"], modo_visao, resumo_pesos_m2)

  with aba_evolucao:

    renderizar_aba_evolucao_rodada (curvas_rodadas, zonas_m1, zonas_m2)

  with aba_diferencas:

    renderizar_aba_diferencas (resultado["comparativo"], partidas)

  with aba_explicacao:

    renderizar_aba_como_funciona()

  with aba_metodo:

    renderizar_aba_metodo_potencias (resultado)


if __name__ == "__main__":

  executar_aplicacao()