from pathlib import Path
import pandas as pd


CAMINHO_PARTIDAS_PADRAO = "data/raw/campeonato-brasileiro-full.csv"
CAMINHO_CARTOES_PADRAO  = "data/raw/campeonato-brasileiro-cartoes.csv"
CAMINHO_SAIDA_PADRAO    = "data/processed/partidas_2024.csv"

TOTAL_ESPERADO_PARTIDAS = 380
TOTAL_ESPERADO_CLUBES   = 20


# Pipeline ETL de higienização e consolidação da base de 2024:
# 1. Lê o CSV bruto de partidas, converte as datas e filtra apenas a temporada 2024.
# 2. Padroniza os nomes das colunas (snake_case), limpa espaços e valida o total de 380 jogos.
# 3. Filtra os cartões de 2024 e pivota a contagem de amarelos e vermelhos por partida e clube.
# 4. Cruza os cartões com mandantes e visitantes via left join, preenchendo ausências com zero.
# 5. Seleciona as colunas finais, ordena por rodada e ID e salva o CSV limpo em data/processed.
def carregar_e_processar_2024 (

    caminho_partidas: str = CAMINHO_PARTIDAS_PADRAO,
    caminho_cartoes:  str = CAMINHO_CARTOES_PADRAO,
    caminho_saida:    str = CAMINHO_SAIDA_PADRAO,

) -> pd.DataFrame:

  # 1. Lê o CSV bruto de partidas, converte as datas e filtra apenas a temporada 2024.
  partidas            = pd.read_csv (caminho_partidas)
  partidas["data_dt"] = pd.to_datetime (partidas["data"], dayfirst = True)
  partidas["ano"]     = partidas["data_dt"].dt.year

  partidas_2024 = partidas[partidas["ano"] == 2024].copy()

  # 2. Padroniza os nomes das colunas (snake_case), limpa espaços e valida o total de 380 jogos.
  mapeamento_colunas = {
    "ID":               "id_partida",
    "rodata":           "rodada",
    "mandante_Placar":  "gols_mandante",
    "visitante_Placar": "gols_visitante",
  }
  partidas_2024 = partidas_2024.rename (columns = mapeamento_colunas)

  partidas_2024["mandante"]       = partidas_2024["mandante"].str.strip()
  partidas_2024["visitante"]      = partidas_2024["visitante"].str.strip()
  partidas_2024["rodada"]         = partidas_2024["rodada"].astype (int)
  partidas_2024["gols_mandante"]  = partidas_2024["gols_mandante"].astype (int)
  partidas_2024["gols_visitante"] = partidas_2024["gols_visitante"].astype (int)

  assert len (partidas_2024) == TOTAL_ESPERADO_PARTIDAS, (

    f"Esperado {TOTAL_ESPERADO_PARTIDAS} jogos, encontrado {len (partidas_2024)}"
  )

  # 3. Filtra os cartões de 2024 e pivota a contagem de amarelos e vermelhos por partida e clube.
  cartoes           = pd.read_csv (caminho_cartoes)
  cartoes["clube"]  = cartoes["clube"].str.strip()
  cartoes["cartao"] = cartoes["cartao"].str.strip()

  ids_partidas_2024 = set (partidas_2024["id_partida"])
  cartoes_2024      = cartoes[cartoes["partida_id"].isin (ids_partidas_2024)].copy()

  contagem_cartoes = (

    cartoes_2024.groupby (["partida_id", "clube", "cartao"])
    .size()
    .unstack (fill_value = 0)
    .reset_index()
  )

  if "Amarelo" not in contagem_cartoes.columns:

    contagem_cartoes["Amarelo"] = 0

  if "Vermelho" not in contagem_cartoes.columns:

    contagem_cartoes["Vermelho"] = 0

  # 4. Cruza os cartões com mandantes e visitantes via left join, preenchendo ausências com zero.
  partidas_com_cartoes = _anexar_cartoes_do_clube (

    partidas_2024,
    contagem_cartoes,
    "mandante",
    "amarelos_mandante",
    "vermelhos_mandante",
  )

  partidas_com_cartoes = _anexar_cartoes_do_clube (

    partidas_com_cartoes,
    contagem_cartoes,
    "visitante",
    "amarelos_visitante",
    "vermelhos_visitante",
  )

  colunas_cartoes = [

    "amarelos_mandante",
    "vermelhos_mandante",
    "amarelos_visitante",
    "vermelhos_visitante",
  ]
  partidas_com_cartoes[colunas_cartoes] = partidas_com_cartoes[colunas_cartoes].fillna (0).astype (int)

  # 5. Seleciona as colunas finais, ordena por rodada e ID e salva o CSV limpo em data/processed.
  colunas_finais = [

    "id_partida",
    "rodada",
    "data",
    "mandante",
    "visitante",
    "gols_mandante",
    "gols_visitante",
    "amarelos_mandante",
    "vermelhos_mandante",
    "amarelos_visitante",
    "vermelhos_visitante",
  ]

  partidas_limpas = (

    partidas_com_cartoes[colunas_finais].sort_values (["rodada", "id_partida"])
    .reset_index (drop = True)
  )

  Path (caminho_saida).parent.mkdir (parents = True, exist_ok = True)
  partidas_limpas.to_csv (caminho_saida, index = False, encoding = "utf-8")

  return partidas_limpas


# Anexa a contagem de cartões amarelos e vermelhos de um papel específico (mandante ou visitante):
# 1. Define as colunas de origem dos cartões e o dicionário de renomeação para o papel do clube.
# 2. Realiza o left join por (id_partida, clube), renomeia as colunas e descarta as chaves auxiliares.
def _anexar_cartoes_do_clube (

    partidas:           pd.DataFrame,
    contagem_cartoes:   pd.DataFrame,
    coluna_clube:       str,
    nome_col_amarelos:  str,
    nome_col_vermelhos: str,

) -> pd.DataFrame:

  # 1. Define as colunas de origem dos cartões e o dicionário de renomeação para o papel do clube.
  colunas_origem = ["partida_id", "clube", "Amarelo", "Vermelho"]
  renomeacao     = {

    "Amarelo":  nome_col_amarelos,
    "Vermelho": nome_col_vermelhos,
  }

  # 2. Realiza o left join por (id_partida, clube), renomeia as colunas e descarta as chaves auxiliares.
  partidas_enriquecidas = (

    partidas.merge  (contagem_cartoes[colunas_origem],
                     left_on  = ["id_partida", coluna_clube],
                     right_on = ["partida_id", "clube"],
                     how      = "left")
    .rename (columns = renomeacao)
    .drop   (columns = ["partida_id", "clube"], errors = "ignore")
  )

  return partidas_enriquecidas


# Reconstrói a tabela oficial de pontos corridos da CBF a partir das partidas limpas:
# 1. Extrai e valida a lista única dos 20 clubes e inicializa seus contadores estatísticos.
# 2. Percorre cada partida contabilizando jogos, gols, cartões e pontos (3 vitória, 1 empate).
# 3. Calcula o saldo de gols, ordena pelos critérios oficiais da CBF e insere a posição final.
def calcular_tabela_oficial (partidas: pd.DataFrame) -> pd.DataFrame:

  # 1. Extrai e valida a lista única dos 20 clubes e inicializa seus contadores estatísticos.
  clubes = sorted (set (partidas["mandante"]).union (set (partidas["visitante"])))

  assert len (clubes) == TOTAL_ESPERADO_CLUBES, (

    f"Esperado {TOTAL_ESPERADO_CLUBES} clubes, encontrado {len (clubes)}"
  )

  estatisticas = _inicializar_estatisticas_clubes (clubes)

  # 2. Percorre cada partida contabilizando jogos, gols, cartões e pontos (3 vitória, 1 empate).
  for partida in partidas.to_dict (orient = "records"):

    mandante            = partida["mandante"]
    visitante           = partida["visitante"]
    gols_mandante       = int (partida["gols_mandante"])
    gols_visitante      = int (partida["gols_visitante"])
    amarelos_mandante   = int (partida["amarelos_mandante"])
    vermelhos_mandante  = int (partida["vermelhos_mandante"])
    amarelos_visitante  = int (partida["amarelos_visitante"])
    vermelhos_visitante = int (partida["vermelhos_visitante"])

    estatisticas_mandante  = estatisticas[mandante]
    estatisticas_visitante = estatisticas[visitante]

    estatisticas_mandante["J"]   += 1
    estatisticas_visitante["J"]  += 1
    estatisticas_mandante["GP"]  += gols_mandante
    estatisticas_mandante["GC"]  += gols_visitante
    estatisticas_visitante["GP"] += gols_visitante
    estatisticas_visitante["GC"] += gols_mandante
    estatisticas_mandante["CA"]  += amarelos_mandante
    estatisticas_mandante["CV"]  += vermelhos_mandante
    estatisticas_visitante["CA"] += amarelos_visitante
    estatisticas_visitante["CV"] += vermelhos_visitante

    if gols_mandante > gols_visitante:

      estatisticas_mandante["Pts"] += 3
      estatisticas_mandante["V"]   += 1
      estatisticas_visitante["D"]  += 1

    elif gols_visitante > gols_mandante:

      estatisticas_visitante["Pts"] += 3
      estatisticas_visitante["V"]   += 1
      estatisticas_mandante["D"]    += 1

    else:

      estatisticas_mandante["Pts"]  += 1
      estatisticas_visitante["Pts"] += 1
      estatisticas_mandante["E"]    += 1
      estatisticas_visitante["E"]   += 1

  # 3. Calcula o saldo de gols, ordena pelos critérios oficiais da CBF e insere a posição final.
  tabela       = pd.DataFrame (estatisticas.values())
  tabela["SG"] = tabela["GP"] - tabela["GC"]

  tabela = (

    tabela.sort_values (by        = ["Pts", "V", "SG", "GP"],
                        ascending = False)
    .reset_index (drop      = True)
  )
  tabela.insert (0, "Pos_Oficial", tabela.index + 1)

  return tabela


# Inicializa o dicionário de estatísticas zeradas para todos os clubes participantes:
# 1. Percorre a lista de clubes criando o registro base de pontos, jogos, gols e cartões.
def _inicializar_estatisticas_clubes (clubes: list[str]) -> dict[str, dict]:

  # 1. Percorre a lista de clubes criando o registro base de pontos, jogos, gols e cartões.
  estatisticas = {}

  for clube in clubes:

    estatisticas[clube] = {
      "Clube": clube,
      "Pts":   0,
      "J":     0,
      "V":     0,
      "E":     0,
      "D":     0,
      "GP":    0,
      "GC":    0,
      "SG":    0,
      "CA":    0,
      "CV":    0,
    }

  return estatisticas
