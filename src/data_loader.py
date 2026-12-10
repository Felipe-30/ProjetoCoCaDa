from pathlib import Path
import pandas as pd


def carregar_e_processar_2024(
    caminho_partidas: str = "data/raw/campeonato-brasileiro-full.csv",
    caminho_cartoes: str = "data/raw/campeonato-brasileiro-cartoes.csv",
    caminho_saida: str = "data/processed/partidas_2024.csv",
) -> pd.DataFrame:
    partidas = pd.read_csv(caminho_partidas)
    partidas["data_dt"] = pd.to_datetime(partidas["data"], dayfirst=True)
    partidas["ano"] = partidas["data_dt"].dt.year

    partidas_2024 = partidas[partidas["ano"] == 2024].copy()
    partidas_2024["mandante"] = partidas_2024["mandante"].str.strip()
    partidas_2024["visitante"] = partidas_2024["visitante"].str.strip()
    partidas_2024["mandante_Placar"] = partidas_2024["mandante_Placar"].astype(int)
    partidas_2024["visitante_Placar"] = partidas_2024["visitante_Placar"].astype(int)

    assert len(partidas_2024) == 380, f"Esperado 380 jogos, encontrado {len(partidas_2024)}"

    cartoes = pd.read_csv(caminho_cartoes)
    cartoes["clube"] = cartoes["clube"].str.strip()
    cartoes["cartao"] = cartoes["cartao"].str.strip()

    ids_2024 = set(partidas_2024["ID"])
    cartoes_2024 = cartoes[cartoes["partida_id"].isin(ids_2024)].copy()

    contagem_cartoes = (
        cartoes_2024.groupby(["partida_id", "clube", "cartao"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    if "Amarelo" not in contagem_cartoes.columns:
        contagem_cartoes["Amarelo"] = 0
    if "Vermelho" not in contagem_cartoes.columns:
        contagem_cartoes["Vermelho"] = 0

    df = partidas_2024.merge(
        contagem_cartoes[["partida_id", "clube", "Amarelo", "Vermelho"]],
        left_on=["ID", "mandante"],
        right_on=["partida_id", "clube"],
        how="left",
    ).rename(columns={"Amarelo": "amarelos_mandante", "Vermelho": "vermelhos_mandante"})
    df = df.drop(columns=["partida_id", "clube"], errors="ignore")

    df = df.merge(
        contagem_cartoes[["partida_id", "clube", "Amarelo", "Vermelho"]],
        left_on=["ID", "visitante"],
        right_on=["partida_id", "clube"],
        how="left",
    ).rename(columns={"Amarelo": "amarelos_visitante", "Vermelho": "vermelhos_visitante"})
    df = df.drop(columns=["partida_id", "clube"], errors="ignore")

    colunas_cartoes = [
        "amarelos_mandante",
        "vermelhos_mandante",
        "amarelos_visitante",
        "vermelhos_visitante",
    ]
    df[colunas_cartoes] = df[colunas_cartoes].fillna(0).astype(int)

    colunas_finais = [
        "ID",
        "rodata",
        "data",
        "mandante",
        "visitante",
        "mandante_Placar",
        "visitante_Placar",
        "amarelos_mandante",
        "vermelhos_mandante",
        "amarelos_visitante",
        "vermelhos_visitante",
    ]
    df_limpo = df[colunas_finais].sort_values(["rodata", "ID"]).reset_index(drop=True)

    Path(caminho_saida).parent.mkdir(parents=True, exist_ok=True)
    df_limpo.to_csv(caminho_saida, index=False, encoding="utf-8")
    return df_limpo


def calcular_tabela_oficial(df: pd.DataFrame) -> pd.DataFrame:
    clubes = sorted(set(df["mandante"]).union(set(df["visitante"])))
    assert len(clubes) == 20, f"Esperado 20 clubes, encontrado {len(clubes)}"

    estatisticas = {
        clube: {"Clube": clube, "Pts": 0, "J": 0, "V": 0, "E": 0, "D": 0, "GP": 0, "GC": 0, "SG": 0, "CA": 0, "CV": 0}
        for clube in clubes
    }

    for _, jogo in df.iterrows():
        m = jogo["mandante"]
        v = jogo["visitante"]
        gm = int(jogo["mandante_Placar"])
        gv = int(jogo["visitante_Placar"])

        estatisticas[m]["J"] += 1
        estatisticas[v]["J"] += 1
        estatisticas[m]["GP"] += gm
        estatisticas[m]["GC"] += gv
        estatisticas[v]["GP"] += gv
        estatisticas[v]["GC"] += gm
        estatisticas[m]["CA"] += int(jogo["amarelos_mandante"])
        estatisticas[m]["CV"] += int(jogo["vermelhos_mandante"])
        estatisticas[v]["CA"] += int(jogo["amarelos_visitante"])
        estatisticas[v]["CV"] += int(jogo["vermelhos_visitante"])

        if gm > gv:
            estatisticas[m]["Pts"] += 3
            estatisticas[m]["V"] += 1
            estatisticas[v]["D"] += 1
        elif gv > gm:
            estatisticas[v]["Pts"] += 3
            estatisticas[v]["V"] += 1
            estatisticas[m]["D"] += 1
        else:
            estatisticas[m]["Pts"] += 1
            estatisticas[v]["Pts"] += 1
            estatisticas[m]["E"] += 1
            estatisticas[v]["E"] += 1

    tabela = pd.DataFrame(estatisticas.values())
    tabela["SG"] = tabela["GP"] - tabela["GC"]
    tabela = tabela.sort_values(by=["Pts", "V", "SG", "GP"], ascending=False).reset_index(drop=True)
    tabela.insert(0, "Pos_Oficial", tabela.index + 1)
    return tabela


if __name__ == "__main__":
    df_2024 = carregar_e_processar_2024()
    tabela_2024 = calcular_tabela_oficial(df_2024)
    print("Base salva com sucesso! Total de jogos:", len(df_2024))
    print("Total de cartoes amarelos cruzados:", df_2024["amarelos_mandante"].sum() + df_2024["amarelos_visitante"].sum())
    print("Total de cartoes vermelhos cruzados:", df_2024["vermelhos_mandante"].sum() + df_2024["vermelhos_visitante"].sum())
    print("\n--- TABELA OFICIAL BRASILEIRAO 2024 ---")
    print(tabela_2024.to_string(index=False))
