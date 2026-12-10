import numpy as np
import pandas as pd


def construir_matriz_modelo_simples(
    df_partidas: pd.DataFrame,
    clubes: list[str],
) -> np.ndarray:
    """
    Modelo 1 (Simples):
    - Apenas vitorias geram aresta direcionada Perdedor -> Vencedor com peso 1.0.
    - Empates sao ignorados.
    """
    indice_por_clube = {clube: idx for idx, clube in enumerate(clubes)}
    num_clubes = len(clubes)
    matriz_adj = np.zeros((num_clubes, num_clubes), dtype=np.float64)

    for _, jogo in df_partidas.iterrows():
        idx_m = indice_por_clube[jogo["mandante"]]
        idx_v = indice_por_clube[jogo["visitante"]]
        gols_m = int(jogo["mandante_Placar"])
        gols_v = int(jogo["visitante_Placar"])

        if gols_m > gols_v:
            matriz_adj[idx_v, idx_m] += 1.0
        elif gols_v > gols_m:
            matriz_adj[idx_m, idx_v] += 1.0

    return matriz_adj


def _fator_disciplinar(amarelos: int, vermelhos: int, peso_amarelo: float, peso_vermelho: float) -> float:
    penalidade = peso_amarelo * amarelos + peso_vermelho * vermelhos
    return float(max(0.5, 1.0 - penalidade))


def construir_matriz_modelo_elaborado(
    df_partidas: pd.DataFrame,
    clubes: list[str],
    peso_gols: float = 0.25,
    multiplicador_visitante: float = 1.25,
    peso_empate: float = 0.35,
    penalidade_amarelo: float = 0.02,
    penalidade_vermelho: float = 0.08,
) -> np.ndarray:
    """
    Modelo 2 (Elaborado):
    - Pondera margem de gols via escala logaritmica: 1 + peso_gols * ln(1 + delta_gols).
    - Aplica multiplicador para resultados conquistados como visitante.
    - Modela empates como transferencia bidirecional leve (valorizando o empate fora).
    - Aplica ajuste disciplinar baseado em cartoes amarelos e vermelhos.
    """
    indice_por_clube = {clube: idx for idx, clube in enumerate(clubes)}
    num_clubes = len(clubes)
    matriz_adj = np.zeros((num_clubes, num_clubes), dtype=np.float64)

    for _, jogo in df_partidas.iterrows():
        idx_m = indice_por_clube[jogo["mandante"]]
        idx_v = indice_por_clube[jogo["visitante"]]
        gols_m = int(jogo["mandante_Placar"])
        gols_v = int(jogo["visitante_Placar"])

        fator_disc_m = _fator_disciplinar(
            int(jogo["amarelos_mandante"]),
            int(jogo["vermelhos_mandante"]),
            penalidade_amarelo,
            penalidade_vermelho,
        )
        fator_disc_v = _fator_disciplinar(
            int(jogo["amarelos_visitante"]),
            int(jogo["vermelhos_visitante"]),
            penalidade_amarelo,
            penalidade_vermelho,
        )

        if gols_m > gols_v:
            delta_gols = gols_m - gols_v
            fator_gols = 1.0 + peso_gols * np.log1p(delta_gols)
            matriz_adj[idx_v, idx_m] += fator_gols * 1.0 * fator_disc_m

        elif gols_v > gols_m:
            delta_gols = gols_v - gols_m
            fator_gols = 1.0 + peso_gols * np.log1p(delta_gols)
            matriz_adj[idx_m, idx_v] += fator_gols * multiplicador_visitante * fator_disc_v

        else:
            matriz_adj[idx_m, idx_v] += peso_empate * multiplicador_visitante * fator_disc_v
            matriz_adj[idx_v, idx_m] += peso_empate * 1.0 * fator_disc_m

    return matriz_adj
