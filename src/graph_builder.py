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
        mandante = jogo["mandante"]
        visitante = jogo["visitante"]
        gols_mandante = int(jogo["mandante_Placar"])
        gols_visitante = int(jogo["visitante_Placar"])

        idx_m = indice_por_clube[mandante]
        idx_v = indice_por_clube[visitante]

        if gols_mandante > gols_visitante:
            # Visitante perdeu -> transfere prestigio para Mandante
            matriz_adj[idx_v, idx_m] += 1.0
        elif gols_visitante > gols_mandante:
            # Mandante perdeu -> transfere prestigio para Visitante
            matriz_adj[idx_m, idx_v] += 1.0

    return matriz_adj
