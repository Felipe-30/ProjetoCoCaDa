import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import networkx as nx
import numpy as np
import pandas as pd

from src.data_loader import calcular_tabela_oficial, carregar_e_processar_2024
from src.graph_builder import construir_matriz_modelo_simples
from src.pagerank_engine import calcular_pagerank_power_iteration


def executar_validacao():
    df_2024 = carregar_e_processar_2024()
    tabela_oficial = calcular_tabela_oficial(df_2024)
    clubes = sorted(tabela_oficial["Clube"].tolist())

    matriz_simples = construir_matriz_modelo_simples(df_2024, clubes)
    scores_numpy, iteracoes, _, _ = calcular_pagerank_power_iteration(matriz_simples, damping_factor=0.85)

    # Validacao cruzada independente via NetworkX
    grafo_nx = nx.DiGraph()
    for idx, clube in enumerate(clubes):
        grafo_nx.add_node(idx, name=clube)
    for u in range(len(clubes)):
        for v in range(len(clubes)):
            peso = matriz_simples[u, v]
            if peso > 0:
                grafo_nx.add_edge(u, v, weight=peso)

    pr_nx_dict = nx.pagerank(grafo_nx, alpha=0.85, tol=1e-12, max_iter=1000, weight="weight")
    scores_nx = np.array([pr_nx_dict[i] for i in range(len(clubes))])

    diferenca_maxima = float(np.max(np.abs(scores_numpy - scores_nx)))
    assert np.allclose(scores_numpy, scores_nx, atol=1e-8), f"Divergencia NumPy vs NetworkX: {diferenca_maxima}"

    resultado = pd.DataFrame({
        "Clube": clubes,
        "PR_Simples": scores_numpy,
    }).sort_values(by="PR_Simples", ascending=False).reset_index(drop=True)
    resultado.insert(0, "Pos_PR_Simples", resultado.index + 1)

    comparativo = resultado.merge(tabela_oficial[["Clube", "Pos_Oficial", "Pts", "V", "E"]], on="Clube")
    comparativo["Delta_Pos"] = comparativo["Pos_Oficial"] - comparativo["Pos_PR_Simples"]

    print(f"Validacao NumPy vs NetworkX aprovada! Diferenca maxima: {diferenca_maxima:.2e} (convergiu em {iteracoes} iteracoes)")
    print("\n--- RANKING MODELO 1 (PAGERANK SIMPLES - SO VITORIAS) ---")
    print(comparativo.to_string(index=False))


if __name__ == "__main__":
    executar_validacao()
