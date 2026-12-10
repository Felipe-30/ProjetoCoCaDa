import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from src.data_loader import calcular_tabela_oficial, carregar_e_processar_2024
from src.graph_builder import (
    construir_matriz_modelo_elaborado,
    construir_matriz_modelo_simples,
)
from src.pagerank_engine import calcular_pagerank_power_iteration


def gerar_comparativo_completo(
    df_2024: pd.DataFrame,
    damping_factor: float = 0.85,
    peso_gols: float = 0.25,
    multiplicador_visitante: float = 1.25,
    peso_empate: float = 0.35,
    penalidade_amarelo: float = 0.02,
    penalidade_vermelho: float = 0.08,
) -> dict:
    tabela_oficial = calcular_tabela_oficial(df_2024)
    clubes = sorted(tabela_oficial["Clube"].tolist())

    matriz_m1 = construir_matriz_modelo_simples(df_2024, clubes)
    scores_m1, iter_m1, hist_m1, trans_m1 = calcular_pagerank_power_iteration(
        matriz_m1, damping_factor=damping_factor
    )

    matriz_m2 = construir_matriz_modelo_elaborado(
        df_2024,
        clubes,
        peso_gols=peso_gols,
        multiplicador_visitante=multiplicador_visitante,
        peso_empate=peso_empate,
        penalidade_amarelo=penalidade_amarelo,
        penalidade_vermelho=penalidade_vermelho,
    )
    scores_m2, iter_m2, hist_m2, trans_m2 = calcular_pagerank_power_iteration(
        matriz_m2, damping_factor=damping_factor
    )

    df_ranks = pd.DataFrame({
        "Clube": clubes,
        "PR_Simples": scores_m1,
        "PR_Elaborado": scores_m2,
    })

    df_ranks["Pos_M1_Simples"] = df_ranks["PR_Simples"].rank(ascending=False, method="min").astype(int)
    df_ranks["Pos_M2_Elaborado"] = df_ranks["PR_Elaborado"].rank(ascending=False, method="min").astype(int)

    comparativo = tabela_oficial.merge(df_ranks, on="Clube")
    comparativo["Delta_Oficial_M1"] = comparativo["Pos_Oficial"] - comparativo["Pos_M1_Simples"]
    comparativo["Delta_Oficial_M2"] = comparativo["Pos_Oficial"] - comparativo["Pos_M2_Elaborado"]
    comparativo["Delta_M1_para_M2"] = comparativo["Pos_M1_Simples"] - comparativo["Pos_M2_Elaborado"]

    spearman_m1, _ = spearmanr(comparativo["Pos_Oficial"], comparativo["Pos_M1_Simples"])
    spearman_m2, _ = spearmanr(comparativo["Pos_Oficial"], comparativo["Pos_M2_Elaborado"])
    kendall_m1, _ = kendalltau(comparativo["Pos_Oficial"], comparativo["Pos_M1_Simples"])
    kendall_m2, _ = kendalltau(comparativo["Pos_Oficial"], comparativo["Pos_M2_Elaborado"])

    return {
        "clubes": clubes,
        "comparativo": comparativo,
        "matriz_m1": matriz_m1,
        "matriz_m2": matriz_m2,
        "transicao_m1": trans_m1,
        "transicao_m2": trans_m2,
        "iteracoes_m1": iter_m1,
        "iteracoes_m2": iter_m2,
        "historico_m1": hist_m1,
        "historico_m2": hist_m2,
        "correlacoes": {
            "spearman_oficial_m1": float(spearman_m1),
            "spearman_oficial_m2": float(spearman_m2),
            "kendall_oficial_m1": float(kendall_m1),
            "kendall_oficial_m2": float(kendall_m2),
        },
    }


def analisar_sensibilidade_damping(df_2024: pd.DataFrame, valores_d: list[float] | None = None) -> pd.DataFrame:
    if valores_d is None:
        valores_d = [0.50, 0.70, 0.85, 0.90, 0.95]

    tabela_oficial = calcular_tabela_oficial(df_2024)
    clubes = sorted(tabela_oficial["Clube"].tolist())
    matriz_m2 = construir_matriz_modelo_elaborado(df_2024, clubes)

    linhas = []
    for d in valores_d:
        scores, iters, _, _ = calcular_pagerank_power_iteration(matriz_m2, damping_factor=d)
        df_tmp = pd.DataFrame({"Clube": clubes, "Score": scores})
        df_tmp["Pos"] = df_tmp["Score"].rank(ascending=False, method="min").astype(int)
        merged = tabela_oficial[["Clube", "Pos_Oficial"]].merge(df_tmp, on="Clube")
        rho, _ = spearmanr(merged["Pos_Oficial"], merged["Pos"])
        tau, _ = kendalltau(merged["Pos_Oficial"], merged["Pos"])
        top3 = merged.sort_values("Pos")["Clube"].head(3).tolist()
        linhas.append({
            "d": d,
            "Iteracoes": iters,
            "Spearman_rho": round(float(rho), 4),
            "Kendall_tau": round(float(tau), 4),
            "Top_3": " > ".join(top3),
        })
    return pd.DataFrame(linhas)


if __name__ == "__main__":
    df_2024 = carregar_e_processar_2024()
    res = gerar_comparativo_completo(df_2024)
    comp = res["comparativo"]
    corr = res["correlacoes"]

    print("=== CORRELACOES COM A TABELA OFICIAL CBF 2024 ===")
    print(f"Modelo 1 (Simples)   -> Spearman rho: {corr['spearman_oficial_m1']:.4f} | Kendall tau: {corr['kendall_oficial_m1']:.4f} | Iteracoes: {res['iteracoes_m1']}")
    print(f"Modelo 2 (Elaborado) -> Spearman rho: {corr['spearman_oficial_m2']:.4f} | Kendall tau: {corr['kendall_oficial_m2']:.4f} | Iteracoes: {res['iteracoes_m2']}")

    cols_exibir = [
        "Pos_Oficial",
        "Clube",
        "Pts",
        "Pos_M1_Simples",
        "Pos_M2_Elaborado",
        "Delta_M1_para_M2",
        "PR_Simples",
        "PR_Elaborado",
    ]
    print("\n=== TABELA COMPARATIVA: OFICIAL vs MODELO 1 vs MODELO 2 ===")
    print(comp[cols_exibir].to_string(index=False))

    print("\n=== ANALISE DE SENSIBILIDADE DO FATOR DE AMORTECIMENTO (d) - MODELO 2 ===")
    print(analisar_sensibilidade_damping(df_2024).to_string(index=False))
