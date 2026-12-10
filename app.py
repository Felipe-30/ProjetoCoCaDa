from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.analysis import analisar_sensibilidade_damping, gerar_comparativo_completo
from src.data_loader import carregar_e_processar_2024

st.set_page_config(
    page_title="PageRank Brasileirão 2024",
    page_icon="⚽",
    layout="wide",
)


@st.cache_data
def obter_dados_2024() -> pd.DataFrame:
    caminho_processado = Path("data/processed/partidas_2024.csv")
    if caminho_processado.exists():
        return pd.read_csv(caminho_processado)
    return carregar_e_processar_2024()


df_2024 = obter_dados_2024()

st.title("⚽ PageRank Aplicado ao Campeonato Brasileiro 2024")
st.caption(
    "Projeto de Computação Científica e Análise de Dados • "
    "Comparação entre Classificação Oficial CBF, PageRank Simples (Vitórias) e PageRank Elaborado (Ponderado)"
)

# --- BARRA LATERAL: HIPERPARAMETROS DO MODELO 2 ---
st.sidebar.header("Parâmetros do Modelo")
damping_factor = st.sidebar.slider(
    "Fator de Amortecimento (d)",
    min_value=0.50,
    max_value=0.95,
    value=0.85,
    step=0.05,
    help="Probabilidade de seguir a cadeia de resultados em vez de teleportar aleatoriamente.",
)

st.sidebar.subheader("Pesos do Modelo 2 (Elaborado)")
peso_gols = st.sidebar.slider("Peso da Margem de Gols (α)", 0.0, 1.0, 0.25, 0.05)
multiplicador_visitante = st.sidebar.slider("Bônus Vitória/Empate Visitante (β)", 1.0, 2.0, 1.25, 0.05)
peso_empate = st.sidebar.slider("Peso Base do Empate (δ)", 0.0, 1.0, 0.35, 0.05)
penalidade_amarelo = st.sidebar.slider("Penalidade Cartão Amarelo (γ_A)", 0.0, 0.10, 0.02, 0.01)
penalidade_vermelho = st.sidebar.slider("Penalidade Cartão Vermelho (γ_V)", 0.0, 0.30, 0.08, 0.02)

resultado = gerar_comparativo_completo(
    df_2024=df_2024,
    damping_factor=damping_factor,
    peso_gols=peso_gols,
    multiplicador_visitante=multiplicador_visitante,
    peso_empate=peso_empate,
    penalidade_amarelo=penalidade_amarelo,
    penalidade_vermelho=penalidade_vermelho,
)

comp = resultado["comparativo"]
corr = resultado["correlacoes"]
clubes = resultado["clubes"]

# --- METRICAS PRINCIPAIS ---
col1, col2, col3, col4 = st.columns(4)
col1.metric(
    "Spearman ρ (Modelo 1 vs CBF)",
    f"{corr['spearman_oficial_m1']:.4f}",
)
col2.metric(
    "Spearman ρ (Modelo 2 vs CBF)",
    f"{corr['spearman_oficial_m2']:.4f}",
    delta=f"{corr['spearman_oficial_m2'] - corr['spearman_oficial_m1']:+.4f}",
)
col3.metric(
    "Kendall τ (Modelo 2 vs CBF)",
    f"{corr['kendall_oficial_m2']:.4f}",
    delta=f"{corr['kendall_oficial_m2'] - corr['kendall_oficial_m1']:+.4f}",
)
col4.metric(
    "Iterações (M1 / M2)",
    f"{resultado['iteracoes_m1']} / {resultado['iteracoes_m2']}",
)

aba1, aba2, aba3, aba4 = st.tabs([
    "📊 Comparação de Rankings",
    "🔄 Diferenças M1 vs M2",
    "🧮 Matriz & Convergência",
    "📖 Guia para o Público",
])

with aba1:
    st.subheader("Tabela Comparativa Completa (380 Partidas)")
    tabela_exibicao = comp[[
        "Pos_Oficial",
        "Clube",
        "Pts",
        "V",
        "E",
        "D",
        "SG",
        "Pos_M1_Simples",
        "Delta_Oficial_M1",
        "Pos_M2_Elaborado",
        "Delta_Oficial_M2",
        "PR_Simples",
        "PR_Elaborado",
    ]].copy()
    tabela_exibicao["PR_Simples_%"] = (tabela_exibicao["PR_Simples"] * 100).round(2)
    tabela_exibicao["PR_Elaborado_%"] = (tabela_exibicao["PR_Elaborado"] * 100).round(2)
    tabela_exibicao = tabela_exibicao.drop(columns=["PR_Simples", "PR_Elaborado"])

    st.dataframe(tabela_exibicao, use_container_width=True, hide_index=True)

    df_scores_long = comp.melt(
        id_vars=["Clube", "Pos_Oficial"],
        value_vars=["PR_Simples", "PR_Elaborado"],
        var_name="Modelo",
        value_name="PageRank",
    )
    df_scores_long["Modelo"] = df_scores_long["Modelo"].replace({
        "PR_Simples": "Modelo 1 (Simples - Só Vitórias)",
        "PR_Elaborado": "Modelo 2 (Elaborado - Ponderado)",
    })
    df_scores_long["PageRank (%)"] = df_scores_long["PageRank"] * 100

    fig_barras = px.bar(
        df_scores_long,
        x="Clube",
        y="PageRank (%)",
        color="Modelo",
        barmode="group",
        title="Distribuição de Prestígio (PageRank %) por Clube — Ordenado pela Tabela Oficial",
    )
    fig_barras.update_layout(xaxis_tickangle=-45)
    st.plotly_chart(fig_barras, use_container_width=True)

with aba2:
    st.subheader("Quem Sobe e Quem Cai ao Incluir Visitante, Gols, Empates e Cartões?")
    comp_delta = comp.sort_values("Delta_M1_para_M2", ascending=True).copy()
    comp_delta["Direcao"] = np.where(
        comp_delta["Delta_M1_para_M2"] > 0,
        "Subiu no Modelo 2",
        np.where(comp_delta["Delta_M1_para_M2"] < 0, "Caiu no Modelo 2", "Manteve Posição"),
    )

    fig_delta = px.bar(
        comp_delta,
        x="Delta_M1_para_M2",
        y="Clube",
        orientation="h",
        color="Direcao",
        color_discrete_map={
            "Subiu no Modelo 2": "#2ecc71",
            "Caiu no Modelo 2": "#e74c3c",
            "Manteve Posição": "#95a5a6",
        },
        labels={"Delta_M1_para_M2": "Variação de Posições (Modelo 1 → Modelo 2)"},
        title="Deslocamento de Posições entre o Modelo 1 e o Modelo 2",
    )
    st.plotly_chart(fig_delta, use_container_width=True)

    col_esq, col_dir = st.columns(2)
    with col_esq:
        st.markdown("**Maiores altas no Modelo 2 (valorizados por empates, gols fora ou disciplina):**")
        altas = comp.sort_values("Delta_M1_para_M2", ascending=False).head(5)[
            ["Clube", "Pos_M1_Simples", "Pos_M2_Elaborado", "Delta_M1_para_M2", "E", "CA", "CV"]
        ]
        st.dataframe(altas, use_container_width=True, hide_index=True)

    with col_dir:
        st.markdown("**Maiores quedas no Modelo 2 (perderam peso relativo):**")
        quedas = comp.sort_values("Delta_M1_para_M2", ascending=True).head(5)[
            ["Clube", "Pos_M1_Simples", "Pos_M2_Elaborado", "Delta_M1_para_M2", "E", "CA", "CV"]
        ]
        st.dataframe(quedas, use_container_width=True, hide_index=True)

with aba3:
    col_conv, col_sens = st.columns(2)

    with col_conv:
        st.subheader("Convergência do Método das Potências")
        fig_conv = go.Figure()
        fig_conv.add_trace(
            go.Scatter(
                x=list(range(1, len(resultado["historico_m1"]) + 1)),
                y=resultado["historico_m1"],
                mode="lines+markers",
                name="Modelo 1 (Simples)",
            )
        )
        fig_conv.add_trace(
            go.Scatter(
                x=list(range(1, len(resultado["historico_m2"]) + 1)),
                y=resultado["historico_m2"],
                mode="lines+markers",
                name="Modelo 2 (Elaborado)",
            )
        )
        fig_conv.update_yaxes(type="log", title="Erro Norma L1 (escala log)")
        fig_conv.update_xaxes(title="Iteração k")
        fig_conv.update_layout(title="Decaimento Geométrico do Erro até Tolerância 1e-10")
        st.plotly_chart(fig_conv, use_container_width=True)

    with col_sens:
        st.subheader("Sensibilidade ao Fator de Amortecimento (d)")
        df_sens = analisar_sensibilidade_damping(df_2024)
        st.dataframe(df_sens, use_container_width=True, hide_index=True)
        st.info(
            "Quanto maior o valor de d, maior o peso da estrutura do campeonato (e mais iterações "
            "o Método das Potências exige). O Top 3 permanece estável na faixa padrão d ∈ [0.70, 0.90]."
        )

    st.subheader("Mapa de Calor da Matriz Estocástica de Transição — Modelo 2")
    fig_heat = px.imshow(
        resultado["transicao_m2"],
        x=clubes,
        y=clubes,
        color_continuous_scale="Blues",
        labels={"x": "Clube Doador (Perdedor/Empate)", "y": "Clube Receptor (Vencedor/Empate)", "color": "Probabilidade"},
        title="Matriz Estocástica M (Colunas somam 1.0)",
    )
    fig_heat.update_layout(height=650)
    st.plotly_chart(fig_heat, use_container_width=True)

with aba4:
    caminho_guia = Path("docs/GUIA_PARA_O_PUBLICO.md")
    if caminho_guia.exists():
        st.markdown(caminho_guia.read_text(encoding="utf-8"))
    else:
        st.warning("Arquivo docs/GUIA_PARA_O_PUBLICO.md não encontrado.")
