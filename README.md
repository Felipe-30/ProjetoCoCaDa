# PageRank Aplicado ao Campeonato Brasileiro Serie A 2024

Projeto final de **Computacao Cientifica e Analise de Dados** que modela o Campeonato Brasileiro de 2024 (380 partidas, 20 clubes) como um grafo direcionado ponderado e compara a classificacao oficial por pontos corridos com duas formulacoes do algoritmo **PageRank**, implementadas numericamente via **Metodo das Potencias** em NumPy.

## 1. Estrutura do Repositorio

- `app.py`: Dashboard interativo em Streamlit
- `data/raw/`: CSVs brutos (partidas e cartoes)
- `data/processed/partidas_2024.csv`: Base consolidada de 2024 (380 jogos + cartoes)
- `docs/GUIA_PARA_O_PUBLICO.md`: Explicacao acessivel sem formalismo matematico
- `docs/ROTEIRO_APRESENTACAO.md`: Guia de fala e respostas para perguntas da banca
- `src/data_loader.py`: Limpeza, join de cartoes e tabela oficial CBF
- `src/graph_builder.py`: Matrizes de adjacencia (Modelo 1 e Modelo 2)
- `src/pagerank_engine.py`: Solver PageRank via Metodo das Potencias (NumPy)
- `src/analysis.py`: Correlacoes (Spearman/Kendall) e sensibilidade ao fator d
- `tests/test_validation.py`: Validacao cruzada NumPy vs. NetworkX

## 2. Formulacao Matematica

Seja $G = (V, E)$ um grafo direcionado com $|V| = 20$ clubes. As arestas apontam do **clube derrotado (ou que cedeu empate) para o vencedor**, representando transferencia de prestigio competitivo.

### 2.1. Solver Numerico (Metodo das Potencias)
Dada a matriz de adjacencia ponderada $A \in \mathbb{R}_{\ge 0}^{20 \times 20}$, construimos a matriz estocastica por colunas $M$:

$$M_{v,u} = \frac{A_{u,v}}{\sum_{k=1}^{20} A_{u,k}}$$

Com o fator de amortecimento $d = 0{,}85$, iteramos a partir de $r_i^{(0)} = \frac{1}{20}$:

$$\mathbf{r}^{(k+1)} = d\,M\mathbf{r}^{(k)} + \frac{1 - d}{20}\mathbf{1}$$

ate que $\|\mathbf{r}^{(k+1)} - \mathbf{r}^{(k)}\|_1 < 10^{-10}$.

### 2.2. Modelo 1 vs. Modelo 2
- **Modelo 1 (Simples - Baseline):** apenas vitorias geram aresta $u \to v$ com peso unitario $w = 1$. Empates sao ignorados.
- **Modelo 2 (Elaborado - Ponderado):** incorpora margem de gols via $1 + \alpha \ln(1 + \Delta g)$, bonus visitante $\beta$, empates bidirecionais leves $\delta$ e fator disciplinar baseado em cartoes amarelos e vermelhos.

## 3. Como Executar Localmente

1. Ativar ambiente virtual: `.venv\Scripts\Activate.ps1`
2. Instalar dependencias: `pip install -r requirements.txt`
3. Rodar validacao e analise: `python tests/test_validation.py` e `python src/analysis.py`
4. Iniciar dashboard: `streamlit run app.py`
