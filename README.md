# PageRank Aplicado ao Campeonato Brasileiro Série A 2024

Projeto final de **Computação Científica e Análise de Dados** que modela o Campeonato Brasileiro de 2024 (380 partidas, 20 clubes) como um grafo direcionado ponderado e compara a classificação oficial por pontos corridos com duas formulações do algoritmo **PageRank**, implementadas numericamente via **Método das Potências** em NumPy.

## 1. Estrutura do Repositório

- `view.py`: Painel interativo em Streamlit
- `data/raw/`: CSVs brutos (partidas e cartões)
- `data/processed/partidas_2024.csv`: Base consolidada de 2024 (380 jogos + cartões)
- `docs/COMO_FUNCIONA_O_PAGERANK.md`: Explicação acessível sobre o funcionamento do modelo sem formalismo matemático
- `src/tratamento_dados.py`: Limpeza, cruzamento de cartões e geração da tabela oficial CBF
- `src/modelagem_grafo.py`: Construção das matrizes de adjacência (Modelo 1 e Modelo 2)
- `src/motor_pagerank.py`: Solver PageRank via Método das Potências (NumPy)
- `src/analise_ranking.py`: Correlações externas (Spearman/Kendall), evolução rodada a rodada e comparativos
- `tests/test_validation.py`: Validação cruzada da implementação NumPy

## 2. Formulação Matemática

Seja $G = (V, E)$ um grafo direcionado com $|V| = 20$ clubes. As arestas apontam do **clube derrotado (ou que cedeu empate) para o vencedor**, representando transferência de prestígio competitivo.

### 2.1. Solver Numérico (Método das Potências)

Dada a matriz de adjacência ponderada $A \in \mathbb{R}_{\ge 0}^{20 \times 20}$, construímos a matriz estocástica por colunas $M$:

$$M_{v,u} = \frac{A_{u,v}}{\sum_{k=1}^{20} A_{u,k}}$$

Com o fator de amortecimento $d = 0{,}85$, iteramos a partir do vetor uniforme $r_i^{(0)} = \frac{1}{20}$:

$$\mathbf{r}^{(k+1)} = d\,M\mathbf{r}^{(k)} + \frac{1 - d}{20}\mathbf{1}$$

até que a norma $L_1$ entre dois passos consecutivos satisfaça $\|\mathbf{r}^{(k+1)} - \mathbf{r}^{(k)}\|_1 < 10^{-10}$.

### 2.2. Modelo 1 vs. Modelo 2

- **Modelo 1 (Apenas Vitórias):** apenas vitórias geram aresta $u \to v$ com peso unitário $w = 1$. Empates são ignorados.
- **Modelo 2 (Critérios Ponderados):** incorpora margem de gols via $1 + \alpha \ln(1 + \Delta g)$, bônus como visitante $\beta$, empates bidirecionais leves $\delta$ e fator disciplinar baseado em cartões amarelos e vermelhos.

## 3. Como Executar Localmente

1. Ativar ambiente virtual: `.venv\Scripts\Activate.ps1`
2. Instalar dependências: `pip install -r requirements.txt`
3. Rodar validação: `python tests/test_validation.py`
4. Iniciar painel: `streamlit run view.py`