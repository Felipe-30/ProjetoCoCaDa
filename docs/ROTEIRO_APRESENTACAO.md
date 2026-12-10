# Roteiro de Apresentacao (5 a 7 minutos)

## Bloco 1 - Problema e Motivacao (1 min)
- No Brasileirao de pontos corridos, vencer o lider fora de casa vale os mesmos 3 pontos que vencer o lanterna em casa.
- Aplicamos o PageRank aos 380 jogos da Serie A de 2024 para medir nao apenas *quantos* jogos cada time venceu, mas *quem* ele venceu.
- Cruzamos 380 placares com 2.096 cartoes (1.968 amarelos e 128 vermelhos), batendo 100% com a tabela oficial da CBF (Botafogo 79 pts ate Cuiaba 30 pts).

## Bloco 2 - Como o Algoritmo Funciona (1 min 30s)
- Cada clube e um no do grafo. Quando o time A perde para o time B, transfere prestigio para B. Vencer um clube do topo vale muito mais do que vencer um clube do Z4.
- Implementamos o **Metodo das Potencias** em NumPy do zero, normalizando a matriz por colunas, tratando nos sumidouros e usando $d = 0{,}85$ ate erro menor que $10^{-10}$ (validado contra o NetworkX).

## Bloco 3 - Modelo 1 vs. Modelo 2 (2 min)
- **Modelo 1 (So Vitorias):** times que venceram gigantes (Cruzeiro, Juventude) sobem bastante, enquanto times com muitos empates (Atletico-MG, Bragantino, com 14 empates) despencam porque mais de um terco de seus jogos fica invisivel.
- **Modelo 2 (Elaborado):** adiciona saldo de gols logaritmico, bonus de visitante, empates como troca leve de prestigio e penalidade disciplinar por cartoes, elevando a correlacao (Spearman e Kendall) com a tabela oficial.

## Bloco 4 - Demonstracao ao Vivo no Dashboard (1 min 30s)
- Mostrar Aba 1 (tabela comparativa e barras em %), Aba 2 (quem sobe e cai entre M1 e M2, mexendo nos sliders ao vivo) e Aba 3 (curva de convergencia e sensibilidade de $d$).

## Perguntas Provaveis da Banca
1. **Por que logaritmo nos gols?** Evita que uma goleada isolada de 5x0 distorca toda a cadeia de Markov como ocorreria num crescimento linear.
2. **O que ocorre se $d$ chegar perto de 1?** O algoritmo depende mais da rede e leva mais iteracoes para convergir, pois a taxa de convergencia e governada por $d$.
3. **Por que nao e apenas uma soma ponderada?** Porque e recursivo (autovetor estacionario): vencer o Botafogo vale mais porque o Botafogo venceu outros times fortes.
