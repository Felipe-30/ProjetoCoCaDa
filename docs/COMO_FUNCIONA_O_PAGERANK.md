## Como o PageRank Avalia o Campeonato Brasileiro de 2024?

### 1. Qual é o problema da tabela tradicional?
No campeonato de pontos corridos, toda vitória vale 3 pontos e todo empate vale 1 ponto, não importa quem está do outro lado do campo. Na prática, isso significa que vencer o líder fora de casa rende exatamente a mesma pontuação que vencer o lanterna dentro do próprio estádio.

### 2. O que é o PageRank aplicado ao futebol?
O PageRank é o algoritmo criado originalmente pelo Google para descobrir quais páginas da internet são mais relevantes, olhando não apenas para a quantidade de links que recebem, mas principalmente para a qualidade de quem aponta para elas.

Trazendo essa lógica para o Brasileirão 2024:
- Cada um dos 20 clubes funciona como um ponto na rede.
- Toda vez que um time perde, ele transfere prestígio para o time que o venceu.
- **Regra de ouro:** vencer um time forte (que derrotou muitos outros adversários) vale muito mais do que vencer um time que perdeu para quase todo mundo.

### 3. Os Dois Modelos Testados no Projeto
Para entender o impacto de cada detalhe do jogo, comparamos a tabela oficial da CBF com duas versões do algoritmo:

**Modelo 1 (Apenas Vitórias)**
- **Como funciona:** considera apenas quem ganhou e quem perdeu. Todas as vitórias têm o mesmo peso base, e os empates são ignorados.
- **O que ele revela:** valoriza times que venceram equipes do topo da tabela (como Cruzeiro e Juventude em 2024, que derrotaram clubes fortes), mas penaliza equipes que empataram muitas partidas (como Atlético-MG e Bragantino, com 14 empates cada), pois mais de um terço da campanha desses times fica invisível.

**Modelo 2 (Critérios Ponderados)**
Para tornar a avaliação mais fiel ao que acontece em campo, o segundo modelo ajusta o peso de cada jogo com quatro fatores:
1. **Saldo de gols:** vencer por 3 ou 4 gols de diferença transfere mais prestígio do que uma vitória por 1 a 0, mas de forma equilibrada para que uma única goleada não distorça o campeonato inteiro.
2. **Fator visitante:** como jogar fora de casa no Brasil é historicamente mais difícil, vitórias e empates conquistados longe do próprio estádio ganham um bônus de valorização.
3. **Empates contam:** em vez de descartar o empate, os dois times trocam uma parcela de prestígio, com ligeira vantagem para o visitante que arrancou ponto fora.
4. **Disciplina (Cartões):** equipes que vencem acumulando muitos cartões amarelos e vermelhos sofrem um leve desconto, premiando vitórias mais limpas e controladas.

### 4. Como avaliamos se o modelo faz sentido?
Comparamos o ranking gerado pelos dois modelos com a classificação oficial da CBF por meio de índices de concordância de ordenação (detalhados na aba técnica) e analisamos quem mais subiu e quem mais caiu quando trocamos a contagem simples de pontos pela força dos adversários enfrentados.