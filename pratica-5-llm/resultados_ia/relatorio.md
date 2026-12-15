# Rótulos da regra × rótulos da IA — Qwen 3.5 2B

Mesmas 732 sentenças, divisão (513/109/110), ordem, prompt e configuração. Só o rótulo muda. Seed 42, uma execução por configuração. Teste via Ollama 0.40.21, GGUF q8_0.
"Concordância" é a fração de respostas iguais ao rótulo daquela fonte. Não é acerto do estilo: nem a regra nem a IA são gabarito.

## Concordância no teste (n = 110)

| Modelo | × regra | F1 macro | × IA | F1 macro |
|---|---|---|---|---|
| Classe majoritária (Acadêmico) | 49,1% | 0,220 | 65,5% | 0,264 |
| Sem ajuste | 51,8% [42,7; 60,9] | 0,327 | 62,7% [53,6; 71,8] | 0,378 |
| LoRA-regra | **84,5%** [77,3; 90,9] | 0,830 | 71,8% [62,7; 80,0] | 0,683 |
| LoRA-IA | 60,9% [51,8; 70,0] | 0,570 | **86,4%** [80,0; 92,7] | 0,790 |
| Completo-regra | **85,5%** [78,2; 91,8] | 0,850 | 69,1% [60,0; 77,3] | 0,672 |
| Completo-IA | 65,5% [56,4; 74,5] | 0,654 | **83,6%** [76,4; 90,0] | 0,793 |

Entre colchetes, IC 95% por bootstrap (10.000 reamostras, seed 42). Regra e IA concordam entre si em 72 de 110 (65,5%). Só o modelo sem ajuste deu respostas inválidas (2).

F1 por classe contra o próprio rótulo:

| Modelo | Acadêmico | Narrativo | Descritivo |
|---|---|---|---|
| LoRA-regra | 0,87 | 0,79 | 0,83 |
| LoRA-IA | 0,90 | 0,93 | **0,54** (recall 7/18) |
| Completo-regra | 0,87 | 0,85 | 0,83 |
| Completo-IA | 0,88 | 0,90 | **0,59** (recall 11/18) |

Matrizes de confusão e métricas de todas as células: `metricas.json`.

## Testes pareados (McNemar exato)

| Comparação | Só o 1º concorda | Só o 2º concorda | p | Diferença (IC 95%) |
|---|---|---|---|---|
| LoRA-regra no próprio rótulo × LoRA-IA no próprio rótulo | 13 | 15 | 0,85 | −1,8 pp [−10,9; 7,3] |
| Completo-regra × completo-IA, cada um no próprio rótulo | 12 | 10 | 0,83 | +1,8 pp [−6,4; 10,0] |
| LoRA-IA × sem ajuste, contra a IA | 32 | 6 | < 0,001 | +23,6 pp [13,6; 33,6] |
| LoRA-IA × classe majoritária, contra a IA | 27 | 4 | < 0,001 | +20,9 pp [11,8; 30,0] |
| LoRA-IA × LoRA-regra, contra a IA | 24 | 8 | 0,007 | +14,5 pp [4,5; 24,5] |
| LoRA-IA × completo-IA, contra a IA | 10 | 7 | 0,63 | +2,7 pp [−4,5; 10,0] |

Sem correção para múltiplos testes. Um p alto não prova igualdade: os intervalos ainda admitem cerca de 10 pontos de diferença.

## Perda por época

![Curvas de perda](curvas_perda.png)

Perda de treino / validação. Negrito = época escolhida.

| Época | LoRA-regra | LoRA-IA | Completo-regra (lr 5e-5) | Completo-IA (lr 5e-5) |
|---|---|---|---|---|
| 0 | — / 0,239 | — / 0,243 | — / 0,239 | — / 0,243 |
| 1 | 0,160 / 0,141 | 0,153 / 0,230 | 0,394 / 2,896 | 0,352 / 0,578 |
| 2 | 0,100 / 0,184 | **0,174 / 0,077** | 0,284 / 0,138 | 0,246 / 0,194 |
| 3 | **0,049 / 0,087** | 0,043 / 0,104 | 0,144 / 0,095 | 0,190 / 0,128 |
| 4 | 0,017 / 0,100 | 0,015 / 0,129 | 0,103 / 0,098 | **0,090 / 0,100** |
| 5 | 0,001 / 0,099 | parou | **0,066 / 0,071** | 0,033 / 0,148 |

Os alvos são diferentes, então os valores absolutos das perdas não são diretamente comparáveis entre regra e IA. Vale a forma: com rótulos da IA, a validação piora logo depois da melhor época, enquanto o treino continua caindo (sobreajuste). Com a regra, o LoRA fica quase estável.
Busca do completo-IA (melhor validação): 1e-5 → 0,107; 2e-5 → 0,128; 5e-5 → 0,100 (escolhido).

## As 38 sentenças em que regra e IA discordam

| Modelo | Seguiu a regra | Seguiu a IA | Nenhuma |
|---|---|---|---|
| Sem ajuste | 12 | 24 | 2 |
| LoRA-regra | 26 | 12 | 0 |
| LoRA-IA | 5 | 33 | 0 |
| Completo-regra | 28 | 10 | 0 |
| Completo-IA | 9 | 29 | 0 |

**O LoRA-IA aprendeu o critério ou só o voto majoritário?** Aprendeu parte do critério.

- **Evidência fraca:** 27 das 33 são regra Descritivo → IA Acadêmico. Responder sempre "Acadêmico" também acertaria essas 27, e o modelo sem ajuste já acerta 24.
- **Evidência melhor:** nas 11 em que a IA não disse Acadêmico, seguiu a IA em 6. Pegou as 5 que a IA chamou de Narrativo. No teste todo, recuperou 20 de 20 Narrativos.
- **O que não aprendeu:** quando a regra diz Acadêmico e a IA diz Descritivo, seguiu a IA em 0 de 5 (completo-IA: 2 de 5). Três dessas 5 vieram do anotador 03, o que mais usou Descritivo.

| Sentença (trecho) | Regra | IA | LoRA-regra | LoRA-IA | Completo-IA |
|---|---|---|---|---|---|
| "A Figura 1 ilustra a composição de um analisador para Elasticsearch." | Descritivo | Acadêmico | Descritivo | Acadêmico | Acadêmico |
| "Os resultados obtidos podem ser visualizados nos graficos da Figura 1." | Descritivo | Acadêmico | Descritivo | Acadêmico | Acadêmico |
| "Já o campo 'DEFINICAO' não é indexado porque não oferecemos buscas…" | Acadêmico | Narrativo | Acadêmico | Narrativo | Narrativo |
| "Ao separarmos os elementos da fórmula de busca, significa que estamos procurando…" | Descritivo | Narrativo | Descritivo | Narrativo | Narrativo |
| "Assim, se T = {t₁, t₂,..., tn} e H = {h₁, h₂,..., hm}, o produto cartesiano…" | Narrativo | Descritivo | Narrativo | Descritivo | Narrativo |
| "Em termos de precisão, o melhor resultado foi alcançado pelo CENÁRIO 2 (…) 91% de precisão." | Acadêmico | Descritivo | Acadêmico | Acadêmico | Descritivo |
| "A técnica de remoção das stopwords é utilizada para remover palavras…" (anotador 03) | Acadêmico | Descritivo | Acadêmico | Acadêmico | Acadêmico |

Leitura: a regra depende de palavras ("Figura 1", lista fixa de verbos). O LoRA-IA não trata "Figura 1" como sinal de Descritivo e reconhece a primeira pessoa fora da lista da regra ("oferecemos", "separarmos"). É uma leitura de exemplos, não um teste causal.

## Limites

- Os números medem concordância com a fonte. Não dizem qual rótulo é melhor.
- A regra é uma função fixa do texto e tende a ser mais fácil de aprender. Mesmo assim, não se viu diferença clara entre os dois lados com n = 110.
- Ruído no rótulo da IA: 10 anotadores, um por sentença, sem critério uniforme para Descritivo (anotador 03: 46%; os outros: 7% a 21%).
- A partição foi estratificada pela regra. No teste, a IA tem só 18 Descritivo e 20 Narrativo.
- Uma seed por treino: a variação entre execuções não foi medida.
