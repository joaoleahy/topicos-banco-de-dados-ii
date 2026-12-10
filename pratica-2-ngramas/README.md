# PRÁTICA 2 — Geração Probabilística de Textos com N-gramas

**Grupo 6 · Corpus STIL 2017 · Herdado da Prática 1**

Esta prática implementa modelos probabilísticos de linguagem baseados em **unigramas**, **bigramas** e **trigramas** sobre os **31 artigos científicos** do corpus STIL 2017 extraídos na Prática 1. Todo o processamento, modelagem, geração de texto e avaliação é conduzido de forma **totalmente independente** para os dois idiomas do corpus: **22 artigos em português (`pt`)** e **9 artigos em inglês (`en`)**, sem mistura de vocabulários, contagens ou probabilidades, e sem cruzar fronteiras entre documentos.

---

## Objetivos da Prática

Conforme o enunciado oficial presente no cabeçalho de `notebook.ipynb`:

1. **Gerar a probabilidade de co-ocorrência pela matriz termo x termo** para unigrama, bigrama e trigrama.
2. **Gerar um texto de até 150 palavras** baseado no próximo token por unigrama, bigrama e trigrama.
3. **Fazer controle de n-gramas repetitivos** e apresentar a estratégia utilizada.

---

## Visão Geral da Pipeline

```text
corpus/stil2017.jsonl (snapshot herdado da Prática 1)
   │
   ▼
ml/herdar.py: carregar("pt") [22 artigos]  |  carregar("en") [9 artigos]
   │
   ▼
ml/ngrama.py: preparar_docs()
   ├─ pt: preservação integral dos tokens em minúsculas (62.006 tokens)
   └─ en: decodificação (article_30) + limpeza de URLs, prosódia, aspas, contrações e hífens (24.246 tokens)
   │
   ▼
ml/ngrama.py: modelos(docs, 3) ──► tabelas T[1], T[2], T[3] (sem cruzar limites de artigo)
   │
   ├──► Objetivo 1: ml/matriz.py (heatmaps top 10) + ml/metricas.py (esparsidade V^n)
   │
   ├──► Objetivo 2: ml/exibir.py (amostragem, seed=42, até 150 palavras reais lado a lado)
   │
   └──► Objetivo 3: evolução em 5 passos (gulosa → limite_tokens → bloquear=3 → backoff → amostragem)
           │
           ▼
        Conferência de isolamento (assert pt vs. en)
```

---

## Estrutura da Pasta

| Arquivo / Pasta | Papel na Prática |
|---|---|
| `notebook.ipynb` | Orquestrador e relatório visual da prática (setup, tabelas HTML lado a lado, heatmaps, diagnóstico de backoff, tabela evolutiva e asserções finais). |
| `pyproject.toml` | Metadados do projeto (`pratica-2-ngramas`), requisito `requires-python = ">=3.11"`, dependências (`ipykernel`, `matplotlib>=3.11.2`) e `[tool.uv] package = false`. |
| `uv.lock` | Lockfile gerenciado pelo `uv` para reprodução exata das dependências no ambiente local. |
| `corpus/stil2017.jsonl` | Snapshot versionado herdado da Prática 1 contendo os 31 artigos (`id`, `titulo`, `idioma`, `artigo_tokenizado_pontuado`). |
| `ml/__init__.py` | Inicialização do pacote `ml` da Prática 2. |
| `ml/herdar.py` | Gera `corpus/stil2017.jsonl` a partir de `../pratica-1-stil/corpus/json/` (quando ausente ou com `--force`) e expõe `carregar(idioma)`. |
| `ml/ngrama.py` | Limpeza/preparação por idioma (`preparar_docs`), contagem de n-gramas (`contar`, `modelos`), probabilidade condicional (`probabilidade`), extração de `kgramas`, seleção de `candidatos` com backoff, geração de texto (`gerar`), checagem de palavra (`eh_palavra`) e reconstrução textual (`juntar`). |
| `ml/matriz.py` | Extração do recorte top 10 (`top_palavras`, `top_contextos`, `top_sucessores`, `submatriz`) e plotagem dos 3 heatmaps termo x termo (`heatmap`, `plotar_matrizes`). |
| `ml/metricas.py` | Métricas dos textos gerados (`repetidos`, `copia`, `resumo`), cálculo de esparsidade (`imprimir_esparsidade`), diagnóstico de `backoff` (`diagnosticar_backoff`) e tabela evolutiva (`imprimir_evolucao`). |
| `ml/exibir.py` | Geração simultânea para unigrama, bigrama e trigrama e formatação em tabela HTML (`lado_a_lado`, `comparar_modelos`). |

---

## Fluxo Detalhado da Pipeline

A execução em `notebook.ipynb` segue rigorosamente a ordem abaixo.

### Etapa 0 — Setup e Configuração

A Célula 0 detecta automaticamente o ambiente por meio de `IN_COLAB = "google.colab" in sys.modules` e chama `ensure_project()`:

- **No Google Colab (`IN_COLAB == True`):** caso `ml/herdar.py` não esteja no diretório corrente, clona o repositório `https://github.com/joaoleahy/topicos-banco-de-dados-ii.git` (`git clone -q --depth 1`) em `/content/topicos-banco-de-dados-ii`, altera o diretório de trabalho com `os.chdir()` para `pratica-2-ngramas/` e instala `PKGS = ["matplotlib"]` via `pip install -q`.
- **Em ambiente local (`IN_COLAB == False`):** exige execução a partir da raiz do projeto (ou de `pratica-2-ngramas/`), adiciona `ROOT` ao `sys.path` e utiliza diretamente a `.venv` sincronizada via `uv sync`, sem executar `pip install`.

### Etapa 1 — Herança e Separação por Idioma (`ml/herdar.py` e `ngrama.preparar_docs`)

1. **`herdar.run()` e `herdar.carregar(idioma)`:**
   - Lê o snapshot versionado `corpus/stil2017.jsonl` (gerado a partir de `../pratica-1-stil/corpus/json/article_*.json` caso não exista, preservando apenas os campos `id`, `titulo`, `idioma` e `artigo_tokenizado_pontuado`).
   - Separa os documentos em dois subconjuntos independentes:
     - **Português (`pt`):** **22 artigos** | **62.006 tokens**.
     - **Inglês (`en`):** **9 artigos** | **24.246 tokens** após limpeza.
2. **Preparação e limpeza por idioma (`ngrama.preparar_docs(artigos, idioma)`):**
   - **Português (`pt`):** preserva integralmente os tokens originais herdados da Prática 1, convertendo apenas para minúsculas (`t.lower()`).
   - **Inglês (`en`):** aplica `_limpar_tokens_en`, executando em sequência:
     - **Decodificação de fonte deslocada (`_CORRECOES_A30`):** corrige 147 entradas de tokens cifrados por deslocamento de fonte presentes no `article_30` (incluindo tokens fundidos que se expandem em dois termos, como `"LOORFXWLRQof" → ["illocution", "of"]`, `"SKHQRPHQRQof" → ["phenomenon", "of"]` e `"ofREYLRXVQH" → ["of", "obviousness"]`).
     - **Remoção de URLs e trechos entre parênteses associados (`_RE_URL`):** descarta tokens contendo `https?://`, `www.`, `github.com/`, `nilc.icmc.usp.br/` ou `](`, mantendo `pular_ate_fecha` ativo até encontrar `)` ou `]` quando a URL abre parêntese sem fechar no mesmo token.
     - **Remoção de aspas soltas e símbolos de ruído:** descarta `_ASPAS_SOLTAS` (`’`, `‘`, `“`, `”`, `"`, `'`) e os tokens `=`, `<`, `>`, `⌊hc/2⌋`, `ϕ`, `[`, `]`.
     - **Remoção de marcadores prosódicos (`_RE_PROSODIA`):** filtra notações prosódicas e códigos de transcrição (`^(/+=?(?:[a-z]+)?=?|/1\]?=.*|bpubdl\d+|bfam\w+\d+)$`).
     - **Correções pontuais de OCR/extração (`_CORRECOES_EN`):** normaliza `so1stl → 1st`, `so2ndl → 2nd`, `so3rdl → 3rd`, `qfequal → equal` e `1angola → angola`.
     - **Limpeza de prefixos de seção e hífens iniciais:** remove numeração de seção em tokens como `1.introduction` via `_RE_SECAO` (`^\d+\.([a-z][a-z\-]*)$`) e remove `-` inicial de tokens alfabéticos (`-word → word`).
     - **Reagrupamento de contrações e possessivos com apóstrofo (`_SUFIXOS_APOSTROFO`):** anexa `’s`, `'s`, `n’t`, `n't`, `’ve`, `'ve`, `’re`, `'re`, `’ll`, `'ll`, `’m`, `'m`, `’d`, `'d` ao token alfanumérico anterior (normalizando `’` para `'`), evitando anexar `'s`/`’s` quando o token anterior pertence ao conjunto `_NAO_POSSESSIVO` (ex.: `and`, `of`, `in`, `the`, `is`).
     - **Reagrupamento de compostos hifenizados:** une sequências `palavra1` + `-` + `palavra2` em `palavra1-palavra2` quando ambos são alfabéticos e o token seguinte não casa `_RE_URL` (decodificando o token seguinte antes da junção).
     - **Colapso de pontuação repetida e normalização:** evita pontuação duplicada em sequência (`.`, `,`, `;`, `:`) e padroniza apóstrofos (`’` → `'`).

---

### Etapas de Português e Inglês (Objetivos 1, 2 e 3)

As mesmas funções são aplicadas separadamente sobre `docs_pt` (com `INICIO_PT = ["o"]`, `INICIO_BACKOFF_PT = ["classe"]`) e `docs_en` (com `INICIO_EN = ["the"]`, `INICIO_BACKOFF_EN = ["class"]`), armazenando os resultados em `modelos_por_idioma` e `geracoes_por_idioma`.

#### Objetivo 1 — Matriz Termo x Termo e Esparsidade

- **Construção dos modelos (`ngrama.modelos(docs, 3)`):**
  - Gera as tabelas `T[1]` (unigrama, contexto `()`), `T[2]` (bigrama, contexto `(a,)`) e `T[3]` (trigrama, contexto `(a, b)`).
  - A função `contar(documentos, n)` itera artigo por artigo a partir do índice `n - 1`, garantindo que nenhum n-grama atravesse a fronteira entre artigos diferentes.
  - `ngrama.probabilidade(tabela, contexto, w)` calcula $P(w \mid \text{contexto}) = \frac{C(\text{contexto}, w)}{C(\text{contexto}, \ast)}$ sobre **toda a linha do contexto** (vocabulário completo do idioma).
- **Heatmaps top 10 (`matriz.plotar_matrizes(T, docs, k=10)`):**
  - Exibe 3 mapas de calor (`YlOrRd`, `figsize=(22, 7)`):
    - **Unigrama `P(w)`:** colunas com `top_palavras(docs, 10)` (10 palavras alfanuméricas mais frequentes via `eh_palavra`).
    - **Bigrama `P(w | a)`:** linhas com `[(w,) for w in top_palavras(docs, 10)]` e colunas com `top_sucessores(T[2], ctx_bi, 10)`.
    - **Trigrama `P(w | a, b)`:** linhas com `top_contextos(T[3], 10)` (os 10 contextos bigramas de palavras com maior frequência total) e colunas com `top_sucessores(T[3], ctx_tri, 10)`.
  - `submatriz` preenche cada célula com a probabilidade real calculada sobre o vocabulário inteiro.
- **Análise de esparsidade (`metricas.imprimir_esparsidade`):** compara células observadas (`células > 0`) contra o espaço teórico $V^n$:

| Idioma | Modelo | Contextos | Células > 0 | Células possíveis ($V^n$) | Preenchido |
|---|---|---:|---:|---:|---:|
| **Português (`pt`)** | Unigrama | 1 | 7.778 | 7.778 | 100,00000% |
| **Português (`pt`)** | Bigrama | 7.778 | 33.474 | 60.497.284 | 0,05533% |
| **Português (`pt`)** | Trigrama | 33.467 | 51.919 | 470.547.874.952 | 0,00001% |
| **Inglês (`en`)** | Unigrama | 1 | 3.625 | 3.625 | 100,00000% |
| **Inglês (`en`)** | Bigrama | 3.625 | 14.517 | 13.140.625 | 0,11047% |
| **Inglês (`en`)** | Trigrama | 14.512 | 21.263 | 47.634.765.625 | 0,00004% |

#### Objetivo 2 — Geração de Até 150 Palavras (`exibir.comparar_modelos`)

- Chama `ngrama.gerar` para `n = 1, 2, 3` com `max_palavras=150`, `seed=42`, amostragem probabilística (`gulosa=False`, `rng.choices` ponderado pelas contagens do contexto) e `backoff=True`, partindo de `INICIO_PT = ["o"]` e `INICIO_EN = ["the"]`.
- A contagem de palavras usa `eh_palavra(token)` (`token[0].isalnum()`), de modo que sinais de pontuação não são contabilizados no limite de 150 palavras.
- `ngrama.juntar(tokens)` formata a saída unindo pontuação final (.,;:!?)]), abertura de parênteses/colchetes (`([`) e sufixos de apóstrofo (`_SUFIXOS_APOSTROFO`).
- `exibir.lado_a_lado` renderiza em HTML os textos dos 3 modelos com as métricas de `metricas.resumo`:

| Idioma | Modelo | Tokens | Palavras | Pontos finais | Trigramas repetidos | Maior trecho copiado do corpus |
|---|---|---:|---:|---:|---:|---:|
| **Português (`pt`)** | Unigrama | 185 | 150 | 4 | 0% | 3 tokens |
| **Português (`pt`)** | Bigrama | 162 | 150 | 2 | 0% | 4 tokens |
| **Português (`pt`)** | Trigrama | 170 | 150 | 9 | 0% | 9 tokens |
| **Inglês (`en`)** | Unigrama | 168 | 150 | 9 | 0% | 3 tokens |
| **Inglês (`en`)** | Bigrama | 172 | 150 | 11 | 0% | 5 tokens |
| **Inglês (`en`)** | Trigrama | 167 | 150 | 7 | 0% | 11 tokens |

#### Objetivo 3 — Controle de Repetição em 5 Passos

A construção da estratégia de controle de n-gramas repetitivos é demonstrada incrementalmente em 5 passos:

1. **Passo 1 — `1. gulosa pura` (`gulosa=True, backoff=False, limite_tokens=1000`):**
   - Escolhe sempre `linha.most_common(1)[0][0]`.
   - Gera ciclos imediatos: em `pt`, o unigrama repete `,` até atingir o teto de `1000` tokens (com apenas `1` palavra), o bigrama entra em loop (`"o que o que..."`, `99%`) e o trigrama trava em `"figura 1."` (`95%`). Em `en`, o unigrama repete `"the"` (`99%`), o bigrama repete `"the best results."` (`98%`) e o trigrama cicla em `81%`.
2. **Passo 2 — `2. + limite de tokens` (`gulosa=True, backoff=False`):**
   - Ativa o limite padrão `limite = limite_tokens or 3 * max_palavras` (`450` tokens). Evita execuções longas quando pontuação trava a contagem de palavras (reduzindo o unigrama em `pt` de `1000` para `450` tokens), mas não elimina repetições.
3. **Passo 3 — `3. + bloqueio de trigrama` (`gulosa=True, backoff=False, bloquear=3`):**
   - Mantém um conjunto `vistos` de trigramas já gerados e descarta candidatos que formariam um trigrama repetido (`no_repeat_ngram_size = 3`).
   - Reduz os trigramas repetidos para `0%` em todos os modelos. Contudo, sem `backoff`, o bigrama em inglês esgota os candidatos válidos e encerra prematuramente com `118` tokens (`104` palavras).
4. **Passo 4 — `4. + backoff` (`gulosa=True, bloquear=3`, com `backoff=True` padrão):**
   - Em `ngrama.candidatos`, quando todos os candidatos do contexto atual são bloqueados (ou o contexto não existe), recua na hierarquia **trigrama → bigrama → unigrama** (e, se todo o unigrama estiver bloqueado, recorre a `tabelas[1][()]` para não interromper).
   - **Diagnóstico (`metricas.diagnosticar_backoff`):**
     - **Português (`pt`):** com início `INICIO_BACKOFF_PT = ["classe"]` em modo guloso + bloqueio, sem backoff a geração para em **13 palavras** (`"... se o estado for goiás, então a classe é"`), enquanto com backoff atinge **150 palavras**. Em amostragem + bloqueio sem backoff sobre `range(200)` seeds a partir de `INICIO_PT = ["o"]`, **18 de 200 seeds** param antes de 150 palavras.
     - **Inglês (`en`):** com início `INICIO_BACKOFF_EN = ["class"]` em modo guloso + bloqueio, ambos os modos atingem **150 palavras** (`"... using 600 dimensions and cbow with 300 dimensions. 4.1.intrinsic"`), mas na amostragem + bloqueio sem backoff sobre `range(200)` seeds a partir de `INICIO_EN = ["the"]`, **22 de 200 seeds** param antes de 150 palavras (além do bigrama guloso no Passo 3 que parava em 104 palavras).
5. **Passo 5 — `5. + amostragem` (`bloquear=3`, `gulosa=False`, `backoff=True`, `seed=42`):**
   - Configuração final: combina sorteio proporcional a $P(w \mid \text{contexto})$, bloqueio de trigrama repetido (`bloquear=3`), backoff hierárquico e limite de segurança de `3 * max_palavras` (`450` tokens).

**Evolução comparada (`metricas.imprimir_evolucao`) — `% trigramas repetidos (tokens gerados)`:**

| Passo | PT Unigrama | PT Bigrama | PT Trigrama | EN Unigrama | EN Bigrama | EN Trigrama |
|---|---:|---:|---:|---:|---:|---:|
| `1. gulosa pura` | 100% (1000) | 99% (150) | 95% (221) | 99% (150) | 98% (199) | 81% (188) |
| `2. + limite de tokens` | 100% (450) | 99% (150) | 95% (221) | 99% (150) | 98% (199) | 81% (188) |
| `3. + bloqueio de trigrama` | 0% (304) | 0% (172) | 0% (182) | 0% (157) | 0% (118) | 0% (176) |
| `4. + backoff` | 0% (304) | 0% (172) | 0% (182) | 0% (157) | 0% (169) | 0% (176) |
| `5. + amostragem` | 0% (185) | 0% (162) | 0% (171) | 0% (168) | 0% (172) | 0% (167) |

**Limitação observada do bloqueio de trigrama (`bloquear=3`):**
O bloqueio de trigrama não impede a repetição de bigramas. Na inspeção de `evolucao["4. + backoff"]["bigrama"]` via `Counter(ngrama.kgramas(..., 2)).most_common(5)`:
- **Português (`pt`):** `[(('de', 'um'), 19), ((',', 'o'), 13), (('a', 'partir'), 5), (('o', 'que'), 4), (('que', 'o'), 4)]`
- **Inglês (`en`):** `[(('the', 'best'), 13), (('.', 'the'), 11), (('the', 'corpus'), 8), (('of', 'the'), 6), ((',', 'the'), 5)]`

---

### Conferência de Separação dos Idiomas e Conclusão

Ao final do notebook, um bloco de asserções (`assert`) valida formalmente o isolamento entre `pt` e `en`:

1. `modelos_por_idioma[idioma][1][()] == Counter(t for doc in docs for t in doc)`: garante que a tabela de unigramas de cada idioma corresponde exatamente às contagens de seus respectivos documentos.
2. `set(texto) <= set(esperado)`: confirma que todas as gerações finais (`geracoes_por_idioma[idioma].values()`) utilizam exclusivamente tokens presentes no vocabulário daquele idioma.
3. `modelos_por_idioma["pt"] is not modelos_por_idioma["en"]`: assegura que os objetos de modelos em memória são distintos.

Em conclusão, o aumento da ordem ($1 \to 2 \to 3$) reduz drasticamente a densidade da matriz termo x termo (`100%` → `0.00001%` em `pt` e `100%` → `0.00004%` em `en`), levando o trigrama a depender de transições mais raras e copiar trechos maiores do corpus (`9` tokens em `pt` e `11` em `en`). A combinação final de **amostragem probabilística**, **bloqueio de trigrama (`bloquear=3`)**, **backoff** e **limite de tokens (`450`)** elimina ciclos (`100%`/`99%` → `0%` de trigramas repetidos) nos dois idiomas, mantendo textos coerentes até 150 palavras.

---

## Como Executar

### Execução Local com `uv`

```bash
cd pratica-2-ngramas
uv sync --python 3.12
uv run python -m ipykernel install --user --name pratica-2-ngramas --display-name "Python (pratica-2-ngramas)"
```

Depois, abra `notebook.ipynb` no VS Code / Jupyter, selecione o kernel **`Python (pratica-2-ngramas)`** e execute todas as células em ordem.

*(Opcional: caso tenha regenerado os JSONs da Prática 1 e queira atualizar o snapshot local, execute `uv run python ml/herdar.py --force`.)*

### Execução no Google Colab

1. Abra [Notebook Prática 2 colab](https://colab.research.google.com/drive/1eo8f1CUlPeyKwKdBIpZeZnBLcRasyJ53#scrollTo=c04) no Google Colab.
2. Execute todas as células sequencialmente a partir da **Célula 0 (Setup)**: ela detectará `IN_COLAB = True`, clonará o repositório em `/content/topicos-banco-de-dados-ii`, entrará em `pratica-2-ngramas/`, instalará `matplotlib` via `pip` e carregará automaticamente o snapshot versionado `corpus/stil2017.jsonl`.
