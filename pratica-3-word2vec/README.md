# PRÁTICA 3 — Word2Vec com `skip-gram`

**Disciplina:** Tópicos em Banco de Dados II · **Grupo 6** · **Corpus:** STIL 2017 (herdado da Prática 1)

Esta prática treina modelos de `embeddings` de palavras com **`Word2Vec` (`skip-gram`)** sobre os artigos científicos do STIL 2017 e compara os espaços vetoriais obtidos com modelos pré-treinados de 100 dimensões.

### Atividades do Enunciado

1. **Vetores gerados** para as palavras:
   - **a)** `modelos` (`models` no bloco em inglês)
   - **b)** `linguagem` (`language` no bloco em inglês)
   - **c)** substantivo de maior frequência do corpus (`NOUN`)
   - **d)** verbo de maior frequência do corpus (`VERB`)
2. **Termos mais similares** (similaridade de cosseno) a essas mesmas quatro palavras.
3. **Soma e subtração de vetores** comparando o `Word2Vec` treinado nos artigos com um modelo `Word2Vec`/embedding pré-treinado equivalente.

### Separação Independente de Idiomas (`pt` vs. `en`)

O snapshot herdado da Prática 1 reúne **31 artigos**: **22 em português (`pt`)** e **9 em inglês (`en`)**. Todas as etapas — preparação de frases, contagem de classes gramaticais, treinamento do `skip-gram`, consultas de similaridade, comparação com pré-treinado e operações vetoriais — são executadas de forma **completamente independente** para cada idioma, sem misturar vocabulários, frequências ou espaços vetoriais.

---

## Visão Geral da Pipeline

```text
corpus/stil2017.jsonl (ml/herdar.py)
  └─► separar por idioma: pt (22 artigos) | en (9 artigos)
        └─► segmentar frases e normalizar tokens (ml/frases.py)
              ├─► identificar alvos NOUN e VERB mais frequentes (ml/frequencia.py)
              └─► treinar Word2Vec skip-gram 100d (ml/skipgram.py)
                    ├─► Atividade 1: extrair vetores de 100 dimensões e normas
                    ├─► Atividade 2: matriz de cosseno, heatmap, PCA 2D e top similares (ml/vetores.py, ml/graficos.py)
                    └─► Atividade 3: carregar pré-treinado 100d (ml/pretreinado.py) + comparar similares + aritmética vetorial e plano 2D
                          └─► conferência por assert dos vocabulários e frequências independentes
```

Fluxo resumido no cabeçalho do `notebook.ipynb`:

```text
corpus → separar por idioma → frases → skip-gram → vetores → similaridade → soma e subtração de vetores
```

---

## Estrutura da Pasta

```text
pratica-3-word2vec/
├── .python-version          # Fixa a versão Python 3.12 do ambiente local
├── pyproject.toml           # Metadados do projeto e dependências (uv / pip)
├── uv.lock                  # Lockfile de versões exatas das dependências
├── notebook.ipynb           # Orquestrador enxuto e relatório visual (células 0 a 95)
├── corpus/
│   └── stil2017.jsonl       # Snapshot versionado com os 31 artigos da Prática 1
└── ml/
    ├── __init__.py          # Identificação do pacote da pipeline da Prática 3
    ├── herdar.py            # Etapa 1: gera/carrega corpus/stil2017.jsonl e filtra por idioma
    ├── frases.py            # Etapa 2: corta artigos em frases e filtra apenas palavras em minúsculas
    ├── frequencia.py        # Etapa 3: conta formas por classe gramatical (pos_tagger)
    ├── skipgram.py          # Etapa 4: treina Word2Vec (sg=1) determinístico com hash MD5 estável
    ├── pretreinado.py       # Etapa 5: baixa e carrega NILC 100d (pt) e GloVe 100d (en)
    ├── vetores.py           # Etapa 6: consultas de similaridade e parser/cálculo de aritmética vetorial
    └── graficos.py          # Etapa 7: heatmap de similaridade, PCA 2D e setas de aritmética vetorial
```

### Papel dos Arquivos de Configuração e Dados

- **`pyproject.toml`**: declara o projeto `pratica-3-word2vec` (`requires-python = ">=3.11"`, `[tool.uv] package = false`) e suas dependências: `gensim>=4.4`, `huggingface-hub`, `safetensors`, `numpy`, `pandas`, `ipykernel`, `ipywidgets` e `matplotlib>=3.11.2`.
- **`.python-version`**: define `3.12` como interpretador padrão para o `uv`.
- **`uv.lock`**: congela a árvore exata de dependências para execução local determinística.
- **`corpus/stil2017.jsonl`**: snapshot versionado contendo um registro JSON por linha com os campos `id`, `titulo`, `idioma`, `artigo_tokenizado_pontuado` e `pos_tagger`.
- **`notebook.ipynb`**: importa os módulos de `ml/`, executa os blocos de português e inglês separadamente e exibe tabelas, vetores e gráficos.

---

## Fluxo Detalhado da Pipeline

### Etapa 0 — Setup e Configuração

A primeira célula de código do `notebook.ipynb` detecta automaticamente o ambiente de execução via `IN_COLAB = "google.colab" in sys.modules` e chama `ensure_project()`:

- **Execução local (`.venv`)**: verifica se `ml/skipgram.py` está no diretório atual (ou em `pratica-3-word2vec/ml/skipgram.py`), define `ROOT` e adiciona ao `sys.path`, usando o ambiente virtual já sincronizado sem rodar `pip install`.
- **Execução no Google Colab**: caso não esteja no diretório do projeto, clona `https://github.com/joaoleahy/topicos-banco-de-dados-ii.git` com `--depth 1` em `/content/topicos-banco-de-dados-ii`, altera o diretório de trabalho (`os.chdir`) para `pratica-3-word2vec/` e instala via `pip install -q` os pacotes `["gensim>=4.4", "huggingface-hub", "safetensors", "matplotlib"]`.

---

### Etapa 1 — Corpus Separado por Idioma (`ml/herdar.py`)

O módulo `ml/herdar.py` gerencia o snapshot `corpus/stil2017.jsonl`:

- `herdar.run(force=False)`: se `corpus/stil2017.jsonl` já existir e `force=False`, apenas retorna o caminho do arquivo. Caso contrário (ou com `--force` via CLI), lê os arquivos `../pratica-1-stil/corpus/json/article_*.json` e grava apenas os campos `CAMPOS = ("titulo", "idioma", "artigo_tokenizado_pontuado", "pos_tagger")`.
- `herdar.carregar(idioma=None)`: lê o arquivo JSONL e filtra os registros pelo campo `idioma`, resultando em:
  - `pt`: **22 artigos**
  - `en`: **9 artigos**

---

### Etapas de Preparação, Seleção de Alvos e Treinamento (Português e Inglês independentes)

O notebook executa exatamente a mesma sequência de preparação, extração de alvos, treinamento e análise primeiro para o subcorpus em **português** e depois para o subcorpus em **inglês**.

#### 1. Segmentação em Frases (`ml/frases.py`)

Como o `skip-gram` aprende a partir de uma janela de contexto ao redor de cada palavra, a janela não deve cruzar fronteiras entre sentenças. O módulo `ml/frases.py` aplica três regras:

1. `dividir_em_frases(tokens)`: quebra a lista `artigo_tokenizado_pontuado` sempre que encontra um token pertencente a `FIM_DE_FRASE = {".", "!", "?", ";"}`.
2. `so_palavras(frase)`: mantém apenas `tokens` com pelo menos uma letra (`eh_palavra(token)` via `any(c.isalpha() for c in token)`) e converte para minúsculas (`t.lower()`), removendo pontuação isolada e números puros.
3. `preparar(artigos)`: descarta frases resultantes com menos de `MIN_PALAVRAS = 2` palavras (sem contexto mínimo para predição).

Volumes obtidos no corpus preparado:

| Idioma | Artigos | Frases (`preparar`) | Palavras totais | Vocabulário (formas distintas) |
|---|---:|---:|---:|---:|
| Português (`pt`) | 22 | 2.178 | 51.489 | 7.419 |
| Inglês (`en`) | 9 | 932 | 20.657 | 3.239 |

#### 2. Palavras-alvo (`ml/frequencia.py`)

O módulo `ml/frequencia.py` extrai as frequências a partir do campo `pos_tagger` da Prática 1 (gerado pelo `spaCy`, no formato `"CLASSE_palavra"`):

- `por_classe(artigos, classe)`: percorre todos os pares `tag, palavra = marcado.split("_", 1)` e contabiliza `palavra.lower()` quando `tag == classe`. Verbos auxiliares possuem tag `AUX` no `spaCy`, portanto a consulta com `"VERB"` considera apenas verbos principais.
- `mais_frequente(artigos, classe)`: retorna o termo de maior frequência na classe solicitada.

Palavras-alvo definidas em cada idioma (junto com sua frequência total em `freq_pt` / `freq_en`):

| Papel | Português (`ALVOS_PT`) | Frequência (`pt`) | Inglês (`ALVOS_EN`) | Frequência (`en`) |
|---|---|---:|---|---:|
| Termo fixo **a)** | `modelos` | 14 | `models` | 28 |
| Termo fixo **b)** | `linguagem` | 49 | `language` | 50 |
| `NOUN` mais frequente **c)** | `palavras` *(156 como `NOUN`)* | 161 | `corpus` *(91 como `NOUN`)* | 108 |
| `VERB` mais frequente **d)** | `pode` *(79 como `VERB`)* | 79 | `used` *(98 como `VERB`)* | 102 |

#### 3. Treinamento `Word2Vec` `skip-gram` (`ml/skipgram.py`)

A função `skipgram.treinar(...)` instancia `gensim.models.Word2Vec` com `sg=1` (`skip-gram`) e os seguintes hiperparâmetros padronizados (`HIPERPARAMETROS`):

| Parâmetro (`treinar`) | Parâmetro (`gensim`) | Valor | Função |
|---|---|---:|---|
| `sg` *(fixo)* | `sg` | `1` | Algoritmo `skip-gram` (`0` seria CBOW) |
| `dimensoes` | `vector_size` | `100` | Dimensão dos vetores (mesma dos modelos pré-treinados) |
| `janela` | `window` | `5` | Tamanho máximo da janela de vizinhos de cada lado |
| `frequencia_minima` | `min_count` | `3` | Descarta palavras com menos de 3 ocorrências |
| `epocas` | `epochs` | `50` | Número de passagens completas sobre as frases |
| `exemplos_negativos` | `negative` | `5` | Quantidade de amostras negativas (*negative sampling*) |
| `seed` | `seed` | `42` | Semente aleatória para reprodutibilidade |
| `workers` *(fixo)* | `workers` | `1` | Execução single-thread para determinismo |
| `hashfxn` *(fixo)* | `hashfxn` | `hash_estavel` | Hash MD5 determinístico (`int(hashlib.md5(...).hexdigest()[:8], 16)`) |

> **Nota sobre determinismo:** o `gensim` inicializa os vetores com `hash(palavra)`, que varia entre execuções do Python devido à randomização de hash (`PYTHONHASHSEED`). A função `hash_estavel` garante que os vetores gerados sejam exatamente reproduzíveis junto de `seed=42` e `workers=1`. Em `gensim 4.4`, o aviso `Exception ignored in: 'gensim.models.word2vec_inner.our_dot_float'` eventualmente impresso no `stderr` não interrompe nem altera o treino.

Resultados dos modelos treinados:

| Modelo | Frases de entrada | Vocabulário com vetor (`count >= 3`) | Forma da matriz (`wv.vectors.shape`) | Todos os 4 alvos no vocabulário? |
|---|---:|---:|---|---|
| `w2v_pt` | 2.178 | 2.404 (de 7.419) | `(2404, 100)` | Sim (`modelos`, `linguagem`, `palavras`, `pode`) |
| `w2v_en` | 932 | 1.112 (de 3.239) | `(1112, 100)` | Sim (`models`, `language`, `corpus`, `used`) |

**Experimento comparativo de épocas (`5`, `50`, `100`):** antes de analisar os alvos finais, o notebook treina modelos variando `epocas` em `(5, 50, 100)` e compara os 6 termos mais similares (`vetores.tabela_similares(..., k=6)`) para `linguagem` e `palavras` (em `pt`) e para `language` e `corpus` (em `en`). Com apenas `5` épocas, os cossenos permanecem próximos de `0.98–1.00` (vetores ainda pouco diferenciados); com `50` e `100` épocas, o modelo separa melhor contextos semânticos e distribuições mais finas.

#### 4. Atividade 1 — Vetores Gerados (100 dimensões)

Para cada uma das quatro palavras-alvo em `pt` e em `en`, o notebook imprime o vetor completo de `100` dimensões, sua norma euclidiana (`np.linalg.norm(v)`) e uma tabela `pandas.DataFrame` `4 × 100` arredondada em 3 casas decimais:

- **Português (`w2v_pt`):** `modelos` (norma `4.08`), `linguagem` (norma `4.75`), `palavras` (norma `4.47`), `pode` (norma `5.01`).
- **Inglês (`w2v_en`):** `models` (norma `3.89`), `language` (norma `4.14`), `corpus` (norma `3.52`), `used` (norma `3.55`).

#### 5. Atividade 2 — Similaridade de Cosseno e Visualizações (`ml/vetores.py`, `ml/graficos.py`)

Em ambos os idiomas, a análise de similaridade segue quatro passos:

1. **Matriz termo × termo entre os 4 alvos:** calcula `wv.similarity(a, b)` para todos os pares em `ALVOS_PT` e `ALVOS_EN`.
2. **`graficos.heatmap(kv, palavras, titulo)`:** plota a matriz de similaridade com colormap `viridis`, mascarando a diagonal principal (sempre `1.0`) em cinza (`lightgray`) para destacar as diferenças entre termos distintos e exibindo os valores numéricos quando `n <= 12`.
3. **`graficos.plano_2d(kv, alvos, k=8, titulo)`:** coleta cada alvo e seus `k=8` vizinhos mais próximos (`com_vizinhos`), normaliza todos os vetores para comprimento unitário e aplica `PCA` via decomposição `SVD` (`projetar_2d` com `np.linalg.svd`), exibindo no título o percentual de variância explicada pelas duas primeiras componentes.
4. **`vetores.tabela_similares(modelos, palavra, k=10)`:** lista os 10 termos mais similares (com cosseno) para cada uma das 4 palavras-alvo em português (`classificadores`, `dinamismo`, `blogs`, `caracteriza` no topo de cada alvo) e em inglês (`embedding`, `natural`, `moraes`, `train` no topo de cada alvo).

---

### Comparação com Modelos Pré-treinados e Atividade 3 (Português e Inglês)

#### Modelos Pré-treinados de 100 Dimensões (`ml/pretreinado.py`)

O módulo `ml/pretreinado.py` fornece um `KeyedVectors` de 100 dimensões para cada idioma via `pretreinado.carregar(idioma)`:

- **Português (`carregar_pt`, padrão `REPO_PT = "nilc-nlp/word2vec-skip-gram-100d"`):** baixa `vocab.txt` e `embeddings.safetensors` do Hugging Face (`hf_hub_download` + `safetensors.numpy.load_file`), verifica o alinhamento entre vocabulário e matriz e monta um `KeyedVectors` com **929.606 palavras × 100 dimensões** (~1,39 bilhão de tokens de treino). Trata-se do modelo publicado por Hartmann et al. no próprio STIL 2017 — o artigo correspondente integra o corpus como `article_15` (presente apenas no subcorpus `en`).
- **Inglês (`carregar_en`, padrão `MODELO_EN = "glove-wiki-gigaword-100"`):** carrega via `gensim.downloader.load` os vetores de **400.000 palavras × 100 dimensões** treinados em Wikipedia 2014 + Gigaword 5.

#### Atividade 2 Comparada (`corpus STIL` vs. Pré-treinado)

Com os dicionários `MODELOS_PT = {"corpus STIL": w2v_pt, "NILC pré-treinado": nilc}` e `MODELOS_EN = {"STIL inglês": w2v_en, "Pré-treinado EN (100d)": en_pre}`, `vetores.tabela_similares(..., k=8)` exibe lado a lado os 8 termos mais similares para cada um dos 4 alvos em `pt` e em `en`.

#### Atividade 3 — Soma e Subtração de Vetores (`ml/vetores.py`, `ml/graficos.py`)

O módulo `ml/vetores.py` implementa a aritmética vetorial sobre vetores normalizados (`norm=True`, comprimento unitário):

- `ler_expressao(expressao)`: interpreta expressões separadas por espaço (ex.: `"verbos - verbo + substantivo"`) em listas `(positivos, negativos)`.
- `fora_do_vocabulario(kv, expressao)`: lista palavras da expressão ausentes de `kv`.
- `calcular(kv, expressao)`: soma os vetores unitários de `positivos` e subtrai os de `negativos`, retornando o vetor resultante de 100 dimensões.
- `resolver(kv, expressao, k=5)`: executa `kv.most_similar(positive=positivos, negative=negativos, topn=k)`, excluindo automaticamente as palavras da própria conta (ao contrário de `similar_by_vector`, que frequentemente devolve termos da própria expressão, como `verbos`).
- `tabela_analogias(modelos, expressoes, k=3)`: compara os resultados de múltiplas expressões entre modelos, reportando `"fora do vocabulário: ..."` quando algum termo não existe no modelo.

No `notebook.ipynb`, a Atividade 3 executa:

1. **Português (`CONTA_PT = "verbos - verbo + substantivo"`):**
   - Exibe o vetor resultante de 100 dimensões e sua norma em `corpus STIL` e `NILC pré-treinado`.
   - Demonstra a diferença entre `nilc.similar_by_vector(...)` (inclui `verbos` no topo) e `vetores.resolver(...)` (retorna `substantivos` com cosseno `~0.80` no NILC).
   - Plota a visualização geométrica lado a lado com `graficos.conta_2d_modelos(MODELOS_PT, CONTA_PT)` (a seta `verbos − verbo` aplicada a partir de `substantivo` apontando para o vetor resultado ★ e seus `k=5` vizinhos mais próximos, projetados via `SVD`/PCA 2D).
   - Avalia tabelas comparativas (`tabela_analogias`) com **analogias de domínio** (`CONTAS_DO_CORPUS_PT`: `verbos - verbo + substantivo`, `palavras - palavra + frase`, `textos - texto + documento`, `modelos - modelo + texto`, `podem - pode + deve`, `sentenças - sentença + palavra`) e **analogias de conhecimento geral** (`CONTAS_GERAIS_PT`: `rei - homem + mulher`, `brasília - brasil + portugal`, `português - portugal + espanha`, `melhor - bom + mau`), evidenciando onde o vocabulário restrito do STIL (`2.404` palavras) não contém termos gerais como `rei`, `homem`, `mulher`, `brasília`, `espanha` e `mau`.

2. **Inglês (modelo próprio e comparação com pré-treinado):**
   - Executa `tabela_analogias` apenas em `STIL inglês` para `CONTAS_INGLES` (`models - model + language`, `words - word + sentence`, `texts - text + document`).
   - Em seguida compara `MODELOS_EN` (`STIL inglês` vs. `Pré-treinado EN (100d)`) com `CONTA_EN = "models - model + language"` (vetor de 100 dimensões, norma e `vetores.resolver`), projeção 2D via `graficos.conta_2d_modelos(MODELOS_EN, CONTA_EN)`, analogias de domínio (`CONTAS_INGLES_COMP`, incluindo `methods - method + system`) e analogias gerais (`CONTAS_GERAIS_EN`: `king - man + woman`, `paris - france + italy`, `spanish - spain + portugal`, `better - good + bad`).

---

### Conferência de Vocabulários Independentes e Conclusão

Na penúltima célula de código, uma checagem automática por `assert` valida a integridade e o isolamento dos dois modelos treinados:

- Para cada idioma (`pt` e `en`), verifica que `set(kv.key_to_index)` coincide exatamente com o conjunto de palavras cuja contagem no respectivo corpus é `>= 3` (`HIPERPARAMETROS["frequencia_minima"]`).
- Verifica que a contagem armazenada no modelo (`kv.get_vecattr(palavra, "count")`) bate exatamente com `freq_idioma[palavra]` para todo o vocabulário.
- Confirma que `modelos_por_idioma["pt"] is not modelos_por_idioma["en"]`.

Na conclusão, o notebook sintetiza que os espaços vetoriais de `pt` e `en` foram treinados e consultados separadamente, não havendo comparação direta entre vetores de modelos diferentes, e que termos estrangeiros presentes dentro de um artigo permanecem no texto do idioma daquele artigo.

---

## Como Executar

### 1. Execução Local (`.venv` com `uv`)

Com o `uv` instalado, execute dentro de `pratica-3-word2vec/`:

```bash
cd pratica-3-word2vec
uv sync --python 3.12
uv run python -m ipykernel install --user --name pratica-3-word2vec --display-name "Python (pratica-3-word2vec)"
```

Se desejar apenas atualizar o snapshot `corpus/stil2017.jsonl` a partir de uma regeneração local da Prática 1 (`pratica-1-stil/corpus/json/`):

```bash
uv run python ml/herdar.py --force
```

Depois, abra [`notebook.ipynb`](notebook.ipynb), selecione o kernel **`Python (pratica-3-word2vec)`** (ou o interpretador `.venv` da pasta) e execute as células em ordem.

### 2. Execução no Google Colab

1. Abra [Notebook Prática 3 colab](https://colab.research.google.com/drive/1sEfAXWxADGrta7RZoeRjh14LZkUkLIA-) no Google Colab.
2. Execute a **Célula 0 (Setup)** e as células seguintes em ordem: o notebook detecta `IN_COLAB = True`, clona o repositório em `/content/topicos-banco-de-dados-ii`, entra em `pratica-3-word2vec/`, instala os pacotes necessários via `pip` e utiliza o snapshot versionado `corpus/stil2017.jsonl` já presente no repositório.

### Cache dos Modelos Pré-treinados

Na primeira execução da Seção 7 (português e inglês), os modelos pré-treinados são baixados para fora do repositório Git:

| Modelo | Idioma | Tamanho aproximado | Diretório de cache padrão |
|---|---|---:|---|
| `nilc-nlp/word2vec-skip-gram-100d` | `pt` | ~380 MB | `~/.cache/huggingface/hub/` (Hugging Face) |
| `glove-wiki-gigaword-100` | `en` | ~130 MB | `~/gensim-data/` (`gensim-data`) |

Em execuções seguintes locais, os arquivos já em cache são reutilizados automaticamente (no Colab, o download ocorre a cada novo runtime).
