# Prática 1 — Coleta, Limpeza, Processamento e Estatísticas do Corpus STIL 2017

## 1. Objetivo da Prática

Esta prática implementa a pipeline completa de **extração, limpeza, estruturação, processamento linguístico e análise estatística** dos artigos científicos dos anais do **STIL 2017** (**Grupo 6**), compostos por **31 artigos** (sendo **22 em português (`pt`)** e **9 em inglês (`en`)**).

Ao final da execução, a prática entrega:

- **Um arquivo JSON por artigo** (`corpus/json/article_01.json` a `corpus/json/article_31.json`) preenchido conforme o template da disciplina (`titulo`, `informacoes_url`, `idioma`, `storage_key`, `autores` com `afiliacao` e `orcid`, `data_publicacao`, `resumo`, `keywords`, `referencias`, `artigo_completo`, `artigo_tokenizado`, `artigo_tokenizado_pontuado`, `pos_tagger` e `lema`), observando as regras oficiais:
  - As **referências bibliográficas** (seção final e citações inline) e os **autores** são preservados nos metadados do JSON, mas **não** são processados no corpo (`artigo_completo`).
  - As **stopwords não são removidas** na tokenização e nas estatísticas principais (a filtragem sem stopwords é calculada apenas de forma paralela para comparação).
- **Estatísticas descritivas do corpus** (`corpus/estatisticas.json`) no agregado geral (31 artigos) e segmentadas por idioma (`22 pt` e `9 en`), contemplando tokens, `types`, sentenças, lemas únicos, distribuição por classe gramatical (`POS-tagging`) e rankings Top 10 (palavras excluindo adjetivos e preposições, substantivos e verbos).
- **Quatro nuvens de palavras** em PNG (`pt`/`en` × com/sem stopwords).

---

## 2. Visão Geral da Pipeline

```text
SOL/SBC (issue 262)
  │
  ▼
[1. ml/baixar.py]     Coleta de metadados e download dos PDFs
  │                   -> corpus/data/artigos.json + corpus/files/article_01..31.pdf
  ▼
[2. ml/ler.py]        Conversão PDF -> Markdown (anydoc com fallback pymupdf4llm)
  │                   -> corpus/text/article_01..31.md
  ▼
[3. ml/limpar.py]     Reconstrução de acentos/mojibake, hifenização e limpeza de ruídos
  │                   -> corpus/text/limpo/article_01..31.md
  ▼
[4. ml/separar.py]    Separação de resumo, corpo e referências + limpeza de citações/tabelas
  │                   -> corpus/json/article_01..31.json (estrutura inicial)
  ▼
[5. ml/processar.py]  Detecção de idioma (langdetect) + spaCy (tokens, POS, lema, keywords)
  │                   -> corpus/json/article_01..31.json (completo) + artigos.json atualizado
  ▼
[6. ml/contar.py]     Estatísticas gerais e por idioma + tabelas POS + nuvens de palavras
  │                   -> corpus/estatisticas.json + corpus/nuvem_{pt,en}_{com,sem}_stopwords.png
  ▼
[7. Salvar/Inspecionar] Validação da amostra do JSON final e listagem dos artefatos em corpus/
```

---

## 3. Estrutura da Pasta

```text
pratica-1-stil/
├── ml/
│   ├── __init__.py      # Inicializa o pacote Python ml/
│   ├── baixar.py        # Etapa 1: scraping dos metadados no SOL/SBC e download dos PDFs
│   ├── ler.py           # Etapa 2: conversão PDF -> Markdown (anydoc / pymupdf4llm)
│   ├── limpar.py        # Etapa 3: conserto de mojibake/acentos, hifenização e cabeçalhos
│   ├── separar.py       # Etapa 4: separação resumo/corpo/referências e montagem inicial do JSON
│   ├── processar.py     # Etapa 5: langdetect + spaCy lg (tokens, POS-tagging, lema e keywords)
│   └── contar.py        # Etapa 6: estatísticas do corpus, relatório POS e nuvens de palavras
├── corpus/              # Gerado localmente pela pipeline (NÃO versionado; listado no .gitignore)
├── notebook.ipynb       # Orquestrador enxuto e relatório visual (Etapas 0 a 7)
├── pyproject.toml       # Metadados do projeto e dependências (Python >= 3.11, uv sources)
└── uv.lock              # Lockfile reprodutível das dependências gerenciadas pelo uv
```

- **`notebook.ipynb`**: mantém apenas a detecção de ambiente, chamadas aos módulos de `ml/` e exibição de amostras, relatórios e imagens, sem duplicar lógica de processamento.
- **`pyproject.toml` e `uv.lock`**: declaram e travam as dependências do projeto (`requests`, `beautifulsoup4`, `firecrawl-anydoc`, `pymupdf4llm`, `spacy>=3.8,<3.9`, `langdetect`, `wordcloud`, `matplotlib`, `ipykernel`) e as URLs diretas das wheels `3.8.0` dos modelos `pt-core-news-lg` e `en-core-web-lg` em `[tool.uv.sources]` (com `[tool.uv] package = false`).
- **`corpus/`**: **não é versionado** (consta em `pratica-1-stil/corpus/` no `.gitignore` na raiz do repositório) para evitar o rastreamento de PDFs binários e arquivos intermediários. Toda a sua estrutura é regenerada do zero ao executar a pipeline. As práticas seguintes (`pratica-2-ngramas`, `pratica-3-word2vec` e `pratica-4-bert`) consomem seus próprios snapshots versionados (`corpus/stil2017.jsonl`) gerados a partir de `corpus/json/`.

---

## 4. Fluxo Detalhado da Pipeline

A execução segue exatamente a sequência das células do `notebook.ipynb`:

### Etapa 0 — Setup e Configuração

A Célula 0 do `notebook.ipynb` detecta o ambiente de execução através de:

```python
IN_COLAB = "google.colab" in sys.modules
```

- **`ensure_project()`**:
  - **Execução local (`.venv`)**: verifica se `ml/baixar.py` existe no diretório atual (ou entra em `pratica-1-stil/` caso executado a partir da raiz), define `ROOT = ensure_project()`, adiciona `ROOT` ao `sys.path` e aponta `CORPUS = ROOT / "corpus"`. Não executa `pip install`, utilizando a `.venv` já criada com `uv sync` e o kernel **`Python (pratica-1-stil)`**.
  - **Execução no Google Colab (`IN_COLAB = True`)**: caso `/content/topicos-banco-de-dados-ii` ainda não exista, clona o repositório `https://github.com/joaoleahy/topicos-banco-de-dados-ii.git` (`git clone --depth 1`), muda para `pratica-1-stil/` com `os.chdir()`, instala via `pip` os pacotes listados em `PKGS` (`requests`, `beautifulsoup4`, `firecrawl-anydoc`, `pymupdf4llm`, `spacy>=3.8,<3.9`, `langdetect`, `wordcloud`, `matplotlib`) e, verificando com `importlib.util.find_spec`, instala as wheels `3.8.0` de `pt_core_news_lg` e `en_core_web_lg` (`MODELOS`) se ainda não estiverem disponíveis.

---

### Etapa 1 — Baixar (`ml/baixar.py` — `baixar.run()`)

Responsável por obter os metadados e os 31 arquivos PDF originais diretamente dos anais do STIL 2017 no portal **SOL/SBC** (OJS):

- **Coleta de IDs e metadados**: consulta `ISSUE_URL = "https://sol.sbc.org.br/index.php/stil/issue/view/262"` (com `BASE = "https://sol.sbc.org.br/index.php/stil"`), extrai os identificadores via `article_ids()` (`article/view/(\d+)`) e visita cada artigo em `parse_article(artigo_id)` usando `BeautifulSoup`.
- **Extração das tags `<meta>` e HTML**:
  - `titulo` (`citation_title`), `data_publicacao` (`citation_date`), `pdf_url` (`citation_pdf_url`), `paginas` (`citation_firstpage`–`citation_lastpage`) e `idioma` preliminar (`DC.Language` ou `citation_language`).
  - `autores`: combina `citation_author`, `citation_author_institution` e `citation_author_orcid` em objetos `{"nome", "afiliacao", "orcid"}`.
  - `resumo`: extraído de `div.abstract` via `abstract(soup)`, removendo o prefixo `"Resumo"` ou `"Abstract"`.
- **Política de requisições e ordenação**: utiliza `HEADERS` padrão de navegador com `DELAY = 0.7` s entre requisições. Ordena os artigos por `(_primeira_pagina, artigo_id)` (via `first_page(soup)`) para preservar a ordem dos anais e numera de `article_01.pdf` até `article_31.pdf` (`storage_key = "corpus/files/article_NN.pdf"`).
- **Download e validação binária**: `baixar_pdfs()` substitui `/article/view/` por `/article/download/` na `pdf_url`, envia o cabeçalho `Referer` com a `informacoes_url` do artigo e valida a assinatura binária `%PDF` (`resp.content.startswith(b"%PDF")` e `pdf_ok(caminho)` verificando `f.read(4) == b"%PDF"` e arquivo não vazio).
- **Idempotência**: se `corpus_pronto()` confirmar que `corpus/data/artigos.json` e todos os PDFs existem e são válidos, não acessa a rede (a menos que `force=True`). Se apenas alguns PDFs faltarem, baixa somente os ausentes.
- **Saídas**: `corpus/data/artigos.json` e `corpus/files/article_01.pdf` … `article_31.pdf`.

---

### Etapa 2 — Ler (`ml/ler.py` — `ler.run()`)

Converte os PDFs baixados em arquivos Markdown mantendo a estrutura de seções:

- **`converter(pdf)`**:
  1. Tenta extrair o Markdown com **`anydoc.to_markdown(str(pdf))`** (`firecrawl-anydoc`).
  2. **Fallback automático**: quando o `anydoc` recusa uma página lançando **`anydoc.NeedsOcrError`** (falso positivo ocorrido em **3 artigos** que já possuem camada de texto), aciona **`pymupdf4llm.to_markdown(str(pdf))`** localmente.
- **Idempotência**: pula arquivos `.md` já existentes e não vazios quando `force=False`.
- **Saída**: `corpus/text/article_01.md` … `article_31.md`.

---

### Etapa 3 — Limpar (`ml/limpar.py` — `limpar.run()`)

Remove ruídos típicos da extração de PDF preservando integralmente a acentuação original e os headings Markdown (`#`, `##`), que são necessários na Etapa 4. No `notebook.ipynb`, esta etapa é chamada com `limpar.run(force=True)`.

- **Recursos construídos sobre todo o corpus**:
  - `montar_lexico(textos)`: constrói um dicionário `forma_sem_acento -> forma_acentuada_mais_frequente` (ex.: `"analise"` → `"análise"`) usando `sem_acento()` e `conserta_acentos()` nos 31 documentos.
  - `montar_vocabulario(textos)`: aplica `normalizar(t, lexico)` e extrai palavras e termos hifenizados válidos (ignorando quebras de linha `_QUEBRA_HIFEN`) para orientar a reconstrução de palavras partidas.
- **Reconstrução de acentos e mojibake (`conserta_acentos`)**:
  - Corrige sequências partidas por espaço ou quebra de linha (`_SEPARADOR`), marcadores duplicados (`_tira_marcador_sobrando`, ex.: `"Log ˜ ´ıstica"`), sufixos `-ção/-ções/-çõe` (`c¸ ... ao/oes/oe`), acentos após a vogal (`_DEPOIS`, ex.: `"e´ o"`), e ocorrências de `_MOJIBAKE` (`_ACENTOS` + `_CASOS`, como `"c¸"` → `"ç"` e `"´ı"` → `"í"`).
  - Usa `_junta_marcador` e `_cola_se_conhecida` consultando o `lexico` e a lista `_PALAVRAS_SOLTAS` (artigos e preposições curtas) para não fundir indevidamente duas palavras distintas (ex.: mantém `"de ˜ agrupamento"` separado e corrige `"geralmente ´ e"` → `"geralmente é"`).
  - Corrige `"çao"` → `"ção"`, `[áâà]o(s?)` → `ão\1`, graves errados via `_GRAVE_ERRADO` (`èìòù` → `éíóú`) e remove marcadores órfãos (`[´ˆ˜¨`]`).
- **Normalização (`normalizar`) e hifenização (`junta_hifenizacao`)**:
  - Substitui `\ufffd` por espaço, elimina caracteres zero-width (`\u200b`, `\u200c`, `\u200d`, `\ufeff`, `\u20dd`), converte NBSP (`\u00a0`) em espaço, remove tags HTML (`<u>`, `<sup>`, `<sub>`, `<br>`, `<b>`, `<i>`, `<em>`, `<strong>`) e marcas de ênfase Markdown (`*` e `_` externos, preservando `a_b`).
  - `_resolve_quebra` junta sílabas partidas em fim de linha (`"inte- resse"` → `"interesse"`), mas **mantém o hífen** em compostos reconhecidos pelo `vocab` (`"pre- processamento"` → `"pre-processamento"`), combinações de dois termos completos (`len(a) >= 4`, `b` diferente de `"mente"`/`"ing"` e ambos presentes em `vocab`) e expressões como `"pré- e pós-"` (via lookahead negativo em `_QUEBRA_HIFEN`).
- **Remoção de cabeçalhos/rodapés repetidos (`limpar`)**: preserva toda linha de heading (`#`), remove linhas vazias e descarta linhas cujo `esqueleto(linha)` inicie com `"proceedingsofsymposium"` ou seja idêntico ao `esqueleto(titulo)` (running head).
- **Saída**: `corpus/text/limpo/article_01.md` … `article_31.md`.

---

### Etapa 4 — Separar (`ml/separar.py` — `separar.run()`)

Segmenta cada Markdown limpo nas partes estruturais do artigo e monta o JSON base. No `notebook.ipynb`, é executada com `separar.run(force=True)`.

- **Localização das partes (`separar`)**:
  - **`inicio_corpo(linhas)`**: encontra a primeira seção numerada (`_SECTION`: `^#+\s*\d`) após a última ocorrência de `resumo`/`abstract` (`_ABS`); se não houver numeração, inicia imediatamente após o resumo.
  - **`achar_referencias(linhas)`**: localiza o bloco de referências seja por um heading isolado (`_REF_HEADING`: `referências`, `references`, `referências bibliográficas`) ou por ocorrência inline (`_REF_INLINE`) seguida de entrada bibliográfica (`_ENTRADA_REF`, ex.: `"Banks, A."`).
- **Limpeza do corpo (`limpar_corpo_markdown` e `remover_citacoes_inline`)**:
  - Descarta linhas de cabeçalhos Markdown (`#`) e linhas de tabelas (`|`) definidas em `_MARCADORES_MD`.
  - Remove **citações bibliográficas inline** nos parágrafos: citações narrativas com `et al.`, `e`/`and`/`&` e ano (`"Barbosa et al. (2016)"`), citações simples `"Autor (2016)"` / `"Autor [2016]"`, citações entre colchetes ou parênteses contendo anos (`(19|20)\d{2}`), referências numéricas estilo IEEE (`[1]`, `[1, 2]`, `[1-4]`) e ocorrências residuais de `et al.`, ajustando espaços antes da pontuação.
  - Caso o corpo extraído fique vazio, utiliza `remover_citacoes_inline(resumo)` como fallback de `artigo_completo`.
- **Preservação sem processamento**: `autores` (com `nome`, `afiliacao`, `orcid` higienizados via `_tidy`) e `referencias` (excluindo headings `#`) são gravados no JSON, permanecendo fora de `artigo_completo`.
- **Keywords explícitas e campos de NLP**: `palavras_chave(linhas)` tenta extrair linhas iniciadas por `Palavras-chave:` / `Keywords:` (`_KEYWORDS`), e os campos `artigo_tokenizado`, `artigo_tokenizado_pontuado`, `pos_tagger` e `lema` são inicializados vazios para a Etapa 5.
- **Saída**: `corpus/json/article_01.json` … `article_31.json`.

---

### Etapa 5 — Processar (`ml/processar.py` — `processar.run()`)

Executa a anotação linguística com os modelos **large** do **spaCy**. No `notebook.ipynb`, é executada com `processar.run(force=True)`.

- **Detecção de idioma**: fixa `DetectorFactory.seed = 0` no `langdetect` e aplica `detectar_idioma()` sobre `artigo_completo` (já que o resumo no SOL pode estar em outro idioma). Classifica cada artigo como `"pt"` (**22 artigos**) ou `"en"` (**9 artigos**) e atualiza o campo `idioma` tanto nos JSONs individuais quanto em `corpus/data/artigos.json`.
- **Modelos spaCy**: carrega `MODELOS = {"pt": "pt_core_news_lg", "en": "en_core_web_lg"}`.
- **Tokenização, POS-tagging e lematização (`processar`)**:
  - Filtra os tokens do `doc` com `eh_token_valido(t)`: exclui espaços (`is_space`), pontuações (`is_punct`), numerais (`like_num`), `_POS_IGNORAR = {"PUNCT", "SYM", "SPACE", "NUM"}` e tokens sem caracteres alfabéticos.
  - **Stopwords são mantidas** conforme exigido pela tarefa.
  - Gera três listas alinhadas de mesmo comprimento e ordem:
    - `artigo_tokenizado`: texto original dos tokens (`t.text`).
    - `pos_tagger`: no formato `"TAG_token"` (`f"{t.pos_}_{t.text}"`, ex.: `"NOUN_desvios"`).
    - `lema`: forma lematizada (`t.lemma_`).
- **Tokenização pontuada (`tokenizar_pontuado`)**: aplica apenas `nlp.make_doc(texto)` mantendo pontuações e numerais (excluindo apenas `t.is_space`) para preencher `artigo_tokenizado_pontuado`, utilizado na geração de texto com n-gramas da Prática 2.
- **Extração de `keywords` (`extrair_keywords`)**: quando `keywords` está vazio (ou `force=True`), extrai até `N_KEYWORDS = 6` sintagmas nominais (`_frases_nominais` combinando tokens `_POS_KW = {"ADJ", "NOUN", "PROPN"}` ligados por `_LIGA = {"de", "da", "do", "dos", "das", "of"}`) priorizando o título e complementando com o resumo no idioma do artigo (com fallback para `corpo[:1500]` se o resumo estiver em outro idioma). Filtra expressões genéricas (`_GENERICOS`), pontua por frequência, presença no título, comprimento e sobreposição lexical, e remove duplicatas contidas em sintagmas maiores.

---

### Etapa 6 — Contar (`ml/contar.py`)

Consolida as métricas dos 31 artigos, imprime o relatório descritivo e gera as nuvens de palavras.

- **`contar.run(force=False)`** (executado com `force=True` no notebook):
  - Carrega todos os JSONs via `carregar()` e utiliza `pt_core_news_lg` e `en_core_web_lg` sobre `artigo_completo` para contar o total de sentenças (`.sents`).
  - Calcula as estatísticas via `_calcular_bloco()` tanto para o **corpus geral** (`31` artigos) quanto em **`por_idioma`**: **`pt`** (`22` artigos com `STOP_PT` de `spacy.lang.pt.stop_words.STOP_WORDS`) e **`en`** (`9` artigos com `STOP_EN` de `spacy.lang.en.stop_words.STOP_WORDS`).
  - Métricas calculadas: `artigos`, `tokens`, `types` (vocabulário único em minúsculas), `sentencas`, `lemas_unicos` (lemas únicos em minúsculas), contagem por classe gramatical (`pos`) e rankings em `com_stopwords` (regra oficial) e `sem_stopwords` (comparativo):
    - `top10_palavras`: exclui classes em `EXCLUIR_TOP = {"ADJ", "ADP", "PUNCT", "SYM", "SPACE", "NUM"}` (adjetivos, preposições e não-palavras).
    - `top10_substantivos`: tokens com `tag == "NOUN"`.
    - `top10_verbos`: tokens com `tag == "VERB"`.
  - Grava o resultado em **`corpus/estatisticas.json`**.
- **`contar.imprimir_relatorio(stats)`**: exibe no notebook os resumos numéricos e Top 10 (geral, Português e Inglês) e chama `imprimir_tabela_pos()` para listar as quantidades totais e médias por artigo de cada classe gramatical traduzida pelo dicionário `MAPA_POS` (Geral, Português e Inglês).
- **Nuvens de palavras (`contar.frequencias()` e `contar.nuvem()`)**:
  - Para cada combinação de idioma (`"pt"`, `"en"`) e filtro (`sem_stopwords=False` e `True`), `frequencias()` contabiliza as palavras válidas fora de `EXCLUIR_TOP` (usando `_stopwords_do_idioma(idioma)` quando `sem_stopwords=True`).
  - `nuvem()` renderiza via `WordCloud(width=1600, height=900, background_color="white", colormap="viridis", max_words=150, collocations=False)` e salva com `matplotlib` (`dpi=110`), exibindo no notebook as **4 imagens**:
    - `corpus/nuvem_pt_com_stopwords.png`
    - `corpus/nuvem_pt_sem_stopwords.png`
    - `corpus/nuvem_en_com_stopwords.png`
    - `corpus/nuvem_en_sem_stopwords.png`

---

### Etapa 7 — JSON Final e Mapeamento de Campos

Na última seção do `notebook.ipynb`, é exibida uma amostra formatada de `corpus/json/article_01.json` (com listas resumidas aos 3 primeiros elementos) e a listagem dos diretórios e arquivos produzidos em `corpus/` (`data/`, `files/`, `text/`, `text/limpo/`, `json/`, `estatisticas.json` e os 4 arquivos `nuvem_*.png`).

| Campo | Etapa | Origem |
|---|---|---|
| `titulo`, `informacoes_url`, `storage_key`, `autores` (com `orcid`), `data_publicacao` | 1 | Metadados extraídos do portal SOL/SBC |
| `resumo` | 1 | Bloco `div.abstract` do portal SOL/SBC |
| `idioma` | 5 | `langdetect` aplicado sobre `artigo_completo` |
| `keywords` | 4 e 5 | Extraídas do PDF ou geradas como sintagmas nominais do título + resumo via spaCy |
| `referencias` | 4 | Extraídas do final do artigo; **não** processadas no corpo |
| `artigo_completo` | 4 | Corpo limpo (sem autores, referências finais, citações inline, cabeçalhos `#` ou tabelas `\|`) |
| `artigo_tokenizado`, `pos_tagger`, `lema` | 5 | spaCy (`pt_core_news_lg` / `en_core_web_lg`), preservando stopwords e excluindo pontuações, símbolos e numerais |
| `artigo_tokenizado_pontuado` | 5 | Tokenizador do spaCy (`nlp.make_doc`) sobre `artigo_completo`, mantendo pontuações e numerais (para a Prática 2) |

---

## 5. Como Executar

### Execução Local (com `uv`)

1. **Sincronize o ambiente virtual e registre o kernel Jupyter** dentro de `pratica-1-stil/`:

```bash
cd pratica-1-stil
uv sync --python 3.12
uv run python -m ipykernel install --user --name pratica-1-stil --display-name "Python (pratica-1-stil)"
```

2. **Via Notebook**: abra `pratica-1-stil/notebook.ipynb`, selecione o kernel **`Python (pratica-1-stil)`** e execute as células em ordem (Células 0 a 7).

3. **Via Linha de Comando (CLI)**: execute os módulos na ordem exata da pipeline (os scripts aceitam `--force` para forçar o reprocessamento de arquivos já existentes):

```bash
cd pratica-1-stil
uv run python ml/baixar.py
uv run python ml/ler.py
uv run python ml/limpar.py
uv run python ml/separar.py
uv run python ml/processar.py
uv run python ml/contar.py
```

*(Observação: a geração das 4 imagens `nuvem_*.png` e a impressão das tabelas formatadas de relatório são orquestradas pelas chamadas finais de `notebook.ipynb` utilizando `contar.imprimir_relatorio()`, `contar.frequencias()` e `contar.nuvem()`.)*

### Execução no Google Colab

1. Abra [Notebook Prática 1 colab](https://colab.research.google.com/drive/1Po_tehU8PF7dXB_vCSBHENyxv0DZvzlp?usp=sharing) no Google Colab.
2. Execute todas as células sequencialmente a partir da **Célula 0 (Setup)**:
   - O notebook detectará automaticamente `IN_COLAB = True`, clonará o repositório `https://github.com/joaoleahy/topicos-banco-de-dados-ii.git` para `/content/topicos-banco-de-dados-ii`, entrará em `pratica-1-stil/` e instalará `PKGS` mais as wheels `3.8.0` de `pt_core_news_lg` e `en_core_web_lg` via `pip`.
   - As Etapas 1 a 7 serão executadas do zero, baixando os 31 PDFs do SOL/SBC e gerando toda a árvore de arquivos em `corpus/`.
