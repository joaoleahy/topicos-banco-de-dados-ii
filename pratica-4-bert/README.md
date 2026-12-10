# Prática 4 — Fine-tuning do BERTimbau sobre o Corpus STIL 2017

## 1. Título e Objetivo da Prática

A **Prática 4** (`pratica-4-bert`) aplica e realiza o `fine-tuning` do modelo pré-treinado **BERTimbau Base** (`neuralmind/bert-base-portuguese-cased`) sobre os artigos científicos em português do **STIL 2017 (Grupo 6)**, cujo corpus é herdado da **Prática 1** (`pratica-1-stil`).

Conforme o cabeçalho do `notebook.ipynb`, o trabalho responde a **três atividades**:

1. **Vetores gerados para as palavras:**
   - **a)** `modelos`
   - **b)** `linguagem`
   - **c)** substantivo de maior frequência do corpus (`palavras`)
   - **d)** verbo de maior frequência do corpus (`pode`)
2. **Termos mais similares aos termos:**
   - **a)** `modelos`
   - **b)** `linguagem`
   - **c)** substantivo de maior frequência do corpus (`palavras`)
   - **d)** verbo de maior frequência do corpus (`pode`)
3. **Proposta de tarefa de classificação de estilo de escrita (3 classes):**
   - **Estilo Acadêmico**
   - **Estilo Narrativo**
   - **Estilo Descritivo**

---

## 2. Visão Geral da Pipeline

```text
corpus/stil2017.jsonl (31 artigos: 22 pt, 9 en)
   │  [ml/herdar.py + ml/corpus.py]
   ▼
22 artigos em português (348.817 chars) + definição das 4 palavras-alvo (pos_tagger)
   │  [ml/preparar.py]
   ▼
Divisão 80/20 por artigo (17 treino / 5 validação) ──▶ Tokenização WordPiece cased + blocos de 128 tokens (516 / 147)
   │  [ml/treinar.py]
   ▼
Ajuste MLM (15% máscaras 80/10/10, AdamW lr=2e-5, early stopping) ──▶ modelos/bertimbau-stil/ (melhor época: 5)
   │  [ml/vetores.py]
   ▼
Alinhamento por offsets (666 contextos, sem quebrar palavras) ──▶ Média dos subtokens (768d) ──▶ Média por forma (7.146 formas / 52.117 ocorrências)
   │
   ├──▶ Atividades 1 e 2: vetores das 4 palavras-alvo + top 10 similares por cosseno (2.411 candidatos) ──▶ resultados/
   │
   └──▶ Atividade 3 [ml/estilo.py]: segmentação e rotulagem (732 sentenças) ──▶ divisão estratificada 70/15/15
        ──▶ fine-tuning BERTimbau (3 classes) ──▶ modelos/bertimbau-estilo/ ──▶ avaliação (Macro-F1, Matriz 3×3) e softmax
```

---

## 3. Estrutura da Pasta

| Arquivo / Pasta | Papel no projeto |
|---|---|
| `notebook.ipynb` | Orquestrador enxuto (seções `0` a `11`) que chama os módulos de `ml/` e exibe resultados e tabelas. |
| `pyproject.toml` | Configuração do projeto `pratica-4-bert` (`requires-python = ">=3.11"`, `package = false`) e dependências (`ipykernel`, `torch>=2.6`, `transformers>=4.57,<5`). |
| `uv.lock` | Arquivo de *lock* exato das dependências gerenciado pelo `uv`. |
| `corpus/stil2017.jsonl` | Snapshot herdado da Prática 1 com os 31 artigos (`22` em português e `9` em inglês) e campos `id`, `titulo`, `idioma`, `artigo_completo` e `pos_tagger`. |
| `corpus/stil2017-pt.jsonl` | Snapshot legado apenas em português, mantido como *fallback* em `ml/corpus.py` caso `stil2017.jsonl` não exista. |
| `modelos/` *(no `.gitignore`)* | Diretório gerado em execução contendo os checkpoints salvos: `modelos/bertimbau-stil/` (MLM + `treinamento.json`) e `modelos/bertimbau-estilo/` (classificador). |
| `resultados/` *(no `.gitignore`)* | Diretório gerado em execução contendo os artefatos exportados da extração lexical: `vetores.pt`, `palavras-alvo.json`, `similares.csv` e `extracao.json`. |

### Módulos em `ml/`

- `ml/__init__.py`: inicialização do pacote Python da Prática 4.
- `ml/herdar.py`: gera e carrega `corpus/stil2017.jsonl` a partir de `../pratica-1-stil/corpus/json/article_*.json` (`run`, `carregar`).
- `ml/corpus.py`: garante o snapshot, filtra os `22` artigos em português mantendo pontuação, acentos, maiúsculas e stopwords (`carregar`), calcula frequências por classe gramatical (`frequencias`) e retorna os 4 termos-alvo (`palavras_alvo`).
- `ml/preparar.py`: separa artigos entre treino e validação (`separar`), tokeniza preservando o identificador do artigo (`tokenizar_artigos`) e cria janelas de tamanho fixo com tokens especiais e `padding` (`criar_blocos`).
- `ml/treinar.py`: concentra semente (`fixar_semente`), seleção de dispositivo (`escolher_dispositivo`), mascaramento MLM (`criar_mascarador`, `criar_lotes`, `fixar_mascaras`), carga do modelo e otimizador (`carregar_modelo`, `criar_otimizador`), avaliação e treino (`avaliar`, `treinar_epoca`, `treinar_com_early_stopping`) e salvamento (`salvar_modelo`, `salvar_resultado`).
- `ml/vetores.py`: alinha subtokens às palavras completas via `offsets` (`preparar_contextos`), extrai representações da última camada (`extrair_ocorrencias`), agrega médias em fluxo (`acumular_ocorrencias`, `calcular_medias`), filtra candidatos e calcula similaridade de cosseno (`selecionar_candidatos`, `normalizar_vetores`, `buscar_similares`) e exporta resultados (`salvar_vetores`, `exportar_alvos`).
- `ml/estilo.py`: segmenta e rotula sentenças nas 3 classes de estilo (`segmentar_sentencas`, `rotular_sentenca`, `construir_dataset`), divide o conjunto de forma estratificada (`dividir_dataset`, `imprimir_resumo_dataset`), treina e avalia o classificador (`treinar_classificador`, `avaliar_classificador`, `imprimir_avaliacao`) e executa inferência com `softmax` (`classificar_exemplos`).

---

## 4. Fluxo Detalhado da Pipeline

### Etapa 0 — Setup e Configuração

A Célula 0 do `notebook.ipynb` detecta o ambiente de execução via `IN_COLAB = "google.colab" in sys.modules` e chama `ensure_project()`:

- **No Google Colab (`IN_COLAB = True`)**: caso `ml/corpus.py` não esteja no diretório atual ou em `pratica-4-bert/`, clona `https://github.com/joaoleahy/topicos-banco-de-dados-ii.git` com `--depth 1` em `/content/topicos-banco-de-dados-ii` (aceitando a variável `REF` via `--branch REF` para selecionar branch ou tag), verifica a presença de `corpus/stil2017.jsonl` ou `corpus/stil2017-pt.jsonl`, faz `os.chdir(raiz)` e instala as dependências com `pip`: `torch>=2.6` e `transformers>=4.57,<5`.
- **Localmente (`IN_COLAB = False`)**: localiza a raiz da prática (`ROOT`), altera o diretório de trabalho com `os.chdir(raiz)`, insere `ROOT` em `sys.path` e utiliza diretamente a `.venv` local sincronizada via `uv sync`, sem executar `pip install`.
- **Seleção de dispositivo**: realizada automaticamente por `escolher_dispositivo()` (`ml/treinar.py`), priorizando `cuda`, depois `mps` e por último `cpu`.

### Etapas 1 e 2 — Corpus e Palavras-alvo (`ml/herdar.py`, `ml/corpus.py`)

- **Herança e carregamento**: `ml/herdar.py` consolida os 31 artigos (`article_*.json`) em `corpus/stil2017.jsonl`. Em `ml/corpus.py`, `gerar_snapshot()` verifica `corpus/stil2017.jsonl`, usa `corpus/stil2017-pt.jsonl` como *fallback* legado se necessário ou aciona `herdar.run()`. A função `carregar()` retorna os **22 artigos em português** (`idioma == "pt"`), preservando `artigo_completo` (pontuação, acentos, maiúsculas e stopwords; sem autores e referências), somando **348.817 caracteres**.
- **Contagem e palavras-alvo**: `frequencias(artigos, classe)` percorre a anotação `pos_tagger` (gerada via spaCy na Prática 1) e contabiliza formas em minúsculas sem lematizar. `palavras_alvo(artigos)` seleciona:
  - **a) palavra indicada**: `modelos`
  - **b) palavra indicada**: `linguagem`
  - **c) substantivo mais frequente (`NOUN`)**: `palavras` (156 ocorrências no `pos_tagger`)
  - **d) verbo mais frequente (`VERB`, excluindo auxiliares `AUX`)**: `pode` (79 ocorrências no `pos_tagger`)

### Etapas 3 e 4 — Divisão por Artigo e Tokenização (`ml/preparar.py`)

- **Divisão por artigo (`separar`)**: ordena os 22 artigos por `id`, embaralha com `random.Random(42)` (`FRACAO_VALIDACAO = 0.20`, `SEED = 42`) e calcula `n = min(len(artigos) - 1, ceil(len(artigos) * fracao_validacao))`. Isso garante que nenhum artigo apareça simultaneamente nos dois conjuntos, resultando em **17 artigos de treino** e **5 artigos de validação** (`['article_31', 'article_11', 'article_03', 'article_24', 'article_17']`).
- **Tokenização (`tokenizar_artigos`)**: usa `AutoTokenizer.from_pretrained("neuralmind/bert-base-portuguese-cased")`, preservando caixa (`cased`) com `add_special_tokens=False` e `truncation=False`, mantendo `artigo_id`.
- **Criação de blocos (`criar_blocos`)**: fatia os tokens de cada artigo em janelas de `TAMANHO_BLOCO = 128` (`capacidade = 126` tokens internos + `[CLS]` e `[SEP]`), aplicando `tokenizer.prepare_for_model(..., padding='max_length', max_length=128, truncation=False)` sem descartar o final do texto e gerando `special_tokens_mask`. O processo produz **516 blocos de treino** e **147 blocos de validação**.

### Etapas 5 e 6 — Ajuste do BERTimbau via MLM (`ml/treinar.py`)

- **Reprodutibilidade e mascaramento**: `fixar_semente(42)` fixa as sementes de `random`, `torch.manual_seed` e `torch.cuda.manual_seed_all`. `criar_mascarador(tokenizer, probabilidade=0.15)` instancia `DataCollatorForLanguageModeling` com `mlm_probability=0.15` aplicando a regra **80% `[MASK]`, 10% token aleatório, 10% token original**, ignorando `padding` e tokens especiais.
- **Lotes dinâmicos vs. fixos**: `criar_lotes` usa `batch_size=8` (`TAMANHO_LOTE = 8`); no treino (`embaralhar=True`, `seed=42`), novas máscaras são sorteadas a cada época, enquanto na validação (`embaralhar=False`), `fixar_mascaras` materializa os lotes uma única vez para comparar todas as épocas sobre os mesmos alvos.
- **Modelo, otimizador e *early stopping***:
  - Carrega `AutoModelForMaskedLM` (`neuralmind/bert-base-portuguese-cased`) e otimizador `AdamW` com `lr=2e-5` e `weight_decay=0.01`, além de *gradient clipping* com `limite_gradiente=1.0`.
  - `treinar_com_early_stopping` executa até `MAX_EPOCAS = 15` com `PACIENCIA = 3` monitorando a perda média por token-alvo (`labels != -100`) na validação:
    - Referência antes do ajuste: **`2.4870`**
    - Evolução nas épocas 1 a 5: `2.2237 -> 1.8229` (ép. 1), `1.9684 -> 1.7596` (ép. 2), `1.8029 -> 1.7329` (ép. 3), `1.8091 -> 1.7012` (ép. 4), `1.6934 -> 1.6828` (ép. 5 — menor perda de validação).
    - Nas épocas 6, 7 e 8 (`1.6885`, `1.6908`, `1.6829`), não houve melhora em relação a `1.6828`, acionando parada antecipada (`early stopping`) na **época 8** e recarregando o melhor checkpoint da **época 5** salvo em `modelos/bertimbau-stil/`.
  - Todos os hiperparâmetros, IDs de treino/validação e histórico ficam registrados em `modelos/bertimbau-stil/treinamento.json` via `salvar_resultado`.

### Etapas 7 a 10 — Extração de Vetores, Atividades 1 e 2 e Exportação (`ml/vetores.py`)

- **Contextos e alinhamento por `offsets` (`preparar_contextos`)**: exige tokenizador *fast* (`is_fast`). Identifica palavras no texto bruto com a regex `PALAVRA = re.compile(r"[^\W\d_]+(?:[-’'][^\W\d_]+)*", re.UNICODE)` e utiliza `return_offsets_mapping=True` junto com `bisect_right` para mapear cada subtoken `WordPiece` à palavra correspondente em blocos de até `TAMANHO_CONTEXTO = 128` (`capacidade = 126`). Se o limite do bloco cortar uma palavra (`alinhamento[fim] == alinhamento[fim - 1]`), o corte recua para mover a palavra inteira para o bloco seguinte. Pontuação entra no contexto sem gerar vetor, formas com hífen ou apóstrofo são preservadas e ocorrências com `[UNK]` são descartadas. Gera **666 contextos**.
- **Extração e agregação (`extrair_ocorrencias`, `acumular_ocorrencias`, `calcular_medias`)**: passa o texto sem máscaras por `encoder = modelo.bert` em `torch.inference_mode()` (`LOTE_EXTRACAO = 8`), extrai a média dos `subtokens` na última camada oculta (**768 dimensões**) por ocorrência e acumula em fluxo a média por forma em minúsculas (mantendo singular e plural separados). Resulta em **7.146 formas com vetor** e **52.117 ocorrências representadas**.
- **Etapa 8 — Atividade 1 (vetores gerados)**: exibe as 12 primeiras dimensões (de 768) e a contagem por alinhamento para as 4 palavras-alvo: `modelos` (14 ocorrências), `linguagem` (49 ocorrências), `palavras` (163 ocorrências no alinhamento; 156 no `pos_tagger`) e `pode` (79 ocorrências).
- **Etapa 9 — Atividade 2 (termos mais similares)**: `selecionar_candidatos(contagens, frequencia_minima=3, tamanho_minimo=2)` filtra **2.411 candidatos** (stopwords permanecem elegíveis). `normalizar_vetores` aplica normalização L2 e `buscar_similares` calcula a similaridade de cosseno para listar os **10 vizinhos** mais próximos de cada alvo (excluindo o próprio termo):
  - `modelos`: `modelo` (`0.8064`), `algoritmos` (`0.6615`), `modelagem` (`0.6491`), …
  - `linguagem`: `língua` (`0.7976`), `linguística` (`0.7285`), `línguas` (`0.7084`), …
  - `palavras`: `palavra` (`0.8240`), `palavras-chave` (`0.7537`), `expressões` (`0.7520`), …
  - `pode`: `podem` (`0.8414`), `pode-se` (`0.7310`), `poderia` (`0.6863`), …
- **Etapa 10 — Exportação (`resultados/`)**:
  - `resultados/vetores.pt`: dicionário PyTorch (`{'vetores': ..., 'contagens': ...}`) via `salvar_vetores`.
  - `resultados/palavras-alvo.json`: os 4 itens com contagem de ocorrências, vetor completo de 768 dimensões e top 10 similares via `exportar_alvos`.
  - `resultados/similares.csv`: tabela com colunas `alvo`, `posicao`, `termo` e `cosseno`.
  - `resultados/extracao.json`: metadados da extração (`modelo`, `epoca`, `camada`, `agregacao`, `tamanho_contexto`, `frequencia_minima`, `tamanho_minimo`, `artigos`).

### Etapa 11 — Atividade 3: Classificação de Estilo de Escrita (`ml/estilo.py`)

- **Definição das 3 classes (`ESTILOS`)**:
  1. `Estilo Acadêmico`: 3ª pessoa do singular impessoal ou voz passiva (ex.: `"observou-se que..."`), evitando adjetivos/gírias/superlativos (`_RE_ACADEMICO` com exclusão de `_RE_EXAGEROS`).
  2. `Estilo Narrativo`: escrita fluida e reflexiva com uso de 1ª pessoa do plural (ex.: `"analisamos os dados..."`, `_RE_NARRATIVO`).
  3. `Estilo Descritivo`: rigor extremo, frases curtas (`<= 35` palavras), objetividade matemática/estatística e ordenação cronológica/lógica (`_RE_DESCRITIVO`).
- **Segmentação, rotulagem e divisão (`segmentar_sentencas`, `rotular_sentenca`, `construir_dataset`, `dividir_dataset`)**:
  - `segmentar_sentencas` extrai trechos de `40..380` caracteres iniciados por letra maiúscula, deduplicados e filtrando URLs (`http://`, `https://`), citações/blocos iniciados por `"Contexto do exemplo"`, aspas ou parênteses e títulos numerados (`^\d+\s+[A-ZÀ-Ú]`).
  - `construir_dataset` gera **732 sentenças rotuladas**: `358` de `Estilo Acadêmico`, `104` de `Estilo Narrativo` e `270` de `Estilo Descritivo`.
  - `dividir_dataset` aplica divisão estratificada **70% / 15% / 15%** com `seed=42`: **513 treino** (`251` Acadêmico, `73` Narrativo, `189` Descritivo), **109 validação** (`53` Acadêmico, `15` Narrativo, `41` Descritivo) e **110 teste** (`54` Acadêmico, `16` Narrativo, `40` Descritivo).
- **Treinamento do classificador (`treinar_classificador`)**:
  - Inicializa `AutoModelForSequenceClassification` (`num_labels=3`, `id2label`, `label2id`) a partir do checkpoint ajustado em `modelos/bertimbau-stil/`.
  - Hiperparâmetros: `max_length=128`, `batch_size=16`, `epocas=6`, `paciencia=2`, `lr=2e-5`, `weight_decay=0.01`, `seed=42`, otimizador `AdamW` e *gradient clipping* (`1.0`).
  - Monitora `Macro-F1` na validação para *early stopping* e salva o melhor classificador em `modelos/bertimbau-estilo/`.
- **Avaliação e inferência (`avaliar_classificador`, `imprimir_avaliacao`, `classificar_exemplos`)**:
  - `avaliar_classificador` e `imprimir_avaliacao` computam e exibem `loss` no teste, `Acurácia`, `Macro-F1`, `Precision`, `Recall`, `F1` e `Suporte` por classe, além da **Matriz de Confusão 3×3**.
  - `classificar_exemplos` aplica `softmax` sobre os *logits* para exibir a classe predita, confiança e distribuição de probabilidades sobre as 3 frases canônicas do enunciado.

---

## 5. Como Executar

### Execução Local (com `uv`)

```bash
cd pratica-4-bert
uv sync --python 3.12
uv run python -m ipykernel install --user --name pratica-4-bert --display-name "Python (pratica-4-bert)"
```

Em seguida, abra `pratica-4-bert/notebook.ipynb`, selecione o kernel **`Python (pratica-4-bert)`** (ou o Python da `.venv` local) e execute as células em ordem a partir da Célula 0.

> **Nota sobre GPU vs. CPU:** `escolher_dispositivo()` detecta automaticamente `cuda`, `mps` ou `cpu`. Com GPU NVIDIA (`cuda`), o ajuste MLM (até 15 épocas com *early stopping* sobre 516 blocos) e o *fine-tuning* do classificador de estilo levam poucos minutos (~3–4 GB de VRAM). Em `cpu`, cada época leva vários minutos; nesse caso, recomenda-se usar GPU no Google Colab.

### Execução no Google Colab

1. Abra o [Notebook Prática 4 colab](https://colab.research.google.com/drive/1OfNfsOu-YgbBVIDlqOU97HK9hkslStzn?usp=sharing) no Google Colab e selecione um ambiente de execução com **GPU**.
2. Caso queira testar uma branch ou tag específica publicada no repositório, defina `REF = "nome-da-branch"` na Célula 0 (o padrão `REF = None` usa a branch padrão).
3. Execute as células em ordem a partir da Célula 0: o notebook detecta `IN_COLAB = True`, clona o repositório, entra em `pratica-4-bert/`, instala `torch>=2.6` e `transformers>=4.57,<5` via `pip` e baixa o modelo `neuralmind/bert-base-portuguese-cased` na primeira execução.
