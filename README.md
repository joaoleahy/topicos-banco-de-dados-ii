# Tópicos em Banco de Dados II

Repositório das apresentações teóricas e atividades práticas da disciplina **Tópicos em Banco de Dados II**, desenvolvidas pela equipe:

- João Victor
- Lucas Rapozo
- Antoniel Magalhães

## Atividades Práticas

As atividades práticas utilizam os anais do **STIL 2017 (Grupo 6)** — **31 artigos científicos** (**22 em português `pt`** e **9 em inglês `en`**).

| Nº | Prática | Resumo da Pipeline | Material |
|---|---|---|---|
| 01 | Coleta, Limpeza, Processamento NLP e Estatísticas do Corpus STIL 2017 | Coleta no SOL/SBC → PDF → Markdown → limpeza de mojibake/hifenização → separação resumo/corpo/referências → spaCy `lg` (tokens, POS, lemas) → estatísticas e nuvens | [Pasta](pratica-1-stil/) · [README](pratica-1-stil/README.md) · [Notebook](pratica-1-stil/notebook.ipynb) |
| 02 | Modelos Probabilísticos de N-gramas, Geração de Texto e Controle de Repetição em PT e EN | Snapshot `stil2017.jsonl` → separação PT/EN → matrizes termo × termo (unigrama, bigrama, trigrama) → geração de até 150 palavras → controle de repetição em 5 passos | [Pasta](pratica-2-ngramas/) · [README](pratica-2-ngramas/README.md) · [Notebook](pratica-2-ngramas/notebook.ipynb) |
| 03 | Embeddings Word2Vec Skip-gram, Similaridade e Aritmética Vetorial em PT e EN | Segmentação em frases → alvos via POS → treino `skip-gram` 100d determinístico (PT/EN isolados) → similaridade/PCA 2D → comparação com NILC 100d / GloVe 100d e analogias | [Pasta](pratica-3-word2vec/) · [README](pratica-3-word2vec/README.md) · [Notebook](pratica-3-word2vec/notebook.ipynb) |
| 04 | Fine-tuning do BERTimbau com MLM, Embeddings Contextuais e Classificação de Estilo de Escrita | Split 80/20 por artigo (`22 pt`) → blocos de 128 tokens → MLM 15% com *early stopping* → vetores 768d por alinhamento → similaridade → classificador de 3 estilos | [Pasta](pratica-4-bert/) · [README](pratica-4-bert/README.md) · [Notebook](pratica-4-bert/notebook.ipynb) |

> **Encadeamento de dados e execução:** a **Prática 1** constrói do zero o corpus dos 31 artigos do STIL 2017 (`pratica-1-stil/corpus/`, não versionado no Git), e as **Práticas 2, 3 e 4** herdam snapshots versionados `corpus/stil2017.jsonl` via `ml/herdar.py`, podendo ser executadas imediatamente após o clone.

## Apresentações

| Nº | Tema | Material |
|---|---|---|
| 01 | Família Bode: modelos de linguagem para o português brasileiro | [Pasta](apresentacoes/01-familia-bode/) · [PDF](apresentacoes/01-familia-bode/main.pdf) · [Roteiro](apresentacoes/01-familia-bode/roteiro.md) |
| 02 | From Tokens to Words: On the Inner Lexicon of LLMs | [Pasta](apresentacoes/teorica-2-tokens-to-words/) · [PDF](apresentacoes/teorica-2-tokens-to-words/main.pdf) · [Roteiro](apresentacoes/teorica-2-tokens-to-words/roteiro.md) |
| 03 | Distributed Representations of Sentences and Documents (Doc2Vec) | [Pasta](apresentacoes/teorica-3-doc2vec/) · [PDF](apresentacoes/teorica-3-doc2vec/main.pdf) · [Roteiro](apresentacoes/teorica-3-doc2vec/roteiro.md) |
| 04 | NorBERTo: A ModernBERT Model Trained for Portuguese with 331B Tokens Corpus | [Pasta](apresentacoes/teorica-4-norberto/) · [PDF](apresentacoes/teorica-4-norberto/main.pdf) · [Roteiro](apresentacoes/teorica-4-norberto/roteiro.md) |
| 05 | Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned | [Pasta](apresentacoes/teorica-5-multi-head-attention/) · [PDF](apresentacoes/teorica-5-multi-head-attention/main.pdf) · [Roteiro](apresentacoes/teorica-5-multi-head-attention/roteiro.md) |

## Organização

- **Atividades práticas (`pratica-1-stil/`, `pratica-2-ngramas/`, `pratica-3-word2vec/`, `pratica-4-bert/`):** seguem arquitetura modular em que `ml/` concentra toda a lógica Python (coleta, preparação, modelagem, métricas e visualizações), o `notebook.ipynb` atua como orquestrador e relatório executável (compatível com `.venv` local e Google Colab via `IN_COLAB`), `pyproject.toml`/`uv.lock` fixam as dependências e `corpus/` armazena os dados/snapshots utilizados.
- **Apresentações (`apresentacoes/`):** cada apresentação possui uma pasta independente em `apresentacoes/`, com identificação da apresentação e nome do tema, como `01-familia-bode/`, `teorica-2-tokens-to-words/`, `teorica-3-doc2vec/`, `teorica-4-norberto/` e `teorica-5-multi-head-attention/`. A pasta contém o código LaTeX, o tema Beamer, as imagens necessárias, o PDF compilado e o roteiro quando disponível.

## Compilação

Entre na pasta da apresentação e use uma das opções:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```
