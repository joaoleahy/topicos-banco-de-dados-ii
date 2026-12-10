"""Dataset de estilo de escrita — o mesmo da PRÁTICA 4 (Atividade 3).

Segmentação, rotulagem, divisão e métricas copiadas de
`pratica-4-bert/ml/estilo.py`, sem alteração, para comparar Qwen e BERTimbau
nas mesmas sentenças e no mesmo split.

Classes definidas no enunciado:
- Estilo Acadêmico: uso frequente da 3ª pessoa do singular impessoal ou voz
  passiva (ex.: "observou-se que..."), evitando adjetivos/gírias/superlativos.
- Estilo Narrativo: escrita mais fluida, reflexiva e uso da 1ª pessoa do plural
  (ex.: "analisamos os dados..."), aproximando-se de um ensaio acadêmico.
- Estilo Descritivo: rigor extremo, frases curtas, objetividade matemática ou
  estatística e ordenação cronológica/lógica.
"""

from __future__ import annotations

import random
import re
from collections import Counter

ESTILOS = ("Estilo Acadêmico", "Estilo Narrativo", "Estilo Descritivo")
ROTULO_PARA_ID = {nome: i for i, nome in enumerate(ESTILOS)}
ID_PARA_ROTULO = {i: nome for i, nome in enumerate(ESTILOS)}

_RE_NARRATIVO = re.compile(
    r"\b("
    r"analisamos|observamos|propomos|apresentamos|utilizamos|realizamos|"
    r"obtivemos|concluímos|buscamos|notamos|percebemos|avaliamos|adotamos|"
    r"definimos|selecionamos|construímos|investigamos|verificamos|"
    r"identificamos|desenvolvemos|escolhemos|extraímos|aplicamos|acreditamos|"
    r"consideramos|fizemos|temos|podemos|devemos|vimos|"
    r"relatamos|testamos|medimos|treinamos|mostramos|discutimos|exemplificamos|"
    r"nosso\s+(?:trabalho|estudo|modelo|método|corpus|objetivo)|"
    r"nossa\s+(?:abordagem|pesquisa|proposta|análise|metodologia)|"
    r"nossos\s+(?:dados|resultados|experimentos|modelos)|"
    r"nossas\s+(?:análises|avaliações|conclusões)"
    r")\b",
    re.IGNORECASE,
)

_RE_ACADEMICO = re.compile(
    r"\b("
    r"observa-se|observou-se|verifica-se|verificou-se|nota-se|constata-se|"
    r"destaca-se|utilizou-se|realizou-se|deve-se|pode-se|trata-se|sabe-se|"
    r"considera-se|define-se|propõe-se|apresenta-se|conclui-se|percebe-se|"
    r"espera-se|busca-se|obteve-se|é\s+possível|"
    r"foi\s+\w+ad[oa]|foram\s+\w+ad[oa]s|são\s+\w+ad[oa]s|é\s+\w+ad[oa]"
    r")\b",
    re.IGNORECASE,
)

_RE_DESCRITIVO = re.compile(
    r"("
    r"\b\d+(?:[.,]\d+)?\s*%|\b(?:tabela|quadro|figura|equação|fórmula|algoritmo)\s+\d*|"
    r"\b(?:média|desvio|precisão|revocação|acurácia|f-measure|f1|total|taxa)\b|"
    r"\b(?:primeiro|segundo|terceiro|etapa|passo)\b|\([ivx]+\)|\b\d+\b.*\b\d+\b"
    r")",
    re.IGNORECASE,
)

_RE_EXAGEROS = re.compile(
    r"\b(incrível|maravilhos[oa]|péssim[oa]|absurdamente|extremamente\s+fácil|fantástic[oa]|muitíssimo)\b",
    re.IGNORECASE,
)


def segmentar_sentencas(artigos: list[dict], min_chars: int = 40, max_chars: int = 380) -> list[dict]:
    """Divide `artigo_completo` em sentenças candidatas preservando o `artigo_id`."""
    sentencas = []
    vistas: set[str] = set()
    for artigo in artigos:
        for paragrafo in artigo["artigo_completo"].splitlines():
            for trecho in re.split(r"(?<=[.!?])\s+", paragrafo.strip()):
                texto = re.sub(r"\s+", " ", trecho).strip()
                if not (min_chars <= len(texto) <= max_chars):
                    continue
                if "http://" in texto or "https://" in texto or texto.startswith(("Contexto do exemplo", "“", '"', "(")):
                    continue
                if re.match(r"^\d+\s+[A-ZÀ-Ú]", texto):
                    continue
                if not texto[0].isupper():
                    continue
                chave = texto.lower()
                if chave in vistas:
                    continue
                vistas.add(chave)
                sentencas.append({"artigo_id": artigo["id"], "texto": texto})
    return sentencas


def rotular_sentenca(texto: str) -> str | None:
    """Atribui um dos 3 estilos conforme as características linguísticas do enunciado."""
    if _RE_NARRATIVO.search(texto):
        return "Estilo Narrativo"
    if _RE_ACADEMICO.search(texto) and not _RE_EXAGEROS.search(texto):
        return "Estilo Acadêmico"
    if _RE_DESCRITIVO.search(texto) and len(texto.split()) <= 35:
        return "Estilo Descritivo"
    return None


def construir_dataset(artigos: list[dict]) -> list[dict]:
    """Extrai e rotula exemplos reais dos artigos em português nas 3 classes de estilo."""
    exemplos = []
    for item in segmentar_sentencas(artigos):
        estilo = rotular_sentenca(item["texto"])
        if estilo is not None:
            exemplos.append({
                "artigo_id": item["artigo_id"],
                "texto": item["texto"],
                "estilo": estilo,
                "label": ROTULO_PARA_ID[estilo],
            })
    return exemplos


def dividir_dataset(
    exemplos: list[dict],
    fracao_treino: float = 0.70,
    fracao_validacao: float = 0.15,
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Divisão estratificada por classe (70% treino, 15% validação, 15% teste) com seed fixa."""
    rng = random.Random(seed)
    treino, validacao, teste = [], [], []
    for estilo in ESTILOS:
        grupo = [e for e in exemplos if e["estilo"] == estilo]
        rng.shuffle(grupo)
        n = len(grupo)
        corte_tr = max(1, int(round(n * fracao_treino)))
        corte_val = max(corte_tr + 1, int(round(n * (fracao_treino + fracao_validacao))))
        treino.extend(grupo[:corte_tr])
        validacao.extend(grupo[corte_tr:corte_val])
        teste.extend(grupo[corte_val:])
    rng.shuffle(treino)
    rng.shuffle(validacao)
    rng.shuffle(teste)
    return treino, validacao, teste


def imprimir_resumo_dataset(
    treino: list[dict],
    validacao: list[dict],
    teste: list[dict],
    exemplos_por_classe: int = 2,
) -> None:
    particoes = [("Treino", treino), ("Validação", validacao), ("Teste", teste)]
    print(f"{'Classe':<22}{'Treino':>9}{'Validação':>12}{'Teste':>9}{'Total':>9}")
    for estilo in ESTILOS:
        conts = [sum(1 for e in p if e["estilo"] == estilo) for _, p in particoes]
        print(f"{estilo:<22}{conts[0]:>9}{conts[1]:>12}{conts[2]:>9}{sum(conts):>9}")
    totais = [len(p) for _, p in particoes]
    print(f"{'Total':<22}{totais[0]:>9}{totais[1]:>12}{totais[2]:>9}{sum(totais):>9}")

    todos = treino + validacao + teste
    print("\nExemplos reais extraídos do corpus STIL 2017:")
    for estilo in ESTILOS:
        print(f"\n[{estilo}]")
        amostras = [e for e in todos if e["estilo"] == estilo][:exemplos_por_classe]
        for ex in amostras:
            print(f"  - ({ex['artigo_id']}) {ex['texto']}")


def calcular_metricas(y_true: list[int], y_pred: list[int]) -> dict:
    """Mesmas métricas da PRÁTICA 4.

    Diferença: um LLM pode responder fora das 3 classes (`y_pred == -1`).
    Essas respostas contam como erro (entram no denominador da acurácia e como
    falso negativo da classe real), mas ficam fora da matriz 3×3.
    """
    n_classes = len(ESTILOS)
    matriz = [[0] * n_classes for _ in range(n_classes)]
    invalidas = [0] * n_classes
    for t, p in zip(y_true, y_pred):
        if p < 0:
            invalidas[t] += 1
        else:
            matriz[t][p] += 1

    acuracia = sum(matriz[i][i] for i in range(n_classes)) / max(1, len(y_true))
    por_classe = {}
    f1s = []
    for i, nome in enumerate(ESTILOS):
        tp = matriz[i][i]
        fp = sum(matriz[r][i] for r in range(n_classes) if r != i)
        fn = sum(matriz[i][c] for c in range(n_classes) if c != i) + invalidas[i]
        suporte = sum(matriz[i]) + invalidas[i]
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        f1s.append(f1)
        por_classe[nome] = {
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "suporte": suporte,
        }

    return {
        "acuracia": acuracia,
        "macro_f1": sum(f1s) / n_classes,
        "por_classe": por_classe,
        "matriz_confusao": matriz,
        "invalidas": sum(invalidas),
    }


def imprimir_avaliacao(metricas: dict, titulo: str = "") -> None:
    if titulo:
        print(f"== {titulo} ==")
    print(f"Acurácia      : {metricas['acuracia']:.2%}")
    print(f"Macro-F1      : {metricas['macro_f1']:.4f}")
    if "invalidas" in metricas:
        print(f"Respostas fora das 3 classes: {metricas['invalidas']}")
    print(f"\n{'Classe':<22}{'Precision':>11}{'Recall':>10}{'F1':>10}{'Suporte':>10}")
    for nome in ESTILOS:
        m = metricas["por_classe"][nome]
        print(f"{nome:<22}{m['precision']:>11.4f}{m['recall']:>10.4f}{m['f1']:>10.4f}{m['suporte']:>10}")

    print("\nMatriz de Confusão (linhas = real, colunas = predito):")
    cab = ["Acad.", "Narr.", "Descr."]
    print(f"{'':<22}" + "".join(f"{c:>10}" for c in cab))
    for nome, linha in zip(ESTILOS, metricas["matriz_confusao"]):
        print(f"{nome:<22}" + "".join(f"{v:>10}" for v in linha))
