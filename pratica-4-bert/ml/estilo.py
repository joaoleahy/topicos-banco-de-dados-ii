"""Atividade 3 — Classificação de estilo de escrita com BERTimbau.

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
from pathlib import Path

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


def _criar_dataloader(exemplos, tokenizer, max_length, batch_size, embaralhar, seed):
    import torch
    from torch.utils.data import DataLoader

    codificados = tokenizer(
        [e["texto"] for e in exemplos],
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    rotulos = torch.tensor([e["label"] for e in exemplos], dtype=torch.long)

    itens = [
        {
            "input_ids": codificados["input_ids"][i],
            "attention_mask": codificados["attention_mask"][i],
            "labels": rotulos[i],
        }
        for i in range(len(exemplos))
    ]
    return DataLoader(
        itens,
        batch_size=batch_size,
        shuffle=embaralhar,
        generator=torch.Generator().manual_seed(seed) if embaralhar else None,
    )


def _avaliar_loss_e_preds(modelo, loader, device):
    import torch

    modelo.eval()
    soma_loss, total = 0.0, 0
    y_true, y_pred = [], []
    with torch.no_grad():
        for lote in loader:
            n = lote["labels"].size(0)
            saida = modelo(**{k: v.to(device) for k, v in lote.items()})
            soma_loss += saida.loss.item() * n
            total += n
            preds = saida.logits.argmax(dim=-1).cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(lote["labels"].tolist())
    return (soma_loss / total if total else 0.0), y_true, y_pred


def _calcular_metricas(y_true: list[int], y_pred: list[int]) -> dict:
    n_classes = len(ESTILOS)
    matriz = [[0] * n_classes for _ in range(n_classes)]
    for t, p in zip(y_true, y_pred):
        matriz[t][p] += 1

    acuracia = sum(matriz[i][i] for i in range(n_classes)) / max(1, len(y_true))
    por_classe = {}
    f1s = []
    for i, nome in enumerate(ESTILOS):
        tp = matriz[i][i]
        fp = sum(matriz[r][i] for r in range(n_classes) if r != i)
        fn = sum(matriz[i][c] for c in range(n_classes) if c != i)
        suporte = sum(matriz[i])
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
    }


def treinar_classificador(
    modelo_inicial: str | Path,
    tokenizer,
    treino: list[dict],
    validacao: list[dict],
    destino: str | Path,
    device: str,
    max_length: int = 128,
    batch_size: int = 16,
    epocas: int = 6,
    paciencia: int = 2,
    lr: float = 2e-5,
    weight_decay: float = 0.01,
    seed: int = 42,
):
    """Fine-tuna o BERTimbau como classificador de sequência nas 3 classes de estilo."""
    import torch
    from transformers import AutoModelForSequenceClassification

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    modelo = AutoModelForSequenceClassification.from_pretrained(
        str(modelo_inicial),
        num_labels=len(ESTILOS),
        id2label=ID_PARA_ROTULO,
        label2id=ROTULO_PARA_ID,
    ).to(device)

    loader_treino = _criar_dataloader(treino, tokenizer, max_length, batch_size, True, seed)
    loader_val = _criar_dataloader(validacao, tokenizer, max_length, batch_size, False, seed)
    otimizador = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=weight_decay)

    destino_path = Path(destino)
    melhor_f1 = -1.0
    melhor_epoca = 0
    sem_melhora = 0
    historico = []

    for epoca in range(1, epocas + 1):
        modelo.train()
        soma, total = 0.0, 0
        for lote in loader_treino:
            n = lote["labels"].size(0)
            otimizador.zero_grad(set_to_none=True)
            saida = modelo(**{k: v.to(device) for k, v in lote.items()})
            saida.loss.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            otimizador.step()
            soma += saida.loss.item() * n
            total += n

        loss_treino = soma / max(1, total)
        loss_val, y_true, y_pred = _avaliar_loss_e_preds(modelo, loader_val, device)
        metricas_val = _calcular_metricas(y_true, y_pred)
        historico.append({
            "epoca": epoca,
            "loss_treino": loss_treino,
            "loss_validacao": loss_val,
            "acuracia_val": metricas_val["acuracia"],
            "macro_f1_val": metricas_val["macro_f1"],
        })
        print(
            f"Época {epoca}/{epocas} — treino={loss_treino:.4f} | "
            f"val={loss_val:.4f} | acc={metricas_val['acuracia']:.2%} | "
            f"macro_f1={metricas_val['macro_f1']:.4f}"
        )

        if metricas_val["macro_f1"] > melhor_f1:
            melhor_f1 = metricas_val["macro_f1"]
            melhor_epoca = epoca
            destino_path.mkdir(parents=True, exist_ok=True)
            modelo.save_pretrained(destino_path)
            tokenizer.save_pretrained(destino_path)
            sem_melhora = 0
        else:
            sem_melhora += 1
            if sem_melhora >= paciencia:
                print(f"Parada antecipada na época {epoca}; melhor época: {melhor_epoca}.")
                break

    del otimizador, modelo
    melhor = AutoModelForSequenceClassification.from_pretrained(str(destino_path)).to(device)
    return melhor, {"historico": historico, "melhor_epoca": melhor_epoca, "melhor_macro_f1": melhor_f1}


def avaliar_classificador(modelo, tokenizer, teste: list[dict], device: str, max_length: int = 128, batch_size: int = 16) -> dict:
    loader_teste = _criar_dataloader(teste, tokenizer, max_length, batch_size, False, 42)
    loss_teste, y_true, y_pred = _avaliar_loss_e_preds(modelo, loader_teste, device)
    metricas = _calcular_metricas(y_true, y_pred)
    metricas["loss"] = loss_teste
    return metricas


def imprimir_avaliacao(metricas: dict) -> None:
    print(f"Loss no teste : {metricas['loss']:.4f}")
    print(f"Acurácia      : {metricas['acuracia']:.2%}")
    print(f"Macro-F1      : {metricas['macro_f1']:.4f}\n")
    print(f"{'Classe':<22}{'Precision':>11}{'Recall':>10}{'F1':>10}{'Suporte':>10}")
    for nome in ESTILOS:
        m = metricas["por_classe"][nome]
        print(f"{nome:<22}{m['precision']:>11.4f}{m['recall']:>10.4f}{m['f1']:>10.4f}{m['suporte']:>10}")

    print("\nMatriz de Confusão (linhas = real, colunas = predito):")
    cab = ["Acad.", "Narr.", "Descr."]
    print(f"{'':<22}" + "".join(f"{c:>10}" for c in cab))
    for nome, linha in zip(ESTILOS, metricas["matriz_confusao"]):
        print(f"{nome:<22}" + "".join(f"{v:>10}" for v in linha))


def classificar_exemplos(modelo, tokenizer, textos: list[str], device: str, max_length: int = 128) -> list[dict]:
    import torch

    modelo.eval()
    entradas = tokenizer(
        textos, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
    ).to(device)
    with torch.no_grad():
        probs = torch.softmax(modelo(**entradas).logits, dim=-1).cpu().tolist()
    resultados = []
    for texto, dist in zip(textos, probs):
        idx = max(range(len(ESTILOS)), key=lambda i: dist[i])
        resultados.append({
            "texto": texto,
            "predicao": ESTILOS[idx],
            "confianca": dist[idx],
            "probabilidades": {ESTILOS[i]: dist[i] for i in range(len(ESTILOS))},
        })
    return resultados
