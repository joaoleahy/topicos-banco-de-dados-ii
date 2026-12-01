"""Snapshot em português, preservando o texto para o tokenizador do BERT."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from ml import herdar

ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT_PT = ROOT / "corpus" / "stil2017-pt.jsonl"


def gerar_snapshot() -> Path:
    """Garante o snapshot principal via ml/herdar.py (com fallback legado stil2017-pt.jsonl)."""
    if herdar.SNAPSHOT.exists():
        return herdar.SNAPSHOT
    if SNAPSHOT_PT.exists():
        return SNAPSHOT_PT
    return herdar.run()


def carregar() -> list[dict]:
    if herdar.SNAPSHOT.exists():
        return herdar.carregar(idioma="pt")
    return [
        json.loads(linha)
        for linha in gerar_snapshot().read_text(encoding="utf-8").splitlines()
        if linha.strip()
    ]


def frequencias(artigos: list[dict], classe: str) -> Counter:
    """Conta formas em minúsculas; VERB exclui AUX, como na Prática 3."""
    contagem = Counter()
    for artigo in artigos:
        for marcado in artigo["pos_tagger"]:
            tag, palavra = marcado.split("_", 1)
            if tag == classe:
                contagem[palavra.lower()] += 1
    return contagem


def palavras_alvo(artigos: list[dict]) -> dict[str, str]:
    return {
        "a) palavra indicada": "modelos",
        "b) palavra indicada": "linguagem",
        "c) substantivo mais frequente": frequencias(artigos, "NOUN").most_common(1)[0][0],
        "d) verbo mais frequente": frequencias(artigos, "VERB").most_common(1)[0][0],
    }


if __name__ == "__main__":
    artigos = carregar()
    print(f"Corpus: {len(artigos)} artigos em português")
    for item, palavra in palavras_alvo(artigos).items():
        print(f"{item}: {palavra}")
