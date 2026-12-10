"""Etapa 1 — Herdar o corpus da PRÁTICA 1.

Snapshot versionado com os 31 artigos (22 em português e 9 em inglês):

    corpus/stil2017.jsonl

Campos: id, titulo, idioma, artigo_completo, pos_tagger.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ORIGEM = ROOT.parent / "pratica-1-stil" / "corpus" / "json"
SNAPSHOT = ROOT / "corpus" / "stil2017.jsonl"
CAMPOS = ("titulo", "idioma", "artigo_completo", "pos_tagger")


def run(force: bool = False) -> Path:
    if SNAPSHOT.exists() and not force:
        return SNAPSHOT
    arquivos = sorted(ORIGEM.glob("article_*.json"))
    if not arquivos:
        raise FileNotFoundError(f"snapshot ausente e PRÁTICA 1 não encontrada em {ORIGEM}")
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    with SNAPSHOT.open("w", encoding="utf-8") as f:
        for p in arquivos:
            d = json.loads(p.read_text(encoding="utf-8"))
            linha = {"id": p.stem, **{c: d[c] for c in CAMPOS}}
            f.write(json.dumps(linha, ensure_ascii=False) + "\n")
    return SNAPSHOT


def carregar(idioma: str | None = None) -> list[dict]:
    run()
    artigos = [json.loads(l) for l in SNAPSHOT.read_text(encoding="utf-8").splitlines() if l.strip()]
    if idioma:
        artigos = [a for a in artigos if a["idioma"] == idioma]
    return artigos


if __name__ == "__main__":
    print(run(force="--force" in sys.argv))
