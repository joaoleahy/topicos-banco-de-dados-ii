"""Mesmas 732 sentenças, mesma divisão e mesma ordem; só o rótulo muda para o da IA."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from ml.estilo import ROTULO_PARA_ID, construir_dataset, dividir_dataset  # noqa: E402
from ml.herdar import carregar  # noqa: E402

# Pasta com anotacao_ia/ e resultados/ (no checkout principal, ainda sem commit).
ENTRADA = Path(os.environ.get("PRATICA5_ENTRADA", RAIZ))
SAIDA = RAIZ / "resultados_ia"
SEED = 42
CONFIG = {
    "seed": SEED, "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "epocas": 5, "paciencia": 2,
    "batch_size": 8, "learning_rate": 2e-4, "weight_decay": 0.0, "max_tokens": 512,
}


def ler_jsonl(caminho: Path) -> list[dict]:
    return [json.loads(l) for l in caminho.read_text(encoding="utf-8").splitlines() if l.strip()]


def particoes() -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    """(partições com rótulo da regra, partições com rótulo da IA), alinhadas posição a posição."""
    anot = {a["texto"]: a for a in ler_jsonl(ENTRADA / "anotacao_ia" / "anotacoes.jsonl")}
    nomes = ("treino", "validacao", "teste")
    regra = dict(zip(nomes, dividir_dataset(construir_dataset(carregar(idioma="pt")), seed=SEED)))
    ia = {}
    for nome, itens in regra.items():
        ia[nome] = []
        for e in itens:
            a = anot[e["texto"]]
            assert a["estilo_regra"] == e["estilo"] and a["particao"] == nome and a["artigo_id"] == e["artigo_id"]
            ia[nome].append({**e, "estilo": a["estilo_ia"], "label": ROTULO_PARA_ID[a["estilo_ia"]],
                             "anotador": a["anotador"], "duvida": a["duvida"]})
    assert [len(regra[n]) for n in nomes] == [513, 109, 110]
    return regra, ia


def so_treino(itens: list[dict]) -> list[dict]:
    """Só os campos que o treino das regras recebeu."""
    return [{k: e[k] for k in ("artigo_id", "texto", "estilo", "label")} for e in itens]
