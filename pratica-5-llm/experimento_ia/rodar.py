"""Treina e classifica no Modal. Uso, em pratica-5-llm/:

    PRATICA5_ENTRADA=<pasta com anotacao_ia/ e resultados/> .venv/bin/python experimento_ia/rodar.py verificar|treinar|classificar|conferir
"""

from __future__ import annotations

import json
import sys
from collections import Counter

from dados import CONFIG, ENTRADA, SAIDA, ler_jsonl, particoes, so_treino

import modal  # noqa: E402

from ml.nuvem_ia import app, classificar_ia, inventario, treinar_ia  # noqa: E402


def gravar(nome: str, dado: dict) -> None:
    SAIDA.mkdir(exist_ok=True)
    (SAIDA / nome).write_text(json.dumps(dado, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(comando: str) -> None:
    regra, ia = particoes()
    antigas = ler_jsonl(ENTRADA / "resultados" / "predicoes.jsonl")
    assert [p["texto"] for p in antigas] == [e["texto"] for e in regra["teste"]]
    assert [p["estilo"] for p in antigas] == [e["estilo"] for e in regra["teste"]]
    assert json.loads((ENTRADA / "resultados" / "metricas.json").read_text())["config"] == CONFIG
    for nome in regra:
        print(nome, len(ia[nome]), dict(Counter(e["estilo"] for e in ia[nome])))

    with modal.enable_output(), app.run():
        if comando == "verificar":
            inv = inventario.remote()
            gravar("volume_antes.json", inv)
            print(len(inv["arquivos"]), "arquivos; saídas -ia já existentes:", inv["saidas_ia_existentes"])
        elif comando == "treinar":
            antes = json.loads((SAIDA / "volume_antes.json").read_text())
            assert not antes["saidas_ia_existentes"]
            saida = treinar_ia.remote(so_treino(ia["treino"]), so_treino(ia["validacao"]), CONFIG)
            gravar("treino.json", saida)
            print(json.dumps(saida, indent=2))
        elif comando == "classificar":
            saida = classificar_ia.remote([e["texto"] for e in ia["teste"]])
            gravar("saida_ollama.json", saida)
            print(saida["versao_ollama"], saida["segundos_funcao"], Counter(saida["respostas"]))
        elif comando == "conferir":
            antes = json.loads((SAIDA / "volume_antes.json").read_text())["arquivos"]
            depois = inventario.remote()["arquivos"]
            gravar("volume_depois.json", {
                "arquivos_antes": len(antes),
                "alterados": [k for k in antes if k in depois and depois[k] != antes[k]],
                "apagados": [k for k in antes if k not in depois],
                "novos": [k for k in depois if k not in antes],
            })
            print((SAIDA / "volume_depois.json").read_text())
        else:
            sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
