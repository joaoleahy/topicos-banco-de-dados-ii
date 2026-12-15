"""Ajuste completo com rótulos de IA: busca de lr (3 em paralelo), finalização e teste.

    PRATICA5_ENTRADA=<pasta> .venv/bin/python experimento_ia/rodar_completo.py

Etapa com resultado já gravado em resultados_ia/ não é repetida.
"""

from __future__ import annotations

import json

from dados import CONFIG, SAIDA, particoes, so_treino

import modal  # noqa: E402

from ml.nuvem_completo_ia import app, classificar_completo_ia, finalizar_completo_ia, treinar_completo_ia  # noqa: E402

LEARNING_RATES = (1e-5, 2e-5, 5e-5)
BASE = {k: v for k, v in CONFIG.items() if not k.startswith("lora_") and k != "learning_rate"}


def etapa(nome: str, executar):
    destino = SAIDA / nome
    if destino.exists():
        return json.loads(destino.read_text(encoding="utf-8"))
    dado = executar()
    destino.write_text(json.dumps(dado, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Gravado:", destino, flush=True)
    return dado


_, ia = particoes()
treino, validacao = so_treino(ia["treino"]), so_treino(ia["validacao"])
configs = [{**BASE, "learning_rate": lr} for lr in LEARNING_RATES]
with modal.enable_output(), app.run():
    busca = etapa("completo_busca.json", lambda: list(
        treinar_completo_ia.starmap([(treino, validacao, c) for c in configs])))
    escolhida = min(busca, key=lambda r: r["melhor_loss_validacao"])["config"]
    print("Escolhida pela validação:", escolhida, flush=True)
    etapa("completo_finalizacao.json", lambda: {
        "config": escolhida, **finalizar_completo_ia.remote(validacao, escolhida)})
    etapa("completo_saida_ollama.json", lambda: classificar_completo_ia.remote([e["texto"] for e in ia["teste"]]))
