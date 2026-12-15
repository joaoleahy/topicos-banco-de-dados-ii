"""Ajuste completo com rótulos de IA: mesmas funções de `ml/nuvem_completo.py`, saídas `-completo-ia`."""

from __future__ import annotations

import modal

from ml import nuvem, nuvem_completo

DADOS = nuvem.DADOS
DIR_BUSCA_IA = f"{DADOS}/modelos/qwen35-2b-estilo-completo-ia-busca"
DIR_FP32_IA = f"{DADOS}/modelos/qwen35-2b-estilo-completo-ia-fp32"
DIR_COMPLETO_IA = f"{DADOS}/modelos/qwen35-2b-estilo-completo-ia"
GGUF_IA = f"{DADOS}/gguf/qwen35-2b-estilo-completo-ia-q8_0.gguf"
OLLAMA_IA = f"{DADOS}/ollama-completo-ia"  # diferente do LoRA-IA e do original
NOME_IA = "qwen35-2b-estilo-completo-ia"
DIR_REGISTRO = f"{DADOS}/resultados-completo-ia"

app = modal.App("pratica-5-qwen-estilo-completo-ia", image=nuvem.imagem)


def _apontar_para_ia() -> None:
    import os

    nuvem_completo.DIR_BUSCA = DIR_BUSCA_IA
    nuvem_completo.DIR_COMPLETO_FP32 = DIR_FP32_IA
    nuvem_completo.DIR_COMPLETO = DIR_COMPLETO_IA
    # "ajustado" fica só para leitura: finalizar_completo mede o tamanho do GGUF original.
    gguf = {"ajustado": f"{DADOS}/gguf/qwen35-2b-estilo-q8_0.gguf", "completo": GGUF_IA}
    nuvem.GGUF = nuvem_completo.GGUF = gguf
    nuvem.NOME_OLLAMA = {"completo": NOME_IA}
    os.environ["OLLAMA_MODELS"] = OLLAMA_IA
    # finalizar_completo apaga DIR_BUSCA: só pode ser o do experimento de IA.
    assert nuvem_completo._dir_candidato(1e-5) == f"{DIR_BUSCA_IA}/lr-1e-05"
    assert nuvem_completo.DIR_BUSCA.endswith("-completo-ia-busca")


@app.function(gpu=nuvem.GPU, volumes={DADOS: nuvem.volume}, timeout=60 * 45)
def treinar_completo_ia(treino: list[dict], validacao: list[dict], config: dict) -> dict:
    import json
    import time
    from pathlib import Path

    inicio = time.time()
    _apontar_para_ia()
    saida = nuvem_completo.treinar_completo.local(treino, validacao, config)
    saida["segundos_funcao"] = time.time() - inicio
    pasta = Path(DIR_REGISTRO)
    pasta.mkdir(parents=True, exist_ok=True)
    (pasta / f"lr-{config['learning_rate']:.0e}.json").write_text(json.dumps(saida), encoding="utf-8")
    nuvem.volume.commit()
    return saida


@app.function(gpu=nuvem.GPU, volumes={DADOS: nuvem.volume}, timeout=60 * 30)
def finalizar_completo_ia(validacao: list[dict], config: dict) -> dict:
    import time

    inicio = time.time()
    _apontar_para_ia()
    saida = nuvem_completo.finalizar_completo.local(validacao, config)
    saida["segundos_funcao"] = time.time() - inicio
    return saida


@app.function(gpu=nuvem.GPU, volumes={DADOS: nuvem.volume}, timeout=60 * 30)
def classificar_completo_ia(textos: list[str]) -> dict:
    import time

    inicio = time.time()
    _apontar_para_ia()
    saida = nuvem.classificar.local(textos, "completo")
    saida["segundos_funcao"] = time.time() - inicio
    return saida
