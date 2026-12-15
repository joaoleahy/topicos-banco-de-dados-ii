"""LoRA treinado com rótulos de IA, no Modal.

Executa as MESMAS funções de `ml/nuvem.py` (treinar e classificar), sem copiar o código.
Dentro do container, só os caminhos de saída e o nome no Ollama mudam (sufixo `-ia`).
Assim o modelo das regras, o base e o ajuste completo ficam intactos no volume.
"""

from __future__ import annotations

import modal

from ml import nuvem

DADOS = nuvem.DADOS
DIR_ADAPTER_IA = f"{DADOS}/modelos/qwen35-2b-estilo-ia-lora"
DIR_AJUSTADO_IA = f"{DADOS}/modelos/qwen35-2b-estilo-ia"
GGUF_IA = f"{DADOS}/gguf/qwen35-2b-estilo-ia-q8_0.gguf"
NOME_OLLAMA_IA = "qwen35-2b-estilo-ia"
OLLAMA_IA = f"{DADOS}/ollama-ia"  # armazenamento próprio: o do modelo das regras não é tocado
DIR_REGISTRO = f"{DADOS}/resultados-ia"
SAIDAS_IA = (DIR_ADAPTER_IA, DIR_AJUSTADO_IA, GGUF_IA, OLLAMA_IA, DIR_REGISTRO)

app = modal.App("pratica-5-qwen-estilo-ia", image=nuvem.imagem)


def _apontar_para_ia() -> None:
    """Troca as saídas no módulo `ml.nuvem` deste container."""
    import os

    originais = {nuvem.DIR_BASE, nuvem.DIR_ADAPTER, nuvem.DIR_AJUSTADO, *nuvem.GGUF.values()}
    if originais & set(SAIDAS_IA):
        raise RuntimeError("um caminho -ia coincide com um caminho original")
    nuvem.DIR_ADAPTER = DIR_ADAPTER_IA
    nuvem.DIR_AJUSTADO = DIR_AJUSTADO_IA
    nuvem.GGUF = {"ajustado": GGUF_IA}
    nuvem.NOME_OLLAMA = {"ajustado": NOME_OLLAMA_IA}
    os.environ["OLLAMA_MODELS"] = OLLAMA_IA


def _registrar(nome: str, dado: dict) -> None:
    import json
    from pathlib import Path

    pasta = Path(DIR_REGISTRO)
    pasta.mkdir(parents=True, exist_ok=True)
    with (pasta / nome).open("a", encoding="utf-8") as f:
        f.write(json.dumps(dado, ensure_ascii=False) + "\n")
    nuvem.volume.commit()


@app.function(volumes={DADOS: nuvem.volume}, timeout=60 * 30, cpu=4)
def inventario() -> dict:
    """sha256 de todos os arquivos do volume que não são saída deste experimento (exceto cache HF)."""
    import hashlib
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    nuvem.volume.reload()
    arquivos = [
        p for sub in ("modelos", "gguf", "ollama") for p in sorted(Path(DADOS, sub).rglob("*"))
        if p.is_file() and not any(p.is_relative_to(s) for s in SAIDAS_IA)
    ]

    def resumo(p: Path) -> str:
        with p.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    with ThreadPoolExecutor(4) as ex:
        somas = list(ex.map(resumo, arquivos))
    return {
        "arquivos": {str(p): s for p, s in zip(arquivos, somas)},
        "saidas_ia_existentes": [s for s in SAIDAS_IA if Path(s).exists()],
    }


@app.function(gpu=nuvem.GPU, volumes={DADOS: nuvem.volume}, timeout=60 * 60)
def treinar_ia(treino: list[dict], validacao: list[dict], config: dict) -> dict:
    import time
    from importlib.metadata import version

    import torch

    inicio = time.time()
    _registrar("execucoes.jsonl", {"evento": "inicio_treino", "quando": inicio})
    _apontar_para_ia()
    saida = nuvem.treinar.local(treino, validacao, config)
    saida["segundos_funcao"] = time.time() - inicio
    saida["gpu"] = torch.cuda.get_device_name(0)
    saida["versoes"] = {p: version(p) for p in ("torch", "transformers", "peft", "accelerate", "numpy")}
    _registrar("execucoes.jsonl", {"evento": "fim_treino", "quando": time.time(), "saida": saida})
    return saida


@app.function(gpu=nuvem.GPU, volumes={DADOS: nuvem.volume}, timeout=60 * 30)
def classificar_ia(textos: list[str]) -> dict:
    import time

    inicio = time.time()
    _apontar_para_ia()
    saida = nuvem.classificar.local(textos, "ajustado")
    saida["segundos_funcao"] = time.time() - inicio
    return saida
