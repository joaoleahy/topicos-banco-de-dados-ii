"""Prepara o Google Colab para rodar, sem Modal, as mesmas etapas de `ml/nuvem.py`.

Instala o que a imagem do Modal já traz: transformers, PEFT, llama.cpp e Ollama.
O PyTorch é o do próprio Colab.

A variável PRATICA5_DADOS precisa estar definida antes de importar este módulo:
ela diz a `ml/nuvem.py` onde guardar os pesos e que a execução é local.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from ml.nuvem import DADOS, LLAMA_CPP, LLAMA_CPP_COMMIT, PACOTES


def _rodar(comando: str) -> None:
    subprocess.run(["bash", "-o", "pipefail", "-ec", comando], check=True)


def preparar() -> None:
    """Instala as dependências; pode ser executada de novo sem repetir os downloads."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Sem GPU. No Colab: Ambiente de execução > Alterar o tipo de ambiente de "
            "execução > GPU T4. Depois execute o notebook desde o início."
        )
    print("GPU:", torch.cuda.get_device_name(0))

    Path(DADOS).mkdir(parents=True, exist_ok=True)
    pip = [sys.executable, "-m", "pip"]
    # O PEFT recusa a versão antiga do torchao que vem no Colab. Não usamos o torchao.
    subprocess.run([*pip, "uninstall", "-q", "-y", "torchao"], check=True)
    subprocess.run([*pip, "install", "-q", *PACOTES], check=True)

    if not Path(LLAMA_CPP, "convert_hf_to_gguf.py").is_file():
        _rodar(
            f"mkdir -p {LLAMA_CPP} && cd {LLAMA_CPP} && git init -q"
            " && (git remote add origin https://github.com/ggml-org/llama.cpp || true)"
            f" && git fetch -q --depth 1 origin {LLAMA_CPP_COMMIT} && git checkout -q FETCH_HEAD"
        )
    subprocess.run([*pip, "install", "-q", f"{LLAMA_CPP}/gguf-py"], check=True)

    if shutil.which("ollama") is None:
        # pciutils: o instalador do Ollama usa o lspci para achar a GPU.
        _rodar("apt-get -qq update && apt-get -qq install -y curl zstd pciutils > /dev/null")
        _rodar("curl -fsSL https://ollama.com/install.sh | sh")
    print("Colab pronto.")
