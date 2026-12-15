"""Etapa remota no Modal: LoRA no Qwen 3.5 2B, GGUF e inferência via Ollama.

O Ollama só executa modelos; ele não treina. Por isso o pipeline é:

    1. preparar_base  — salva o Qwen 3.5 2B (só texto) e converte para GGUF.
    2. treinar        — LoRA (transformers + PEFT), funde o adapter, converte para GGUF.
    3. classificar    — importa o GGUF no Ollama (`ollama create`) e classifica as
                        sentenças pela API HTTP do Ollama.

Tudo roda em GPU no Modal. Os pesos, os GGUF e os modelos do Ollama ficam no
volume `pratica-5-qwen`; só os resultados (dicts/listas) voltam para a máquina local.

No Google Colab as mesmas funções rodam na GPU do próprio Colab, sem Modal. Isso
acontece quando a variável de ambiente PRATICA5_DADOS está definida: ela indica a
pasta dos pesos (ver `ml/colab.py`).

Uso pelo notebook, nos dois casos:

    from ml.nuvem import executar, preparar_base, treinar, classificar
    executar(preparar_base)
"""

from __future__ import annotations

import os

import modal

MODELO_HF = "Qwen/Qwen3.5-2B"
LLAMA_CPP_COMMIT = "0bc838c75ca2daedab8791077f954a0b8eff0c15"
LLAMA_CPP = "/opt/llama.cpp"
GPU = "L40S"
PACOTES = [
    "transformers==5.27.0",
    "peft==0.22.0",
    "accelerate",
    "sentencepiece",
    "protobuf",
    "numpy",
    "requests",
]

LOCAL = "PRATICA5_DADOS" in os.environ  # True no Colab; nunca no container do Modal
DADOS = os.environ.get("PRATICA5_DADOS", "/dados")
DIR_BASE = f"{DADOS}/modelos/qwen35-2b-base"
DIR_ADAPTER = f"{DADOS}/modelos/qwen35-2b-estilo-lora"
DIR_AJUSTADO = f"{DADOS}/modelos/qwen35-2b-estilo"
GGUF = {
    "base": f"{DADOS}/gguf/qwen35-2b-base-q8_0.gguf",
    "ajustado": f"{DADOS}/gguf/qwen35-2b-estilo-q8_0.gguf",
}
NOME_OLLAMA = {"base": "qwen35-2b-base", "ajustado": "qwen35-2b-estilo"}

volume = modal.Volume.from_name("pratica-5-qwen", create_if_missing=True)

imagem = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl", "ca-certificates", "zstd")
    .pip_install("torch==2.15.0", *PACOTES)
    .run_commands(
        f"mkdir -p {LLAMA_CPP} && cd {LLAMA_CPP} && git init -q"
        " && git remote add origin https://github.com/ggml-org/llama.cpp"
        f" && git fetch -q --depth 1 origin {LLAMA_CPP_COMMIT} && git checkout -q FETCH_HEAD",
        f"pip install {LLAMA_CPP}/gguf-py",
        "curl -fsSL https://ollama.com/install.sh | sh",
    )
    .env({"HF_HOME": f"{DADOS}/hf", "OLLAMA_MODELS": f"{DADOS}/ollama"})
    .add_local_python_source("ml")
)

app = modal.App("pratica-5-qwen-estilo", image=imagem)


def executar(funcao, *args):
    """Roda uma das etapas abaixo: no Modal ou, no Colab, neste mesmo processo."""
    if not LOCAL:
        with modal.enable_output(), app.run():
            return funcao.remote(*args)

    import gc
    import warnings

    import torch

    # O Modal avisa que o volume não está montado; aqui ele não é usado.
    warnings.filterwarnings("ignore", message=".*executing locally.*")
    try:
        return funcao.local(*args)
    finally:
        # As etapas dividem a mesma GPU: libera a memória para a próxima (e para o Ollama).
        gc.collect()
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Auxiliares (executam dentro do container ou no Colab)
# ---------------------------------------------------------------------------

def _gravar_volume() -> None:
    if not LOCAL:
        volume.commit()


def _prompt(tokenizer, texto: str) -> str:
    """Prompt no formato de chat do Qwen, com o modo de raciocínio desligado."""
    from ml.prompt import mensagens

    return tokenizer.apply_chat_template(
        mensagens(texto), tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def _converter_gguf(origem: str, destino: str) -> None:
    import subprocess
    import sys
    from pathlib import Path

    Path(destino).parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable, f"{LLAMA_CPP}/convert_hf_to_gguf.py", origem,
            "--outfile", destino, "--outtype", "q8_0",
        ],
        check=True,
    )


def _salvar_base(destino: str) -> None:
    """Salva só o modelo de texto (Qwen3_5ForCausalLM) e o tokenizador."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODELO_HF)
    modelo = AutoModelForCausalLM.from_pretrained(MODELO_HF, dtype=torch.bfloat16)
    modelo.save_pretrained(destino)
    tokenizer.save_pretrained(destino)


# ---------------------------------------------------------------------------
# 1. Modelo base em GGUF (referência zero-shot)
# ---------------------------------------------------------------------------

@app.function(gpu=GPU, volumes={DADOS: volume}, timeout=60 * 30)
def preparar_base(forcar: bool = False) -> str:
    from pathlib import Path

    if Path(GGUF["base"]).exists() and not forcar:
        return GGUF["base"]
    _salvar_base(DIR_BASE)
    _converter_gguf(DIR_BASE, GGUF["base"])
    _gravar_volume()
    return GGUF["base"]


# ---------------------------------------------------------------------------
# 2. Fine-tuning LoRA
# ---------------------------------------------------------------------------

def _codificar(tokenizer, exemplos: list[dict], max_tokens: int) -> list[dict]:
    """Prompt + resposta; a perda é calculada só nos tokens da resposta."""
    fim = tokenizer.convert_tokens_to_ids("<|im_end|>")
    itens = []
    for e in exemplos:
        ids_prompt = tokenizer(_prompt(tokenizer, e["texto"]), add_special_tokens=False)["input_ids"]
        ids_resposta = tokenizer(e["estilo"], add_special_tokens=False)["input_ids"] + [fim]
        ids = (ids_prompt + ids_resposta)[-max_tokens:]
        rotulos = ([-100] * len(ids_prompt) + ids_resposta)[-max_tokens:]
        itens.append({"input_ids": ids, "labels": rotulos})
    return itens


def _lotes(itens: list[dict], tamanho: int, pad_id: int, embaralhar: bool, gerador):
    import torch

    ordem = torch.randperm(len(itens), generator=gerador).tolist() if embaralhar else range(len(itens))
    ordem = list(ordem)
    for i in range(0, len(ordem), tamanho):
        lote = [itens[j] for j in ordem[i:i + tamanho]]
        maior = max(len(x["input_ids"]) for x in lote)
        ids = [x["input_ids"] + [pad_id] * (maior - len(x["input_ids"])) for x in lote]
        rot = [x["labels"] + [-100] * (maior - len(x["labels"])) for x in lote]
        mask = [[1] * len(x["input_ids"]) + [0] * (maior - len(x["input_ids"])) for x in lote]
        yield {
            "input_ids": torch.tensor(ids),
            "labels": torch.tensor(rot),
            "attention_mask": torch.tensor(mask),
        }


def _perda(modelo, lote: dict):
    """Perda nos tokens da resposta.

    No Colab, calcula a saída só a partir da resposta. O valor é o mesmo, porque o
    prompt não entra na perda, e a memória cabe em uma GPU T4 (16 GB).
    """
    if not LOCAL:
        return modelo(**lote).loss
    rotulos = lote["labels"]
    primeiro = int((rotulos != -100).any(dim=0).nonzero()[0])
    manter = rotulos.shape[1] - max(0, primeiro - 1)  # o token anterior prevê o primeiro da resposta
    return modelo(
        input_ids=lote["input_ids"], attention_mask=lote["attention_mask"],
        labels=rotulos[:, -manter:], logits_to_keep=manter,
    ).loss


@app.function(gpu=GPU, volumes={DADOS: volume}, timeout=60 * 60)
def treinar(treino: list[dict], validacao: list[dict], config: dict) -> dict:
    """Treina o LoRA, escolhe a época pela perda de validação e gera o GGUF ajustado."""
    import math
    import random
    import time

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

    seed = config["seed"]
    random.seed(seed)
    torch.manual_seed(seed)
    gerador = torch.Generator().manual_seed(seed)

    tokenizer = AutoTokenizer.from_pretrained(MODELO_HF)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    base = AutoModelForCausalLM.from_pretrained(MODELO_HF, dtype=torch.bfloat16).to("cuda")

    lora = LoraConfig(
        r=config["lora_r"],
        lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"],
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    modelo = get_peft_model(base, lora)
    if LOCAL:
        # Na T4 (16 GB) as ativações do lote não cabem: guarda só a entrada de cada
        # camada e recalcula o resto no backward. Mais lento, com os mesmos gradientes.
        modelo.gradient_checkpointing_enable({"use_reentrant": False})
    treinaveis = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    total = sum(p.numel() for p in modelo.parameters())
    print(f"Parâmetros treináveis: {treinaveis:,} de {total:,} ({treinaveis / total:.2%})")

    itens_treino = _codificar(tokenizer, treino, config["max_tokens"])
    itens_val = _codificar(tokenizer, validacao, config["max_tokens"])

    otimizador = torch.optim.AdamW(
        [p for p in modelo.parameters() if p.requires_grad],
        lr=config["learning_rate"], weight_decay=config["weight_decay"],
    )
    passos = config["epocas"] * math.ceil(len(itens_treino) / config["batch_size"])
    agendador = get_linear_schedule_with_warmup(otimizador, int(0.1 * passos), passos)

    def perda_validacao() -> float:
        modelo.eval()
        soma, n = 0.0, 0
        with torch.no_grad():
            for lote in _lotes(itens_val, config["batch_size"], pad_id, False, None):
                lote = {k: v.to("cuda") for k, v in lote.items()}
                alvos = int((lote["labels"][:, 1:] != -100).sum())
                soma += _perda(modelo, lote).item() * alvos
                n += alvos
        return soma / max(1, n)

    historico = [{"epoca": 0, "loss_treino": None, "loss_validacao": perda_validacao()}]
    print(f"Época 0 — validação={historico[0]['loss_validacao']:.4f}")
    melhor, melhor_epoca, espera = math.inf, 0, 0
    inicio = time.time()

    for epoca in range(1, config["epocas"] + 1):
        modelo.train()
        soma, n = 0.0, 0
        for lote in _lotes(itens_treino, config["batch_size"], pad_id, True, gerador):
            lote = {k: v.to("cuda") for k, v in lote.items()}
            perda = _perda(modelo, lote)
            perda.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            otimizador.step()
            agendador.step()
            otimizador.zero_grad()
            soma += perda.item()
            n += 1
        linha = {"epoca": epoca, "loss_treino": soma / n, "loss_validacao": perda_validacao()}
        historico.append(linha)
        print(f"Época {epoca} — treino={linha['loss_treino']:.4f} | validação={linha['loss_validacao']:.4f}")

        if linha["loss_validacao"] < melhor:
            melhor, melhor_epoca, espera = linha["loss_validacao"], epoca, 0
            modelo.save_pretrained(DIR_ADAPTER)
        else:
            espera += 1
            if espera >= config["paciencia"]:
                print("Early stopping.")
                break

    duracao = time.time() - inicio

    # Funde o melhor adapter no modelo base e gera o GGUF para o Ollama.
    del modelo, base
    torch.cuda.empty_cache()
    base = AutoModelForCausalLM.from_pretrained(MODELO_HF, dtype=torch.bfloat16)
    fundido = PeftModel.from_pretrained(base, DIR_ADAPTER).merge_and_unload()
    fundido.save_pretrained(DIR_AJUSTADO)
    tokenizer.save_pretrained(DIR_AJUSTADO)
    _converter_gguf(DIR_AJUSTADO, GGUF["ajustado"])
    _gravar_volume()

    return {
        "historico": historico,
        "melhor_epoca": melhor_epoca,
        "melhor_loss_validacao": melhor,
        "parametros_treinaveis": treinaveis,
        "parametros_totais": total,
        "segundos_treino": duracao,
        "gguf": GGUF["ajustado"],
    }


# ---------------------------------------------------------------------------
# 3. Inferência via Ollama
# ---------------------------------------------------------------------------

def _subir_ollama():
    import subprocess
    import time
    from pathlib import Path

    import requests

    env = os.environ.copy()
    if LOCAL:
        cuda_dirs = [d for d in ("/usr/lib64-nvidia", "/usr/local/cuda/lib64") if Path(d).is_dir()]
        if cuda_dirs:
            atual = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = ":".join(cuda_dirs + ([atual] if atual else []))

    log = open("/tmp/ollama.log", "w")
    processo = subprocess.Popen(["ollama", "serve"], stdout=log, stderr=subprocess.STDOUT, env=env)
    for _ in range(60):
        try:
            requests.get("http://127.0.0.1:11434/api/version", timeout=1).raise_for_status()
            return processo
        except Exception:
            time.sleep(1)
    raise RuntimeError("Ollama não respondeu em 60 s")


def _criar_modelo_ollama(variante: str) -> str:
    import subprocess
    import tempfile
    from pathlib import Path

    nome = NOME_OLLAMA[variante]
    with tempfile.TemporaryDirectory() as pasta:
        modelfile = Path(pasta) / "Modelfile"
        modelfile.write_text(
            f"FROM {GGUF[variante]}\n"
            "PARAMETER temperature 0\n"
            "PARAMETER num_ctx 512\n"
            "PARAMETER num_predict 16\n"
            'PARAMETER stop "<|im_end|>"\n'
        )
        subprocess.run(["ollama", "create", nome, "-f", str(modelfile)], check=True, capture_output=True)
    return nome


@app.function(gpu=GPU, volumes={DADOS: volume}, timeout=60 * 30)
def classificar(textos: list[str], variante: str) -> dict:
    """Envia cada sentença ao Ollama e devolve as respostas em texto.

    Usamos `raw: true` com o prompt já formatado pelo tokenizador do Qwen. Assim o
    texto que o Ollama recebe é idêntico ao usado no treino.
    """
    import time

    import requests
    from transformers import AutoTokenizer

    if variante not in GGUF:
        raise ValueError(f"variante deve ser uma de {list(GGUF)}")
    if not LOCAL:
        volume.reload()
    tokenizer = AutoTokenizer.from_pretrained(MODELO_HF)
    processo = _subir_ollama()
    try:
        nome = _criar_modelo_ollama(variante)
        versao = requests.get("http://127.0.0.1:11434/api/version").json()["version"]

        # Warm-up: força o carregamento do GGUF na VRAM antes do loop de inferência.
        requests.post(
            "http://127.0.0.1:11434/api/generate",
            json={
                "model": nome,
                "prompt": "ok",
                "raw": True,
                "stream": False,
                "options": {"temperature": 0, "num_ctx": 512, "num_predict": 1},
            },
            timeout=300,
        ).raise_for_status()

        respostas = []
        inicio = time.time()
        for texto in textos:
            r = requests.post(
                "http://127.0.0.1:11434/api/generate",
                json={
                    "model": nome,
                    "prompt": _prompt(tokenizer, texto),
                    "raw": True,
                    "stream": False,
                    "options": {
                        "temperature": 0,
                        "num_ctx": 512,
                        "num_predict": 16,
                        "stop": ["<|im_end|>"],
                    },
                },
                timeout=300,
            )
            r.raise_for_status()
            respostas.append(r.json()["response"].strip())
        duracao = time.time() - inicio
        em_execucao = requests.get("http://127.0.0.1:11434/api/ps").json()["models"]
    finally:
        processo.terminate()
    return {
        "modelo_ollama": nome,
        "versao_ollama": versao,
        "respostas": respostas,
        "segundos": duracao,
        "ollama_ps": em_execucao,
    }