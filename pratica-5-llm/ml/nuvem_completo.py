"""Ajuste fino completo (todos os pesos, sem LoRA) do Qwen 3.5 2B no Modal.

Serve para comparar com o LoRA de `ml/nuvem.py`. Dados, prompt, lotes, perda,
early stopping, conversão GGUF e avaliação são os mesmos; as funções de
`ml/nuvem.py` são reutilizadas. O que muda:

- todos os parâmetros do modelo de texto são treináveis;
- pesos e otimizador em float32, com autocast bf16 (em bf16 puro, atualizações
  pequenas se perdem no arredondamento);
- learning rate menor, escolhido pela perda de validação.

Cada learning rate grava um candidato em `DIR_BUSCA`. `finalizar_completo` promove
o escolhido a `DIR_COMPLETO_FP32`, gera a cópia bf16 e o GGUF, e apaga `DIR_BUSCA`.
Nenhum artefato do LoRA ou do modelo base é alterado.
"""

from __future__ import annotations

from ml.nuvem import (
    DADOS, GGUF, GPU, MODELO_HF, _codificar, _converter_gguf, _lotes, app, volume,
)

DIR_BUSCA = f"{DADOS}/modelos/qwen35-2b-estilo-completo-busca"
DIR_COMPLETO_FP32 = f"{DADOS}/modelos/qwen35-2b-estilo-completo-fp32"
DIR_COMPLETO = f"{DADOS}/modelos/qwen35-2b-estilo-completo"


def _dir_candidato(lr: float) -> str:
    return f"{DIR_BUSCA}/lr-{lr:.0e}"


def _bytes(caminho: str) -> int:
    from pathlib import Path

    p = Path(caminho)
    return p.stat().st_size if p.is_file() else sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def _perda_validacao(modelo, itens: list[dict], tamanho_lote: int, pad_id: int, autocast: bool) -> float:
    """Mesma conta de `treinar`: média por token de resposta."""
    import torch

    modelo.eval()
    soma, n = 0.0, 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        for lote in _lotes(itens, tamanho_lote, pad_id, False, None):
            lote = {k: v.to("cuda") for k, v in lote.items()}
            alvos = int((lote["labels"][:, 1:] != -100).sum())
            soma += modelo(**lote).loss.item() * alvos
            n += alvos
    return soma / max(1, n)


@app.function(gpu=GPU, volumes={DADOS: volume}, timeout=60 * 45)
def treinar_completo(
    treino: list[dict], validacao: list[dict], config: dict, max_passos: int | None = None,
) -> dict:
    """Treina todos os pesos com um learning rate e guarda a melhor época.

    Com `max_passos`, faz só um teste de memória e velocidade nas sentenças mais
    longas do treino, sem gravar nada no volume.
    """
    import math
    import random
    import shutil
    import time
    from pathlib import Path

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

    destino = _dir_candidato(config["learning_rate"])
    if max_passos is None and Path(destino).exists():
        raise FileExistsError(destino)

    seed = config["seed"]
    random.seed(seed)
    torch.manual_seed(seed)
    gerador = torch.Generator().manual_seed(seed)

    tokenizer = AutoTokenizer.from_pretrained(MODELO_HF)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    modelo = AutoModelForCausalLM.from_pretrained(MODELO_HF, dtype=torch.float32).to("cuda")
    modelo.requires_grad_(True)
    parametros = list(modelo.parameters())
    treinaveis = sum(p.numel() for p in parametros if p.requires_grad)
    total = sum(p.numel() for p in parametros)
    tipos = sorted({str(p.dtype) for p in parametros})
    print(f"{type(modelo).__name__}: {treinaveis:,} treináveis de {total:,}; tipos {tipos}")

    itens_treino = _codificar(tokenizer, treino, config["max_tokens"])
    itens_val = _codificar(tokenizer, validacao, config["max_tokens"])
    if max_passos:
        itens_treino.sort(key=lambda x: -len(x["input_ids"]))
        itens_treino = itens_treino[:max_passos * config["batch_size"]]

    otimizador = torch.optim.AdamW(
        parametros, lr=config["learning_rate"], weight_decay=config["weight_decay"],
    )
    epocas = 1 if max_passos else config["epocas"]
    passos = epocas * math.ceil(len(itens_treino) / config["batch_size"])
    agendador = get_linear_schedule_with_warmup(otimizador, int(0.1 * passos), passos)

    def validar() -> float:
        return _perda_validacao(modelo, itens_val, config["batch_size"], pad_id, autocast=True)

    historico = [{"epoca": 0, "loss_treino": None, "loss_validacao": validar()}]
    print(f"Época 0 — validação={historico[0]['loss_validacao']:.4f}")
    melhor, melhor_epoca, espera = math.inf, 0, 0
    sem_gradiente = None
    segundos_gravacao = 0.0
    local = "/tmp/melhor"
    torch.cuda.reset_peak_memory_stats()
    inicio = time.time()

    for epoca in range(1, epocas + 1):
        modelo.train()
        soma, n = 0.0, 0
        t_epoca = time.time()
        for lote in _lotes(itens_treino, config["batch_size"], pad_id, True, gerador):
            lote = {k: v.to("cuda") for k, v in lote.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                perda = modelo(**lote).loss
            perda.backward()
            if sem_gradiente is None:
                sem_gradiente = [k for k, p in modelo.named_parameters() if p.grad is None]
                print(f"Tensores sem gradiente: {sem_gradiente}")
            torch.nn.utils.clip_grad_norm_(parametros, 1.0)
            otimizador.step()
            agendador.step()
            otimizador.zero_grad()
            soma += perda.item()
            n += 1
            if n <= 6 or n % 20 == 0:
                print(f"lr={config['learning_rate']:.0e} época {epoca} passo {n}: {time.time() - t_epoca:.1f} s", flush=True)
        linha = {"epoca": epoca, "loss_treino": soma / n, "loss_validacao": validar()}
        linha["segundos"] = time.time() - t_epoca
        historico.append(linha)
        print(f"lr={config['learning_rate']:.0e} época {epoca} — "
              f"treino={linha['loss_treino']:.4f} | validação={linha['loss_validacao']:.4f}")
        if max_passos:
            break

        if linha["loss_validacao"] < melhor:
            melhor, melhor_epoca, espera = linha["loss_validacao"], epoca, 0
            t = time.time()
            shutil.rmtree(local, ignore_errors=True)
            modelo.save_pretrained(local)
            segundos_gravacao += time.time() - t
        else:
            espera += 1
            if espera >= config["paciencia"]:
                print("Early stopping.")
                break

    duracao = time.time() - inicio
    pico = torch.cuda.max_memory_allocated()
    pico_reservado = torch.cuda.max_memory_reserved()

    if max_passos is None:
        tokenizer.save_pretrained(local)
        shutil.copytree(local, destino)
        volume.commit()

    return {
        "config": config,
        "classe_modelo": type(modelo).__name__,
        "tipos_pesos": tipos,
        "autocast": "bfloat16",
        "historico": historico,
        "melhor_epoca": melhor_epoca,
        "melhor_loss_validacao": None if max_passos else melhor,
        "parametros_treinaveis": treinaveis,
        "parametros_totais": total,
        "tensores_sem_gradiente": sem_gradiente,
        "segundos_treino": duracao,
        "segundos_gravacao_checkpoints": segundos_gravacao,
        "pico_gpu_alocado_bytes": pico,
        "pico_gpu_reservado_bytes": pico_reservado,
        "gpu": torch.cuda.get_device_name(),
        "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory,
        "versoes": {"torch": str(torch.__version__), "transformers": transformers.__version__},
    }


@app.function(gpu=GPU, volumes={DADOS: volume}, timeout=60 * 30)
def finalizar_completo(validacao: list[dict], config: dict) -> dict:
    """Promove o candidato escolhido, gera bf16 e GGUF e apaga os intermediários.

    O caminho até o GGUF é o mesmo do LoRA: modelo em bf16 no disco → GGUF q8_0.
    A perda de validação é medida antes e depois do arredondamento para bf16.
    """
    import shutil
    from pathlib import Path

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    volume.reload()
    for caminho in (DIR_COMPLETO_FP32, DIR_COMPLETO, GGUF["completo"]):
        if Path(caminho).exists():
            raise FileExistsError(caminho)
    shutil.move(_dir_candidato(config["learning_rate"]), DIR_COMPLETO_FP32)

    tokenizer = AutoTokenizer.from_pretrained(DIR_COMPLETO_FP32)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    itens_val = _codificar(tokenizer, validacao, config["max_tokens"])
    modelo = AutoModelForCausalLM.from_pretrained(DIR_COMPLETO_FP32, dtype=torch.float32).to("cuda")
    perda_fp32 = _perda_validacao(modelo, itens_val, config["batch_size"], pad_id, autocast=True)
    modelo = modelo.to(torch.bfloat16)
    perda_bf16 = _perda_validacao(modelo, itens_val, config["batch_size"], pad_id, autocast=False)

    modelo.save_pretrained(DIR_COMPLETO)
    tokenizer.save_pretrained(DIR_COMPLETO)
    _converter_gguf(DIR_COMPLETO, GGUF["completo"])
    shutil.rmtree(DIR_BUSCA)
    volume.commit()

    from ml.nuvem import DIR_ADAPTER, DIR_AJUSTADO

    return {
        "loss_validacao_fp32_autocast": perda_fp32,
        "loss_validacao_bf16": perda_bf16,
        "bytes": {
            c: _bytes(c)
            for c in (DIR_ADAPTER, DIR_AJUSTADO, GGUF["ajustado"],
                      DIR_COMPLETO_FP32, DIR_COMPLETO, GGUF["completo"])
        },
    }
