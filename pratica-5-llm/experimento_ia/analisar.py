"""Compara os modelos treinados com rótulos da regra e da IA. Só lê predições; não usa GPU.

    PRATICA5_ENTRADA=<pasta> PRATICA5_COMPLETO=<pasta resultados/ do ajuste completo> \
        .venv/bin/python experimento_ia/analisar.py

Roda também com resultados parciais (modelos ainda sem predição ficam de fora).
"""

from __future__ import annotations

import json
import os
import random
from collections import Counter
from math import comb
from pathlib import Path

from dados import ENTRADA, SAIDA, ler_jsonl, particoes

from ml.estilo import ESTILOS, ROTULO_PARA_ID, calcular_metricas  # noqa: E402
from ml.prompt import interpretar  # noqa: E402

COMPLETO = Path(os.environ.get("PRATICA5_COMPLETO", ENTRADA / "resultados"))
B = 10_000


def ler(caminho: Path):
    return json.loads(caminho.read_text(encoding="utf-8"))


def kappa(a: list[int], b: list[int]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum(a.count(k) * b.count(k) for k in set(a) | set(b)) / n**2
    return (po - pe) / (1 - pe) if pe < 1 else 0.0


def quantis(v: list[float]) -> list[float]:
    v = sorted(v)
    return [v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]]


def amostras(n: int) -> list[list[int]]:
    rng = random.Random(42)
    return [[rng.randrange(n) for _ in range(n)] for _ in range(B)]


regra, ia = particoes()
teste = regra["teste"]
n = len(teste)
rotulos = {"regra": [e["label"] for e in teste], "ia": [e["label"] for e in ia["teste"]]}

antigas = ler_jsonl(ENTRADA / "resultados" / "predicoes.jsonl")
textuais = {"sem_ajuste": [p["zero_shot"] for p in antigas], "lora_regra": [p["ajustado"] for p in antigas]}
if (SAIDA / "saida_ollama.json").exists():
    textuais["lora_ia"] = ler(SAIDA / "saida_ollama.json")["respostas"]
if (COMPLETO / "completo_predicoes.jsonl").exists():
    linhas = ler_jsonl(COMPLETO / "completo_predicoes.jsonl")
    assert [x["texto"] for x in linhas] == [e["texto"] for e in teste]
    textuais["completo_regra"] = [x["completo"] for x in linhas]
if (SAIDA / "completo_saida_ollama.json").exists():
    textuais["completo_ia"] = ler(SAIDA / "completo_saida_ollama.json")["respostas"]
assert all(len(v) == n for v in textuais.values())
pred = {m: [interpretar(r) for r in v] for m, v in textuais.items()}

# 1 e 2. Cada modelo contra cada fonte de rótulo ------------------------------------------------
indices = amostras(n)
celulas = {}
for modelo, p in pred.items():
    for fonte, y in rotulos.items():
        m = calcular_metricas(y, p)
        boot = [calcular_metricas([y[i] for i in idx], [p[i] for i in idx]) for idx in indices]
        celulas[f"{modelo}|{fonte}"] = {
            "concordancia": m.pop("acuracia"), **m, "acertos": sum(a == b for a, b in zip(y, p)),
            "kappa": kappa(y, p),
            "ic95_concordancia": quantis([b["acuracia"] for b in boot]),
            "ic95_macro_f1": quantis([b["macro_f1"] for b in boot]),
        }

# 5. Referências ---------------------------------------------------------------------------------
referencias = {}
for fonte, y in rotulos.items():
    classe = Counter(y).most_common(1)[0][0]
    m = calcular_metricas(y, [classe] * n)
    referencias[f"majoritaria|{fonte}"] = {
        "classe": ESTILOS[classe], "concordancia": m["acuracia"], "macro_f1": m["macro_f1"]}
m = calcular_metricas(rotulos["ia"], rotulos["regra"])
referencias["regra_x_ia"] = {"iguais": sum(a == b for a, b in zip(*rotulos.values())),
                             "concordancia": m["acuracia"], "macro_f1": m["macro_f1"],
                             "kappa": kappa(rotulos["regra"], rotulos["ia"])}


# 4. Testes pareados -----------------------------------------------------------------------------
def pareado(nome: str, a: list[bool], b: list[bool]) -> dict:
    so_a, so_b = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))
    d = so_a + so_b
    p = min(1.0, 2 * sum(comb(d, i) for i in range(min(so_a, so_b) + 1)) / 2**d)
    dif = [x - y for x, y in zip(a, b)]
    return {"comparacao": nome, "ambos": sum(x and y for x, y in zip(a, b)), "so_primeiro": so_a,
            "so_segundo": so_b, "nenhum": sum(not x and not y for x, y in zip(a, b)), "mcnemar_exato_p": p,
            "diferenca": sum(dif) / n, "ic95_diferenca": quantis([sum(dif[i] for i in idx) / n for idx in indices])}


def certo(modelo: str, fonte: str) -> list[bool]:
    return [a == b for a, b in zip(pred[modelo], rotulos[fonte])]


majoritaria_ia = [y == ROTULO_PARA_ID["Estilo Acadêmico"] for y in rotulos["ia"]]
pares = [
    ("lora_regra|regra", "lora_ia|ia"), ("completo_regra|regra", "completo_ia|ia"),
    ("lora_ia|ia", "sem_ajuste|ia"), ("completo_ia|ia", "sem_ajuste|ia"),
    ("lora_ia|ia", "completo_ia|ia"), ("lora_ia|ia", "lora_regra|ia"), ("completo_ia|ia", "completo_regra|ia"),
]
testes = [pareado(f"{a} × {b}", certo(*a.split("|")), certo(*b.split("|"))) for a, b in pares
          if a.split("|")[0] in pred and b.split("|")[0] in pred]
testes += [pareado(f"{m}|ia × majoritaria|ia", certo(m, "ia"), majoritaria_ia)
           for m in ("lora_ia", "completo_ia") if m in pred]

# 6. Onde regra e IA discordam -------------------------------------------------------------------
disc = [i for i in range(n) if rotulos["regra"][i] != rotulos["ia"][i]]
CURTO = [e.replace("Estilo ", "") for e in ESTILOS]


def quem_seguiu(p: list[int], idx: list[int]) -> dict:
    c = Counter("regra" if p[i] == rotulos["regra"][i] else "ia" if p[i] == rotulos["ia"][i] else "nenhum" for i in idx)
    return {k: c[k] for k in ("regra", "ia", "nenhum")}


grupos = {}
for i in disc:
    grupos.setdefault(f"{CURTO[rotulos['regra'][i]]} → {CURTO[rotulos['ia'][i]]}", []).append(i)
nao_acad = [i for i in disc if rotulos["ia"][i] != 0]
discordancias = {
    "n": len(disc),
    "seguiu": {m: quem_seguiu(p, disc) for m, p in pred.items()},
    "ia_nao_academico": {"n": len(nao_acad), "seguiu": {m: quem_seguiu(p, nao_acad) for m, p in pred.items()}},
    "por_par_regra_ia": {g: {"n": len(idx), "seguiu": {m: quem_seguiu(p, idx) for m, p in pred.items()}}
                         for g, idx in sorted(grupos.items(), key=lambda x: -len(x[1]))},
}

saida = {"modelos": list(pred), "n_teste": n, "celulas": celulas, "referencias": referencias,
         "testes_pareados": testes, "discordancias": discordancias,
         "distribuicao_predicoes": {m: {CURTO[k] if k >= 0 else "inválida": c for k, c in sorted(Counter(p).items())}
                                    for m, p in pred.items()},
         "bootstrap": {"reamostras": B, "seed": 42, "metodo": "percentil, pareado por sentença"}}
completa = len(pred) == 5
SAIDA.mkdir(exist_ok=True)
(SAIDA / ("metricas.json" if completa else "parcial.json")).write_text(
    json.dumps(saida, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
with (SAIDA / "predicoes.jsonl").open("w", encoding="utf-8") as f:
    for i, e in enumerate(teste):
        f.write(json.dumps({"artigo_id": e["artigo_id"], "texto": e["texto"], "estilo_regra": e["estilo"],
                            "estilo_ia": ia["teste"][i]["estilo"], "anotador": ia["teste"][i]["anotador"],
                            **{m: v[i] for m, v in textuais.items()}}, ensure_ascii=False) + "\n")

for k, c in celulas.items():
    print(f"{k:<24}{c['acertos']:>4}/{n} {c['concordancia']:.1%} IC{[round(x, 3) for x in c['ic95_concordancia']]} "
          f"F1={c['macro_f1']:.3f} IC{[round(x, 3) for x in c['ic95_macro_f1']]} k={c['kappa']:.2f} inv={c['invalidas']} "
          f"M={c['matriz_confusao']} F1c={[round(v['f1'], 2) for v in c['por_classe'].values()]}")
print(json.dumps(referencias, ensure_ascii=False))
for t in testes:
    print(t)
print(json.dumps(discordancias, ensure_ascii=False))
print(saida["distribuicao_predicoes"])
