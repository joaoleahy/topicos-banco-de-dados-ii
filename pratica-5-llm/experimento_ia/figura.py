"""Curvas de perda. Uso: uv run --no-project --with matplotlib python experimento_ia/figura.py <metricas do LoRA-regra> <busca do completo-regra>"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SAIDA = Path(__file__).resolve().parent.parent / "resultados_ia"


def ler(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def melhor(busca):
    return min(busca, key=lambda r: r["melhor_loss_validacao"])


series = {"LoRA": (ler(sys.argv[1])["treino"], ler(SAIDA / "treino.json")),
          "Ajuste completo": (melhor(ler(sys.argv[2])), melhor(ler(SAIDA / "completo_busca.json")))}
TINTA, SUAVE = "#222222", "#666666"
plt.rcParams.update({"font.size": 10, "text.color": TINTA, "axes.labelcolor": SUAVE,
                     "xtick.color": SUAVE, "ytick.color": SUAVE})
fig, eixos = plt.subplots(2, 2, figsize=(9.5, 6.4), sharex=True, sharey="row")
for col, (metodo, pares) in enumerate(series.items()):
    for lin, (chave, nome) in enumerate((("loss_treino", "treino"), ("loss_validacao", "validação"))):
        ax = eixos[lin][col]
        for t, rotulo, cor, marca in zip(pares, ("Rótulos da regra", "Rótulos da IA"), ("#257de0", "#f47230"), "os"):
            h = [x for x in t["historico"] if x[chave] is not None]
            ax.plot([x["epoca"] for x in h], [x[chave] for x in h], color=cor, marker=marca, lw=2, ms=6, label=rotulo)
            if chave == "loss_validacao":
                m = next(x for x in h if x["epoca"] == t["melhor_epoca"])
                ax.plot(m["epoca"], m[chave], "o", ms=13, mfc="none", mec=cor, mew=1.5)
        ax.set_yscale("log")
        ax.margins(y=0.12)
        ax.set_title(f"{metodo} · perda de {nome}", fontsize=10.5, loc="left")
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
        for lado in ("left", "bottom"):
            ax.spines[lado].set_color("#cccccc")
        if lin:
            ax.set_xlabel("Época")
    eixos[0][0].set_ylabel("Perda (escala log)")
    eixos[1][0].set_ylabel("Perda (escala log)")
alcas, nomes = eixos[0][0].get_legend_handles_labels()
fig.legend(alcas, nomes, loc="upper left", ncol=2, frameon=False, bbox_to_anchor=(0.06, 0.995))
fig.text(0.07, 0.012, "Círculo = época escolhida na validação. Os alvos são diferentes: compare a forma das curvas, não o valor absoluto.",
         fontsize=8.5, color=SUAVE)
fig.tight_layout(rect=(0, 0.035, 1, 0.95))
fig.savefig(SAIDA / "curvas_perda.png", dpi=180)
