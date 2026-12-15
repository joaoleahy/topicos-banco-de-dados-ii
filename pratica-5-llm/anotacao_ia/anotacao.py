"""Anotação cega do estilo das sentenças por IA: prepara lotes, valida e consolida.

Uso (dentro de pratica-5-llm/):
    .venv/bin/python anotacao_ia/anotacao.py preparar
    .venv/bin/python anotacao_ia/anotacao.py validar
    .venv/bin/python anotacao_ia/anotacao.py consolidar
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))

from ml.estilo import ESTILOS, construir_dataset, dividir_dataset, rotular_sentenca, segmentar_sentencas  # noqa: E402
from ml.herdar import carregar  # noqa: E402

SEED = 42
TAM_LOTE = 10
N_AGENTES = 10
MODELO = "opencode-go/deepseek-v4.1-flash"
LOTES = AQUI / "lotes"
RESPOSTAS = AQUI / "respostas"


def ler(caminho: Path) -> list[dict]:
    return [json.loads(l) for l in caminho.read_text(encoding="utf-8").splitlines() if l.strip()]


def gravar(caminho: Path, linhas: list[dict]) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in linhas), encoding="utf-8")


def base() -> list[dict]:
    """Sentenças embaralhadas, com id estável, rótulo da regra e partição."""
    artigos = carregar("pt")
    sentencas = segmentar_sentencas(artigos)
    partes = dividir_dataset(construir_dataset(artigos))
    particao = {e["texto"]: nome for nome, p in zip(("treino", "validacao", "teste"), partes) for e in p}
    for s in sentencas:
        s["estilo_regra"] = rotular_sentenca(s["texto"])
        s["particao"] = particao.get(s["texto"])
    regra = Counter(s["estilo_regra"] for s in sentencas)
    obtido = (len(sentencas), [regra[e] for e in ESTILOS], regra[None], [len(p) for p in partes])
    esperado = (1912, [358, 104, 270], 1180, [513, 109, 110])
    if obtido != esperado:
        sys.exit(f"números inesperados: {obtido} != {esperado}")
    random.Random(SEED).shuffle(sentencas)
    for i, s in enumerate(sentencas, 1):
        s["id"] = f"s{i:04d}"
    return sentencas


def planejar(sentencas: list[dict]) -> dict[str, list[dict]]:
    """Caminho relativo do lote -> sentenças. Lotes contíguos por agente."""
    lotes = [sentencas[i:i + TAM_LOTE] for i in range(0, len(sentencas), TAM_LOTE)]
    q, resto = divmod(len(lotes), N_AGENTES)
    plano, n = {}, 0
    for a in range(1, N_AGENTES + 1):
        for _ in range(q + (a <= resto)):
            plano[f"agente_{a:02d}/lote_{n + 1:03d}.jsonl"] = lotes[n]
            n += 1
    return plano


def preparar() -> None:
    plano = planejar(base())
    for rel, linhas in plano.items():
        gravar(LOTES / rel, [{"id": s["id"], "texto": s["texto"]} for s in linhas])
        (RESPOSTAS / rel).parent.mkdir(parents=True, exist_ok=True)
    for a in range(1, N_AGENTES + 1):
        nomes = [r for r in plano if r.startswith(f"agente_{a:02d}/")]
        print(nomes[0], "->", nomes[-1], len(nomes), "lotes", sum(len(plano[r]) for r in nomes), "sentenças")


def validar(plano: dict[str, list[dict]]) -> tuple[dict[str, dict], list[str]]:
    """Confere lotes (texto inalterado) e respostas (ids, classes, dúvida)."""
    respostas, problemas = {}, []
    for rel, linhas in plano.items():
        if ler(LOTES / rel) != [{"id": s["id"], "texto": s["texto"]} for s in linhas]:
            problemas.append(f"{rel}: lote de entrada alterado")
        if not (RESPOSTAS / rel).exists():
            problemas.append(f"{rel}: sem resposta")
            continue
        try:
            itens = ler(RESPOSTAS / rel)
            ids = [r["id"] for r in itens]
            if sorted(ids) != sorted(s["id"] for s in linhas):
                problemas.append(f"{rel}: ids faltando, repetidos ou estranhos")
            for r in itens:
                if r.get("estilo") not in ESTILOS:
                    problemas.append(f"{rel}: {r['id']} com classe inválida {r.get('estilo')!r}")
                if not isinstance(r.get("duvida", False), bool):
                    problemas.append(f"{rel}: {r['id']} com duvida inválida")
                if set(r) - {"id", "estilo", "duvida"}:
                    problemas.append(f"{rel}: {r['id']} com campos extras")
                respostas[r["id"]] = {**r, "anotador": rel.split("/")[0]}
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            problemas.append(f"{rel}: JSONL inválido ({e!r})")
    extras = {str(p.relative_to(RESPOSTAS)) for p in RESPOSTAS.rglob("*") if p.is_file()} - set(plano)
    problemas += [f"{x}: arquivo inesperado" for x in sorted(extras)]
    return respostas, problemas


def distribuicao(linhas: list[dict]) -> dict:
    c = Counter(x["estilo_ia"] for x in linhas)
    return {e: {"n": c[e], "percentual": round(100 * c[e] / len(linhas), 2)} for e in ESTILOS}


def concordancia(linhas: list[dict]) -> dict:
    n = len(linhas)
    m = [[sum(x["estilo_regra"] == r and x["estilo_ia"] == i for x in linhas) for i in ESTILOS] for r in ESTILOS]
    po = sum(m[k][k] for k in range(3)) / n
    pe = sum(sum(m[k]) * sum(l[k] for l in m) for k in range(3)) / n**2
    return {
        "n": n,
        "coincidentes": sum(m[k][k] for k in range(3)),
        "concordancia_percentual": round(100 * po, 2),
        "kappa_cohen": round((po - pe) / (1 - pe), 4),
        "matriz": {"linhas": "regra", "colunas": "ia", "ordem": list(ESTILOS), "valores": m},
    }


def consolidar() -> None:
    sentencas = base()
    respostas, problemas = validar(planejar(sentencas))
    if problemas:
        sys.exit("\n".join(problemas))
    linhas = [{
        "id": s["id"], "artigo_id": s["artigo_id"], "texto": s["texto"],
        "estilo_regra": s["estilo_regra"], "estilo_ia": respostas[s["id"]]["estilo"],
        "duvida": respostas[s["id"]].get("duvida", False), "particao": s["particao"],
        "anotador": respostas[s["id"]]["anotador"],
    } for s in sentencas]
    gravar(AQUI / "anotacoes.jsonl", linhas)
    com = [x for x in linhas if x["estilo_regra"]]
    sem = [x for x in linhas if not x["estilo_regra"]]
    teste = [x for x in com if x["particao"] == "teste"]
    resumo = {
        "modelo": MODELO,
        "modelo_rotulo": "DeepSeek V4.1 Flash 1214",
        "anotadores": N_AGENTES,
        "tamanho_lote": TAM_LOTE,
        "seed_embaralhamento": SEED,
        "total_sentencas": len(linhas),
        "distribuicao_ia": {
            "com_regra_732": distribuicao(com), "sem_regra_1180": distribuicao(sem), "teste_110": distribuicao(teste),
        },
        "concordancia_ia_regra": {"com_regra_732": concordancia(com), "teste_110": concordancia(teste)},
        "duvidas": {nome: sum(x["duvida"] for x in g) for nome, g in
                    (("total", linhas), ("com_regra_732", com), ("sem_regra_1180", sem), ("teste_110", teste))},
        "por_anotador": {a: {"n": len(g), "duvidas": sum(x["duvida"] for x in g), "distribuicao_ia": distribuicao(g)}
                         for a in sorted({x["anotador"] for x in linhas})
                         for g in [[x for x in linhas if x["anotador"] == a]]},
        "observacao": "Concordância entre duas fontes de rótulo; não é acurácia, pois nenhuma delas é gabarito.",
    }
    (AQUI / "resumo.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(resumo, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    comando = sys.argv[1] if len(sys.argv) > 1 else ""
    if comando == "preparar":
        preparar()
    elif comando == "validar":
        _, erros = validar(planejar(base()))
        print("\n".join(erros) or "tudo certo")
        sys.exit(bool(erros))
    elif comando == "consolidar":
        consolidar()
    else:
        sys.exit(__doc__)
