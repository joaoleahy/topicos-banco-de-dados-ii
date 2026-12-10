# /// script
# requires-python = ">=3.11"
# dependencies = ["requests", "beautifulsoup4"]
# ///
"""Etapa 1 — Baixar.

Pega a issue do STIL 2017 no SOL/SBC, extrai os metadados de cada artigo
(titulo, autores+afiliacao+orcid, data, resumo, urls) e baixa os PDFs.

Os arquivos saem numerados na ordem dos anais: files/article_01.pdf ... article_NN.pdf.
O `artigo_id` do SOL fica guardado no JSON pra rastrear a origem.

Uso:
    uv run ml/baixar.py            # baixa o que falta
    uv run ml/baixar.py --force    # re-baixa tudo
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

ISSUE_URL = "https://sol.sbc.org.br/index.php/stil/issue/view/262"
BASE = "https://sol.sbc.org.br/index.php/stil"

ROOT = Path(__file__).resolve().parent.parent
FILES_DIR = ROOT / "corpus" / "files"
DATA_DIR = ROOT / "corpus" / "data"
META_FILE = DATA_DIR / "artigos.json"

DELAY = 0.7  # educacao com o servidor do SBC

HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "application/pdf,text/html;q=0.9,*/*;q=0.8",
}

def get(url: str, referer: str | None = None) -> requests.Response:
    headers = dict(HEADERS)
    if referer:
        headers["Referer"] = referer
    r = requests.get(url, headers=headers, timeout=60, allow_redirects=True)
    r.raise_for_status()
    return r


def article_ids(html: str) -> list[str]:
    ids = re.findall(r"article/view/(\d+)", html)
    seen: dict[str, None] = {}
    for i in ids:
        seen.setdefault(i, None)
    return list(seen)


def meta(soup: BeautifulSoup, name: str) -> list[str]:
    return [m.get("content", "").strip() for m in soup.find_all("meta", attrs={"name": name})]


def abstract(soup: BeautifulSoup) -> str:
    div = soup.select_one("div.abstract")
    if not div:
        return ""
    text = div.get_text(" ", strip=True)
    return re.sub(r"^(Resumo|Abstract)\s*", "", text).strip()


def first_page(soup: BeautifulSoup) -> int:
    valor = (meta(soup, "citation_firstpage") or [""])[0]
    return int(valor) if valor.isdigit() else 9999


def pdf_ok(caminho: Path) -> bool:
    if not caminho.exists() or caminho.stat().st_size == 0:
        return False
    with caminho.open("rb") as f:
        return f.read(4) == b"%PDF"


def corpus_pronto() -> bool:
    if not META_FILE.exists():
        return False
    registros = json.loads(META_FILE.read_text(encoding="utf-8"))
    return bool(registros) and all(pdf_ok(ROOT / r["storage_key"]) for r in registros)


def baixar_pdfs(registros: list[dict], force: bool = False) -> None:
    for reg in registros:
        destino = ROOT / reg["storage_key"]
        if pdf_ok(destino) and not force:
            print(f"  {reg['storage_key']} ja existia", file=sys.stderr)
            continue
        pdf_url = reg.get("pdf_url", "")
        if not pdf_url:
            print(f"  {reg['storage_key']} SEM pdf_url", file=sys.stderr)
            continue
        pdf_url = pdf_url.replace("/article/view/", "/article/download/")
        try:
            resp = get(pdf_url, referer=reg.get("informacoes_url"))
            if not resp.content.startswith(b"%PDF"):
                print(f"  erro: {pdf_url} retornou {resp.headers.get('Content-Type')} (url final: {resp.url})", file=sys.stderr)
                continue
            destino.write_bytes(resp.content)
            print(f"  {reg['storage_key']} baixado", file=sys.stderr)
        except Exception as e:  # noqa: BLE001
            print(f"  erro no pdf: {e}", file=sys.stderr)
        time.sleep(DELAY)


def parse_article(artigo_id: str) -> dict:
    url = f"{BASE}/article/view/{artigo_id}"
    soup = BeautifulSoup(get(url).text, "html.parser")

    autores = []
    nomes = meta(soup, "citation_author")
    afiliacoes = meta(soup, "citation_author_institution")
    orcids = meta(soup, "citation_author_orcid")
    for i, nome in enumerate(nomes):
        autores.append(
            {
                "nome": nome,
                "afiliacao": afiliacoes[i] if i < len(afiliacoes) else "",
                "orcid": orcids[i] if i < len(orcids) else "",
            }
        )

    pdf_url = (meta(soup, "citation_pdf_url") or [""])[0]
    data = (meta(soup, "citation_date") or [""])[0]
    primeira = (meta(soup, "citation_firstpage") or [""])[0]
    ultima = (meta(soup, "citation_lastpage") or [""])[0]

    return {
        "artigo_id": artigo_id,
        "_primeira_pagina": first_page(soup),
        "titulo": (meta(soup, "citation_title") or [""])[0].strip(),
        "idioma": (meta(soup, "DC.Language") or meta(soup, "citation_language") or ["pt"])[0] or "pt",
        "informacoes_url": url,
        "pdf_url": pdf_url,
        "autores": autores,
        "data_publicacao": data,
        "paginas": f"{primeira}-{ultima}".strip("-"),
        "resumo": abstract(soup),
    }


def run(force: bool = False) -> int:
    """Baixa metadados + PDFs. Se o corpus já estiver completo, não mexe na rede."""
    FILES_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not force and corpus_pronto():
        n = len(json.loads(META_FILE.read_text(encoding="utf-8")))
        print(f"{n} artigos ja em {META_FILE.relative_to(ROOT)}", file=sys.stderr)
        return 0
    if META_FILE.exists() and not force:
        registros = json.loads(META_FILE.read_text(encoding="utf-8"))
        faltando = [r for r in registros if not pdf_ok(ROOT / r["storage_key"])]
        print(f"metadados ok; faltam {len(faltando)} pdfs", file=sys.stderr)
        baixar_pdfs(registros, force=False)
        return 0

    ids = article_ids(get(ISSUE_URL).text)
    print(f"artigos encontrados: {len(ids)}", file=sys.stderr)

    # 1) metadados de todos
    registros = []
    for n, artigo_id in enumerate(ids, 1):
        print(f"[{n}/{len(ids)}] metadata {artigo_id}", file=sys.stderr)
        try:
            registros.append(parse_article(artigo_id))
        except Exception as e:  # noqa: BLE001
            print(f"  erro nos metadados: {e}", file=sys.stderr)
        time.sleep(DELAY)

    # 2) ordena como nos anais e numera 01..N
    registros.sort(key=lambda r: (r["_primeira_pagina"], r["artigo_id"]))
    for i, reg in enumerate(registros, 1):
        reg["ordem"] = i
        reg["storage_key"] = f"corpus/files/article_{i:02d}.pdf"
        reg.pop("_primeira_pagina", None)

    # 3) baixa os PDFs numerados
    baixar_pdfs(registros, force=force)

    META_FILE.write_text(json.dumps(registros, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n{len(registros)} artigos -> {META_FILE.relative_to(ROOT)}", file=sys.stderr)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-baixar PDFs existentes")
    args = ap.parse_args()
    return run(force=args.force)


if __name__ == "__main__":
    raise SystemExit(main())
