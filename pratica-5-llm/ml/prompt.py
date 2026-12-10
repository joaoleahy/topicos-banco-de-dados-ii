"""Formato de entrada e saída do LLM.

Entrada: uma sentença do corpus, dentro de uma conversa com instrução de sistema.
Saída: o nome de um dos 3 estilos, como texto.

    system    → SISTEMA (definição das classes e formato da resposta)
    user      → sentença
    assistant → "Estilo Acadêmico" | "Estilo Narrativo" | "Estilo Descritivo"

O mesmo prompt é usado no treino (LoRA) e na inferência (Ollama), no modelo
base (zero-shot) e no modelo ajustado.
"""

from __future__ import annotations

import unicodedata

from ml.estilo import ESTILOS, ROTULO_PARA_ID

SISTEMA = (
    "Classifique o estilo de escrita da sentença de um artigo científico "
    "em português em uma de três classes:\n"
    "- Estilo Acadêmico: terceira pessoa do singular ou voz passiva "
    "(ex.: \"observou-se que...\"); evita adjetivos, jargões, gírias e "
    "superlativos desnecessários.\n"
    "- Estilo Narrativo: escrita fluida e reflexiva, com primeira pessoa do "
    "plural (ex.: \"analisamos os dados...\"), próxima de um ensaio acadêmico.\n"
    "- Estilo Descritivo: rigor extremo, frases curtas, objetividade "
    "matemática ou estatística e ordenação cronológica/lógica.\n"
    "Responda somente com o nome da classe: Estilo Acadêmico, Estilo "
    "Narrativo ou Estilo Descritivo."
)


def mensagens(texto: str) -> list[dict]:
    """Conversa de entrada, sem a resposta do assistente."""
    return [
        {"role": "system", "content": SISTEMA},
        {"role": "user", "content": texto},
    ]


def _normalizar(texto: str) -> str:
    sem_acento = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return sem_acento.lower()


_RADICAIS = {"academic": "Estilo Acadêmico", "narrativ": "Estilo Narrativo", "descritiv": "Estilo Descritivo"}


def interpretar(resposta: str) -> int:
    """Converte a resposta do modelo em id de classe; -1 se não houver classe clara."""
    texto = _normalizar(resposta)
    achados = {nome for radical, nome in _RADICAIS.items() if radical in texto}
    if len(achados) != 1:
        return -1
    return ROTULO_PARA_ID[achados.pop()]


__all__ = ["ESTILOS", "SISTEMA", "mensagens", "interpretar"]
