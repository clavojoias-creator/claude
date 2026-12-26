"""Leitura do texto da página.

Usa dois motores porque nenhum serve sozinho (medições em docs/leitura.md): o RapidOCR
encontra o texto mesmo sobre arte escura, mas não conhece ã, ç e õ; o Tesseract lê bem a
acentuação, mas confunde textura com letra. O RapidOCR localiza, os dois leem, e o
Tesseract só vale quando as letras concordam.

Os dois são opcionais. Sem nenhum, a leitura continua, só que sem texto.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

FIOS = 0
"""Fios por leitura. 0 deixa o motor decidir; quem lê páginas em paralelo usa 1."""

IDIOMAS = {"pt": "por", "en": "eng", "es": "spa"}


@dataclass(frozen=True)
class Linha:
    caixa: tuple[float, float, float, float]
    """x, y, largura, altura em pixels da imagem recebida."""
    texto: str
    confianca: float


@lru_cache(maxsize=1)
def _tesseract() -> str | None:
    achado = shutil.which("tesseract")
    if achado:
        return achado
    # O instalador do Windows não põe o programa no PATH.
    for base in (os.environ.get("PROGRAMFILES"), os.environ.get("LOCALAPPDATA")):
        for meio in ("", "Programs"):
            caminho = Path(base or ".", meio, "Tesseract-OCR", "tesseract.exe")
            if base and caminho.exists():
                return str(caminho)
    return None


@lru_cache(maxsize=8)
def _tem_idioma(codigo: str) -> bool:
    if not _tesseract():
        return False
    r = subprocess.run([_tesseract(), "--list-langs"], capture_output=True, text=True, errors="replace")
    return codigo in (r.stdout + r.stderr).split()


@lru_cache(maxsize=1)
def _rapid():
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        return None
    return RapidOCR(intra_op_num_threads=FIOS, inter_op_num_threads=1) if FIOS else RapidOCR()


def motores(idioma: str = "pt") -> list[str]:
    """Motores prontos para uso neste computador."""
    nomes = ["rapidocr"] if _rapid() else []
    return nomes + (["tesseract"] if _tem_idioma(IDIOMAS[idioma]) else [])


def _palavras_tesseract(img: np.ndarray, codigo: str) -> list[tuple[float, float, float, float, str, float, tuple]]:
    ok, dados = cv2.imencode(".png", img)
    comando = [_tesseract(), "stdin", "stdout", "-l", codigo, "--psm", "11", "tsv"]
    try:
        r = subprocess.run(
            comando, input=dados.tobytes(), capture_output=True, timeout=60, env={**os.environ, "OMP_THREAD_LIMIT": "1"}
        )
    except subprocess.TimeoutExpired:
        return []
    saida = []
    for linha in r.stdout.decode("utf-8", "replace").splitlines()[1:]:
        c = linha.split("\t")
        if len(c) >= 12 and c[0] == "5" and c[11].strip():
            x, y, w, h = map(int, c[6:10])
            saida.append((x, y, x + w, y + h, c[11].strip(), float(c[10]) / 100, (c[2], c[3], c[4])))
    return saida


def _letras(texto: str) -> str:
    base = unicodedata.normalize("NFD", texto.casefold())
    return "".join(c for c in base if c.isalnum())


def _distancia(a: str, b: str) -> float:
    """Distância de edição relativa ao texto maior (0 = iguais)."""
    if not a or not b:
        return 1.0
    anterior = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        atual = [i]
        for j, y in enumerate(b, 1):
            atual.append(min(anterior[j] + 1, atual[-1] + 1, anterior[j - 1] + (x != y)))
        anterior = atual
    return anterior[-1] / max(len(a), len(b))


def ler_linhas(img: np.ndarray, idioma: str = "pt") -> list[Linha]:
    codigo = IDIOMAS[idioma]
    palavras = _palavras_tesseract(img, codigo) if _tem_idioma(codigo) else []
    rapid = _rapid()
    if rapid is None:
        return _so_tesseract(palavras)
    achadas, _ = rapid(img)
    linhas = []
    for pontos, texto, nota in achadas or []:
        p = np.asarray(pontos, float)
        (x0, y0), (x1, y1) = p.min(axis=0), p.max(axis=0)
        h, nota = y1 - y0, float(nota)
        perto = sorted(
            w
            for w in palavras
            if y0 - 0.1 * h <= (w[1] + w[3]) / 2 <= y1 + 0.1 * h and x0 - 0.4 * h <= (w[0] + w[2]) / 2 <= x1 + 0.4 * h
        )
        outra = " ".join(w[4] for w in perto)
        d = _distancia(_letras(texto), _letras(outra))
        if d <= 0.2 or (d <= 0.34 and nota < 0.86):
            texto, nota = outra, max(nota, 0.9)
        linhas.append(Linha((x0, y0, x1 - x0, h), texto.strip(), nota))
    return linhas


def _so_tesseract(palavras: list[tuple]) -> list[Linha]:
    grupos: dict[tuple, list[tuple]] = {}
    for w in palavras:
        if w[5] >= 0.55 and _letras(w[4]):
            grupos.setdefault(w[6], []).append(w)
    linhas = []
    for g in grupos.values():
        x0, y0 = min(w[0] for w in g), min(w[1] for w in g)
        x1, y1 = max(w[2] for w in g), max(w[3] for w in g)
        texto = " ".join(w[4] for w in sorted(g))
        linhas.append(Linha((x0, y0, x1 - x0, y1 - y0), texto, sum(w[5] for w in g) / len(g)))
    return linhas
