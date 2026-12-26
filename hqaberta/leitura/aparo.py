"""Tira as tarjas brancas que um conversor de PDF põe em volta da página para encher a folha.

A folha A4 é mais larga que a revista: o conversor encolhe a página até caber e completa com
branco dos lados. Com as tarjas, "página em largura cheia" vira página com moldura branca.

Só corta quando a edição inteira mostra o mesmo desenho: todas as folhas do mesmo tamanho,
tarja igual dos dois lados e arte encostando nas outras duas bordas. A margem que é da própria
revista fica. O arquivo original não é tocado.
"""

from __future__ import annotations

import numpy as np

Corte = tuple[int, int, int, int]  # esquerda, direita, alto, baixo, em pixels
NADA: Corte = (0, 0, 0, 0)
CLARO = 246  # o JPEG não deixa o branco perfeito
FOLGA = 3
MENOR, MAIOR = 0.015, 0.3  # tarja menor não compensa; maior já não é tarja
PARTE = 0.3  # páginas que precisam mostrar a mesma tarja
POUCAS = 5


def _seguidas(v: np.ndarray) -> int:
    return len(v) if v.all() else int(np.argmin(v))


def margens(img: np.ndarray) -> Corte:
    """Colunas e linhas brancas de ponta a ponta, contadas a partir de cada borda."""
    claro = (img.min(axis=2) if img.ndim == 3 else img) >= CLARO
    colunas, linhas = claro.mean(axis=0) > 0.998, claro.mean(axis=1) > 0.998
    return _seguidas(colunas), _seguidas(colunas[::-1]), _seguidas(linhas), _seguidas(linhas[::-1])


def _tarja_comum(medidas: list[Corte], largura: int) -> tuple[int, int] | None:
    """Tarja dos lados que se repete na edição. `medidas` com os lados nas duas primeiras posições."""
    encostam = [(e, d) for e, d, a, b in medidas if max(a, b) <= FOLGA and min(e, d) >= MENOR * largura]
    if not encostam:
        return None
    e, d = min(x[0] for x in encostam), min(x[1] for x in encostam)
    iguais = sum(x[0] - e <= FOLGA and x[1] - d <= FOLGA for x in encostam)
    if iguais < max(3, PARTE * len(medidas)) or abs(e - d) > FOLGA or max(e, d) > MAIOR * largura:
        return None
    return e, d


def _um_lado(medida: int, tarja: int) -> int:
    """A página que sangra perde a tarja que tem; a que tem margem própria perde só a tarja."""
    return medida if medida - tarja <= FOLGA else tarja + 1


def cortes(medidas: list[Corte], tamanhos: list[tuple[int, int]]) -> list[Corte]:
    """O que cortar de cada página de uma edição. `tamanhos` são (largura, altura)."""
    nada = [NADA] * len(medidas)
    if len(medidas) < POUCAS or len(set(tamanhos)) != 1:
        return nada
    largura, altura = tamanhos[0]
    deitada = False
    tarja = _tarja_comum(medidas, largura)
    if tarja is None:
        deitada = True
        medidas = [(a, b, e, d) for e, d, a, b in medidas]
        largura, altura = altura, largura
        tarja = _tarja_comum(medidas, largura)
        if tarja is None:
            return nada
    saida = []
    for e, d, a, b in medidas:
        c = NADA
        if e >= tarja[0] - 1 and d >= tarja[1] - 1 and e + d < largura:
            c = (_um_lado(e, tarja[0]), _um_lado(d, tarja[1]), 0, 0)
        elif max(e, d) <= FOLGA and min(a, b) >= MENOR * altura and abs(a - b) <= FOLGA:
            c = (0, 0, a, b)  # página dupla: encosta nos lados e sobra em cima e embaixo
        saida.append((c[2], c[3], c[0], c[1]) if deitada else c)
    return saida


def aplicar(img: np.ndarray, corte: Corte) -> np.ndarray:
    altura, largura = img.shape[:2]
    e, d, a, b = corte
    return img[a : altura - b, e : largura - d]
