"""Balões e recordatórios.

Junta as linhas lidas em blocos e cresce cada bloco até a borda do balão, pela cor de
fundo do texto. A câmera usa essas regiões para não cortar balão; o índice usa o texto.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from .ocr import Linha

Caixa = tuple[float, float, float, float]
CORPO = 26.0  # altura de letra, em pixels, na escala em que o balão é procurado


@dataclass(frozen=True)
class Regiao:
    caixa: Caixa
    """x, y, largura, altura normalizados (0 a 1) pela página."""
    poligono: tuple[tuple[float, float], ...]
    texto: str
    tipo: str
    """balao, recordatorio ou solto (sem fundo próprio: onomatopeia, placa, letreiro)."""
    confianca: float


def _agrupar(linhas: list[Linha]) -> list[list[Linha]]:
    """Linhas vizinhas, alinhadas e de altura parecida formam um bloco."""
    pai = list(range(len(linhas)))

    def raiz(i: int) -> int:
        while pai[i] != i:
            pai[i] = pai[pai[i]]
            i = pai[i]
        return i

    for i, a in enumerate(linhas):
        ax, ay, aw, ah = a.caixa
        for j in range(i):
            bx, by, bw, bh = linhas[j].caixa
            alto = min(ah, bh)
            if max(ah, bh) > 1.9 * alto:
                continue
            vao = max(ay, by) - min(ay + ah, by + bh)
            comum = min(ax + aw, bx + bw) - max(ax, bx)
            lado = max(ax, bx) - min(ax + aw, bx + bw)
            empilhadas = vao < 0.75 * alto and comum > 0.3 * min(aw, bw)
            mesma_linha = vao < -0.6 * alto and lado < 0.9 * alto
            if empilhadas or mesma_linha:
                pai[raiz(i)] = raiz(j)
    grupos: dict[int, list[Linha]] = {}
    for i, linha in enumerate(linhas):
        grupos.setdefault(raiz(i), []).append(linha)
    return list(grupos.values())


def falas(linhas: list[Linha]) -> list[list[Caixa]]:
    """Linhas de cada fala, em pixels. Palavra solta fica de fora: quase sempre é onomatopeia."""
    blocos = _agrupar([k for k in linhas if k.texto and k.confianca >= 0.5])
    return [[k.caixa for k in b] for b in blocos if len(" ".join(k.texto for k in b).split()) > 1]


def _em_ordem(bloco: list[Linha]) -> str:
    """Texto do bloco: de cima para baixo, e da esquerda para a direita na mesma linha."""
    fileiras: list[list[Linha]] = []
    for linha in sorted(bloco, key=lambda k: k.caixa[1] + k.caixa[3] / 2):
        centro = linha.caixa[1] + linha.caixa[3] / 2
        if fileiras:
            ult = fileiras[-1][0].caixa
            if abs(centro - ult[1] - ult[3] / 2) < 0.5 * linha.caixa[3]:
                fileiras[-1].append(linha)
                continue
        fileiras.append([linha])
    return " ".join(k.texto for f in fileiras for k in sorted(f, key=lambda k: k.caixa[0]))


def _crescer(lab: np.ndarray, x0: float, y0: float, x1: float, y1: float, corpo: float, quadro=None):
    """Região de cor uniforme em volta do texto. None se o texto está solto sobre a arte."""
    altura, largura = lab.shape[:2]
    if corpo > 1.3 * CORPO:
        # Letreiro grande: procura numa cópia reduzida, senão os filtros crescem com a letra.
        e = CORPO / corpo
        menor = cv2.resize(lab, None, fx=e, fy=e, interpolation=cv2.INTER_AREA)
        achado = _crescer(menor, x0 * e, y0 * e, x1 * e, y1 * e, CORPO, quadro)
        return achado and (achado[0] / e, achado[1] / e**2)
    folga_x, folga_y = 0.45 * (x1 - x0) + 3 * corpo, 0.6 * (y1 - y0) + 3 * corpo
    jx0, jy0 = max(0, int(x0 - folga_x)), max(0, int(y0 - folga_y))
    jx1, jy1 = min(largura, int(x1 + folga_x)), min(altura, int(y1 + folga_y))
    janela = lab[jy0:jy1, jx0:jx1].astype(np.int16)
    tx0, ty0, tx1, ty1 = int(x0) - jx0, int(y0) - jy0, int(x1) - jx0, int(y1) - jy0
    miolo = janela[max(ty0, 0) : ty1, max(tx0, 0) : tx1].reshape(-1, 3)
    if len(miolo) < 30:
        return None
    # A cor mais frequente dentro do bloco é o fundo; as letras ocupam menos área.
    cestos = miolo // 12
    codigo = cestos[:, 0] * 4096 + cestos[:, 1] * 64 + cestos[:, 2]
    valores, contagem = np.unique(codigo, return_counts=True)
    fundo = np.median(miolo[codigo == valores[contagem.argmax()]], axis=0)
    igual = (np.abs(janela - fundo) * np.array([0.7, 1.6, 1.6])).max(axis=2) < 17
    dentro = igual[max(ty0, 0) : ty1, max(tx0, 0) : tx1].mean()
    if dentro < 0.42:
        return None
    if quadro:
        qx, qy, qw, qh = (int(v * d) for v, d in zip(quadro, (largura, altura, largura, altura)))
        limite = np.zeros_like(igual)
        limite[max(0, qy - jy0) : max(0, qy + qh - jy0), max(0, qx - jx0) : max(0, qx + qw - jx0)] = True
        igual &= limite
    n, rotulos, dados, _ = cv2.connectedComponentsWithStats(igual.astype(np.uint8), connectivity=4)
    if n < 2:
        return None
    no_texto = np.bincount(rotulos[max(ty0, 0) : ty1, max(tx0, 0) : tx1].ravel(), minlength=n)
    no_texto[0] = 0
    qual = int(no_texto.argmax())
    regiao = (rotulos == qual).astype(np.uint8)
    # Afina para soltar a cauda do balão e vazamentos por frestas, depois recompõe.
    raio = max(3, int(0.45 * corpo))
    nucleo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * raio + 1, 2 * raio + 1))
    cheia = cv2.morphologyEx(
        cv2.copyMakeBorder(regiao, raio * 2, raio * 2, raio * 2, raio * 2, cv2.BORDER_CONSTANT), cv2.MORPH_CLOSE, nucleo
    )
    cheia = cv2.morphologyEx(cheia, cv2.MORPH_OPEN, nucleo)[raio * 2 : -raio * 2, raio * 2 : -raio * 2]
    n, rotulos, dados, _ = cv2.connectedComponentsWithStats(cheia, connectivity=4)
    if n < 2:
        return None
    no_texto = np.bincount(rotulos[max(ty0, 0) : ty1, max(tx0, 0) : tx1].ravel(), minlength=n)
    no_texto[0] = 0
    qual = int(no_texto.argmax())
    if no_texto[qual] < 0.6 * (tx1 - tx0) * (ty1 - ty0):
        return None
    final = (rotulos == qual).astype(np.uint8)
    # Vazou se encosta na borda da janela (que não seja borda da página) numa extensão grande.
    bordas = [
        (final[0], jy0 > 0),
        (final[-1], jy1 < altura),
        (final[:, 0], jx0 > 0),
        (final[:, -1], jx1 < largura),
    ]
    if sum(b.mean() > 0.12 for b, conta in bordas if conta) >= 1:
        return None
    contornos, _ = cv2.findContours(final, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contorno = max(contornos, key=cv2.contourArea)
    contorno = cv2.approxPolyDP(contorno, 0.12 * corpo, True)[:, 0]
    return contorno + [jx0, jy0], float(final.sum())


def regioes(img: np.ndarray, linhas: list[Linha], quadros: Sequence[Caixa] = ()) -> list[Regiao]:
    """Balões da página, na ordem de leitura aproximada (cima para baixo, esquerda para direita).

    `quadros` são as caixas normalizadas dos quadros, usadas quando o balão encosta na sarjeta.
    """
    altura, largura = img.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0), cv2.COLOR_BGR2LAB)
    itens = []
    for bloco in _agrupar([k for k in linhas if k.texto and k.confianca >= 0.5]):
        x0, y0 = min(k.caixa[0] for k in bloco), min(k.caixa[1] for k in bloco)
        x1 = max(k.caixa[0] + k.caixa[2] for k in bloco)
        y1 = max(k.caixa[1] + k.caixa[3] for k in bloco)
        corpo = float(np.median([k.caixa[3] for k in bloco]))
        # Texto todo dentro de um quadro: o balão também fica nele. Sem esse limite, balão
        # branco colado na sarjeta branca escorre por ela.
        fx, fy = 0.4 * corpo / largura, 0.4 * corpo / altura
        dono = [
            q
            for q in quadros
            if q[0] - fx <= x0 / largura
            and q[1] - fy <= y0 / altura
            and x1 / largura <= q[0] + q[2] + fx
            and y1 / altura <= q[1] + q[3] + fy
        ]
        achado = _crescer(lab, x0, y0, x1, y1, corpo, min(dono, key=lambda q: q[2] * q[3], default=None))
        texto = sum(k.caixa[2] * k.caixa[3] for k in bloco)
        if achado and (achado[1] > 9 * texto or achado[1] < 0.72 * cv2.contourArea(cv2.convexHull(achado[0].astype(np.float32)))):
            achado = None  # mancha da própria arte atrás de uma onomatopeia
        if achado is None:
            m = 0.25 * corpo
            x0, y0, x1, y1 = max(0, x0 - m), max(0, y0 - m), min(largura, x1 + m), min(altura, y1 + m)
            pontos, area = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]), None
        else:
            pontos, area = achado
        itens.append([bloco, pontos, area])
    itens = _unir(itens)
    saida = []
    for bloco, pontos, area in itens:
        (x0, y0), (x1, y1) = pontos.min(axis=0), pontos.max(axis=0)
        if area is None:
            tipo = "solto"
        else:
            tipo = "recordatorio" if area > 0.93 * max(1.0, (x1 - x0) * (y1 - y0)) else "balao"
        saida.append(
            Regiao(
                (float(x0 / largura), float(y0 / altura), float((x1 - x0) / largura), float((y1 - y0) / altura)),
                tuple((round(float(x / largura), 5), round(float(y / altura), 5)) for x, y in pontos),
                _em_ordem(bloco),
                tipo,
                float(np.mean([k.confianca for k in bloco])),
            )
        )
    return sorted(saida, key=lambda r: (round(r.caixa[1] / 0.05), r.caixa[0]))


def _unir(itens: list) -> list:
    """Dois blocos que cresceram até o mesmo balão são um só."""
    saida: list = []
    for bloco, pontos, area in sorted(itens, key=lambda i: -(i[2] or 0)):
        centro = tuple(float(v) for v in pontos.mean(axis=0))
        for outro in saida:
            if outro[2] and cv2.pointPolygonTest(outro[1].astype(np.float32), centro, False) >= 0:
                outro[0] = outro[0] + bloco
                break
        else:
            saida.append([bloco, pontos, area])
    return saida
