"""Texto sobre imagem: cartão de cena pendente e faixa técnica da prévia.

Nada daqui entra no vídeo final. Serve para a prévia mostrar o que falta e por quê.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTES = {
    False: ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"),
    True: ("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"),
}
AMARELO, BRANCO, CINZA = (255, 205, 60), (245, 245, 245), (165, 170, 180)
FUNDO = (18, 13, 12)  # BGR


@lru_cache(maxsize=64)
def fonte(tamanho: int, negrito: bool = False):
    for nome in FONTES[negrito]:
        try:
            return ImageFont.truetype(nome, tamanho)
        except OSError:
            continue
    return ImageFont.load_default(tamanho)


def quebrar(texto: str, letra, largura: float) -> list[str]:
    linhas, atual = [], ""
    for palavra in texto.split():
        teste = f"{atual} {palavra}".strip()
        if atual and letra.getlength(teste) > largura:
            linhas.append(atual)
            atual = palavra
        else:
            atual = teste
    return linhas + ([atual] if atual else [])


def _reticencias(linhas: list[str], limite: int) -> list[str]:
    return linhas if len(linhas) <= limite else [*linhas[: limite - 1], linhas[limite - 1].rstrip(".,; ") + "…"]


def pendente(largura: int, altura: int, titulo: str, necessidade: str, detalhes: list[tuple[str, str]]) -> np.ndarray:
    """Espaço reservado de uma cena sem imagem, com o que ela precisa mostrar."""
    u = min(largura, altura) / 1080
    img = Image.new("RGB", (largura, altura), (22, 24, 30))
    d = ImageDraw.Draw(img)
    m = int(90 * u)
    # Moldura tracejada: deixa claro que é um lugar vazio, não uma imagem escura.
    x0, y0, x1, y1 = m, int(70 * u), largura - m, altura - int(70 * u)
    passo = int(34 * u)
    for x in range(x0, x1, passo * 2):
        for y in (y0, y1):
            d.line((x, y, min(x + passo, x1), y), fill=AMARELO, width=max(2, int(4 * u)))
    for y in range(y0, y1, passo * 2):
        for x in (x0, x1):
            d.line((x, y, x, min(y + passo, y1)), fill=AMARELO, width=max(2, int(4 * u)))
    borda = int(70 * u)
    util = x1 - x0 - 2 * borda
    linhas: list[tuple[str, int, bool, tuple, int]] = []  # texto, corpo, negrito, cor, espaço antes

    def bloco(texto: str, corpo: int, negrito: bool, cor: tuple, limite: int, antes: int) -> None:
        for k, x in enumerate(_reticencias(quebrar(texto, fonte(int(corpo * u), negrito), util), limite) if texto else []):
            linhas.append((x, corpo, negrito, cor, antes if not k else 0))

    bloco("IMAGEM PENDENTE", 40, True, AMARELO, 1, 0)
    bloco(titulo, 84, True, BRANCO, 2, 14)
    bloco(necessidade, 54, False, BRANCO, 6, 26)
    for k, (nome, texto) in enumerate(x for x in detalhes if x[1]):
        bloco(f"{nome}: {texto}", 40, False, CINZA, 2, 34 if not k else 4)
    y = (y0 + y1) / 2 - sum(corpo * 1.32 + antes for _, corpo, _, _, antes in linhas) * u / 2
    for texto, corpo, negrito, cor, antes in linhas:
        y += antes * u
        d.text((x0 + borda, y), texto, font=fonte(int(corpo * u), negrito), fill=cor)
        y += corpo * 1.32 * u
    return np.asarray(img)[:, :, ::-1].copy()


def faixa(largura: int, alto: int, palavras: list[str], atual: int, rodape: str) -> np.ndarray:
    """Faixa abaixo da imagem com a fala e a palavra do momento em destaque.

    A altura e a posição das linhas são fixas: o texto nunca pula.
    """
    img = Image.new("RGB", (largura, alto), FUNDO[::-1])
    d = ImageDraw.Draw(img)
    letra, pequena = fonte(round(alto * 0.215), True), fonte(round(alto * 0.14))
    limite, espaco = largura * 0.92, letra.getlength(" ")
    linhas: list[list[int]] = [[]]
    x = 0.0
    for i, p in enumerate(palavras):
        w = letra.getlength(p)
        if linhas[-1] and x + w > limite:
            linhas.append([])
            x = 0.0
        linhas[-1].append(i)
        x += w + espaco
    # Mostra a dupla de linhas em que a palavra do momento está.
    onde = next((k for k, linha in enumerate(linhas) if atual in linha), 0)
    y = alto * 0.09
    for linha in linhas[onde - onde % 2 : onde - onde % 2 + 2]:
        x = (largura - sum(letra.getlength(palavras[i]) for i in linha) - espaco * (len(linha) - 1)) / 2
        for i in linha:
            d.text((x, y), palavras[i], font=letra, fill=AMARELO if i == atual else BRANCO if i < atual else CINZA)
            x += letra.getlength(palavras[i]) + espaco
        y += alto * 0.29
    texto = _reticencias(quebrar(rodape, pequena, limite), 1)[0] if rodape else ""
    d.text(((largura - pequena.getlength(texto)) / 2, alto * 0.76), texto, font=pequena, fill=(125, 130, 142))
    return np.asarray(img)[:, :, ::-1].copy()
