"""Localiza os quadros de uma página e define a ordem de leitura.

O método procura as sarjetas (o espaço entre os quadros) e corta a página ao longo
delas, inclusive as inclinadas. Depois procura molduras fechadas, para os quadros
que ficam por cima de outros. Nada aqui é treinado: roda em CPU e não depende de
modelo com licença restrita.

Toda detecção sai com uma nota de confiança. Página duvidosa é marcada para revisão
em vez de seguir adiante como se estivesse certa.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .. import imagem

LADO_DE_TRABALHO = 1400

Caixa = tuple[float, float, float, float]  # x, y, largura, altura


@dataclass
class Quadro:
    ordem: int
    caixa: Caixa  # normalizada de 0 a 1
    poligono: list[tuple[float, float]]  # normalizado de 0 a 1
    confianca: float
    metodo: str  # "sarjeta", "moldura", "fundo" ou "pagina"


@dataclass
class Deteccao:
    quadros: list[Quadro]
    cor_sarjeta: tuple[int, int, int] | None
    confianca: float
    avisos: list[str] = field(default_factory=list)

    @property
    def precisa_revisao(self) -> bool:
        return bool(self.avisos) or self.confianca < 0.75


# ------------------------------------------------------------ geometria básica


def _area(poligono: np.ndarray) -> float:
    return float(cv2.contourArea(poligono.astype(np.float32)))


def _aparar(poligono: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """Mantém a parte do polígono convexo em que a*x + b*y + c >= 0."""
    saida = []
    n = len(poligono)
    d = poligono @ np.array([a, b]) + c
    for i in range(n):
        j = (i + 1) % n
        if d[i] >= 0:
            saida.append(poligono[i])
        if (d[i] >= 0) != (d[j] >= 0):
            t = d[i] / (d[i] - d[j])
            saida.append(poligono[i] + t * (poligono[j] - poligono[i]))
    return np.array(saida, dtype=np.float64).reshape(-1, 2)


def intersecao(a: Caixa, b: Caixa) -> float:
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h)


def iou(a: Caixa, b: Caixa) -> float:
    i = intersecao(a, b)
    return i / (a[2] * a[3] + b[2] * b[3] - i) if i else 0.0


def ordenar(caixas: list[Caixa], direita_para_esquerda: bool = False) -> list[int]:
    """Ordem de leitura: linhas de cima para baixo e, em cada linha, da esquerda
    para a direita. Trata colunas empilhadas ao lado de um quadro alto."""

    def separar(idx: list[int], eixo: int) -> list[list[int]]:
        """Grupos separados por um espaço livre no eixo (com folga para sobreposição)."""
        itens = sorted(idx, key=lambda i: caixas[i][eixo] + caixas[i][eixo + 2] / 2)
        grupos, atual = [], [itens[0]]
        fim = caixas[itens[0]][eixo] + caixas[itens[0]][eixo + 2]
        for i in itens[1:]:
            ini, tam = caixas[i][eixo], caixas[i][eixo + 2]
            menor = min([tam, *(caixas[k][eixo + 2] for k in atual)])
            if ini >= fim - 0.22 * menor:
                grupos.append(atual)
                atual = [i]
                fim = ini + tam
            else:
                atual.append(i)
                fim = max(fim, ini + tam)
        return [*grupos, atual]

    def resolver(idx: list[int]) -> list[int]:
        if len(idx) <= 1:
            return idx
        linhas = separar(idx, 1)
        if len(linhas) > 1:
            return [k for g in linhas for k in resolver(g)]
        colunas = separar(idx, 0)
        if len(colunas) > 1:
            if direita_para_esquerda:
                colunas.reverse()
            return [k for g in colunas for k in resolver(g)]
        # Sobreposição de verdade: quem contém outro vem antes; no resto, topo e lado.
        sinal = -1 if direita_para_esquerda else 1
        return sorted(
            idx,
            key=lambda i: (
                round(caixas[i][1] / 0.08),
                sinal * caixas[i][0],
                -caixas[i][2] * caixas[i][3],
            ),
        )

    return resolver(list(range(len(caixas)))) if caixas else []


# ---------------------------------------------------------- cortes por sarjeta


@dataclass
class _Corte:
    a: float  # reta a*x + b*y + c = 0, positiva para baixo/direita
    b: float
    c: float
    nota: float
    medidas: tuple = ()


class _Cortador:
    """Divide a página em quadros seguindo sarjetas e filetes de moldura.

    As cores de fundo são descobertas uma vez, de fora para dentro: muita página tem
    margem de uma cor e sarjeta de outra. Dentro dos quadros a procura para, senão o
    fundo liso de um desenho passaria por sarjeta.
    """

    FOLGA = 3  # irregularidade tolerada no traço, em pixels da imagem reduzida

    def __init__(self, img: np.ndarray, cinza: np.ndarray):
        self.img = img.astype(np.int16)
        self.h, self.w = img.shape[:2]
        self.area = self.h * self.w
        self.cinza = cinza
        self.escuro = (cinza < 62).astype(np.uint8)
        self.notas: list[float] = []
        self.quase = 0  # cortes que quase passaram na região em exame
        self.duvidas = 0  # quadros finais em que sobrou uma divisão provável
        self._mascaras: dict[tuple, np.ndarray] = {}

    def inteiro(self) -> np.ndarray:
        return np.array([[0, 0], [self.w, 0], [self.w, self.h], [0, self.h]], dtype=np.float64)

    # -- cor da sarjeta

    def mascara(self, cor: np.ndarray, tolerancia: int = 0) -> np.ndarray:
        tolerancia = tolerancia or (16 if cor.mean() < 90 else 30)
        chave = (*(int(v) // 6 for v in cor), tolerancia)
        if chave not in self._mascaras:
            dif = np.abs(self.img - np.asarray(cor, np.int16)).max(axis=2)
            self._mascaras[chave] = cv2.medianBlur((dif <= tolerancia).astype(np.uint8), 3)
        return self._mascaras[chave]

    def cor_da_borda(self, poligono: np.ndarray) -> tuple[np.ndarray, float, int] | None:
        """Cor dominante no contorno da região, a fração do contorno que ela ocupa e o quanto varia."""
        (x0, y0, x1, y1), regiao = self._recorte(poligono)
        if regiao is None:
            return None
        miolo = cv2.erode(regiao, np.ones((9, 9), np.uint8), borderValue=0)
        pixels = self.img[y0:y1, x0:x1][(regiao - miolo) > 0]
        if len(pixels) < 50:
            return None
        blocos = (pixels[:, 0] // 16) * 256 + (pixels[:, 1] // 16) * 16 + pixels[:, 2] // 16
        comum = np.bincount(blocos.astype(np.int64)).argmax()
        cor = np.median(pixels[blocos == comum], axis=0)
        perto = np.abs(pixels - cor).max(axis=1) <= 22
        cor = np.median(pixels[perto], axis=0)
        return cor, float(perto.mean()), _variacao(pixels, cor)

    def _recorte(self, poligono: np.ndarray, minimo: int = 24):
        x0, y0 = np.floor(poligono.min(axis=0)).astype(int).clip(0)
        x1, y1 = np.ceil(poligono.max(axis=0)).astype(int)
        x1, y1 = min(int(x1), self.w), min(int(y1), self.h)
        if x1 - x0 < minimo or y1 - y0 < minimo:
            return (x0, y0, x1, y1), None
        regiao = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillConvexPoly(regiao, np.round(poligono - [x0, y0]).astype(np.int32), 1)
        return (int(x0), int(y0), x1, y1), regiao

    # -- cortes

    def cortes(self, poligono: np.ndarray, fundos: list[np.ndarray], finos: bool) -> list[_Corte]:
        """Retas que atravessam a região inteira por cima de sarjeta ou de moldura."""
        (x0, y0, x1, y1), regiao0 = self._recorte(poligono)
        if regiao0 is None:
            return []
        camadas = [(m[y0:y1, x0:x1] & regiao0, False) for m in fundos]
        camadas.append((self.escuro[y0:y1, x0:x1] & regiao0, True))
        saida = []
        for vertical in (False, True):
            regiao = regiao0.T if vertical else regiao0
            alt, larg = regiao.shape
            passo = max(0.013, 2.0 * self.FOLGA / larg)
            limite = 0.03 if finos else 0.29
            lista = [0.0] + [s * k * passo for k in range(1, int(limite / passo) + 2) for s in (1, -1)]
            if not finos:
                lista = [m for m in lista if abs(m) > 0.03]
            for m in lista:
                folga = int(np.ceil(abs(m) * larg / 2)) + 1 if m else 0
                mat = np.float32([[1, 0, 0], [-m, 1, m * larg / 2 + folga]])
                tam = (larg, alt + 2 * folga)

                def torcer(x: np.ndarray, mat=mat, tam=tam, m=m, vertical=vertical) -> np.ndarray:
                    x = np.ascontiguousarray(x.T) if vertical else x
                    return cv2.warpAffine(x, mat, tam, flags=cv2.INTER_NEAREST) if m else x

                reg = torcer(regiao0)
                validos = reg.sum(axis=1, dtype=np.float32)
                util = validos >= 0.5 * larg
                for camada, filete in camadas:
                    masc = torcer(camada)
                    if filete:
                        masc = cv2.morphologyEx(masc, cv2.MORPH_OPEN, np.ones((1, 25), np.uint8))
                    for alfa, beta, nota, medidas in self._retas(
                        reg, masc, validos, util, filete, m, larg / (self.h if vertical else self.w)
                    ):
                        inclinacao = m + beta
                        c0 = alfa - folga - m * larg / 2
                        # v = c0 + inclinacao * u, com (u, v) = (x, y) ou (y, x)
                        if vertical:
                            saida.append(_Corte(1.0, -inclinacao, -(c0 + x0) + inclinacao * y0, nota, medidas))
                        else:
                            saida.append(_Corte(-inclinacao, 1.0, -(c0 + y0) + inclinacao * x0, nota, medidas))
        return saida

    def _retas(self, reg, masc, validos, util, filete, m, comprimento):
        """Candidatas quase horizontais: (posição, inclinação residual, nota)."""
        k = self.FOLGA
        gorda = cv2.dilate(masc, np.ones((2 * k + 1, 1), np.uint8)) & reg
        cobertura = np.where(util, gorda.sum(axis=1, dtype=np.float32) / np.maximum(validos, 1), 0)
        minimo = 0.88 if filete else 0.78
        ok = cobertura >= minimo
        if not ok.any():
            return
        crua = np.where(util, masc.sum(axis=1, dtype=np.float32) / np.maximum(validos, 1), 0)
        bordas = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(np.int8), [0]])))
        x = np.arange(reg.shape[1], dtype=np.float32)
        for ini, fim in zip(bordas[::2], bordas[1::2]):
            topo = np.flatnonzero(crua[ini:fim] >= crua[ini:fim].max() - 0.01)
            r = int(ini + topo[len(topo) // 2])
            alcance = int(fim - ini) + 14
            dentro = reg[r] > 0
            vivo = (gorda[r] > 0) & dentro
            subida = self._corrida(gorda, vivo, r, -1, alcance)
            descida = self._corrida(gorda, vivo, r, 1, alcance)
            cima, baixo = r - subida + k, r + descida - k
            grossura = float(np.median((baixo - cima)[vivo])) + 1
            if grossura < 2:
                continue
            total = max(int(dentro.sum()), 1)
            alfa_c, beta_c, bom_c = self._ajuste(x, cima, vivo)
            alfa_b, beta_b, bom_b = self._ajuste(x, baixo, vivo)
            reto_c, reto_b = bom_c.sum() / total, bom_b.sum() / total
            # Vale a coluna em que pelo menos uma das beiradas segue a reta: do outro
            # lado pode haver arte escura encostada na moldura.
            uniao = float((bom_c | bom_b).sum() / total)
            melhor, pior = max(reto_c, reto_b), min(reto_c, reto_b)
            cob = float(crua[max(ini, r - 1) : r + 2].max())
            limpa = not filete and cob > 0.985 and grossura >= 0.0055 * self.h
            inclinacao = abs(m + beta_c)
            if not self._convence(filete, cob, uniao, melhor, pior, grossura, inclinacao, comprimento, limpa):
                no_meio = 0.07 * len(reg) < r < 0.93 * len(reg)
                if no_meio and uniao >= 0.80 and cob >= 0.74 and inclinacao <= 0.05:
                    self.quase += 1
                continue
            if reto_c >= 0.4 and reto_b >= 0.4:
                alfa, beta = (alfa_c + alfa_b) / 2, (beta_c + beta_b) / 2
            elif melhor >= 0.4:
                desvio = min(grossura / 2, 3.0)
                alfa, beta = (alfa_c + desvio, beta_c) if reto_c > reto_b else (alfa_b - desvio, beta_b)
            else:
                alfa, beta = float(r), 0.0
            nota = 0.30 * min(1.0, float(cobertura[r])) + 0.50 * max(uniao, 0.88 * limpa)
            nota += 0.20 * max(pior, 0.6 * limpa)
            medidas = (filete, float(cobertura[r]), cob, uniao, melhor, pior, grossura / self.h, bool(limpa))
            yield float(alfa), float(beta), float(nota) - (0.06 if filete else 0.0), medidas

    def _convence(self, filete, cob, uniao, melhor, pior, grossura, inclinacao, comprimento, limpa) -> bool:
        """Critério de aceitação, ajustado em 887 cortes rotulados (ver docs/leitura.md).

        Linha inclinada comum em desenho é o falso positivo mais frequente, por isso
        corte inclinado só passa por sarjeta limpa. Filete sozinho, sem sarjeta, só vale
        quase reto e atravessando boa parte da página.
        """
        if filete:
            fino = grossura <= 0.013 * self.h
            return fino and inclinacao <= 0.03 and comprimento >= 0.5 and uniao >= 0.78 and pior >= 0.30
        if melhor < 0.45 and not limpa:
            return False
        if inclinacao <= 0.05:
            return limpa or (cob >= 0.90 and uniao >= 0.72 + inclinacao) or (cob >= 0.66 and uniao >= 0.88)
        return cob >= 0.97 and uniao >= 0.86

    @staticmethod
    def _corrida(masc: np.ndarray, vivo: np.ndarray, r: int, passo: int, alcance: int) -> np.ndarray:
        vivo = vivo.copy()
        total = np.zeros(masc.shape[1], np.float32)
        for j in range(1, alcance):
            i = r + passo * j
            if not 0 <= i < len(masc):
                break
            vivo &= masc[i] > 0
            if not vivo.any():
                break
            total += vivo
        return total

    @staticmethod
    def _ajuste(x, y, vivo) -> tuple[float, float, np.ndarray]:
        """Reta robusta pela beirada e as colunas que ficam em cima dela."""
        nada = np.zeros_like(vivo)
        if vivo.sum() < 12:
            return 0.0, 0.0, nada
        base, inclinacao = float(np.median(y[vivo])), 0.0
        for limite in (8.0, 4.0, 2.5):
            perto = vivo & (np.abs(y - base - inclinacao * x) <= limite)
            if perto.sum() < 12:
                return base, inclinacao, nada
            inclinacao, base = np.polyfit(x[perto], y[perto], 1)
        return float(base), float(inclinacao), vivo & (np.abs(y - base - inclinacao * x) <= 2.2)

    # -- recursão

    def dividir(self, poligono: np.ndarray, nivel: int = 0) -> list[np.ndarray]:
        poligono = self.encolher(poligono)
        if poligono is None:
            return []
        lados = poligono.max(axis=0) - poligono.min(axis=0)
        if nivel > 11 or _area(poligono) < 0.02 * self.area or min(lados) < 0.09 * self.w:
            return [poligono]
        fundos = [self.mascara(c) for c in self.cores]
        self.quase = 0
        for finos in (True, False):
            for corte in sorted(self.cortes(poligono, fundos, finos), key=lambda c: -c.nota):
                antes = _aparar(poligono, -corte.a, -corte.b, -corte.c)
                depois = _aparar(poligono, corte.a, corte.b, corte.c)
                if min(len(antes), len(depois)) < 3:
                    continue
                if min(self._largura(antes, corte), self._largura(depois, corte)) < 0.014 * self.h:
                    continue
                if self._sobra_fina(antes, corte) or self._sobra_fina(depois, corte):
                    continue
                if self._fatia(antes, corte) or self._fatia(depois, corte):
                    continue
                if self._corta_texto(corte, poligono):
                    continue
                cortadas = self._atravessadas(corte, poligono)
                if cortadas:
                    filete, _, cob, uniao, *_ = corte.medidas
                    if filete or cob < 0.93 or uniao < 0.85:
                        continue
                    # Sarjeta contínua pesa mais: a moldura era a soma de dois quadros.
                    self.molduras = [m for m in self.molduras if m not in cortadas]
                self.notas.append(corte.nota)
                return self.dividir(antes, nivel + 1) + self.dividir(depois, nivel + 1)
        self.duvidas += self.quase > 0
        return [poligono]

    @staticmethod
    def _largura(poligono: np.ndarray, corte: _Corte) -> float:
        """Distância máxima da região até a reta de corte."""
        d = np.abs(poligono @ np.array([corte.a, corte.b]) + corte.c)
        return float(d.max() / np.hypot(corte.a, corte.b))

    def tem_desenho(self, caixa: Caixa) -> bool:
        x, y, lw, lh = (int(v) for v in caixa)
        if lw < 1 or lh < 1:
            return False  # traço duplo colado: moldura sem miolo
        return float(self._liso(y, y + lh, x, x + lw).mean()) < 0.90

    def sarjeta_entre(self, a: Caixa, b: Caixa) -> bool:
        """Dois retângulos vizinhos separados por uma faixa com a cor de fundo da página."""
        for eixo in (0, 1):
            outro = 1 - eixo
            p, q = (a, b) if a[eixo] < b[eixo] else (b, a)
            ini, fim = int(p[eixo] + p[eixo + 2]), int(q[eixo])
            de = int(max(p[outro], q[outro]))
            ate = int(min(p[outro] + p[outro + 2], q[outro] + q[outro + 2]))
            if 2 <= fim - ini <= 0.035 * self.h and ate - de > 0.05 * self.h:
                faixa = self._liso(de, ate, ini, fim) if eixo == 0 else self._liso(ini, fim, de, ate)
                if faixa.mean() > 0.5:
                    return True
        return False

    def encostar(self, caixa: Caixa) -> Caixa:
        """Encosta a moldura no desenho, tirando margem e sarjeta que ficaram dentro dela."""
        e = 5
        x0, y0, x1, y1 = caixa[0], caixa[1], caixa[0] + caixa[2], caixa[1] + caixa[3]
        a, b, c, d = max(0, x0 - e), max(0, y0 - e), min(self.w, x1 + e), min(self.h, y1 + e)
        menor = self.encolher(_retangulo((a, b, c - a, d - b)))
        if menor is None:
            return caixa
        (na, nb), (nc, nd) = menor.min(axis=0), menor.max(axis=0)
        # Lado em que não havia nada liso para tirar fica onde o traço foi achado.
        x0, y0 = na if na > a + 1 else x0, nb if nb > b + 1 else y0
        x1, y1 = nc if nc < c - 1 else x1, nd if nd < d - 1 else y1
        return (float(x0), float(y0), float(x1 - x0), float(y1 - y0))

    def encaixar(self, regiao: Caixa, moldura: Caixa) -> Caixa:
        """Acerta a região pelos lados da moldura, um por um.

        O lado muda quando a diferença é sarjeta lisa (a sobra sai) ou quando o traço da
        moldura está mesmo mais para fora (a beirada clara volta). Se há desenho no meio,
        é balão ou figura saindo do quadro, e a região continua como estava.
        """
        fora = [round(v) for v in (regiao[0], regiao[1], regiao[0] + regiao[2], regiao[1] + regiao[3])]
        traco = [round(v) for v in (moldura[0], moldura[1], moldura[0] + moldura[2], moldura[1] + moldura[3])]
        x0, y0 = min(fora[0], traco[0]), min(fora[1], traco[1])
        x1, y1 = max(fora[2], traco[2]), max(fora[3], traco[3])
        arte = 1 - self._liso(y0, y1, x0, x1)
        colunas = arte[traco[1] - y0 : traco[3] - y0].mean(axis=0)
        linhas = arte[:, traco[0] - x0 : traco[2] - x0].mean(axis=1)
        lados = []
        for r, m, perfil, sentido in (
            (fora[0] - x0, traco[0] - x0, colunas, 1), (fora[1] - y0, traco[1] - y0, linhas, 1),
            (fora[2] - x0, traco[2] - x0, colunas, -1), (fora[3] - y0, traco[3] - y0, linhas, -1),
        ):  # fmt: skip
            faixa = perfil[min(r, m) : max(r, m)][::sentido]  # de fora para dentro
            if (m - r) * sentido > 0:
                troca = len(faixa) <= 4 or faixa[4:].max() < 0.05
            else:
                troca = len(faixa) <= 4 or faixa[:5].max() > 0.7
            lados.append(m if troca else r)
        return (float(lados[0] + x0), float(lados[1] + y0), float(lados[2] - lados[0]), float(lados[3] - lados[1]))

    def _sobra_fina(self, parte: np.ndarray, corte: _Corte) -> bool:
        """Tira estreita cheia de desenho: a reta passou por dentro de um quadro."""
        referencia = self.w if corte.a == 1.0 else self.h
        if self._largura(parte, corte) > 0.075 * referencia:
            return False
        (x0, y0, x1, y1), regiao = self._recorte(parte)
        if regiao is None:
            return False
        arte = regiao & (1 - self._liso(y0, y1, x0, x1))
        return float(arte.sum()) > 0.35 * float(regiao.sum())

    def _fatia(self, parte: np.ndarray, corte: _Corte) -> bool:
        """Tira fina demais para ser quadro, com desenho encostado nas laterais.

        É o vão entre as linhas de texto de um balão branco largo: cortar ali perde o balão.
        Número de página e rodapé também são tiras finas, mas com as laterais vazias.
        """
        (x0, y0, x1, y1), regiao = self._recorte(parte, 8)
        menor = self.encolher(parte, 8)
        if menor is None or not self.pequeno(menor):
            return False
        arte = regiao & (1 - self._liso(y0, y1, x0, x1, self.ruido))
        if corte.a == 1.0:
            arte = arte.T
        lado = max(2, round(0.03 * arte.shape[1]))
        return float((arte[:, :lado].any(axis=1) | arte[:, -lado:].any(axis=1)).mean()) > 0.5

    def _corta_texto(self, corte: _Corte, poligono: np.ndarray) -> bool:
        """A reta parte uma fala ao meio e, fora do balão, não há sarjeta que a justifique.

        Balão branco cruza a página de um lado a outro e imita sarjeta. Quando ele cobre a
        sarjeta de verdade, o resto da reta corre limpo dos dois lados.
        """
        normal = np.array([corte.a, corte.b]) / np.hypot(corte.a, corte.b)
        c = corte.c / np.hypot(corte.a, corte.b)
        ao_longo = np.array([-normal[1], normal[0]])
        for bloco in self.textos:
            centros = bloco[:, :2] + bloco[:, 2:] / 2
            if cv2.pointPolygonTest(poligono.astype(np.float32), tuple(float(v) for v in centros.mean(axis=0)), False) < 0:
                continue
            d = centros @ normal + c
            meia = bloco[:, 2:] @ np.abs(normal) / 2  # meia espessura de cada linha, na direção do corte
            if (d - 0.5 * meia > 0).all() or (d + 0.5 * meia < 0).all():
                continue
            corpo = float(np.median(bloco[:, 3]))
            na_reta = [p @ ao_longo for x, y, lw, lh in bloco for p in np.array([[x, y], [x + lw, y + lh]])]
            origem = -c * normal
            limites = poligono @ ao_longo
            passos = np.arange(limites.min(), limites.max(), 2.0)
            fora = passos[(passos < min(na_reta) - corpo) | (passos > max(na_reta) + corpo)]
            if len(fora) < 0.15 * len(passos):
                return True
            pontos = np.round(origem + fora[:, None] * ao_longo).astype(int)
            pontos = pontos[(pontos[:, 0] >= 0) & (pontos[:, 0] < self.w) & (pontos[:, 1] >= 0) & (pontos[:, 1] < self.h)]
            camada = self.escuro if corte.medidas[0] else self._liso(0, self.h, 0, self.w, self.ruido)
            if not len(pontos) or camada[pontos[:, 1], pontos[:, 0]].mean() < 0.92:
                return True
        return False

    def so_texto(self, caixa: Caixa) -> bool:
        """Fora das falas, a caixa é toda lisa: tem balão ou legenda e nenhum desenho."""
        x, y, lw, lh = (int(v) for v in caixa)
        beira = max(3, round(0.01 * self.w))  # a moldura não conta
        livre = np.zeros((lh, lw), bool)
        livre[beira:-beira, beira:-beira] = True
        achou = False
        for bloco in self.textos:
            m = 1.6 * float(np.median(bloco[:, 3]))
            (x0, y0), (x1, y1) = bloco[:, :2].min(axis=0) - m, (bloco[:, :2] + bloco[:, 2:]).max(axis=0) + m
            if intersecao((float(x0), float(y0), float(x1 - x0), float(y1 - y0)), caixa) > 0:
                achou = True
                livre[max(0, int(y0) - y) : max(0, int(y1) - y), max(0, int(x0) - x) : max(0, int(x1) - x)] = False
        pixels = self.img[y : y + lh, x : x + lw][livre].astype(np.int16)
        if not achou or len(pixels) < 50:
            return achou
        return float((np.abs(pixels - np.median(pixels, axis=0)).max(axis=1) > 14).mean()) < 0.05

    def pequeno(self, poligono: np.ndarray) -> bool:
        lw, lh = poligono.max(axis=0) - poligono.min(axis=0)
        return _area(poligono) < 0.011 * self.area or lw < 0.055 * self.w or lh < 0.045 * self.h

    def descobrir_fundos(self) -> np.ndarray | None:
        """Define as cores de fundo da página e devolve a área útil, sem as margens."""
        regiao: np.ndarray | None = self.inteiro()
        self.cores = [self.margem] if self.margem is not None else []
        for _ in range(3):
            regiao = self.encolher(regiao)
            if regiao is None:
                return None
            borda = self.cor_da_borda(regiao)
            if borda is None or borda[1] < 0.55:
                break
            if all(np.abs(borda[0] - c).max() > 10 for c in self.cores):
                self.ruido = max(self.ruido, borda[2]) if self.cores else borda[2]
                self.cores.append(borda[0])
            else:
                break
        if not self.cores:
            # Página sangrada, sem margem: testa os dois fundos mais comuns.
            self.cores = [np.array([252, 252, 252]), np.array([4, 4, 4])]
        return regiao

    def _liso(self, y0: int, y1: int, x0: int, x1: int, tolerancia: int = 0) -> np.ndarray:
        """1 onde o pixel tem alguma das cores de fundo da página."""
        soma = np.zeros((y1 - y0, x1 - x0), np.uint8)
        for cor in self.cores:
            soma |= self.mascara(cor, tolerancia)[y0:y1, x0:x1]
        return soma

    margem: np.ndarray | None = None
    ruido = 30
    """Tolerância da cor da sarjeta, medida nesta página."""
    cores: list[np.ndarray] = []
    molduras: list[Caixa] = []
    textos: list[np.ndarray] = []
    """Linhas de cada fala, em pixels da imagem reduzida: x, y, largura, altura."""

    def _atravessadas(self, corte: _Corte, poligono: np.ndarray) -> list[Caixa]:
        """Molduras desta região cortadas ao meio pela reta."""
        (rx, ry), (mx, my) = poligono.min(axis=0), poligono.max(axis=0)
        regiao = (rx, ry, mx - rx, my - ry)
        achadas = []
        for caixa in self.molduras:
            x, y, lw, lh = caixa
            if intersecao(caixa, regiao) < 0.5 * lw * lh:
                continue  # a reta é infinita, mas o corte só vale dentro da região
            dx, dy = 0.06 * lw, 0.06 * lh
            cantos = np.array([
                [x + dx, y + dy], [x + lw - dx, y + dy],
                [x + dx, y + lh - dy], [x + lw - dx, y + lh - dy],
            ])  # fmt: skip
            d = cantos @ np.array([corte.a, corte.b]) + corte.c
            if d.min() < 0 < d.max():
                achadas.append(caixa)
        return achadas

    def encolher(self, poligono: np.ndarray, minimo: int = 24) -> np.ndarray | None:
        """Tira as beiradas lisas da região. None se ela não tiver desenho."""
        (x0, y0, x1, y1), regiao = self._recorte(poligono, minimo)
        if regiao is None:
            return None
        arte = regiao & (1 - self._liso(y0, y1, x0, x1, self.ruido))
        arte = cv2.morphologyEx(arte, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        if arte.sum() < 0.0012 * self.area:
            return None
        linhas, colunas = _extensao(arte, regiao), _extensao(arte.T, regiao.T)
        ya, yb = _limites(arte, linhas, colunas)
        xa, xb = _limites(arte.T, colunas, linhas)
        for a, b, c in ((1, 0, -(x0 + xa)), (-1, 0, x0 + xb), (0, 1, -(y0 + ya)), (0, -1, y0 + yb)):
            poligono = _aparar(poligono, a, b, c)
            if len(poligono) < 3:
                return None
        return poligono


def _extensao(arte: np.ndarray, regiao: np.ndarray) -> tuple[int, int]:
    """Primeira e última linha com desenho."""
    perfil = arte.sum(axis=1, dtype=np.float32) / np.maximum(regiao.sum(axis=1), 1)
    tem = np.flatnonzero(perfil > 0.012)
    return (int(tem[0]), int(tem[-1]) + 1) if len(tem) else (0, len(perfil))


def _limites(arte: np.ndarray, linhas: tuple[int, int], colunas: tuple[int, int]) -> tuple[int, int]:
    """Extensão do desenho sem o que é do vizinho.

    Balão e figura que saem do quadro ficam dentro da caixa: cortar um balão é pior do
    que incluir um pouco de sarjeta. Só é retirado o pedaço que entrou pela linha de
    corte, isto é, que pertence ao quadro vizinho.
    """
    (ini, fim), (a, b) = linhas, colunas
    if ini <= 3:
        ini += _invasao(arte[ini:fim, a:b])
    if fim >= len(arte) - 3:
        fim -= _invasao(arte[ini:fim, a:b][::-1])
    return ini, max(fim, ini + 1)


def _invasao(arte: np.ndarray) -> int:
    """Altura do que invadiu a região pela ponta; 0 se a ponta já é o próprio quadro."""
    alcance = max(1, int(0.14 * len(arte)))
    perfil = arte.mean(axis=1)
    lado = max(2, round(0.03 * arte.shape[1]))
    pontas = np.maximum(arte[:, :lado].mean(axis=1), arte[:, -lado:].mean(axis=1))
    # Sarjeta limpa de ponta a ponta: o que veio antes dela é do vizinho.
    vazia = (perfil <= 0.012) & (pontas <= 0.02)
    for ini in np.flatnonzero(vazia[:alcance]):
        if vazia[ini : ini + 3].all():
            resto = np.flatnonzero(~vazia[ini:])
            return int(ini + resto[0]) if len(resto) else 0
    forte = np.flatnonzero(perfil[:alcance] > 0.72)
    if not len(forte) or not forte[0] or perfil[: forte[0]].mean() > 0.35:
        return 0
    trecho = arte[: forte[0]]
    nas_pontas = (trecho[:, :lado].any(axis=1) | trecho[:, -lado:].any(axis=1)).mean()
    return int(forte[0]) if nas_pontas < 0.4 else 0


def _variacao(pixels: np.ndarray, cor: np.ndarray) -> int:
    """Quanto a cor de fundo varia: pouco em arquivo digital, muito em papel escaneado."""
    desvio = np.abs(pixels - cor).max(axis=1)
    return int(np.clip(1.3 * np.percentile(desvio[desvio <= 28], 97) + 4, 8, 30))


def _cor_da_margem(img: np.ndarray) -> tuple[np.ndarray, int] | None:
    """Cor da margem da página e o quanto ela varia, se a margem for lisa."""
    h, w = img.shape[:2]
    mx, my = max(3, round(0.018 * w)), max(3, round(0.012 * h))
    margem = np.concatenate([
        img[my // 3 : my].reshape(-1, 3), img[h - my : h - my // 3].reshape(-1, 3),
        img[:, mx // 3 : mx].reshape(-1, 3), img[:, w - mx : w - mx // 3].reshape(-1, 3),
    ]).astype(np.int16)  # fmt: skip
    mediana = np.median(margem, axis=0)
    lisa = (np.abs(margem - mediana).max(axis=1) <= 28).mean() > 0.5
    return (mediana, _variacao(margem, mediana)) if lisa else None


# ----------------------------------------------------------- molduras fechadas


def _evidencia(cinza: np.ndarray, vertical: bool) -> np.ndarray:
    """1 onde há traço ou degrau de tom na direção pedida, com folga de 2 pixels."""
    g = cinza.T if vertical else cinza
    g = np.ascontiguousarray(g)
    degrau = np.abs(cv2.Sobel(g, cv2.CV_16S, 0, 1, ksize=3)) > 95
    ao_longo = np.abs(cv2.Sobel(g, cv2.CV_16S, 1, 0, ksize=3))
    reto = degrau & (np.abs(cv2.Sobel(g, cv2.CV_16S, 0, 1, ksize=3)) > 1.6 * ao_longo)
    return cv2.dilate(reto.astype(np.uint8), np.ones((5, 1), np.uint8))


def _posicoes(ev: np.ndarray, minimo: int, maximo: int) -> list[int]:
    """Linhas do mapa com os trechos contínuos mais longos de evidência."""
    ev = cv2.morphologyEx(ev, cv2.MORPH_CLOSE, np.ones((1, 9), np.uint8))
    corrida = np.zeros(len(ev), np.int32)
    maior = np.zeros(len(ev), np.int32)
    for coluna in ev.T:
        corrida = (corrida + 1) * (coluna > 0)
        np.maximum(maior, corrida, out=maior)
    escolhidas: list[int] = []
    for i in np.argsort(-maior, kind="stable"):
        if maior[i] < minimo or len(escolhidas) >= maximo:
            break
        if all(abs(i - j) > 5 for j in escolhidas):
            escolhidas.append(int(i))
    return sorted(escolhidas)


def _molduras(cinza: np.ndarray, caixa: Caixa) -> list[tuple[Caixa, float]]:
    """Quadros desenhados por cima de uma arte maior: quatro lados e quatro cantos."""
    h, w = cinza.shape
    x0, y0 = int(caixa[0]), int(caixa[1])
    x1, y1 = min(w, int(caixa[0] + caixa[2])), min(h, int(caixa[1] + caixa[3]))
    g = cinza[y0:y1, x0:x1]
    alt, larg = g.shape
    ev_h, ev_v = _evidencia(g, False), _evidencia(g, True)
    # A beirada da região também serve de lado para um quadro encostado nela.
    ev_h[:3] = ev_h[-3:] = 1
    ev_v[:3] = ev_v[-3:] = 1
    ys = _posicoes(ev_h, round(0.12 * w), 30)
    xs = _posicoes(ev_v, round(0.07 * h), 30)
    ys, xs = sorted({1, alt - 2, *ys}), sorted({1, larg - 2, *xs})
    # Moldura desenhada à mão entorta alguns pixels: a conferência dos lados é mais folgada.
    ev_h, ev_v = (cv2.dilate(e, np.ones((5, 1), np.uint8)) for e in (ev_h, ev_v))
    ac_h = np.pad(np.cumsum(ev_h[ys], axis=1, dtype=np.int32), ((0, 0), (1, 0)))
    ac_v = np.pad(np.cumsum(ev_v[xs], axis=1, dtype=np.int32), ((0, 0), (1, 0)))

    def lado(ac: np.ndarray, i: int, a: int, b: int) -> float:
        """Cobertura do lado, valendo também o pior dos dois cantos."""
        ponta = max(8, round(0.12 * (b - a)))
        todo = (ac[i, b] - ac[i, a]) / (b - a)
        cantos = min(ac[i, a + ponta] - ac[i, a], ac[i, b] - ac[i, b - ponta]) / ponta
        return min(todo, 0.35 + 0.65 * cantos)

    pares_y = [(i, j) for i in range(len(ys)) for j in range(i + 1, len(ys)) if ys[j] - ys[i] >= 0.075 * h]
    pares_x = [(i, j) for i in range(len(xs)) for j in range(i + 1, len(xs)) if xs[j] - xs[i] >= 0.13 * w]
    if not pares_x or not pares_y:
        return []
    verticais = np.array([[lado(ac_v, k, ys[i], ys[j]) for i, j in pares_y] for k in range(len(xs))])
    horizontais = np.array([[lado(ac_h, k, xs[i], xs[j]) for i, j in pares_x] for k in range(len(ys))])
    achados: list[tuple[Caixa, float]] = []
    iy, jy = np.array(pares_y).T
    for n, (i, j) in enumerate(pares_x):
        lados = np.stack([verticais[i], verticais[j], horizontais[iy, n], horizontais[jy, n]])
        for m in np.flatnonzero((lados.min(axis=0) >= 0.74) & (lados.mean(axis=0) >= 0.86)):
            cx = (xs[i], ys[iy[m]], xs[j] - xs[i], ys[jy[m]] - ys[iy[m]])
            if 0.022 * h * w < cx[2] * cx[3] < 0.86 * alt * larg:
                achados.append(((float(cx[0] + x0), float(cx[1] + y0), float(cx[2]), float(cx[3])), float(lados[:, m].mean())))
    return _sem_somas(achados, 0.009 * h)


def _lados_comuns(a: Caixa, b: Caixa, folga: float) -> int:
    """Quantos lados de um retângulo coincidem com os do outro."""
    pares = ((a[0], b[0]), (a[1], b[1]), (a[0] + a[2], b[0] + b[2]), (a[1] + a[3], b[1] + b[3]))
    return sum(abs(p - q) <= folga for p, q in pares)


def _sem_somas(achados: list[tuple[Caixa, float]], folga: float) -> list[tuple[Caixa, float]]:
    """Tira retângulos que são só a soma de quadros vizinhos e resolve sobreposições."""
    achados = sorted(achados, key=lambda t: -t[1])
    unicos: list[tuple[Caixa, float]] = []
    for cx, nota in achados:
        if all(iou(cx, o) < 0.80 for o, _ in unicos):
            unicos.append((cx, nota))

    def soma(grande: Caixa) -> bool:
        """Há um menor dentro dele encostado em três dos seus lados."""
        area = grande[2] * grande[3]
        for menor, _ in unicos:
            if menor[2] * menor[3] < 0.88 * area and intersecao(menor, grande) > 0.95 * menor[2] * menor[3]:
                if _lados_comuns(menor, grande, folga) >= 3:
                    return True
        return False

    simples = sorted((t for t in unicos if not soma(t[0])), key=lambda t: -t[0][2] * t[0][3])
    finais: list[tuple[Caixa, float]] = []
    descartados: set[int] = set()
    for i, (cx, nota) in enumerate(simples):
        if i in descartados:
            continue
        area = cx[2] * cx[3]
        internos: list[int] = []
        for j in sorted(range(i + 1, len(simples)), key=lambda j: -simples[j][1]):
            c = simples[j][0]
            if intersecao(c, cx) > 0.93 * c[2] * c[3] and all(
                intersecao(c, simples[k][0]) < 0.10 * min(c[2] * c[3], simples[k][0][2] * simples[k][0][3]) for k in internos
            ):
                internos.append(j)
        ocupado = sum(simples[j][0][2] * simples[j][0][3] for j in internos) / area
        if len(internos) >= 2 and ocupado > 0.33:
            continue  # é a página ou uma arte de fundo; os quadros são os de dentro
        # Um retângulo isolado dentro de um quadro costuma ser janela, porta ou monitor.
        descartados.update(
            j for j in range(i + 1, len(simples)) if intersecao(simples[j][0], cx) > 0.5 * simples[j][0][2] * simples[j][0][3]
        )
        if all(intersecao(cx, o) < 0.12 * min(area, o[2] * o[3]) for o, _ in finais):
            finais.append((cx, nota))
    return finais


# ------------------------------------------------------------------- detecção


def detectar(img: np.ndarray, direita_para_esquerda: bool = False, textos: list[list[Caixa]] = ()) -> Deteccao:
    """Quadros da página em ordem de leitura, com coordenadas de 0 a 1.

    `textos` são as linhas de cada fala, em pixels de `img`. Com elas, nenhum corte passa
    por dentro de um balão.
    """
    peq, escala = imagem.limitar(img, LADO_DE_TRABALHO)
    h, w = peq.shape[:2]
    # Filete de 1 ou 2 pixels some na redução; aqui o tom mais escuro da vizinhança prevalece.
    cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if escala < 1:
        lado = max(2, round(1 / escala))
        cinza = cv2.resize(cv2.erode(cinza, np.ones((lado, lado), np.uint8)), (w, h), interpolation=cv2.INTER_AREA)
    cortador = _Cortador(peq, cinza)
    cortador.textos = [np.array(bloco, np.float64).reshape(-1, 4) * escala for bloco in textos if len(bloco)]
    if margem := _cor_da_margem(peq):
        cortador.margem, cortador.ruido = margem
    util = cortador.descobrir_fundos()
    molduras = [(cortador.encostar(m), nota) for m, nota in _molduras(cinza, (0.0, 0.0, float(w), float(h)))]
    cortador.molduras = [m for m, _ in molduras]
    regioes = cortador.dividir(util) if util is not None else []
    clareza = float(np.mean(cortador.notas)) if cortador.notas else 0.45
    itens: list[tuple[np.ndarray, Caixa, float, str]] = []
    for q in regioes:
        x, y = q.min(axis=0)
        lw, lh = q.max(axis=0) - q.min(axis=0)
        if _area(q) < 0.011 * h * w or lw < 0.055 * w or lh < 0.035 * h:
            continue
        itens.append((q, (float(x), float(y), float(lw), float(lh)), clareza, "sarjeta"))
    itens = _combinar(itens, [m for m in molduras if m[0] in cortador.molduras], cortador)
    itens = _abrigar(_devolver_legendas(itens, cortador), cortador)
    cor_final = cortador.cores[-1]

    avisos: list[str] = []
    if not itens:
        tudo = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64)
        itens = [(tudo, (0.0, 0.0, float(w), float(h)), 0.4, "pagina")]
    if len(itens) == 1:
        avisos.append("Um quadro só: pode ser página inteira ou falha na detecção.")
    if cortador.duvidas:
        avisos.append(f"Possível divisão não confirmada em {cortador.duvidas} quadro(s).")
    if any(i[3] in ("moldura", "fundo") for i in itens):
        avisos.append("Há quadro por cima de arte maior: confira os limites.")
    if len(itens) > 1 and any(cortador.so_texto(i[1]) for i in itens):
        avisos.append("Há balão ou legenda separado como quadro: confira se é parte do vizinho.")
    if len(itens) > 12:
        avisos.append(f"{len(itens)} quadros: confira se não houve corte a mais.")
    maior = max(i[1][2] * i[1][3] for i in itens) / (h * w)
    if len(itens) > 1 and maior > 0.62:
        avisos.append("Um quadro ocupa quase a página toda: pode haver quadros juntos.")

    ordem = ordenar([(x / w, y / h, a / w, b / h) for _, (x, y, a, b), *_ in itens], direita_para_esquerda)
    quadros = []
    for pos, k in enumerate(ordem, 1):
        q, (x, y, lw, lh), conf, metodo = itens[k]
        quadros.append(
            Quadro(
                ordem=pos,
                caixa=(round(x / w, 5), round(y / h, 5), round(lw / w, 5), round(lh / h, 5)),
                poligono=[(round(float(px) / w, 5), round(float(py) / h, 5)) for px, py in q],
                confianca=round(min(0.99, conf), 3),
                metodo=metodo,
            )
        )
    media = float(np.mean([q.confianca for q in quadros]))
    if len(quadros) == 1:
        media = min(media, 0.6)
    cor = tuple(int(v) for v in cor_final) if cor_final is not None else None
    return Deteccao(quadros, cor, round(media, 3), avisos)


def _combinar(itens: list, molduras: list[tuple[Caixa, float]], cortador: _Cortador) -> list:
    """Junta as regiões cortadas com as molduras confirmadas.

    Moldura que coincide com a região só acerta a caixa. Moldura menor que a região é
    quadro sobreposto: sai separado, e o que sobra livre da arte de fundo vira outro.
    """
    folga = 0.012 * cortador.h
    molduras = [m for m in molduras if cortador.tem_desenho(m[0])]
    saida, usadas = [], set()
    for item in itens:
        _, cx, conf, _ = item
        area = cx[2] * cx[3]
        dentro = [k for k, (m, _) in enumerate(molduras) if intersecao(m, cx) > 0.80 * m[2] * m[3]]
        usadas.update(dentro)
        igual = [k for k in dentro if iou(molduras[k][0], cx) > 0.88]
        if igual:
            m, nota = molduras[igual[0]]
            m = cortador.encaixar(cx, m)
            saida.append((_retangulo(m), m, max(conf, nota), "sarjeta"))
            continue
        # Encostar em três lados não é sobreposição: é uma divisão que o corte já recusou.
        # Só vale se houver sarjeta entre ela e a vizinha (um balão pode cobrir parte).
        dentro = [
            k
            for k in dentro
            if _lados_comuns(molduras[k][0], cx, folga) < 3
            or any(cortador.sarjeta_entre(molduras[k][0], molduras[j][0]) for j in dentro if j != k)
        ]
        if not dentro:
            saida.append(item)
            continue
        saida += [(_retangulo(molduras[k][0]), molduras[k][0], 0.95 * molduras[k][1], "moldura") for k in dentro]
        livre = _maior_faixa_livre(cx, [molduras[k][0] for k in dentro])
        if livre and livre[2] * livre[3] > 0.12 * area and min(livre[2] / cortador.w, livre[3] / cortador.h) > 0.06:
            saida.append((_retangulo(livre), livre, 0.7, "fundo"))
    saida += [
        (_retangulo(m), m, 0.9 * nota, "moldura")
        for k, (m, nota) in enumerate(molduras)
        if k not in usadas and all(intersecao(m, i[1]) < 0.3 * m[2] * m[3] for i in saida)
    ]
    return saida


def _devolver_legendas(itens: list, cortador: _Cortador) -> list:
    """Recordatório da cor da sarjeta, de um lado a outro do quadro, sai como tira separada: volta para o quadro."""
    itens = list(itens)
    for tira in sorted(itens, key=lambda i: i[1][2] * i[1][3]):
        x, y, lw, lh = tira[1]
        if lh > 0.14 * cortador.h:
            continue
        texto = 0.0
        for bloco in cortador.textos:
            m = 0.6 * float(np.median(bloco[:, 3]))
            (x0, y0), (x1, y1) = bloco[:, :2].min(axis=0) - m, (bloco[:, :2] + bloco[:, 2:]).max(axis=0) + m
            texto += intersecao((x0, y0, x1 - x0, y1 - y0), tira[1])
        if texto < 0.5 * lw * lh:
            continue
        for k, (_, o, conf, metodo) in enumerate(itens):
            vao = max(o[1] - y - lh, y - o[1] - o[3])
            alinhado = abs(o[0] - x) < 0.05 * cortador.w and abs(o[0] + o[2] - x - lw) < 0.05 * cortador.w
            if o is not tira[1] and alinhado and abs(vao) <= 0.006 * cortador.h:
                a, b = min(x, o[0]), min(y, o[1])
                junta = (a, b, max(x + lw, o[0] + o[2]) - a, max(y + lh, o[1] + o[3]) - b)
                itens[k] = (_retangulo(junta), junta, conf, metodo)
                itens = [i for i in itens if i[1] is not tira[1]]
                break
    return itens


def _abrigar(itens: list, cortador: _Cortador) -> list:
    """Estica o quadro até conter as falas que são dele e passam um pouco da beirada."""
    itens = list(itens)
    for bloco in cortador.textos:
        (x0, y0), (x1, y1) = bloco[:, :2].min(axis=0), (bloco[:, :2] + bloco[:, 2:]).max(axis=0)
        fala = (float(x0), float(y0), float(x1 - x0), float(y1 - y0))
        area = fala[2] * fala[3]
        k = max(range(len(itens)), key=lambda i: intersecao(itens[i][1], fala), default=None)
        if k is None or not 0.5 * area < intersecao(itens[k][1], fala) < 0.97 * area:
            continue
        poligono, cx, conf, metodo = itens[k]
        m = 0.5 * float(np.median(bloco[:, 3]))  # a borda do balão fica a mais ou menos meia linha do texto
        a, b = min(cx[0], max(0.0, x0 - m)), min(cx[1], max(0.0, y0 - m))
        c, d = max(cx[0] + cx[2], min(cortador.w, x1 + m)), max(cx[1] + cx[3], min(cortador.h, y1 + m))
        nova = (float(a), float(b), float(c - a), float(d - b))
        esticou = max(cx[0] - a, cx[1] - b, nova[2] - cx[2] - cx[0] + a, nova[3] - cx[3] - cx[1] + b)
        invade = max((intersecao(nova, o[1]) - intersecao(cx, o[1]) for i, o in enumerate(itens) if i != k), default=0.0)
        if esticou > 0.06 * cortador.h or invade > 0.004 * cortador.area:
            continue
        cantos = np.array([[x0 - m, y0 - m], [x1 + m, y0 - m], [x1 + m, y1 + m], [x0 - m, y1 + m]])
        cantos = np.clip(cantos, 0, [cortador.w, cortador.h])
        casco = cv2.convexHull(np.vstack([poligono, cantos]).astype(np.float32))[:, 0].astype(np.float64)
        reto = _area(poligono) > 0.985 * cx[2] * cx[3]
        itens[k] = (_retangulo(nova) if reto else casco, nova, conf, metodo)
    return itens


def _retangulo(cx: Caixa) -> np.ndarray:
    x, y, a, b = cx
    return np.array([[x, y], [x + a, y], [x + a, y + b], [x, y + b]], dtype=np.float64)


def _maior_faixa_livre(fora: Caixa, ocupados: list[Caixa]) -> Caixa | None:
    """Maior retângulo da região que não encosta em nenhum quadro sobreposto."""
    x0, y0, x1, y1 = fora[0], fora[1], fora[0] + fora[2], fora[1] + fora[3]
    ys = sorted({y0, y1, *(o[1] for o in ocupados), *(o[1] + o[3] for o in ocupados)})
    xs = sorted({x0, x1, *(o[0] for o in ocupados), *(o[0] + o[2] for o in ocupados)})
    melhor, area = None, 0.0
    for i, ya in enumerate(ys):
        for yb in ys[i + 1 :]:
            for j, xa in enumerate(xs):
                for xb in xs[j + 1 :]:
                    cx = (xa, ya, xb - xa, yb - ya)
                    if cx[2] * cx[3] > area and all(intersecao(cx, o) < 0.01 * cx[2] * cx[3] for o in ocupados):
                        melhor, area = cx, cx[2] * cx[3]
    return melhor
