"""Direção de câmera no padrão HQ ABERTA.

A página fica aberta na largura do vídeo sempre que dá. O quadro aparece inteiro antes de
qualquer aproximação, a aproximação só acontece com motivo, e o que ainda não foi contado
fica coberto. Se não há tempo para um movimento suave, o movimento encolhe: nunca acelera.

Uma vista é [cx, cy, largura]: centro em fração da página e largura visível em fração da
largura da página (1.0 = página inteira na largura; menor = mais perto).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import tempo
from .decupagem import Cena, Projeto

ABERTA = 1.04
QUADRO_MAIS_PERTO = 0.66
INTERESSE_MAIS_PERTO = 0.46
RAZAO_MAXIMA = 0.60
"""A aproximação nunca mostra menos que 60% do enquadramento do quadro inteiro."""
GANHO_MINIMO = 0.80
"""Aproximação que mostraria mais que 80% do quadro inteiro não compensa: a câmera fica."""
AMPLIACAO_MAXIMA = 2.6
MOSTRAR_INTEIRO = 1.0
VELOCIDADE_NO_QUADRO = 0.30
VELOCIDADE_ENTRE_QUADROS = 0.95
VELOCIDADE_DO_ZOOM = 0.28
"""Picos: deslocamento em larguras de tela por segundo; zoom em ln(escala) por segundo."""
DERIVA = 0.006
DERIVA_MAXIMA = 0.035
RABICHO = 0.025
"""O rabicho passa da caixa do balão: balão fora da tela precisa ficar a essa distância da borda."""
PICO = 1.875  # velocidade máxima da curva suave em relação à média
TEMPO_DE_TRANSICAO = {"corte": 0.0, "fusao": 0.5, "deslizar": 0.7, "escurecer": 0.8}


@dataclass(frozen=True)
class Vista:
    cx: float
    cy: float
    largura: float

    def lista(self) -> list[float]:
        return [round(self.cx, 5), round(self.cy, 5), round(self.largura, 5)]


@dataclass(frozen=True)
class Formato:
    """Proporções que ligam a página à tela."""

    razao_pagina: float  # altura / largura da página
    razao_tela: float  # largura / altura do vídeo
    minimo_quadro: float = QUADRO_MAIS_PERTO
    minimo_interesse: float = INTERESSE_MAIS_PERTO

    def altura(self, largura: float) -> float:
        """Altura visível, em fração da altura da página."""
        return largura / (self.razao_tela * self.razao_pagina)

    def retangulo(self, v: Vista) -> tuple[float, float, float, float]:
        h = self.altura(v.largura)
        return v.cx - v.largura / 2, v.cy - h / 2, v.largura, h


@dataclass(frozen=True)
class Folha:
    """Como a página aparece num momento: quadro ativo em destaque e regiões cobertas."""

    pagina: str
    ativo: tuple[tuple[float, float], ...] | None
    cobertos: tuple[tuple[tuple[float, float], ...], ...] = ()
    """Polígonos cobertos. O quadro ativo nunca é atingido por eles."""
    dentro: tuple[tuple[float, float], ...] = ()
    """Parte do próprio quadro ativo que ainda não pode aparecer."""


@dataclass(frozen=True)
class Movimento:
    t0: float
    t1: float
    de: Vista
    ate: Vista


@dataclass
class Tomada:
    """Trecho do vídeo governado por uma cena, já em tempo absoluto."""

    cena: Cena
    entra: float
    sai: float
    folhas: list[tuple[float, Folha]] = field(default_factory=list)
    """(instante em que começa a valer, folha)."""
    movimentos: list[Movimento] = field(default_factory=list)
    base: Vista = Vista(0.5, 0.5, ABERTA)
    transicao: str = "corte"
    tempo_transicao: float = 0.0
    formato: Formato | None = None

    def vista(self, t: float) -> Vista:
        v = self.base
        for m in self.movimentos:
            if t >= m.t1:
                v = m.ate
            elif t > m.t0:
                v = interpolar(m.de, m.ate, suave((t - m.t0) / (m.t1 - m.t0)))
                break
            else:
                break
        # Deriva quase imperceptível: evita imagem congelada sem parecer mudança de escala.
        passado = max(0.0, min(t, self.sai + 1) - self.entra)
        return Vista(v.cx, v.cy, v.largura * math.exp(-min(DERIVA * passado, DERIVA_MAXIMA)))


# ------------------------------------------------------------------ geometria


def suave(u: float) -> float:
    """Curva de aceleração sem tranco: velocidade e aceleração nulas nas pontas."""
    u = min(1.0, max(0.0, u))
    return u * u * u * (10 + u * (6 * u - 15))


def interpolar(a: Vista, b: Vista, s: float) -> Vista:
    """Zoom em escala logarítmica com ponto fixo: a imagem não escorrega durante a aproximação."""
    largura = a.largura * (b.largura / a.largura) ** s
    # `peso` mistura as duas fórmulas para não haver salto quando a escala quase não muda.
    zoom = abs(math.log(b.largura / a.largura))
    fixo = (a.largura - largura) / (a.largura - b.largura) if zoom > 1e-6 else s
    peso = min(1.0, zoom / 0.15)
    g = peso * fixo + (1 - peso) * s
    return Vista(a.cx + (b.cx - a.cx) * g, a.cy + (b.cy - a.cy) * g, largura)


def distancia(a: Vista, b: Vista, f: Formato) -> float:
    """Deslocamento visto na tela, em larguras de tela."""
    media = math.sqrt(a.largura * b.largura)
    return math.hypot(b.cx - a.cx, (b.cy - a.cy) * f.razao_pagina) / media


def limitar(v: Vista, f: Formato) -> Vista:
    """Mantém a janela sobre a página, sem mostrar vazio de um lado só."""
    borda = 0.02
    h = f.altura(v.largura)
    cx = 0.5 if v.largura >= 1 - 2 * borda else min(max(v.cx, v.largura / 2 - borda), 1 - v.largura / 2 + borda)
    by = borda / f.razao_pagina
    cy = 0.5 if h >= 1 + 2 * by else min(max(v.cy, h / 2 - by), 1 - h / 2 + by)
    return Vista(cx, cy, v.largura)


def enquadrar(caixa, f: Formato, minimo: float, folga: float = 0.025) -> Vista:
    """Menor janela que contém a caixa inteira, respeitando o limite de aproximação."""
    x, y, w, h = caixa
    por_largura = w + 2 * folga
    por_altura = (h * f.razao_pagina + 2 * folga) * f.razao_tela
    return limitar(Vista(x + w / 2, y + h / 2, max(por_largura, por_altura, minimo)), f)


def vista_do_quadro(caixa, f: Formato, minimo: float) -> Vista:
    """Enquadramento do quadro inteiro. Quadro largo fica com a página aberta."""
    v = enquadrar(caixa, f, max(minimo, f.minimo_quadro))
    if 0.80 < v.largura < ABERTA:
        v = limitar(Vista(v.cx, v.cy, ABERTA), f)
        # A página aberta pode precisar subir ou descer para caber o quadro todo.
        x, y, w, h = caixa
        alto = f.altura(ABERTA)
        if h <= alto:
            cy = min(max(v.cy, y + h - alto / 2), y + alto / 2)
            v = Vista(v.cx, cy, ABERTA)
    return v


def contem(v: Vista, caixa, f: Formato, tolerancia: float = 0.004) -> bool:
    x, y, w, h = f.retangulo(v)
    cx, cy, cw, ch = caixa
    return x - tolerancia <= cx and y - tolerancia <= cy and cx + cw <= x + w + tolerancia and cy + ch <= y + h + tolerancia


def parte_visivel(v: Vista, caixa, f: Formato) -> float:
    x, y, w, h = f.retangulo(v)
    cx, cy, cw, ch = caixa
    lx = max(0.0, min(x + w, cx + cw) - max(x, cx))
    ly = max(0.0, min(y + h, cy + ch) - max(y, cy))
    return lx * ly / (cw * ch) if cw * ch > 0 else 0.0


def _com_rabicho(r: dict, f: Formato) -> tuple[float, float, float, float]:
    x, y, w, h = r["caixa"]
    mx = RABICHO if r["tipo"] == "balao" else 0.0
    my = mx / f.razao_pagina
    return x - mx, y - my, w + 2 * mx, h + 2 * my


def cortados(v: Vista, regioes: list[dict], f: Formato) -> list[dict]:
    """Balões e rostos que a borda da tela corta: nem inteiros dentro, nem inteiros fora."""
    return [r for r in regioes if parte_visivel(v, r["caixa"], f) < 0.98 and parte_visivel(v, _com_rabicho(r, f), f) > 0.02]


def _parada(v: Vista) -> Vista:
    """A mesma vista no fim da cena, depois da deriva."""
    return Vista(v.cx, v.cy, v.largura * math.exp(-DERIVA_MAXIMA))


def proteger(v: Vista, alvo, regioes: list[dict], f: Formato, teto: float) -> Vista:
    """Ajusta a janela para não cortar rosto nem balão, sem perder o alvo de vista."""
    if not cortados(v, regioes, f) and not cortados(_parada(v), regioes, f):
        return v
    escala, ix, iy = (
        x.ravel() for x in np.meshgrid([1.0, 1.06, 1.12, 1.2, 1.3], np.arange(-6, 7), np.arange(-6, 7), indexing="ij")
    )
    largura = np.minimum(v.largura * escala, teto)
    altura = f.altura(largura)
    borda = 0.02
    by = borda / f.razao_pagina
    cx, cy = v.cx + ix * 0.03 * largura, v.cy + iy * 0.03 * altura
    cx = np.where(largura >= 1 - 2 * borda, 0.5, np.minimum(np.maximum(cx, largura / 2 - borda), 1 - largura / 2 + borda))
    cy = np.where(altura >= 1 + 2 * by, 0.5, np.minimum(np.maximum(cy, altura / 2 - by), 1 - altura / 2 + by))

    def visivel(caixa, aperto: float = 1.0) -> np.ndarray:
        x, y, w, h = caixa
        mx, my = largura * aperto / 2, altura * aperto / 2
        lx = np.minimum(cx + mx, x + w) - np.maximum(cx - mx, x)
        ly = np.minimum(cy + my, y + h) - np.maximum(cy - my, y)
        return np.clip(lx, 0, None) * np.clip(ly, 0, None) / (w * h)

    fim = math.exp(-DERIVA_MAXIMA)
    custo = 0.6 * (escala - 1) + 0.05 * np.hypot(ix, iy) / 6
    for r in regioes:
        fora = _com_rabicho(r, f)
        corta = np.zeros(len(cx), bool)
        for aperto in (1.0, fim):
            corta |= (visivel(r["caixa"], aperto) < 0.98) & (visivel(fora, aperto) > 0.02)
        custo += corta * (3.0 if r["tipo"] == "rosto" else 1.0) * (0.5 + 0.5 * visivel(r["caixa"]))
    custo[visivel(alvo, fim) < 0.97] = np.inf
    i = int(np.argmin(custo))
    return Vista(float(cx[i]), float(cy[i]), float(largura[i])) if np.isfinite(custo[i]) else v


# -------------------------------------------------------------- planejamento


def _formato(projeto: Projeto, pagina: dict) -> Formato:
    v = projeto.video
    return Formato(
        pagina["altura"] / pagina["largura"],
        v["largura"] / v["altura"],
        v.get("minimo_quadro", QUADRO_MAIS_PERTO),
        v.get("minimo_interesse", INTERESSE_MAIS_PERTO),
    )


def _limite_de_nitidez(projeto: Projeto, pagina: dict) -> float:
    return projeto.video["largura"] / (pagina["largura"] * AMPLIACAO_MAXIMA)


def regioes_do_quadro(biblioteca, quadro: dict, razao_pagina: float) -> list[dict]:
    """Balões e rostos do quadro, que o enquadramento deve respeitar.

    Balões encostados contam como um só: cortar entre eles deixa meio balão na borda.
    Frase lida sem que o contorno do balão fosse achado também conta, com folga maior.
    """
    grupos: list[dict] = []
    avulsos = []
    textos = [t for t in biblioteca.textos(quadro["pagina"]) if t["quadro"] == quadro["id"]]
    for t in textos:
        sem_contorno = t["tipo"] == "solto"
        if sem_contorno and (len(t["texto"].split()) < 2 or sum(c.isalpha() for c in t["texto"]) < 8):
            avulsos.append(t)  # onomatopeia, quase sempre
            continue
        folga = 0.022 if sem_contorno else 0.008
        x, y, w, h = t["caixa"]
        novo = [x - folga, y - folga / razao_pagina, x + w + folga, y + h + folga / razao_pagina]
        nome = t["texto"][:40]
        juntou = True
        while juntou:
            juntou = False
            for g in grupos:
                a = g["lados"]
                if novo[0] < a[2] and a[0] < novo[2] and novo[1] < a[3] and a[1] < novo[3]:
                    novo = [min(novo[0], a[0]), min(novo[1], a[1]), max(novo[2], a[2]), max(novo[3], a[3])]
                    nome, juntou, sem_contorno = g["nome"], True, sem_contorno or g["sem_contorno"]
                    grupos.remove(g)
                    break
        grupos.append({"lados": novo, "nome": nome, "sem_contorno": sem_contorno})
    for t in avulsos:
        # Palavra única encostada numa fala sem contorno: é o começo ou o fim do mesmo balão.
        x, y, w, h = t["caixa"]
        for g in grupos:
            a = g["lados"]
            if g["sem_contorno"] and x < a[2] and a[0] < x + w and y < a[3] and a[1] < y + h:
                g["lados"] = [
                    min(x - 0.022, a[0]),
                    min(y - 0.022 / razao_pagina, a[1]),
                    max(x + w + 0.022, a[2]),
                    max(y + h, a[3]),
                ]
    baloes = [
        {"caixa": [a[0], a[1], a[2] - a[0], a[3] - a[1]], "tipo": "balao", "nome": g["nome"]}
        for g in grupos for a in [g["lados"]]
    ]  # fmt: skip
    return baloes + [p for p in quadro["interesse"] if p.get("tipo") == "rosto"]


def planejar(projeto: Projeto, biblioteca) -> list[Tomada]:
    """Calcula os enquadramentos das cenas e devolve as tomadas prontas para montar.

    Cena ajustada à mão ou já aprovada mantém o enquadramento, mesmo que as vizinhas mudem.
    Planejar duas vezes dá sempre o mesmo resultado.
    """
    tempos = projeto.tempos
    tomadas: list[Tomada] = []
    paginas: dict[str, dict] = {}
    for cena in projeto.cenas:
        anterior = tomadas[-1] if tomadas else None
        if not cena.quadro:
            tomadas.append(Tomada(cena, cena.inicio, cena.termino))
            continue
        quadro = biblioteca.quadro(cena.quadro)
        pagina = paginas.setdefault(quadro["pagina"], biblioteca.pagina(quadro["pagina"]))
        f = _formato(projeto, pagina)
        minimo = _limite_de_nitidez(projeto, pagina)
        regioes = regioes_do_quadro(biblioteca, quadro, f.razao_pagina)
        mesma = bool(anterior and anterior.folhas and anterior.folhas[-1][1].pagina == pagina["id"])
        repetido = mesma and anterior.cena.quadro == cena.quadro
        inteiro = vista_do_quadro(cena.caixa_quadro, f, minimo)
        definida = bool(cena.enquadramento_inicial and cena.enquadramento_final)
        fixa = definida and (cena.ajuste_manual or cena.situacao == "aprovada")
        if not fixa:
            seguidas = [t.cena.movimento for t in tomadas[-2:]]
            cansou = len(seguidas) == 2 and all(m in ("aproximar", "entre_personagens") for m in seguidas)
            _dirigir(cena, inteiro, regioes, f, minimo, anterior if repetido else None, cansou)
        inicial = Vista(*cena.enquadramento_inicial)
        final = Vista(*cena.enquadramento_final)
        _escolher_transicao(cena, anterior, pagina, mesma, inicial, f)
        t = _tomada(cena, anterior, inicial, final, f, tempos, repetido, None if fixa else regioes)
        t.folhas = _folhas(projeto, biblioteca, cena, quadro, t, tempos)
        tomadas.append(t)
    for a, b in zip(tomadas, tomadas[1:]):
        a.sai = b.entra
    if tomadas:
        tomadas[-1].sai = tempos.duracao
    return tomadas


def _dirigir(cena: Cena, inteiro: Vista, regioes, f: Formato, minimo: float, continua: Tomada | None, cansou: bool) -> None:
    """Escolhe o movimento e escreve o motivo. Sem motivo narrativo, a câmera fica no quadro inteiro."""
    alvo, pedido = cena.regiao_interesse, cena.movimento_pedido
    onde = f" quando a narração diz “{_limpa(cena.palavra_movimento)}”" if cena.palavra_movimento else ""
    inicial, final, movimento = inteiro, inteiro, "parado"
    motivo = "Quadro inteiro: a narração descreve a cena toda."
    rostos = [r for r in regioes if r["tipo"] == "rosto"]
    if pedido == "parado":
        motivo = "Quadro inteiro, por escolha de quem revisou."
    elif pedido in ("pan_horizontal", "pan_vertical", "diagonal"):
        inicial, final = _percurso(cena.caixa_quadro, alvo, pedido, inteiro, f, minimo)
        movimento, motivo = pedido, f"Percorre o quadro na ordem em que ele conta a cena{onde}."
    elif pedido == "entre_personagens" and len(rostos) > 1:
        de, ate = _dupla(cena.narracao, rostos)
        limite = max(minimo, f.minimo_interesse, RAZAO_MAXIMA * inteiro.largura)
        inicial, final = (
            proteger(enquadrar(r["caixa"], f, limite, 0.05), r["caixa"], regioes, f, inteiro.largura) for r in (de, ate)
        )
        movimento, motivo = pedido, f"Vai de {de['nome']} para {ate['nome']}: a cena está na relação entre os dois."
    elif alvo:
        limite = max(minimo, f.minimo_interesse, RAZAO_MAXIMA * inteiro.largura)
        perto = proteger(enquadrar(alvo, f, limite, folga=0.05), alvo, regioes, f, inteiro.largura)
        if pedido == "afastar":
            inicial, movimento = perto, "afastar"
            motivo = f"Abre do detalhe para o quadro inteiro{onde}: mostra o contexto do que foi contado."
        elif not pedido and cansou:
            motivo = "Quadro inteiro: as duas cenas anteriores já aproximaram, e repetir o movimento cansa."
        elif perto.largura > GANHO_MINIMO * inteiro.largura and pedido != "aproximar":
            dx, dy = abs(perto.cx - inteiro.cx) / perto.largura, abs(perto.cy - inteiro.cy) / f.altura(perto.largura)
            if max(dx, dy) > 0.12 and inteiro.largura < 1:
                final = Vista(perto.cx, perto.cy, min(perto.largura, inteiro.largura))
                movimento = "diagonal" if min(dx, dy) > 0.05 else "pan_horizontal" if dx > dy else "pan_vertical"
                motivo = f"Leva o olhar até o ponto citado{onde}."
            else:
                motivo = f"O ponto citado já ocupa o quadro; basta manter{onde}."
        else:
            final, movimento, motivo = perto, "aproximar", f"Aproxima do ponto citado{onde}."
        if pedido == "revelar":
            movimento, motivo = "revelar", f"Parte do quadro fica coberta e só aparece{onde or ' no momento narrado'}."
    elif inteiro.largura > 1.25:
        # Quadro mais alto que a tela: mostra tudo e depois chega à página aberta.
        x, y, w, h = cena.caixa_quadro
        final = limitar(Vista(0.5, y + min(h / 2, f.altura(ABERTA) / 2), max(ABERTA, minimo)), f)
        final = proteger(final, (x, final.cy - 0.01, w, 0.02), regioes, f, inteiro.largura)
        movimento, motivo = (
            "aproximar",
            "Quadro mais alto que a tela: mostra tudo e depois chega perto o bastante para ler a arte.",
        )
    elif continua:
        movimento, motivo = "afastar", "Mesmo quadro da fala anterior: reabre no quadro inteiro."
        ultima = continua.vista(cena.inicio)
        if distancia(ultima, inteiro, f) < 0.03 and abs(math.log(ultima.largura / inteiro.largura)) < 0.05:
            movimento, motivo = "parado", "Mesmo quadro da fala anterior: a imagem se mantém até a ideia terminar."
    cena.enquadramento_inicial, cena.enquadramento_final = inicial.lista(), final.lista()
    cena.movimento = movimento
    if not cena.justificativa or cena.extra.get("justificativa_automatica"):
        cena.justificativa = motivo
        cena.extra["justificativa_automatica"] = True


def _percurso(caixa, alvo, eixo: str, inteiro: Vista, f: Formato, minimo: float) -> tuple[Vista, Vista]:
    """Duas janelas de mesma escala nas pontas do quadro. Com ponto citado, termina nele."""
    x, y, w, h = caixa
    perto = 0.72 * inteiro.largura
    if eixo == "pan_horizontal":
        perto = min(perto, (h * f.razao_pagina + 0.03) * f.razao_tela)
    elif eixo == "pan_vertical":
        perto = min(perto, w + 0.05)
    largura = max(minimo, f.minimo_interesse, perto)
    mx, my = min(w, largura) / 2, min(h, f.altura(largura)) / 2
    xs = (x + mx, x + w - mx) if eixo != "pan_vertical" else (x + w / 2,) * 2
    ys = (y + my, y + h - my) if eixo != "pan_horizontal" else (y + h / 2,) * 2
    a, b = (limitar(Vista(cx, cy, largura), f) for cx, cy in zip(xs, ys))
    if alvo:
        ax, ay = alvo[0] + alvo[2] / 2, alvo[1] + alvo[3] / 2
        if math.hypot(ax - a.cx, ay - a.cy) < math.hypot(ax - b.cx, ay - b.cy):
            a, b = b, a
    return a, b


def _dupla(narracao: str, rostos: list[dict]) -> tuple[dict, dict]:
    """Os dois rostos do movimento, na ordem em que a narração cita. Sem citação, na ordem da ficha."""
    falado = [tempo.chave(p) for p in narracao.split()]

    def quando(r: dict) -> int:
        nomes = {tempo.chave(p) for p in r["nome"].split()}
        return next((i for i, p in enumerate(falado) if p in nomes), len(falado))

    return tuple(sorted(rostos, key=quando)[:2])


def _escolher_transicao(cena: Cena, anterior: Tomada | None, pagina: dict, mesma: bool, inicial: Vista, f: Formato) -> None:
    if anterior is None or not anterior.folhas:
        cena.transicao = "corte"
        return
    if cena.extra.get("transicao_manual"):
        if cena.transicao == "mesma_pagina" and not mesma:
            cena.transicao = "corte"
        return
    if mesma:
        longe = distancia(anterior.vista(cena.inicio), inicial, f) > 1.6
        cena.transicao = "corte" if longe else "mesma_pagina"
    else:
        antes, depois = anterior.folhas[-1][1].pagina, pagina["id"]
        seguinte = antes.split("/")[0] == depois.split("/")[0] and int(depois[-3:]) == int(antes[-3:]) + 1
        # Virar a página diz "a história segue"; o corte seco diz "mudou de lugar ou de hora".
        cena.transicao = "deslizar" if seguinte else "corte"


def _tomada(cena: Cena, anterior, inicial: Vista, final: Vista, f: Formato, tempos, repetido: bool, regioes) -> Tomada:
    if cena.transicao == "mesma_pagina" and anterior:
        partida = anterior.vista(cena.inicio)
        d = distancia(partida, inicial, f)
        zoom = abs(math.log(inicial.largura / partida.largura))
        dur = min(2.2, max(0.9, PICO * d / VELOCIDADE_ENTRE_QUADROS, PICO * zoom / 0.6))
        # A câmera só sai depois de terminar o movimento anterior: cortar no meio dá tranco.
        solta = max((m.t1 for m in anterior.movimentos), default=0.0)
        entra = cena.inicio if repetido else min(cena.inicio, max(cena.inicio - 0.45 * dur, anterior.cena.inicio + 1.2, solta))
        t = Tomada(cena, entra, cena.termino, transicao="mesma_pagina", tempo_transicao=dur, formato=f)
        partida = anterior.vista(entra)
        t.base = partida
        # Mesmo quadro em sequência: não volta ao começo, segue de onde a câmera está.
        if not (repetido and cena.regiao_interesse):
            t.movimentos.append(Movimento(entra, entra + dur, partida, inicial))
            livre, vista = entra + dur, inicial
        else:
            livre, vista = cena.inicio, partida
            t.tempo_transicao = 0.4
    else:
        dur = TEMPO_DE_TRANSICAO[cena.transicao] if anterior else 0.0
        t = Tomada(cena, cena.inicio - dur / 2, cena.termino, transicao=cena.transicao, tempo_transicao=dur, formato=f)
        t.base = inicial
        livre, vista = cena.inicio + dur / 2, inicial
    _acrescentar(t, vista, final, livre, repetido, f, tempos, regioes)
    return t


def _duracao(de: Vista, ate: Vista, f: Formato) -> float:
    zoom = abs(math.log(ate.largura / de.largura))
    return max(1.4, PICO * distancia(de, ate, f) / VELOCIDADE_NO_QUADRO, PICO * zoom / VELOCIDADE_DO_ZOOM)


def _acrescentar(t: Tomada, de: Vista, ate: Vista, livre: float, repetido: bool, f: Formato, tempos, regioes) -> None:
    """Põe o movimento principal no tempo certo: chega junto com a palavra que o motiva.

    Trecho curto ou balão no caminho encolhem o movimento; ele nunca acelera para caber.
    `regioes` é None quando o enquadramento foi definido ou aprovado por alguém: aí a cena
    não é alterada, e o que não coube fica anotado para a pessoa ver.
    """
    cena = t.cena
    cena.extra.pop("movimento_cancelado", None)
    cena.extra.pop("movimento_encurtado", None)
    if _parecidas(de, ate, f, 0.02):
        return
    cedo = livre + (0.2 if repetido else MOSTRAR_INTEIRO)
    tarde = cena.termino - 0.35
    if tarde - cedo < 0.9:
        cena.extra["movimento_cancelado"] = "Sem tempo para um movimento suave."
        _parar(cena, de, regioes, "A câmera fica: o trecho é curto para um movimento suave.")
        return
    cabe = min(1.0, (tarde - cedo) / _duracao(de, ate, f))
    cabe = 1.0 if cabe > 0.98 else cabe
    alvo = cena.regiao_interesse or (ate.cx - 0.02, ate.cy - 0.02, 0.04, 0.04)
    corta: list[dict] = []
    for parte in (1.0, 0.85, 0.7, 0.55, 0.4):
        # Vale a posição em que a câmera para de verdade, já com a deriva até o fim da cena.
        # Arredonda como no arquivo: planejar de novo a partir do que foi gravado dá a mesma tomada.
        chegada = Vista(*interpolar(de, ate, cabe * parte).lista()) if cabe * parte < 1 else ate
        if regioes is None:
            break
        ruim = cortados(chegada, regioes, f) or cortados(_parada(chegada), regioes, f)
        corta = corta or ruim
        if ruim:
            chegada = Vista(*proteger(chegada, alvo, regioes, f, max(de.largura, ate.largura)).lista())
            ruim = cortados(chegada, regioes, f) or cortados(_parada(chegada), regioes, f)
        if not ruim and _duracao(de, chegada, f) <= (tarde - cedo) / 0.98:
            break
    else:
        o_que = "um rosto" if any(r["tipo"] == "rosto" for r in corta) else "um balão"
        _parar(cena, de, regioes, f"A câmera fica: aproximar cortaria {o_que}.")
        return
    if regioes is None and cabe < 0.9:
        cena.extra["movimento_encurtado"] = f"O trecho é curto: a câmera faz {cabe:.0%} do movimento definido."
    elif regioes is not None:
        if chegada is not ate and not cena.movimento_pedido and _parecidas(de, chegada, f, 0.10):
            _parar(cena, de, regioes, "A câmera fica: o que daria para aproximar aqui não faria diferença.")
            return
        cena.enquadramento_final = chegada.lista()
    dur = min(tarde - cedo, _duracao(de, chegada, f))
    alvo = instante(cena, tempos)
    inicio = alvo + 0.25 - 0.75 * dur if alvo is not None else livre + 0.28 * (cena.termino - livre)
    inicio = max(cedo, min(inicio, tarde - dur))
    t.movimentos.append(Movimento(inicio, inicio + dur, de, chegada))


def _parecidas(a: Vista, b: Vista, f: Formato, quanto: float) -> bool:
    return distancia(a, b, f) < quanto and abs(math.log(b.largura / a.largura)) < quanto


def _parar(cena: Cena, de: Vista, regioes, motivo: str) -> None:
    if regioes is None:
        return
    cena.movimento, cena.enquadramento_final = "parado", de.lista()
    if cena.extra.get("justificativa_automatica"):
        cena.justificativa = motivo


def instante(cena: Cena, tempos: tempo.Narracao) -> float | None:
    """Momento em que a palavra que move a câmera é dita."""
    if not cena.palavra_movimento:
        return None
    alvo = [tempo.chave(x) for x in cena.palavra_movimento.split() if tempo.chave(x)]
    a, b = cena.palavras
    falado = [tempo.chave(p.texto) for p in tempos.palavras[a:b]]
    for i in range(len(falado) - len(alvo) + 1):
        if falado[i : i + len(alvo)] == alvo:
            return tempos.palavras[a + i].inicio
    return None


def _folhas(projeto: Projeto, biblioteca, cena: Cena, quadro: dict, t: Tomada, tempos) -> list[tuple[float, Folha]]:
    """Página com o quadro ativo em destaque e o que ainda é segredo coberto."""
    i = projeto.cenas.index(cena)
    ja_visto = {c.quadro for c in projeto.cenas[: i + 1]}
    segredo = {c.quadro for c in projeto.cenas[i + 1 :] if c.revelacao} - ja_visto
    cobertos = [
        tuple(tuple(p) for p in q["poligono"])
        for q in biblioteca.quadros(pagina=quadro["pagina"])
        if q["id"] != quadro["id"] and (q["id"] in segredo or (q["revelacao"] and q["id"] not in ja_visto))
    ]
    contorno = tuple(tuple(p) for p in quadro["poligono"])
    folha = Folha(quadro["pagina"], contorno, tuple(sorted(cobertos)))
    if cena.movimento != "revelar" or not cena.regiao_interesse:
        return [(t.entra, folha)]
    quando = instante(cena, tempos)
    if quando is None:
        quando = cena.inicio + 0.5 * cena.duracao
    x, y, w, h = cena.regiao_interesse
    tampado = Folha(folha.pagina, contorno, folha.cobertos, ((x, y), (x + w, y), (x + w, y + h), (x, y + h)))
    return [(t.entra, tampado), (max(t.entra + 0.8, quando - 0.15), folha)]


def _limpa(texto: str) -> str:
    return texto.strip(".,;:!?…\"'“”()")


# ------------------------------------------------------------------- medidas


def tranco(antes: Tomada, depois: Tomada, fps: float = 30.0) -> float:
    """Mudança de velocidade na emenda de duas cenas da mesma página: 0 é contínuo."""
    f, e, t = depois.formato, 1 / fps, depois.entra
    a, b, c = antes.vista(t - e), depois.vista(t), depois.vista(t + e)
    pan = abs(distancia(a, b, f) - distancia(b, c, f)) * fps
    zoom = abs(math.log(b.largura / a.largura) - math.log(c.largura / b.largura)) * fps
    return max(pan, zoom)


def medir(tomada: Tomada, fps: float = 30.0) -> dict:
    """Velocidades e proximidade reais da tomada, quadro a quadro."""
    f = tomada.formato
    if f is None:
        return {"pan": 0.0, "zoom": 0.0, "menor_largura": None}
    n = max(2, int((tomada.sai - tomada.entra) * fps))
    vs = [tomada.vista(tomada.entra + i / fps) for i in range(n)]
    pan = max(distancia(a, b, f) * fps for a, b in zip(vs, vs[1:]))
    zoom = max(abs(math.log(b.largura / a.largura)) * fps for a, b in zip(vs, vs[1:]))
    return {"pan": pan, "zoom": zoom, "menor_largura": min(v.largura for v in vs)}
