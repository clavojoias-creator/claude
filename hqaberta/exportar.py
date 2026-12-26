"""Da lista de escolhas ao plano de câmera de outro motor, com a página aberta na largura da tela.

A lista tem uma imagem por linha, na ordem do vídeo:

    fala  palavra_que_chama  edição:página:quadros  [opções]

    1  um_navio   7:1:1
    2  o_sino     7:1:2-3   desce
    3  ninguém    7:capa

A página é o número impresso, `capa` ou `pNNN` (posição no arquivo). Opções:
`desce`, `sobe` e `fica` mandam no movimento; `@.2-.6` limita a altura da página que interessa;
`solto` mostra só o quadro, para guardar uma surpresa ou separar duas cenas da mesma página;
`corta` troca de imagem mesmo que o próximo quadro seja vizinho; `apoio` marca imagem da mesma
história, mas de outro momento.

O enquadramento sai da posição dos quadros e dos balões: o quadro citado aparece inteiro quando
cabe, a borda da tela evita cortar balão, e a legenda cai onde não cobre texto. Duas imagens
seguidas da mesma página viram uma câmera só, que anda até o próximo quadro.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

TELA = 16 / 9
APROXIMA = 0.96
"""Largura no fim do plano: a aproximação é quase imperceptível."""
MAIS_PERTO = 0.90
"""Até onde a largura pode chegar quando a câmera continua na mesma página."""
PASSO = 0.055
"""Descida máxima, em alturas de página por segundo."""
VIZINHO = 0.16
"""Distância máxima, em alturas de página, para a câmera andar em vez de trocar de imagem."""
LEGENDA = 0.885
ALTURAS_DA_LEGENDA = tuple(round(x, 3) for x in np.arange(0.80, 0.9301, 0.01))
MEIA_LEGENDA = (0.215, 0.024)
"""Metade da largura e da altura de uma linha de legenda, em frações da tela."""
CURTO, LONGO = 2.0, 8.5
MOVIMENTOS = {"desce", "sobe", "fica"}
MARCAS = {"solto", "corta", "apoio"}


class ErroDeLista(ValueError):
    """Linha que não dá para entender ou que aponta para algo que não existe."""


@dataclass(frozen=True)
class Escolha:
    fala: int
    palavra: str
    edicao: str
    pagina: str
    quadros: tuple[int, ...] = ()
    movimento: str = ""
    foco: tuple[float, float] | None = None
    solto: bool = False
    corta: bool = False
    apoio: bool = False


def palavras(texto: str) -> list[str]:
    """Só letras e números, em minúsculas: é assim que a palavra da lista é procurada na fala.

    “Para” e “pra” contam como a mesma palavra: o roteiro escreve de um jeito e a voz diz do outro.
    """
    return ["pra" if p == "para" else p for p in re.findall(r"\w+", str(texto).lower())]


def _numeros(texto: str) -> tuple[int, ...]:
    saida: list[int] = []
    for parte in filter(None, texto.split(",")):
        a, _, b = parte.partition("-")
        saida += range(int(a), int(b or a) + 1)
    return tuple(saida)


def ler_lista(texto: str) -> list[Escolha]:
    escolhas = []
    for n, linha in enumerate(texto.splitlines(), 1):
        linha = linha.split("#")[0].split()
        if not linha:
            continue
        try:
            fala, palavra, onde, *opcoes = linha
            edicao, pagina, *resto = onde.split(":")
            movimento, foco, marcas = "", None, set()
            for o in opcoes:
                if o in MOVIMENTOS:
                    movimento = o
                elif o in MARCAS:
                    marcas.add(o)
                elif o.startswith("@"):
                    a, b = (float(x) for x in o[1:].split("-"))
                    if not 0 <= a < b <= 1:
                        raise ValueError("faixa fora da página")
                    foco = a, b
                else:
                    raise ValueError(f"opção desconhecida: {o}")
            quadros = _numeros(resto[0]) if resto else ()
            if "solto" in marcas and not quadros:
                raise ValueError("quadro solto precisa do número do quadro")
            escolhas.append(
                Escolha(
                    int(fala), palavra.replace("_", " "), edicao, pagina, quadros, movimento, foco,
                    "solto" in marcas, "corta" in marcas, "apoio" in marcas,
                )
            )  # fmt: skip
        except ValueError as erro:
            raise ErroDeLista(f"linha {n} da lista: {erro}") from None
    return escolhas


# ------------------------------------------------------------------ enquadramento


def _cortes(topo, altura: float, baloes: np.ndarray, meus: np.ndarray) -> np.ndarray:
    """Quanto cada altura de janela corta balões ao meio. `topo` é um vetor de candidatos."""
    if not len(baloes):
        return np.zeros_like(topo)
    y0, y1 = baloes[:, 1][:, None], baloes[:, 3][:, None]
    dentro = np.clip(np.minimum(topo + altura, y1) - np.maximum(topo, y0), 0, None) / (y1 - y0)
    cortado = (dentro > 0.03) & (dentro < 0.97)
    peso = (0.4 + baloes[:, 2] - baloes[:, 0]) * np.where(meus, 2.5, 1.0)
    return (cortado * (0.4 + np.minimum(dentro, 1 - dentro)) * peso[:, None]).sum(0)


def _legendas(topo, altura: float, baloes: np.ndarray, alturas=ALTURAS_DA_LEGENDA) -> tuple[np.ndarray, np.ndarray]:
    """Para cada candidato, a altura de legenda que menos cobre texto e quanto ela ainda cobre."""
    legs = np.array(alturas)[:, None]
    centro = topo + legs * altura
    meia_x, meia_y = MEIA_LEGENDA[0], MEIA_LEGENDA[1] * altura
    cobre = 0.012 * np.abs(legs - LEGENDA) / 0.05 + np.zeros_like(centro)
    for x0, y0, x1, y1 in baloes:
        lx = max(0.0, min(0.5 + meia_x, x1) - max(0.5 - meia_x, x0)) / (2 * meia_x)
        ly = np.clip(np.minimum(centro + meia_y, y1) - np.maximum(centro - meia_y, y0), 0, None) / (2 * meia_y)
        cobre = cobre + lx * ly
    i = cobre.argmin(0)
    return np.array(alturas)[i], cobre.min(0)


def _melhor(baixo: float, alto: float, ideal: float, altura: float, baloes, meus) -> tuple[float, float, float]:
    """Topo da janela entre `baixo` e `alto` com menos balão cortado e legenda limpa."""
    topo = np.linspace(baixo, alto, max(2, int((alto - baixo) / 0.002) + 1)) if alto > baixo else np.array([baixo])
    corte = _cortes(topo, altura, baloes, meus)
    leg, cobre = _legendas(topo, altura, baloes)
    custo = corte + 1.2 * cobre + 0.35 * np.abs(topo - ideal) / altura
    i = int(custo.argmin())
    return float(topo[i]), float(leg[i]), float(corte[i])


def enquadrar(alvo, baloes: Iterable, razao: float, segundos: float = 4.0, movimento: str = "", dupla: bool = False) -> dict:
    """Janelas de início e fim, [centro x, centro y, largura], e a altura da legenda.

    `alvo` e `baloes` são [x0, y0, x1, y1] em fração da página; `razao` é altura / largura dela.
    """
    x0, y0, x1, y1 = alvo
    todos = np.array([list(b) for b in baloes], float).reshape(-1, 4)
    meus = (todos[:, 0] < x1 - 0.02) & (todos[:, 2] > x0 + 0.02) & (todos[:, 1] < y1 - 0.01) & (todos[:, 3] > y0 + 0.01)
    largura = min(1.0, max(0.58, x1 - x0 + 0.04, (y1 - y0) * TELA * razao)) if dupla else 1.0
    cx = min(max((x0 + x1) / 2, largura / 2), 1 - largura / 2)
    altura = largura / (TELA * razao)
    fundo = 1 - altura
    if fundo <= 0:  # a página inteira cabe na tela
        return {"de": [0.5, 0.5, 1.0], "ate": [0.5, 0.5, APROXIMA], "legenda_y": LEGENDA, "corte": 0.0, "cabe": True}
    visiveis = todos[(todos[:, 0] < cx + largura / 2) & (todos[:, 2] > cx - largura / 2)]
    donos = meus[(todos[:, 0] < cx + largura / 2) & (todos[:, 2] > cx - largura / 2)]
    limite = lambda t: min(max(t, 0.0), fundo)  # noqa: E731
    centro = lambda topo: round(topo + altura / 2, 5)  # noqa: E731

    if y1 - y0 <= altura * 1.01:
        ideal = limite((y0 + y1) / 2 - 0.47 * altura)
        baixo, alto = limite(y1 - altura), limite(y0)
        topo, leg, corte = _melhor(min(baixo, alto), max(baixo, alto), ideal, altura, visiveis, donos)
        de = [round(cx, 5), centro(topo), round(largura, 4)]
        if movimento == "fica":
            return {"de": de, "ate": list(de), "legenda_y": leg, "corte": corte, "cabe": True}
        # Aproximação com a legenda parada sobre o mesmo ponto da página.
        fim = largura * APROXIMA
        ponto = topo + leg * altura
        topo_fim = min(max(ponto - leg * altura * APROXIMA, 0.0), 1 - altura * APROXIMA)
        cx_fim = min(max((x0 + x1) / 2, fim / 2), 1 - fim / 2)
        cx_fim = cx + min(max(cx_fim - cx, -(largura - fim) / 2), (largura - fim) / 2)
        ate = [round(cx_fim, 5), round(topo_fim + altura * APROXIMA / 2, 5), round(fim, 4)]
        return {"de": de, "ate": ate, "legenda_y": leg, "corte": corte, "cabe": True}

    # Quadro mais alto que a tela: a câmera percorre, sem correr.
    a, b = limite(y0 - 0.01), limite(y1 - altura + 0.01)
    anda = min(b - a, PASSO * max(0.0, segundos))
    if movimento == "sobe":
        a, b = b, b - anda
    elif movimento == "fica":
        meio = (a + b) / 2
        a = b = meio
    else:
        b = a + anda
    margem = 0.03
    ta, _, ca = _melhor(limite(a - margem), limite(a + margem), a, altura, visiveis, donos)
    tb, leg, cb = _melhor(limite(b - margem), limite(b + margem), b, altura, visiveis, donos)
    if movimento == "fica":
        tb, cb = ta, ca
    de, ate = ([round(cx, 5), centro(t), round(largura, 4)] for t in (ta, tb))
    return {"de": de, "ate": ate, "legenda_y": leg, "corte": max(ca, cb), "cabe": False}


def _legenda_do_percurso(de, ate, razao: float, baloes) -> float:
    """Altura de legenda que menos cobre texto do começo ao fim do movimento."""
    lista = np.array([list(b) for b in baloes], float).reshape(-1, 4)
    soma = np.zeros(len(ALTURAS_DA_LEGENDA))
    for u in np.linspace(0, 1, 5):
        cx, cy, largura = (a + (b - a) * u for a, b in zip(de, ate))
        altura = largura / (TELA * razao)
        vista = lista.copy()
        vista[:, [0, 2]] = (vista[:, [0, 2]] - cx) / largura + 0.5
        for i, y in enumerate(ALTURAS_DA_LEGENDA):
            soma[i] += _legendas(np.array([cy - altura / 2]), altura, vista, (y,))[1][0]
    return ALTURAS_DA_LEGENDA[int(soma.argmin())]


def continuar(antes: dict, agora: dict, alvo, razao: float, segundos: float) -> dict | None:
    """Mesma página e lugar vizinho: em vez de trocar a imagem, a câmera anda de onde parou.

    Devolve `None` quando o lugar é longe: a imagem chegaria depois da palavra, então é troca.
    """
    chegada = agora["de"] if agora["cabe"] else agora["ate"]
    distancia = chegada[1] - antes["ate"][1]
    if abs(antes["de"][2] - agora["de"][2]) > 0.1 or abs(distancia) > min(VIZINHO, PASSO * max(0.0, segundos) + 0.02):
        return None
    largura = antes["ate"][2]
    if abs(distancia) < 0.03:
        largura = max(min(largura, MAIS_PERTO), largura - 0.03)
    altura = largura / (TELA * razao)
    cx = min(max((alvo[0] + alvo[2]) / 2, largura / 2), 1 - largura / 2)
    cy = min(max(chegada[1], altura / 2), 1 - altura / 2) if altura < 1 else 0.5
    return {**agora, "de": list(antes["ate"]), "ate": [round(cx, 5), round(cy, 5), round(largura, 4)]}


# ---------------------------------------------------------------------- planos


def _pagina(biblioteca, e: Escolha) -> dict:
    for p in biblioteca.paginas(e.edicao):
        if e.pagina == "capa":
            certo = p["tipo"] == "capa"
        elif re.fullmatch(r"p\d+", e.pagina):
            certo = p["numero"] == int(e.pagina[1:])
        else:
            certo = e.pagina in re.split(r"\D+", str(p["impressa"] or ""))
        if certo:
            return p
    raise ErroDeLista(f"fala {e.fala}: a edição {e.edicao} não tem a página {e.pagina}")


def _alvo(biblioteca, e: Escolha, pagina: dict) -> tuple[list[float], list[dict]]:
    todos = {q["ordem"]: q for q in biblioteca.quadros(pagina=pagina["id"])}
    falta = [n for n in e.quadros if n not in todos]
    if falta:
        raise ErroDeLista(f"fala {e.fala}: a página {e.pagina} da {e.edicao} não tem o quadro {falta[0]}")
    escolhidos = [todos[n] for n in e.quadros]
    caixas = [q["caixa"] for q in escolhidos] or [[0, 0, 1, 1]]
    x0, y0 = min(c[0] for c in caixas), min(c[1] for c in caixas)
    x1, y1 = max(c[0] + c[2] for c in caixas), max(c[1] + c[3] for c in caixas)
    if e.foco:
        y0, y1 = max(y0, e.foco[0]), min(y1, e.foco[1])
        if y1 <= y0:
            raise ErroDeLista(f"fala {e.fala}: a faixa pedida fica fora do quadro")
    return [x0, y0, x1, y1], escolhidos


def _baloes(biblioteca, pagina: dict) -> list[list[float]]:
    """Falas e recordatórios da página. Onomatopeia solta não conta: faz parte do desenho."""
    saida = []
    for t in biblioteca.textos(pagina["id"]):
        x, y, w, h = t["caixa"]
        if t["tipo"] == "solto" and (len(t["texto"].split()) < 3 or h > 0.2):
            continue
        saida.append([x, y, x + w, y + h])
    return saida


def ler_falas(texto: str) -> tuple[list[dict], float]:
    """Tempos da narração: `{"falas": [{"palavras": [[palavra, início, fim], ...]}, ...], "total": segundos}`."""
    try:
        dados = json.loads(texto)
        falas, total = dados["falas"], float(dados["total"])
        if not falas or not all(len(w) >= 2 and float(w[1]) >= 0 for f in falas for w in f["palavras"]):
            raise ValueError
    except (ValueError, KeyError, TypeError):
        raise ErroDeLista("o arquivo de tempos precisa de “falas”, com as palavras e seus segundos, e de “total”") from None
    return falas, total


def quando(falas: list[dict], fala: int, palavra: str) -> float:
    """Segundo em que a palavra é dita. `falas` = [{"palavras": [[palavra, início, fim], ...]}, ...]."""
    if not 1 <= fala <= len(falas):
        raise ErroDeLista(f"a narração não tem a fala {fala}")
    ditas = falas[fala - 1]["palavras"]
    normais = ["".join(palavras(w[0])) for w in ditas]
    alvo = palavras(palavra)
    for k in range(len(ditas) - len(alvo) + 1):
        if normais[k : k + len(alvo)] == alvo:
            return float(ditas[k][1])
    raise ErroDeLista(f"fala {fala}: não achei “{palavra}”")


def planejar(biblioteca, escolhas: list[Escolha], falas: list[dict], total: float) -> list[dict]:
    """Um plano por escolha, com entrada, duração, origem, janelas e altura da legenda."""
    entradas = [quando(falas, e.fala, e.palavra) for e in escolhas]
    for e, antes, agora in zip(escolhas[1:], entradas, entradas[1:]):
        if agora <= antes:
            raise ErroDeLista(f"fala {e.fala}: “{e.palavra}” entra antes da imagem anterior")
    planos: list[dict] = []
    for i, (e, entra) in enumerate(zip(escolhas, entradas)):
        segundos = (entradas[i + 1] if i + 1 < len(entradas) else total) - entra
        pagina = _pagina(biblioteca, e)
        alvo, quadros = _alvo(biblioteca, e, pagina)
        razao = pagina["altura"] / pagina["largura"]
        antes = planos[-1] if planos else None
        tipo, segue = "cheio", False
        if e.solto or (e.pagina == "capa" and not e.quadros):
            tipo = "solto" if e.solto else "capa"
            j = {"de": [0.5, 0.5, 0.9], "ate": [0.5, 0.5, 0.97], "legenda_y": LEGENDA, "corte": 0.0, "cabe": True}
        else:
            baloes = _baloes(biblioteca, pagina)
            j = enquadrar(alvo, baloes, razao, segundos, e.movimento, bool(pagina["dupla"]))
            if antes and antes["tipo"] == tipo and antes["id_pagina"] == pagina["id"] and not e.corta:
                junto = continuar(antes, j, alvo, razao, segundos)
                j, segue = junto or j, bool(junto)
            if j["de"][1:] != j["ate"][1:]:
                j["legenda_y"] = _legenda_do_percurso(j["de"], j["ate"], razao, baloes)
        planos.append(
            {
                "fala": e.fala, "em": e.palavra, "entra": round(entra, 2), "segundos": round(segundos, 2),
                "edicao": e.edicao, "pagina": e.pagina, "arquivo": pagina["numero"], "id_pagina": pagina["id"],
                "quadros": list(e.quadros), "mostra": "; ".join(q["descricao"] for q in quadros if q["descricao"]),
                "apoio": e.apoio, "tipo": tipo, "regiao": [round(v, 4) for v in alvo], "segue": segue,
                "de": j["de"], "ate": j["ate"], "legenda_y": round(j["legenda_y"], 3),
                "corte": round(j["corte"], 3), "cabe": j["cabe"], "dupla": bool(pagina["dupla"]),
                "movimento": _nome_do_movimento(j["de"], j["ate"], segue),
            }
        )  # fmt: skip
    return planos


def _nome_do_movimento(de: list[float], ate: list[float], segue: bool = False) -> str:
    dx, dy = ate[0] - de[0], ate[1] - de[1]
    if abs(dy) > 0.03:
        nome = "descida lenta" if dy > 0 else "subida lenta"
    elif abs(ate[2] - de[2]) > 0.01 or abs(dx) > 0.03:
        nome = "aproximação lenta"
    else:
        nome = "parada"
    return f"a câmera continua na mesma página ({nome})" if segue else nome


def avisos(planos: list[dict]) -> list[str]:
    """O que merece um olhar antes de montar."""
    saida = []
    usos: dict[tuple, int] = {}
    for a, p in zip([None, *planos], planos):
        onde = f"{int(p['entra']) // 60}:{int(p['entra']) % 60:02d}, fala {p['fala']} (“{p['em']}”)"
        if p["segundos"] < CURTO:
            saida.append(f"{onde}: só {p['segundos']:.1f} s de imagem")
        elif p["segundos"] > LONGO:
            saida.append(f"{onde}: {p['segundos']:.1f} s na mesma imagem")
        if p["corte"] > 0.8:
            saida.append(f"{onde}: a borda da tela corta balão")
        if a and a["id_pagina"] == p["id_pagina"] and a["tipo"] == p["tipo"] != "solto" and not p["segue"]:
            if abs(a["ate"][1] - p["de"][1]) < 0.1:
                saida.append(f"{onde}: quase o mesmo enquadramento da imagem anterior, sem tempo de a câmera andar")
        chave = (p["id_pagina"], tuple(p["quadros"]))
        usos[chave] = usos.get(chave, 0) + 1
        if usos[chave] == 3:
            saida.append(f"{onde}: terceira vez da mesma imagem")
    return saida
