"""Conferência de qualidade: primeiro o plano, depois o arquivo pronto.

Passar aqui não aprova nada. A conferência aponta o que está errado e monta a folha
visual; a aprovação continua sendo de quem assiste ao vídeo.

Níveis: "erro" impede a montagem final ou a publicação; "aviso" pede um olhar humano.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from . import camera, cartao, imagem, tempo
from .biblioteca import Biblioteca
from .decupagem import DURACAO_MINIMA, ErroDeDecupagem, Projeto, sincronizar
from .render import Pintor

NITIDEZ_CONFORTAVEL = 1.8


@dataclass
class Achado:
    nivel: str
    regra: str
    detalhe: str
    cena: str = ""

    def __str__(self) -> str:
        onde = f"{self.cena}: " if self.cena else ""
        return f"[{self.nivel}] {onde}{self.detalhe}"


def _n(valor: float, casas: int = 1) -> str:
    return f"{valor:.{casas}f}".replace(".", ",")


# -------------------------------------------------------------------- plano


def conferir_plano(projeto: Projeto, biblioteca: Biblioteca) -> list[Achado]:
    achados: list[Achado] = []

    def erro(regra, detalhe, cena=""):
        achados.append(Achado("erro", regra, detalhe, cena))

    def aviso(regra, detalhe, cena=""):
        achados.append(Achado("aviso", regra, detalhe, cena))

    if not projeto.cenas:
        return [Achado("erro", "cenas", "O projeto não tem cenas.")]
    try:
        sincronizar(projeto)
    except ErroDeDecupagem as e:
        return [Achado("erro", "sincronia", str(e))]
    tempos = projeto.tempos
    if not tempos.real:
        aviso("tempo_estimado", "Os tempos são estimados. A montagem final exige a narração real.")
    for a in tempos.avisos if tempos.real else []:
        aviso("tempo", a)
    if not projeto.audio:
        aviso("sem_audio", "O projeto ainda não tem o áudio da narração.")
    elif not (projeto.pasta / projeto.audio).exists():
        erro("audio_ausente", f"Áudio não encontrado: {projeto.audio}")

    usados: dict[str, list[int]] = {}
    lidas: dict[str, bool] = {}
    for i, c in enumerate(projeto.cenas):
        if c.duracao < DURACAO_MINIMA - 0.01 and not (i and projeto.cenas[i - 1].quadro == c.quadro and c.quadro):
            erro("duracao_minima", f"Fica {_n(c.duracao)} s na tela; o mínimo é {DURACAO_MINIMA:.0f} s.", c.id)
        if not c.quadro:
            erro("imagem_pendente", f"Sem imagem. Precisa mostrar: {c.necessidade or c.narracao}", c.id)
            continue
        quadro = biblioteca.quadro(c.quadro)
        pagina = biblioteca.pagina(quadro["pagina"])
        if projeto.edicoes and pagina["edicao"] not in projeto.edicoes:
            erro("outra_revista", f"{c.quadro} não pertence às edições deste projeto.", c.id)
        if pagina["tipo"] in ("anuncio", "creditos"):
            erro("pagina_errada", f"A imagem vem de uma página de {pagina['tipo']}.", c.id)
        if pagina["id"] not in lidas:
            arquivo = biblioteca.pasta / pagina["arquivo"]
            lidas[pagina["id"]] = arquivo.exists() and _sha256(arquivo, arquivo.stat().st_mtime_ns) == pagina["sha256"]
        if not lidas[pagina["id"]]:
            erro("arquivo_da_pagina", f"Arquivo da página ausente ou alterado: {pagina['arquivo']}", c.id)
        if c.situacao == "reprovada":
            erro("reprovada", f"Cena reprovada{': ' + c.comentario if c.comentario else ', sem motivo anotado'}", c.id)
        elif c.situacao != "aprovada" and (c.motivos or c.confianca < 0.6):
            motivo = " ".join(c.motivos) or "A narração e a descrição do quadro têm pouco em comum."
            aviso("conferir_imagem", f"Confiança {c.confianca:.0%}. {motivo}", c.id)
        usados.setdefault(c.quadro, []).append(i)

    if n := sum(c.situacao == "sugerida" and bool(c.quadro) for c in projeto.cenas):
        aviso("sem_aprovacao", f"{n} cena(s) ainda não foram conferidas por uma pessoa.")
    incertas = sorted({p for p in lidas if biblioteca.pagina(p)["revisar"]})
    if incertas:
        aviso("recorte_incerto", f"Recorte dos quadros ainda não conferido: {', '.join(incertas)}.")
    for e in sorted({biblioteca.quadro(q)["pagina"].split("/")[0] for q in usados}):
        ed = biblioteca.edicao(e)
        if ed["autorizacao"] != "confirmada":
            situacao = "negada" if ed["autorizacao"] == "negada" else "não confirmada"
            erro("autorizacao", f"{ed['revista']} #{ed['numero']}: autorização de uso {situacao}. Não publicar.")
    for q, onde in usados.items():
        soltos = [i for a, i in zip(onde, onde[1:]) if i != a + 1]
        for i in soltos:
            aviso("repeticao", f"O quadro {q} já apareceu na cena {projeto.cenas[onde[0]].id}.", projeto.cenas[i].id)
    for a, b, _ in biblioteca.parecidos(4):
        if a in usados and b in usados:
            aviso("quadros_iguais", f"{a} e {b} são praticamente a mesma imagem.", projeto.cenas[usados[b][0]].id)

    achados += _conferir_camera(projeto, biblioteca)
    return achados


@lru_cache(maxsize=4096)
def _sha256(arquivo: Path, _modificado: int) -> str:
    return hashlib.sha256(arquivo.read_bytes()).hexdigest()


def _conferir_camera(projeto: Projeto, biblioteca: Biblioteca) -> list[Achado]:
    achados = []
    moles: list[tuple[float, str]] = []
    tomadas = camera.planejar(projeto, biblioteca)
    for i, t in enumerate(tomadas):
        c, f = t.cena, t.formato
        if f is None:
            continue
        quadro = biblioteca.quadro(c.quadro)
        pagina = biblioteca.pagina(quadro["pagina"])
        repetido = i and tomadas[i - 1].cena.quadro == c.quadro
        # O que alguém pediu ou ajustou à mão vira aviso: a decisão é da pessoa, mas ela fica sabendo.
        grave = "aviso" if c.movimento_pedido or c.ajuste_manual else "erro"
        # O que vale é o que aparece: mede a vista depois que a transição termina.
        chegada = max(c.inicio, t.entra + t.tempo_transicao) + 0.15
        if not repetido and not camera.contem(t.vista(chegada), c.caixa_quadro, f, 0.012):
            achados.append(Achado(grave, "quadro_inteiro", "O quadro não aparece inteiro antes do movimento.", c.id))
        m = camera.medir(t)
        alto = c.caixa_quadro[3] * f.razao_pagina * f.razao_tela
        natural = max(c.caixa_quadro[2], alto)
        if m["menor_largura"] < min(f.minimo_interesse, natural) * 0.95:
            achados.append(
                Achado(grave, "zoom", f"Perto demais: só {m['menor_largura']:.0%} da largura da página na tela.", c.id)
            )
        amplia = projeto.video["largura"] / (m["menor_largura"] * pagina["largura"])
        if amplia > camera.AMPLIACAO_MAXIMA * 1.06:
            achados.append(Achado("erro", "nitidez", f"Imagem ampliada {_n(amplia)}×: vai ficar borrada.", c.id))
        elif amplia > NITIDEZ_CONFORTAVEL:
            moles.append((amplia, c.id))
        entre = camera.VELOCIDADE_ENTRE_QUADROS if t.transicao == "mesma_pagina" else camera.VELOCIDADE_NO_QUADRO
        if m["pan"] > entre * 1.15 or m["zoom"] > 0.75:
            achados.append(Achado("erro", "movimento_brusco", f"Câmera rápida demais ({_n(m['pan'], 2)} telas/s).", c.id))
        if t.transicao == "mesma_pagina" and camera.tranco(tomadas[i - 1], t) > 0.03:
            achados.append(Achado("erro", "movimento_brusco", "A câmera muda de velocidade de repente ao entrar na cena.", c.id))
        final = t.vista(t.sai - 0.05)
        for r in camera.cortados(final, camera.regioes_do_quadro(biblioteca, quadro, f.razao_pagina), f):
            nivel = "erro" if r["tipo"] == "rosto" else "aviso"
            achados.append(Achado(nivel, f"{r['tipo']}_cortado", f"A tela corta {_nome(r)}.", c.id))
        if c.movimento != "parado" and not c.justificativa.strip():
            achados.append(Achado("aviso", "sem_motivo", "Movimento de câmera sem justificativa.", c.id))
        for nota in ("movimento_cancelado", "movimento_encurtado"):
            if nota in c.extra:
                achados.append(Achado("aviso", nota, c.extra[nota], c.id))
        if i >= 2 and c.movimento != "parado" and all(x.cena.movimento == c.movimento for x in tomadas[i - 2 : i]):
            achados.append(Achado("aviso", "movimento_repetido", f"Terceira cena seguida com “{c.movimento}”.", c.id))
    if moles:
        pior = max(moles)
        texto = f"{len(moles)} cena(s) com imagem ampliada mais de {_n(NITIDEZ_CONFORTAVEL)}× (até {_n(pior[0])}×, em {pior[1]}). Páginas maiores ficariam mais nítidas."
        achados.append(Achado("aviso", "nitidez", texto))
    return achados + _conferir_segredos(projeto, biblioteca, tomadas)


def _nome(regiao: dict) -> str:
    return regiao["nome"] if regiao["tipo"] == "rosto" else f"o balão “{regiao['nome']}”"


def _conferir_segredos(projeto: Projeto, biblioteca: Biblioteca, tomadas) -> list[Achado]:
    """Refaz a pergunta pelo lado do espectador: algum segredo aparece antes da hora?"""
    achados = []
    estreia = {}
    for i, c in enumerate(projeto.cenas):
        if c.quadro and c.revelacao:
            estreia.setdefault(c.quadro, i)
    for q, quando in estreia.items():
        alvo = biblioteca.quadro(q)
        poligono = tuple(tuple(p) for p in alvo["poligono"])
        for t in tomadas[:quando]:
            if not t.folhas or t.folhas[0][1].pagina != alvo["pagina"]:
                continue
            fim = min(t.sai, tomadas[quando].entra)
            visto = any(
                camera.parte_visivel(t.vista(t.entra + k * 0.25), alvo["caixa"], t.formato) > 0.05
                for k in range(int((fim - t.entra) / 0.25) + 1)
            )
            if visto and any(poligono not in folha.cobertos for _, folha in t.folhas):
                achados.append(
                    Achado(
                        "erro", "revelacao_antecipada", f"Mostra {q}, que só é contado em {projeto.cenas[quando].id}.", t.cena.id
                    )
                )
    return achados


# ------------------------------------------------------------------ arquivo


def _rodar(argumentos: list[str]) -> str:
    r = subprocess.run(argumentos, capture_output=True)
    return r.stderr.decode("utf-8", "replace") + r.stdout.decode("utf-8", "replace")


def medidas_do_arquivo(video: Path) -> dict:
    texto = subprocess.run(
        ["ffprobe", "-v", "error", "-count_packets", "-show_streams", "-show_format", "-of", "json", str(video)],
        capture_output=True,
    ).stdout
    d = json.loads(texto or b"{}")
    saida: dict = {"video": None, "audio": None, "duracao": float(d.get("format", {}).get("duration", 0))}
    for s in d.get("streams", []):
        if s["codec_type"] == "video" and not saida["video"]:
            n, m = s["r_frame_rate"].split("/")
            saida["video"] = {
                "largura": s["width"], "altura": s["height"], "fps": int(n) / int(m),
                "fotogramas": int(s.get("nb_read_packets", 0)), "duracao": float(s.get("duration", 0)),
                "pixels": s.get("pix_fmt"), "cor": s.get("color_space"),
            }  # fmt: skip
        elif s["codec_type"] == "audio" and not saida["audio"]:
            saida["audio"] = {"duracao": float(s.get("duration", 0)), "taxa": int(s["sample_rate"]), "canais": s["channels"]}
    return saida


def conferir_arquivo(projeto: Projeto, biblioteca: Biblioteca, video: str | Path, tecnica: bool = False) -> list[Achado]:
    """Abre o arquivo pronto e procura defeito: decodificação, preto, imagem parada, som, imagem trocada."""
    video = Path(video)
    achados: list[Achado] = []

    def acha(nivel, regra, detalhe, cena=""):
        achados.append(Achado(nivel, regra, detalhe, cena))

    if not video.exists():
        return [Achado("erro", "arquivo", f"Arquivo não encontrado: {video.name}")]
    m = medidas_do_arquivo(video)
    if not m["video"]:
        return [Achado("erro", "arquivo", "O arquivo não tem imagem ou está corrompido.")]
    v, fps, tempos = m["video"], projeto.video["fps"], projeto.tempos
    esperado = round(tempos.duracao * fps)
    if v["fotogramas"] != esperado:
        acha("erro", "duracao", f"O vídeo tem {v['fotogramas']} fotogramas; o plano pede {esperado}.")
    if abs(v["fps"] - fps) > 0.01:
        acha("erro", "fps", f"{_n(v['fps'], 2)} quadros por segundo em vez de {fps}.")
    if v["pixels"] != "yuv420p" or v["cor"] != "bt709":
        acha("aviso", "cor", f"Formato de cor fora do padrão do YouTube ({v['pixels']}, {v['cor']}).")
    filtros = ["-vf", "blackdetect=d=0.10:pic_th=0.98:pix_th=0.06,freezedetect=n=-68dB:d=2.5"]
    if m["audio"]:
        filtros += ["-af", "silencedetect=n=-48dB:d=1.6,ebur128=peak=true"]
    texto = _rodar(["ffmpeg", "-hide_banner", "-nostats", "-i", str(video), *filtros, "-f", "null", "-"])
    for linha in re.findall(r"^.*(?:[Ee]rror while decoding|[Ii]nvalid data|corrupt).*$", texto, re.M)[:3]:
        acha("erro", "decodificacao", f"Erro ao decodificar: {linha.strip()[:160]}")
    tomadas = camera.planejar(projeto, biblioteca)
    escuras = [(t.entra, t.entra + t.tempo_transicao) for t in tomadas if t.transicao == "escurecer"]
    for a, b in re.findall(r"black_start:([\d.]+) black_end:([\d.]+)", texto):
        if not any(x - 0.1 <= float(a) and float(b) <= y + 0.1 for x, y in escuras):
            acha("erro", "preto", f"Tela preta de {_n(float(a), 2)} a {_n(float(b), 2)} s.", _cena_em(projeto, float(a)))
    for a in re.findall(r"freeze_start: ([\d.]+)", texto):
        cena = _cena_em(projeto, float(a) + 0.1)
        if projeto.cena(cena).quadro:
            acha("aviso", "congelado", f"Imagem parada a partir de {_n(float(a))} s.", cena)
    if projeto.audio:
        achados += _conferir_som(projeto, m, texto)
    achados += _conferir_imagens(projeto, biblioteca, tomadas, video, v, tecnica)
    return achados


def _conferir_som(projeto: Projeto, m: dict, texto: str) -> list[Achado]:
    if not m["audio"]:
        return [Achado("erro", "audio_ausente", "O arquivo saiu sem som.")]
    achados = []
    if abs(m["audio"]["duracao"] - m["video"]["duracao"]) > 0.12:
        achados.append(
            Achado(
                "erro",
                "sincronia",
                f"Som e imagem com durações diferentes ({_n(m['audio']['duracao'], 2)} e {_n(m['video']['duracao'], 2)} s).",
            )
        )
    volume = re.findall(r"I:\s+(-?[\d.]+) LUFS", texto)
    pico = re.findall(r"Peak:\s+(-?[\d.]+) dBFS", texto)
    if volume and abs(float(volume[-1]) + 14) > 1.5:
        achados.append(Achado("aviso", "volume", f"Volume em {_n(float(volume[-1]))} LUFS; o alvo é −14."))
    if pico and float(pico[-1]) > -0.3:
        achados.append(Achado("aviso", "pico", f"Pico em {_n(float(pico[-1]))} dBFS: risco de distorção."))
    # Silêncio só é defeito se a narração de origem não tem essa pausa.
    origem = tempo.pausas(tempo.ler_audio(projeto.pasta / projeto.audio), minimo=1.0)
    inicios = [float(x) for x in re.findall(r"silence_start: (-?[\d.]+)", texto)]
    duracoes = [float(x) for x in re.findall(r"silence_duration: ([\d.]+)", texto)]
    for a, d in zip(inicios, duracoes):
        if not any(x - 0.3 <= a and a + d <= y + 0.3 for x, y in origem):
            achados.append(
                Achado(
                    "aviso", "silencio", f"Silêncio de {_n(d)} s em {_n(a)} s que não existe na narração.", _cena_em(projeto, a)
                )
            )
    return achados


def _cena_em(projeto: Projeto, t: float) -> str:
    return next((c.id for c in projeto.cenas if c.inicio <= t < c.termino), projeto.cenas[-1].id)


def _fotogramas(video: Path, indices: list[int], largura: int, altura: int) -> list[np.ndarray]:
    """Fotogramas exatos do arquivo pronto, numa passada só."""
    ordem = sorted(set(indices))
    escolha = "+".join(f"eq(n\\,{i})" for i in ordem)
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-vf",
         f"select='{escolha}',scale={largura}:{altura}:in_color_matrix=bt709:in_range=tv:out_range=pc:flags=area",
         "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        capture_output=True,
    )  # fmt: skip
    todos = np.frombuffer(r.stdout, np.uint8)
    n = len(todos) // (largura * altura * 3)
    lidos = dict(zip(ordem, todos[: n * largura * altura * 3].reshape(n, altura, largura, 3)))
    return [lidos.get(i) for i in indices]


def _conferir_imagens(projeto, biblioteca, tomadas, video: Path, v: dict, tecnica: bool) -> list[Achado]:
    """Compara o arquivo com o plano: pega imagem trocada, deformada ou cena fora do lugar."""
    fps = projeto.video["fps"]
    largura, altura = 480, round(480 * v["altura"] / v["largura"] / 2) * 2
    pintor = Pintor(projeto, biblioteca, tomadas, 480 / projeto.video["largura"], tecnica)
    momentos = [int((t.cena.inicio * 0.35 + t.cena.termino * 0.65) * fps) for t in tomadas]
    achados = []
    for i, (n, img) in enumerate(zip(momentos, _fotogramas(video, momentos, largura, altura))):
        if img is None:
            achados.append(Achado("erro", "imagem_diferente", "O fotograma da cena não existe no arquivo.", tomadas[i].cena.id))
            continue
        esperado = cv2.resize(pintor.fotograma(i, n / fps), (largura, altura), interpolation=cv2.INTER_AREA)
        a, b = (cv2.GaussianBlur(x, (5, 5), 0).astype(np.float32) for x in (img, esperado))
        diferenca = float(np.abs(a - b).mean())
        if diferenca > 9:
            achados.append(
                Achado(
                    "erro",
                    "imagem_diferente",
                    f"A imagem do arquivo não é a do plano (diferença {diferenca:.0f}).",
                    tomadas[i].cena.id,
                )
            )
    return achados


# ------------------------------------------------------------ folha visual


def folha_visual(projeto: Projeto, video: str | Path, destino: str | Path, colunas: int = 4) -> Path:
    """Três instantes de cada cena, tirados do arquivo pronto, com a fala embaixo. É para olhar."""
    video, destino = Path(video), Path(destino)
    v = medidas_do_arquivo(video)["video"]
    fps = projeto.video["fps"]
    w = 300
    h = round(w * v["altura"] / v["largura"] / 2) * 2
    momentos = [int((c.inicio + (c.termino - c.inicio) * p) * fps) for c in projeto.cenas for p in (0.25, 0.6, 0.92)]
    imagens = _fotogramas(video, momentos, w, h)
    cartoes = []
    from PIL import Image, ImageDraw

    letra, forte = cartao.fonte(17), cartao.fonte(17, True)
    for k, c in enumerate(projeto.cenas):
        trio = [x if x is not None else np.zeros((h, w, 3), np.uint8) for x in imagens[3 * k : 3 * k + 3]]
        base = Image.new("RGB", (w * 3 + 16, h + 100), (28, 30, 36))
        base.paste(Image.fromarray(np.hstack(trio)[:, :, ::-1]), (8, 8))
        d = ImageDraw.Draw(base)
        d.text(
            (10, h + 14), f"{c.id}  {c.inicio:.1f}–{c.termino:.1f} s  {c.origem or 'SEM IMAGEM'}", font=forte, fill=cartao.AMARELO
        )
        for i, linha in enumerate(cartao.quebrar(c.narracao, letra, w * 3 - 8)[:3]):
            d.text((10, h + 38 + 20 * i), linha, font=letra, fill=cartao.BRANCO)
        cartoes.append(np.asarray(base)[:, :, ::-1])
    while len(cartoes) % colunas:
        cartoes.append(np.full_like(cartoes[0], 28))
    folha = np.vstack([np.hstack(cartoes[i : i + colunas]) for i in range(0, len(cartoes), colunas)])
    imagem.gravar(destino, folha, 88)
    return destino


def registrar(projeto: Projeto, biblioteca: Biblioteca, video: Path, tecnica: bool) -> dict:
    """Confere o plano e o arquivo, anota o resultado na ficha do vídeo e grava a folha visual."""
    resultado = relatorio([*conferir_plano(projeto, biblioteca), *conferir_arquivo(projeto, biblioteca, video, tecnica)])
    ficha = video.with_suffix(".json")
    dados = json.loads(ficha.read_text(encoding="utf-8")) if ficha.exists() else {}
    dados["conferencia"] = resultado
    ficha.write_text(json.dumps(dados, ensure_ascii=False, indent=1), encoding="utf-8")
    folha_visual(projeto, video, video.with_name(f"{video.stem}_folha.jpg"))
    return resultado


def impedimentos(achados: Iterable[Achado]) -> list[Achado]:
    """Erros que barram a montagem final. Falta de autorização barra a publicação, não a montagem."""
    return [a for a in achados if a.nivel == "erro" and a.regra != "autorizacao"]


def relatorio(achados: Iterable[Achado]) -> dict:
    lista = [asdict(a) for a in achados]
    erros = sum(a["nivel"] == "erro" for a in lista)
    return {"erros": erros, "avisos": len(lista) - erros, "achados": lista}


__all__ = ["Achado", "conferir_arquivo", "conferir_plano", "folha_visual", "impedimentos", "registrar", "relatorio"]
