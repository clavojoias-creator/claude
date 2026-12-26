"""Montagem do vídeo a partir da decupagem.

Cada tomada vira um arquivo de segmento guardado em cache pelo conteúdo: trocar uma
imagem ou um enquadramento refaz só o segmento afetado. A versão pronta nunca é
sobrescrita, e só uma montagem pesada roda por vez no computador.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np

from . import cartao, imagem
from .arquivo import trocar
from .biblioteca import Biblioteca
from .camera import Folha, Formato, Tomada, Vista, planejar, suave
from .decupagem import MOVIMENTOS, Projeto

VERSAO = 4
ESCURECER = 0.50
"""Brilho dos quadros vizinhos enquanto a narração está em outro."""
TROCA_DE_FOLHA = 0.45
AREA_DA_IMAGEM = 0.84
QUALIDADES = {
    "previa": {"escala": 0.5, "preset": "veryfast", "crf": 25},
    "final": {"escala": 1.0, "preset": "medium", "crf": 17},
}


class ErroDeMontagem(RuntimeError):
    pass


# ------------------------------------------------------------------- imagem


def compor_folha(img: np.ndarray, folha: Folha) -> np.ndarray:
    """Página com o quadro ativo em destaque e as regiões secretas cobertas."""
    altura, largura = img.shape[:2]
    saida = img.copy()
    medida = np.array([largura, altura], np.float32)
    livre = np.full((altura, largura), 255, np.uint8)
    if folha.ativo:
        cv2.fillPoly(livre, [np.int32(np.round(np.array(folha.ativo) * medida))], 0)
    for poligono in [*folha.cobertos, *([folha.dentro] if folha.dentro else [])]:
        pontos = np.array(poligono, np.float32) * medida
        x0, y0 = np.maximum(np.floor(pontos.min(axis=0)), 0).astype(int)
        x1, y1 = np.minimum(np.ceil(pontos.max(axis=0)) + 1, medida).astype(int)
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        # Reduz a pouquíssimos pontos antes de ampliar: não sobra detalhe para reconhecer.
        trecho = img[y0:y1, x0:x1]
        pontinhos = (max(2, (x1 - x0) * 6 // largura), max(2, (y1 - y0) * 6 // largura))
        pouco = cv2.resize(trecho, pontinhos, interpolation=cv2.INTER_AREA)
        borrado = cv2.resize(pouco, (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC)
        borrado = (cv2.GaussianBlur(borrado, (0, 0), largura / 60) * 0.95).astype(np.uint8)
        mascara = np.zeros(trecho.shape[:2], np.uint8)
        cv2.fillPoly(mascara, [np.int32(np.round(pontos - [x0, y0]))], 255)
        if poligono is not folha.dentro:
            mascara &= livre[y0:y1, x0:x1]
        saida[y0:y1, x0:x1][mascara > 0] = borrado[mascara > 0]
    if folha.ativo and ESCURECER < 1:
        e = 4
        mascara = np.full((altura // e + 1, largura // e + 1), int(255 * ESCURECER), np.uint8)
        pontos = np.array([[x * largura / e, y * altura / e] for x, y in folha.ativo], np.float32)
        cv2.fillPoly(mascara, [np.int32(np.round(pontos))], 255)
        borda = max(3, int(largura / e * 0.012) | 1)
        mascara = cv2.dilate(mascara, np.ones((borda, borda), np.uint8))
        mascara = cv2.GaussianBlur(mascara, (0, 0), borda / 2)
        mascara = cv2.resize(mascara, (largura, altura), interpolation=cv2.INTER_LINEAR)
        saida = cv2.multiply(saida, cv2.merge([mascara] * 3), scale=1 / 255)
    return saida


def piramide(img: np.ndarray) -> list[np.ndarray]:
    niveis = [img]
    while min(niveis[-1].shape[:2]) > 200:
        a = niveis[-1]
        niveis.append(cv2.resize(a, ((a.shape[1] + 1) // 2, (a.shape[0] + 1) // 2), interpolation=cv2.INTER_AREA))
    return niveis


def fundo_desfocado(img: np.ndarray, largura: int, altura: int) -> np.ndarray:
    """A própria página, desfocada e escura, no lugar de faixas pretas."""
    e = max(largura / img.shape[1], altura / img.shape[0]) / 8
    menor = cv2.resize(img, None, fx=e, fy=e, interpolation=cv2.INTER_AREA)
    y = max(0, (menor.shape[0] - altura // 8) // 3)
    menor = menor[y : y + altura // 8 + 1, : largura // 8 + 1]
    menor = cv2.GaussianBlur(menor, (0, 0), 7)
    return (cv2.resize(menor, (largura, altura), interpolation=cv2.INTER_CUBIC) * 0.30).astype(np.uint8)


def desenhar(niveis: list[np.ndarray], v: Vista, razao: float, largura: int, altura: int, fundo: np.ndarray) -> np.ndarray:
    """Um fotograma: a janela `v` da página, com posição fracionária para não tremer."""
    tela = largura / v.largura  # largura da página inteira, em pixels do vídeo
    alto = tela * razao
    x0, y0 = largura / 2 - v.cx * tela, altura / 2 - v.cy * alto
    k = 0
    while k + 1 < len(niveis) and tela / niveis[k].shape[1] < 0.72:
        k += 1
    n = niveis[k]
    ex, ey = tela / n.shape[1], alto / n.shape[0]
    m = np.array([[ex, 0, x0 + ex / 2 - 0.5], [0, ey, y0 + ey / 2 - 0.5]])
    img = cv2.warpAffine(n, m, (largura, altura), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    x1, y1 = x0 + tela, y0 + alto
    if x0 <= 0 and y0 <= 0 and x1 >= largura and y1 >= altura:
        return img
    # A borda da página é misturada por fração de pixel, senão ela "anda" aos saltos.
    ax = np.clip(np.minimum(np.arange(largura) + 1 - x0, x1 - np.arange(largura)), 0, 1).astype(np.float32)
    ay = np.clip(np.minimum(np.arange(altura) + 1 - y0, y1 - np.arange(altura)), 0, 1).astype(np.float32)
    saida = fundo.copy()
    cols, lins = np.flatnonzero(ax > 0), np.flatnonzero(ay > 0)
    if not len(cols) or not len(lins):
        return saida
    c0, c1, l0, l1 = cols[0], cols[-1] + 1, lins[0], lins[-1] + 1
    saida[l0:l1, c0:c1] = img[l0:l1, c0:c1]
    for i in {c0, c1 - 1}:
        if ax[i] < 1:
            saida[l0:l1, i] = (img[l0:l1, i] * ax[i] + fundo[l0:l1, i] * (1 - ax[i])).astype(np.uint8)
    for i in {l0, l1 - 1}:
        if ay[i] < 1:
            saida[i, c0:c1] = (img[i, c0:c1] * ay[i] + fundo[i, c0:c1] * (1 - ay[i])).astype(np.uint8)
    return saida


class Pintor:
    """Desenha qualquer instante do vídeo. Guarda na memória só as folhas em uso."""

    def __init__(self, projeto: Projeto, biblioteca: Biblioteca, tomadas: list[Tomada], escala: float, tecnica: bool):
        self.projeto, self.biblioteca, self.tomadas, self.tecnica = projeto, biblioteca, tomadas, tecnica
        self.saida = tuple(int(projeto.video[k] * escala) // 2 * 2 for k in ("largura", "altura"))
        # Na prévia técnica a imagem encolhe para a faixa caber embaixo, sem cobrir nada.
        self.largura, self.altura = (int(v * AREA_DA_IMAGEM) // 2 * 2 for v in self.saida) if tecnica else self.saida
        self.tempos = projeto.tempos
        self._folhas: OrderedDict[Folha, tuple] = OrderedDict()
        self._fundos: dict[str, np.ndarray] = {}
        self._cartoes: dict[str, np.ndarray] = {}
        self._faixas: OrderedDict[tuple, tuple] = OrderedDict()

    def _folha(self, folha: Folha) -> tuple[list[np.ndarray], float, np.ndarray]:
        if folha not in self._folhas:
            pagina = self.biblioteca.pagina(folha.pagina)
            img = imagem.ler(self.biblioteca.pasta / pagina["arquivo"])
            if folha.pagina not in self._fundos:
                self._fundos[folha.pagina] = fundo_desfocado(img, self.largura, self.altura)
            self._folhas[folha] = (piramide(compor_folha(img, folha)), img.shape[0] / img.shape[1])
            while len(self._folhas) > 4:
                self._folhas.popitem(last=False)
        self._folhas.move_to_end(folha)
        niveis, razao = self._folhas[folha]
        return niveis, razao, self._fundos[folha.pagina]

    def _da_folha(self, folha: Folha, v: Vista) -> np.ndarray:
        niveis, razao, fundo = self._folha(folha)
        return desenhar(niveis, v, razao, self.largura, self.altura, fundo)

    def _tomada(self, i: int, t: float) -> np.ndarray:
        """Imagem da tomada `i` no instante `t`, sem a transição de entrada."""
        tomada = self.tomadas[i]
        if not tomada.folhas:
            c = tomada.cena
            if c.id not in self._cartoes:
                previsto = MOVIMENTOS.get(c.movimento_pedido, "")
                onde = f"na palavra “{c.palavra_movimento.strip('.,;:!?')}”" if previsto and c.palavra_movimento else ""
                self._cartoes[c.id] = cartao.pendente(
                    self.largura,
                    self.altura,
                    c.acontecimento or "Imagem a definir",
                    c.necessidade or "Nenhum quadro escolhido para este trecho.",
                    [("Onde procurar", c.origem), ("Câmera", ", ".join(x for x in (previsto, onde) if x))],
                )
            return self._cartoes[c.id]
        v = tomada.vista(t)
        atual = 0
        while atual + 1 < len(tomada.folhas) and t >= tomada.folhas[atual + 1][0]:
            atual += 1
        quando, folha = tomada.folhas[atual]
        img = self._da_folha(folha, v)
        if atual:
            antes = tomada.folhas[atual - 1][1]
        elif tomada.transicao == "mesma_pagina" and i:
            antes = self.tomadas[i - 1].folhas[-1][1]
        else:
            return img
        dur = TROCA_DE_FOLHA if atual else tomada.tempo_transicao
        s = suave((t - quando) / dur) if dur else 1.0
        return img if s >= 1 or antes == folha else _misturar(self._da_folha(antes, v), img, s)

    def fotograma(self, i: int, t: float) -> np.ndarray:
        """Fotograma final no instante `t`, governado pela tomada `i`."""
        tomada = self.tomadas[i]
        img = self._tomada(i, t)
        u = (t - tomada.entra) / tomada.tempo_transicao if tomada.tempo_transicao else 1.0
        if i and u < 1 and tomada.transicao in ("fusao", "deslizar", "escurecer"):
            antes, s = self._tomada(i - 1, t), suave(u)
            if tomada.transicao == "fusao":
                img = _misturar(antes, img, s)
            elif tomada.transicao == "deslizar":
                d = int(round(s * self.largura))
                img = np.hstack([antes[:, d:], img[:, :d]]) if 0 < d < self.largura else (img if d else antes)
            else:
                lado, brilho = (antes, 1 - 2 * u) if u < 0.5 else (img, 2 * u - 1)
                img = (lado * suave(brilho)).astype(np.uint8)
        return self._com_faixa(img, i, t) if self.tecnica else img

    def _palavra(self, cena, t: float) -> int:
        a, b = cena.palavras
        ditas = [k for k in range(a, b) if self.tempos.palavras[k].inicio <= t + 0.02]
        return (ditas[-1] if ditas else a) - a

    def _com_faixa(self, img: np.ndarray, i: int, t: float) -> np.ndarray:
        cena = self.tomadas[i].cena
        if t < cena.inicio and i:  # a câmera já anda, mas a fala ainda é da cena anterior
            cena = self.tomadas[i - 1].cena
        chave = (cena.id, self._palavra(cena, t))
        if chave not in self._faixas:
            imagem = [cena.origem, MOVIMENTOS[cena.movimento]] if cena.quadro else ["imagem pendente"]
            rodape = " · ".join(x for x in (cena.id, *imagem, self._aviso()) if x)
            largura, altura = self.saida
            alto = altura - self.altura
            self._faixas[chave] = cartao.faixa(largura, alto, cena.narracao.split(), chave[1], rodape)
            while len(self._faixas) > 8:
                self._faixas.popitem(last=False)
        lado = (self.saida[0] - self.largura) // 2
        img = cv2.copyMakeBorder(img, 0, 0, lado, self.saida[0] - self.largura - lado, cv2.BORDER_CONSTANT, value=cartao.FUNDO)
        return np.vstack([img, self._faixas[chave]])

    def _aviso(self) -> str:
        return "" if self.tempos.real else "tempo estimado"


def _misturar(a: np.ndarray, b: np.ndarray, s: float) -> np.ndarray:
    return cv2.addWeighted(a, 1 - s, b, s, 0)


# ---------------------------------------------------------------- segmentos


def _intervalos(tomadas: list[Tomada], fps: float) -> list[tuple[int, int]]:
    """Fotogramas de cada tomada. A soma dá exatamente a duração do vídeo."""
    cortes = [0] + [math.ceil(t.entra * fps - 1e-6) for t in tomadas[1:]] + [round(tomadas[-1].sai * fps)]
    return list(zip(cortes, cortes[1:]))


def _chave(pintor: Pintor, i: int, de: int, ate: int, fps: float, q: dict) -> str:
    """Impressão digital do que o segmento mostra: igual por dentro, mesmo arquivo."""
    t, dados = pintor.tomadas[i], []
    for k in range(de, ate):
        s = k / fps
        linha = t.vista(s).lista() if t.folhas else []
        if i and s < t.entra + t.tempo_transicao:
            ant = pintor.tomadas[i - 1]
            linha = [*linha, round(s - t.entra, 4), *(ant.vista(s).lista() if ant.folhas else [])]
        if pintor.tecnica:
            linha.append(pintor._palavra(t.cena, s))
        dados.append(linha)
    envolvidas = [pintor.tomadas[i - 1], t] if i and t.tempo_transicao else [t]
    fontes = [
        [round(max(0.0, a - t.entra), 4), asdict(f), pintor.biblioteca.pagina(f.pagina)["sha256"]]
        for x in envolvidas
        for a, f in x.folhas
    ]
    c = t.cena
    textos = [c.narracao, c.origem, c.movimento, c.movimento_pedido, c.palavra_movimento, c.necessidade, c.acontecimento, c.id]
    textos = textos if pintor.tecnica or not t.folhas else []
    bruto = json.dumps(
        [VERSAO, ESCURECER, fps, pintor.largura, pintor.altura, q, t.transicao, pintor.tecnica, dados, fontes, textos]
    )
    return hashlib.sha256(bruto.encode()).hexdigest()[:24]


def _gravar_segmento(tarefa: tuple) -> str:
    """Desenha e codifica uma tomada. Roda em processo separado."""
    plano, pasta, i, de, ate, destino, qualidade, tecnica, fios = tarefa
    cv2.setNumThreads(fios)
    projeto = Projeto.ler(Path(plano).read_text(encoding="utf-8"), Path(pasta))
    q = QUALIDADES[qualidade]
    fps = projeto.video["fps"]
    with Biblioteca(projeto.pasta / projeto.biblioteca) as biblioteca:
        pintor = Pintor(projeto, biblioteca, planejar(projeto, biblioteca), q["escala"], tecnica)
        _codificar((pintor.fotograma(i, k / fps) for k in range(de, ate)), Path(destino), *pintor.saida, fps, q, fios)
    return destino


def _codificar(fotogramas, destino: Path, largura: int, altura: int, fps: float, q: dict, fios: int) -> None:
    parcial = destino.with_name(destino.stem + ".parcial.mp4")
    comando = [
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{largura}x{altura}",
        "-r", str(fps), "-i", "-", "-an",
        # Conversão explícita: sem isso o ffmpeg usa BT.601 e o vermelho muda de tom no YouTube.
        "-vf", "scale=in_range=pc:out_range=tv:out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=yuv420p",
        "-c:v", "libx264", "-preset", q["preset"], "-crf", str(q["crf"]), "-g", str(int(fps * 2)), "-threads", str(fios),
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
        "-video_track_timescale", "90000", str(parcial),
    ]  # fmt: skip
    with tempfile.TemporaryFile() as erros:
        p = subprocess.Popen(comando, stdin=subprocess.PIPE, stderr=erros)
        try:
            for img in fotogramas:
                p.stdin.write(img.tobytes())
            p.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        except BaseException:
            p.kill()
            p.wait()
            parcial.unlink(missing_ok=True)
            raise
        if p.wait():
            erros.seek(0)
            parcial.unlink(missing_ok=True)
            raise ErroDeMontagem(f"ffmpeg falhou em {destino.name}: {erros.read().decode('utf-8', 'replace')[-400:]}")
    trocar(parcial, destino)


# ----------------------------------------------------------------- montagem


class Trava:
    """Só uma montagem pesada por vez no computador, inclusive entre projetos."""

    def __init__(self, ignorar_ffmpeg: bool = False):
        self.arquivo = Path(tempfile.gettempdir()) / "hqaberta-montagem.lock"
        self.ignorar = ignorar_ffmpeg

    def __enter__(self) -> Trava:
        for _ in range(2):
            try:
                fd = os.open(self.arquivo, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                break
            except FileExistsError:
                texto = self.arquivo.read_text(errors="replace").strip()
                if texto.isdigit() and _vivo(int(texto)):
                    raise ErroDeMontagem(f"Já existe uma montagem em andamento (processo {texto}).") from None
                self.arquivo.unlink(missing_ok=True)  # sobra de uma queda
        else:
            raise ErroDeMontagem("Não foi possível reservar a montagem.")
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        if not self.ignorar and _outro_ffmpeg():
            self.arquivo.unlink(missing_ok=True)
            raise ErroDeMontagem("Há outro ffmpeg trabalhando neste computador. Espere terminar para não travar os dois.")
        return self

    def __exit__(self, *_) -> None:
        self.arquivo.unlink(missing_ok=True)


def _vivo(pid: int) -> bool:
    if os.name == "nt":
        r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True, errors="replace")
        return str(pid) in r.stdout
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _outro_ffmpeg() -> bool:
    comando = ["tasklist", "/FI", "IMAGENAME eq ffmpeg.exe", "/NH"] if os.name == "nt" else ["pgrep", "-x", "ffmpeg"]
    try:
        r = subprocess.run(comando, capture_output=True, text=True, errors="replace")
    except FileNotFoundError:
        return False
    return "ffmpeg.exe" in r.stdout if os.name == "nt" else r.returncode == 0


def _segmentos(projeto: Projeto, qualidade: str, tecnica: bool, so: set[int] | None, processos: int, progresso) -> list[Path]:
    q = QUALIDADES[qualidade]
    fps = projeto.video["fps"]
    cache = projeto.pasta / "cache" / "segmentos"
    cache.mkdir(parents=True, exist_ok=True)
    with Biblioteca(projeto.pasta / projeto.biblioteca) as biblioteca:
        pintor = Pintor(projeto, biblioteca, planejar(projeto, biblioteca), q["escala"], tecnica)
        itens = []
        for i, (de, ate) in enumerate(_intervalos(pintor.tomadas, fps)):
            if so is not None and i not in so:
                continue
            if ate <= de:
                raise ErroDeMontagem(f"A cena {pintor.tomadas[i].cena.id} ficou sem duração")
            itens.append((i, de, ate, cache / f"{_chave(pintor, i, de, ate, fps, q)}.mp4"))
    faltam = [x for x in itens if not x[3].exists()]
    fios = max(1, (os.cpu_count() or 2) // max(1, min(processos, len(faltam) or 1)))
    # Cópia congelada do plano: quem editar o projeto durante a montagem não mistura versões.
    plano = projeto.pasta / "cache" / f"plano-{uuid.uuid4().hex[:12]}.json"
    plano.write_text(projeto.em_json(), encoding="utf-8")
    tarefas = [(str(plano), str(projeto.pasta), i, de, ate, str(d), qualidade, tecnica, fios) for i, de, ate, d in faltam]
    progresso(0, len(tarefas))
    try:
        if processos == 1 or len(tarefas) < 2:
            for k, x in enumerate(tarefas, 1):
                _gravar_segmento(x)
                progresso(k, len(tarefas))
        else:
            with ProcessPoolExecutor(processos, mp_context=get_context("spawn")) as equipe:
                for k, _ in enumerate(equipe.map(_gravar_segmento, tarefas), 1):
                    progresso(k, len(tarefas))
    finally:
        plano.unlink(missing_ok=True)
    return [x[3] for x in itens]


def recusa_final(projeto: Projeto) -> str:
    """Motivo para não montar em qualidade final, ou vazio."""
    if faltam := projeto.pendencias():
        return f"Montagem final recusada: cenas sem imagem ({', '.join(c.id for c in faltam)}). Use a prévia técnica."
    if not projeto.tempos.real:
        return "Montagem final recusada: os tempos são estimados, sem narração."
    return ""


def numero_da_versao(arquivo: Path) -> int:
    m = re.search(r"_v(\d+)(?:_previa)?(?:_folha)?\.\w+$", arquivo.name)
    return int(m[1]) if m else 0


def montar(
    projeto: Projeto,
    *,
    qualidade: str = "final",
    tecnica: bool = False,
    processos: int = 2,
    ignorar_ffmpeg: bool = False,
    progresso: Callable[[int, int], None] = lambda feito, total: None,
) -> Path:
    """Monta o vídeo inteiro numa versão nova em `saida/`. Nada pronto é sobrescrito."""
    if not projeto.cenas:
        raise ErroDeMontagem("O projeto não tem cenas")
    if qualidade == "final" and not tecnica and (motivo := recusa_final(projeto)):
        raise ErroDeMontagem(motivo)
    with Trava(ignorar_ffmpeg):
        partes = _segmentos(projeto, qualidade, tecnica, None, processos, progresso)
        saida = projeto.pasta / "saida"
        saida.mkdir(exist_ok=True)
        numero = max(map(numero_da_versao, saida.iterdir()), default=0) + 1
        rotulo = "" if qualidade == "final" and not tecnica else "_previa"
        destino = saida / f"{projeto.id}_v{numero:03d}{rotulo}.mp4"
        _juntar(projeto, partes, destino)
    ficha = {
        "arquivo": destino.name,
        "quando": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "qualidade": qualidade,
        "tecnica": tecnica,
        "segmentos": [p.name for p in partes],
        "cenas": [[c.id, c.inicio, c.termino, c.quadro, c.enquadramento_inicial, c.enquadramento_final] for c in projeto.cenas],
    }
    destino.with_suffix(".json").write_text(json.dumps(ficha, ensure_ascii=False, indent=1), encoding="utf-8")
    return destino


def previa_da_cena(projeto: Projeto, id_: str, tecnica: bool = False) -> Path:
    """Refaz só o segmento de uma cena, com o trecho certo do áudio."""
    i = projeto.cenas.index(projeto.cena(id_))
    with Trava(ignorar_ffmpeg=True):
        parte = _segmentos(projeto, "previa", tecnica, {i}, 1, lambda *_: None)[0]
    if not projeto.audio:
        return parte
    with Biblioteca(projeto.pasta / projeto.biblioteca) as biblioteca:
        t = planejar(projeto, biblioteca)[i]
    audio = projeto.pasta / projeto.audio
    marca = hashlib.sha256(f"{parte.stem}{t.entra:.3f}{t.sai:.3f}{audio.stat().st_mtime_ns}".encode()).hexdigest()[:16]
    destino = projeto.pasta / "cache" / f"cena-{id_}-{marca}.mp4"
    if not destino.exists():
        _ffmpeg(["-i", str(parte), "-ss", f"{t.entra:.3f}", "-t", f"{t.sai - t.entra:.3f}", "-i", str(audio),
                 "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", str(destino)])  # fmt: skip
    return destino


def _juntar(projeto: Projeto, partes: list[Path], destino: Path) -> None:
    lista = partes[0].parent / f"lista-{destino.stem}.txt"
    lista.write_text("".join(f"file '{p.name}'\n" for p in partes), encoding="utf-8")
    total = round(projeto.tempos.duracao * projeto.video["fps"]) / projeto.video["fps"]
    comando = ["-f", "concat", "-safe", "0", "-i", str(lista)]
    if projeto.audio:
        audio = projeto.pasta / projeto.audio
        comando += ["-i", str(audio), "-map", "0:v", "-map", "1:a", "-af", f"{_volume(audio)},aresample=48000,apad",
                    "-c:a", "aac", "-b:a", "256k", "-ac", "2"]  # fmt: skip
    parcial = destino.with_name(destino.stem + ".parcial.mp4")
    try:
        _ffmpeg([*comando, "-c:v", "copy", "-t", f"{total:.4f}", "-movflags", "+faststart", str(parcial)])
        trocar(parcial, destino)
    finally:
        parcial.unlink(missing_ok=True)
        lista.unlink(missing_ok=True)


def _volume(audio: Path) -> str:
    """Filtro que leva a narração a −14 LUFS com um único ganho, sem comprimir a voz."""
    alvo = "loudnorm=I=-14:TP=-1:LRA=11"
    r = subprocess.run(
        ["ffmpeg", "-v", "info", "-nostats", "-i", str(audio), "-af", f"{alvo}:print_format=json", "-f", "null", "-"],
        capture_output=True,
    )
    texto = r.stderr.decode("utf-8", "replace")
    try:
        d = json.loads(texto[texto.rindex("{") : texto.rindex("}") + 1])
        float(d["input_i"])
    except ValueError as erro:
        raise ErroDeMontagem(f"Não foi possível medir o volume de {audio.name}") from erro
    return (
        f"{alvo}:linear=true:measured_I={d['input_i']}:measured_TP={d['input_tp']}:measured_LRA={d['input_lra']}"
        f":measured_thresh={d['input_thresh']}:offset={d['target_offset']}"
    )


def _ffmpeg(argumentos: list[str]) -> None:
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", *argumentos], capture_output=True)
    if r.returncode:
        raise ErroDeMontagem(f"ffmpeg falhou: {r.stderr.decode('utf-8', 'replace').strip()[-500:]}")


def fotograma_em(projeto: Projeto, biblioteca: Biblioteca, t: float, largura: int = 640, tecnica: bool = False) -> np.ndarray:
    """Um fotograma isolado, para miniatura e conferência."""
    tomadas = planejar(projeto, biblioteca)
    i = max(k for k, x in enumerate(tomadas) if x.entra <= t or k == 0)
    return Pintor(projeto, biblioteca, tomadas, largura / projeto.video["largura"], tecnica).fotograma(i, t)


def disponivel() -> bool:
    return bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


__all__ = ["ErroDeMontagem", "Formato", "Pintor", "disponivel", "fotograma_em", "montar", "numero_da_versao", "previa_da_cena",
           "recusa_final"]  # fmt: skip
