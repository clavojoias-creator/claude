"""Abre a revista (PDF, CBZ, CBR ou imagens) e entrega as páginas.

O arquivo original nunca é alterado. Quando a página é uma imagem só, os bytes
originais são copiados como estão, sem recomprimir. A renderização fica para os
casos em que não há outra saída (página vetorial, imagem em tiras, texto por cima).
"""

from __future__ import annotations

import hashlib
import io
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from collections.abc import Iterator

import cv2
import numpy as np
from PIL import Image, ImageSequence

from .. import imagem

EXT_IMAGEM = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp", ".gif"}
LARGURA_VETORIAL = 2880  # página sem imagem embutida: 1,5x a largura do vídeo
LARGURA_MAXIMA = 5000
TAMANHO_MAXIMO_INTERNO = 300 * 1024 * 1024


class ErroDeLeitura(RuntimeError):
    """Arquivo ausente, corrompido ou em formato sem suporte neste computador."""


@dataclass(frozen=True)
class Pagina:
    numero: int  # posição no arquivo, começando em 1 (não é a numeração impressa)
    nome: str
    dados: bytes
    extensao: str
    largura: int
    altura: int
    metodo: str  # "original" ou "renderizada"

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.dados).hexdigest()

    def pixels(self) -> np.ndarray:
        return imagem.decodificar(self.dados)


@dataclass
class Revista:
    caminho: Path
    formato: str
    total: int
    metadados: dict = field(default_factory=dict)
    _leitor: object = None

    def paginas(self) -> Iterator[Pagina]:
        yield from self._leitor()


def ordem_natural(nome: str) -> list:
    """'pagina2' antes de 'pagina10' e '!capa' antes de '01', como nos leitores de HQ."""
    chave = []
    for parte in re.findall(r"\d+|\D+", nome.casefold()):
        if parte.isdigit():
            chave.append((1, int(parte), ""))
        else:
            chave.append((0 if parte[0] < "0" else 2, 0, parte))
    return chave


def abrir(caminho: str | Path) -> Revista:
    caminho = Path(caminho)
    if not caminho.exists():
        raise ErroDeLeitura(f"Arquivo não encontrado: {caminho}")
    if caminho.is_dir():
        return _abrir_pasta(caminho)
    # O tipo vem do conteúdo: é comum achar .cbr que na verdade é ZIP.
    with caminho.open("rb") as f:
        inicio = f.read(8)
    if inicio.startswith(b"%PDF"):
        return _abrir_pdf(caminho)
    if inicio.startswith(b"PK"):
        return _abrir_zip(caminho)
    if inicio.startswith((b"Rar!", b"7z\xbc\xaf\x27\x1c")):
        return _abrir_rar(caminho)
    if caminho.suffix.lower() in EXT_IMAGEM:
        return _abrir_imagem(caminho)
    if b"%PDF" in caminho.read_bytes()[:1024]:
        return _abrir_pdf(caminho)
    raise ErroDeLeitura(f"Formato não reconhecido: {caminho.name}")


# ------------------------------------------------------------------ imagens


def _montar(numero: int, nome: str, dados: bytes, metodo: str = "original") -> Pagina:
    try:
        largura, altura = imagem.dimensoes(dados)
    except Exception as erro:
        raise ErroDeLeitura(f"Página {numero} ({nome}) não abre como imagem: {erro}") from erro
    ext = PurePosixPath(nome.replace("\\", "/")).suffix.lower() or ".jpg"
    return Pagina(numero, nome, dados, ext, largura, altura, metodo)


def _quadros_tiff(caminho: Path) -> int:
    with Image.open(caminho) as img:
        return getattr(img, "n_frames", 1)


def _abrir_imagem(caminho: Path) -> Revista:
    n = _quadros_tiff(caminho) if caminho.suffix.lower() in (".tif", ".tiff") else 1

    def ler() -> Iterator[Pagina]:
        if n == 1:
            yield _montar(1, caminho.name, caminho.read_bytes())
            return
        with Image.open(caminho) as img:
            for i, quadro in enumerate(ImageSequence.Iterator(img), 1):
                buf = io.BytesIO()
                quadro.convert("RGB").save(buf, "PNG")
                yield _montar(i, f"{caminho.stem}-{i:04d}.png", buf.getvalue())

    return Revista(caminho, "imagem", n, _leitor=ler)


def _abrir_pasta(caminho: Path) -> Revista:
    arquivos = sorted(
        (a for a in caminho.iterdir() if a.is_file() and a.suffix.lower() in EXT_IMAGEM),
        key=lambda a: ordem_natural(a.name),
    )
    if not arquivos:
        raise ErroDeLeitura(f"Nenhuma imagem em {caminho}")

    def ler() -> Iterator[Pagina]:
        for i, a in enumerate(arquivos, 1):
            yield _montar(i, a.name, a.read_bytes())

    return Revista(caminho, "pasta", len(arquivos), _leitor=ler)


# ---------------------------------------------------------------- CBZ e CBR


def _nomes_de_paginas(nomes: list[str]) -> list[str]:
    validos = []
    for nome in nomes:
        p = PurePosixPath(nome.replace("\\", "/"))
        if p.suffix.lower() not in EXT_IMAGEM:
            continue
        if any(parte == "__MACOSX" or parte.startswith(".") for parte in p.parts):
            continue
        validos.append(nome)
    return sorted(validos, key=ordem_natural)


def _comicinfo(xml: bytes) -> dict:
    """Metadados que programas de catálogo gravam dentro do CBZ."""
    if b"<!DOCTYPE" in xml or b"<!ENTITY" in xml:
        return {}
    try:
        raiz = ET.fromstring(xml)
    except ET.ParseError:
        return {}
    de_para = {
        "Series": "serie", "Number": "numero", "Title": "titulo", "Year": "ano",
        "Publisher": "editora", "Writer": "roteiro", "Penciller": "desenho",
        "Inker": "arte_final", "Colorist": "cores", "Letterer": "letras",
        "CoverArtist": "capa", "Editor": "edicao", "StoryArc": "arco",
    }  # fmt: skip
    return {de_para[e.tag]: (e.text or "").strip() for e in raiz if e.tag in de_para and (e.text or "").strip()}


def _abrir_zip(caminho: Path) -> Revista:
    try:
        with zipfile.ZipFile(caminho) as z:
            nomes = _nomes_de_paginas(z.namelist())
            info = next((n for n in z.namelist() if n.lower().endswith("comicinfo.xml")), None)
            metadados = _comicinfo(z.read(info)) if info else {}
    except zipfile.BadZipFile as erro:
        raise ErroDeLeitura(f"CBZ corrompido: {caminho.name}") from erro
    if not nomes:
        raise ErroDeLeitura(f"Nenhuma página de imagem dentro de {caminho.name}")

    def ler() -> Iterator[Pagina]:
        with zipfile.ZipFile(caminho) as z:
            for i, nome in enumerate(nomes, 1):
                if z.getinfo(nome).file_size > TAMANHO_MAXIMO_INTERNO:
                    raise ErroDeLeitura(f"{nome}: arquivo interno grande demais")
                yield _montar(i, nome, z.read(nome))

    return Revista(caminho, "cbz", len(nomes), metadados, ler)


def _executar(args: list[str]) -> bytes | None:
    try:
        r = subprocess.run(args, capture_output=True, stdin=subprocess.DEVNULL, timeout=300)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout if r.returncode == 0 else None


def _extratores() -> list[tuple[str, list[str], list[str]]]:
    """Programas que abrem RAR: (nome, comando de listar, comando de extrair p/ stdout).

    Extrair para a saída padrão evita gravar em disco nomes vindos de um arquivo
    baixado da internet.
    """
    achados = []
    candidatos_tar = [shutil.which("bsdtar"), shutil.which("tar")]
    if sys.platform == "win32":
        candidatos_tar.append(r"C:\Windows\System32\tar.exe")  # já vem com o Windows 10/11
    for exe in filter(None, candidatos_tar):
        if b"bsdtar" in (_executar([exe, "--version"]) or b""):
            achados.append(("bsdtar", [exe, "-tf"], [exe, "-xOf"]))
            break
    for exe in (shutil.which("unrar"), r"C:\Program Files\WinRAR\UnRAR.exe"):
        if exe and Path(exe).exists():
            achados.append(("unrar", [exe, "lb"], [exe, "p", "-inul"]))
            break
    for exe in (shutil.which("7z"), r"C:\Program Files\7-Zip\7z.exe"):
        if exe and Path(exe).exists():
            achados.append(("7z", [exe, "l", "-ba", "-slt"], [exe, "e", "-so", "-bd"]))
            break
    return achados


def abre_rar() -> bool:
    return bool(_extratores())


def _abrir_rar(caminho: Path) -> Revista:
    extratores = _extratores()
    if not extratores:
        raise ErroDeLeitura(
            f"{caminho.name} é RAR e não há programa para abri-lo. Instale o 7-Zip (gratuito) ou converta o arquivo para CBZ."
        )
    for nome_prog, listar, extrair in extratores:
        saida = _executar([*listar, str(caminho)])
        if saida is None:
            continue
        linhas = saida.decode("utf-8", "replace").splitlines()
        if nome_prog == "7z":
            linhas = [x[7:] for x in linhas if x.startswith("Path = ")]
        nomes = _nomes_de_paginas([x.strip() for x in linhas if x.strip()])
        if not nomes or not _executar([*extrair, str(caminho), nomes[0]]):
            continue

        def ler(extrair=extrair, nomes=nomes) -> Iterator[Pagina]:
            for i, nome in enumerate(nomes, 1):
                dados = _executar([*extrair, str(caminho), nome])
                if not dados:
                    raise ErroDeLeitura(f"Falha ao extrair {nome} de {caminho.name}")
                yield _montar(i, nome, dados)

        return Revista(caminho, "cbr", len(nomes), _leitor=ler)
    raise ErroDeLeitura(
        f"Nenhum programa instalado conseguiu abrir {caminho.name} (tentados: {', '.join(e[0] for e in extratores)})."
    )


# ---------------------------------------------------------------------- PDF


def _abrir_pdf(caminho: Path) -> Revista:
    import pypdfium2 as pdfium

    try:
        pdf = pdfium.PdfDocument(caminho)
    except pdfium.PdfiumError as erro:
        raise ErroDeLeitura(f"PDF não abre (corrompido ou com senha): {caminho.name}") from erro
    total = len(pdf)
    bruto = pdf.get_metadata_dict(skip_empty=True)
    pdf.close()
    metadados = {
        nome: bruto[campo].replace("\x00", "").strip()
        for campo, nome in (("Title", "titulo"), ("Author", "autor"))
        if bruto.get(campo)
    }

    def ler() -> Iterator[Pagina]:
        doc = pdfium.PdfDocument(caminho)
        try:
            for i in range(total):
                pg = doc[i]
                try:
                    yield _pagina_pdf(pg, i + 1)
                finally:
                    pg.close()
        finally:
            doc.close()

    return Revista(caminho, "pdf", total, metadados, ler)


def _pagina_pdf(pg, numero: int) -> Pagina:
    import pypdfium2.raw as c

    nome = f"pagina-{numero:04d}"
    imagens = [o for o in pg.get_objects(max_depth=3) if o.type == c.FPDF_PAGEOBJ_IMAGE]
    if len(imagens) == 1:
        dados = _jpeg_embutido(imagens[0])
        if dados and _mesma_aparencia(pg, dados):
            return _montar(numero, nome + ".jpg", dados)

    # Renderiza na resolução nativa da maior imagem; página só vetorial usa o alvo fixo.
    largura_pt = pg.get_size()[0]
    escala = LARGURA_VETORIAL / largura_pt
    densidades = []
    for obj in imagens:
        esq, _, dir_, _ = obj.get_bounds()
        meta = obj.get_metadata()
        if dir_ - esq > largura_pt * 0.2 and meta.width:
            densidades.append(meta.width / (dir_ - esq))
    if densidades:
        escala = max(densidades)
    escala = min(escala, LARGURA_MAXIMA / largura_pt)
    bitmap = pg.render(scale=escala, rev_byteorder=False)
    m = bitmap.to_numpy()
    m = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR) if m.ndim == 2 or m.shape[2] == 1 else m[:, :, :3]
    ok, buf = cv2.imencode(".png", np.ascontiguousarray(m))
    if not ok:
        raise ErroDeLeitura(f"Falha ao renderizar a página {numero}")
    return _montar(numero, nome + ".png", buf.tobytes(), "renderizada")


def _jpeg_embutido(obj) -> bytes | None:
    if obj.get_filters() != ["DCTDecode"]:
        return None
    return bytes(obj.get_data(decode_simple=False))


def _mesma_aparencia(pg, dados: bytes) -> bool:
    """Confere se a imagem embutida é mesmo o que a página mostra.

    Pega de uma vez rotação, espelhamento, corte, texto por cima e cor trocada (CMYK).
    """
    try:
        extraida = imagem.decodificar(dados)
    except Exception:
        return False
    # Renderiza no tamanho nativo e só depois reduz: o PDFium serrilha ao reduzir sozinho.
    m = pg.render(scale=min(extraida.shape[1], 3000) / pg.get_size()[0]).to_numpy()
    m = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR) if m.ndim == 2 or m.shape[2] == 1 else m[:, :, :3]
    razao = (extraida.shape[0] / extraida.shape[1]) / (m.shape[0] / m.shape[1])
    if not 0.98 < razao < 1.02:
        return False
    tamanho = (360, round(360 * extraida.shape[0] / extraida.shape[1]))
    a, b = (
        cv2.GaussianBlur(cv2.resize(np.ascontiguousarray(i), tamanho, interpolation=cv2.INTER_AREA), (3, 3), 0)
        for i in (extraida, m)
    )
    dif = cv2.absdiff(a, b)
    return float(dif.mean()) < 3.0 and float((dif.max(axis=2) > 40).mean()) < 0.001
