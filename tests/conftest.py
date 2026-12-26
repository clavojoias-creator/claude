"""Revista de mentira, desenhada por código: os testes não usam a arte de ninguém."""

import io
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw

from hqaberta import cartao, tempo
from hqaberta.biblioteca import Biblioteca
from hqaberta.decupagem import Projeto, decupar, importar_correspondencia
from hqaberta.leitura import ocr

LARGURA, ALTURA = 1000, 1500


def arte(largura: int, altura: int, semente: int) -> np.ndarray:
    """Desenho qualquer, diferente para cada semente: degradê, formas e traços."""
    rng = np.random.default_rng(semente)
    cantos = rng.integers(30, 190, (2, 2, 3)).astype(np.uint8)
    img = cv2.resize(cantos, (largura, altura), interpolation=cv2.INTER_LINEAR)
    for _ in range(18):
        cor = tuple(int(v) for v in rng.integers(20, 235, 3))
        x, y = int(rng.integers(0, largura)), int(rng.integers(0, altura))
        a, b = int(rng.integers(12, max(14, largura // 5))), int(rng.integers(12, max(14, altura // 5)))
        cv2.ellipse(img, (x, y), (a, b), float(rng.uniform(0, 180)), 0, 360, cor, -1, cv2.LINE_AA)
        cv2.ellipse(img, (x, y), (a, b), float(rng.uniform(0, 180)), 0, 360, (15, 15, 15), 2, cv2.LINE_AA)
    ruido = rng.normal(0, 5, img.shape)
    return np.clip(img + ruido, 0, 255).astype(np.uint8)


def pagina(quadros, fundo=(255, 255, 255), semente=0, contorno=3, tamanho=(LARGURA, ALTURA)) -> np.ndarray:
    """Página com um desenho em cada quadro. `quadros` em pixels: (x, y, largura, altura) ou polígono."""
    img = np.full((tamanho[1], tamanho[0], 3), fundo, np.uint8)
    for i, q in enumerate(quadros):
        pontos = np.int32(q) if len(q) > 4 or not np.isscalar(q[0]) else np.int32(
            [[q[0], q[1]], [q[0] + q[2], q[1]], [q[0] + q[2], q[1] + q[3]], [q[0], q[1] + q[3]]]
        )  # fmt: skip
        mascara = np.zeros(img.shape[:2], np.uint8)
        cv2.fillPoly(mascara, [pontos], 255)
        desenho = arte(tamanho[0], tamanho[1], 100 * semente + i)
        img[mascara > 0] = desenho[mascara > 0]
        if contorno:
            cv2.polylines(img, [pontos], True, (0, 0, 0), contorno)
    return img


def escrever(img: np.ndarray, x: int, y: int, linhas: list[str], corpo: int = 24, cor=(0, 0, 0)) -> list[ocr.Linha]:
    """Escreve centrado em `x` a partir de `y` e devolve o que um leitor de texto acharia."""
    base = Image.fromarray(img[:, :, ::-1])
    d = ImageDraw.Draw(base)
    letra = cartao.fonte(corpo)
    achadas = []
    for i, texto in enumerate(linhas):
        largura = d.textlength(texto, font=letra)
        topo = y + int(i * 1.3 * corpo)
        d.text((x - largura / 2, topo), texto, font=letra, fill=cor)
        achadas.append(ocr.Linha((float(x - largura / 2), float(topo + 0.1 * corpo), float(largura), float(corpo)), texto, 0.95))
    img[:] = np.asarray(base)[:, :, ::-1]
    return achadas


def balao(img: np.ndarray, x: int, y: int, linhas: list[str], corpo: int = 24) -> tuple[list[ocr.Linha], tuple]:
    """Balão branco com contorno, centrado em (x, y). Devolve as linhas e a caixa do balão."""
    largura = int(0.42 * corpo * max(map(len, linhas)) + 1.4 * corpo)
    altura = int(0.95 * corpo * len(linhas) + 1.1 * corpo)
    cv2.ellipse(img, (x, y), (largura, altura), 0, 0, 360, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.ellipse(img, (x, y), (largura, altura), 0, 0, 360, (0, 0, 0), 2, cv2.LINE_AA)
    lidas = escrever(img, x, int(y - 0.62 * corpo * len(linhas)), linhas, corpo)
    return lidas, (x - largura, y - altura, 2 * largura, 2 * altura)


def norma(caixa, tamanho=(LARGURA, ALTURA)) -> tuple:
    return tuple(v / t for v, t in zip(caixa, (*tamanho, *tamanho)))


def jpeg(img: np.ndarray, qualidade: int = 92) -> bytes:
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, qualidade])[1].tobytes()


# ---------------------------------------------------------------- a revista

PAGINA_2 = [(40, 40, 920, 440), (40, 500, 450, 960), (510, 500, 450, 960)]
PAGINA_3 = [(40, 40, 450, 700), (510, 40, 450, 700), (40, 760, 290, 700), (350, 760, 300, 700), (670, 760, 290, 700)]
FICHAS = {
    "7/p002/q1": dict(descricao="Um navio sai do porto debaixo de chuva", acontecimento="O navio parte", emocao="mistério",
                      interesse=[{"nome": "navio", "tipo": "objeto", "caixa": [0.60, 0.08, 0.20, 0.12]}]),
    "7/p002/q2": dict(descricao="O sino do cais balança sozinho", acontecimento="O sino toca", emocao="tensão"),
    "7/p002/q3": dict(descricao="O navio volta vazio, sem ninguém no leme", acontecimento="O navio volta vazio", emocao="medo"),
    "7/p003/q1": dict(descricao="O capitão jura com a mão no peito", personagens=["Capitão"], acontecimento="O capitão jura inocência",
                      interesse=[{"nome": "Capitão", "tipo": "rosto", "caixa": [0.15, 0.10, 0.16, 0.12]}]),
    "7/p003/q2": dict(descricao="Uma lanterna acesa em cima da mesa", objetos=["lanterna"], acontecimento="A lanterna continua acesa",
                      interesse=[{"nome": "lanterna", "tipo": "objeto", "caixa": [0.66, 0.30, 0.14, 0.12]}]),
    "7/p003/q3": dict(descricao="Um diário aberto na última página", objetos=["diário"], acontecimento="O diário aparece aberto"),
    "7/p003/q4": dict(descricao="Uma mão escreve com tinta vermelha", acontecimento="Alguém escreve um nome", revelacao=True),
    "7/p003/q5": dict(descricao="A cidade olha para o farol apagado", acontecimento="A cidade desconfia"),
}  # fmt: skip
ROTEIRO = (
    "Numa noite de chuva, um navio sai do porto sem ninguém no leme. "
    "Na mesma hora, o sino do cais começa a tocar sozinho e acorda a cidade. "
    "Três dias depois, o navio volta completamente vazio, sem nenhuma marca.\n\n"
    "O capitão jura, com a mão no peito, que nunca passou por ali. "
    "Só que em cima da mesa dele tem uma lanterna acesa. "
    "Do lado, um diário aberto bem na última página. "
    "E alguém tinha escrito um nome ali, com tinta vermelha."
)
ESCOLHAS = ["p002/q1", "p002/q2", "p002/q3", "p003/q1", "p003/q2", "p003/q3", "p003/q4"]


def _paginas() -> tuple[list[np.ndarray], dict[int, list]]:
    capa = pagina([(0, 0, LARGURA, ALTURA)], semente=1, contorno=0)
    # Cada página tem uma altura própria: é por ela que o leitor de texto de mentira a reconhece.
    dois = pagina(PAGINA_2, semente=2, tamanho=(LARGURA, ALTURA + 2))
    tres = pagina(PAGINA_3, semente=3, tamanho=(LARGURA, ALTURA + 4))
    falas = {ALTURA + 2: [], ALTURA + 4: []}
    falas[ALTURA + 2] += balao(dois, 250, 130, ["Cadê todo", "mundo?"])[0]
    falas[ALTURA + 2] += balao(dois, 270, 620, ["Esse sino", "de novo!"])[0]
    falas[ALTURA + 4] += balao(tres, 265, 640, ["Eu juro que", "não fui eu"])[0]
    anuncio = pagina([(0, 0, LARGURA, ALTURA + 6)], semente=4, contorno=0, tamanho=(LARGURA, ALTURA + 6))
    return [capa, dois, tres, anuncio], falas


def _ler_de_mentira(m: pytest.MonkeyPatch) -> dict:
    falas = _paginas()[1]
    m.setattr(ocr, "ler_linhas", lambda img, idioma="pt": falas.get(img.shape[0], []))
    return falas


@pytest.fixture
def falso_ocr(monkeypatch):
    """Troca o leitor de texto por respostas conhecidas: o teste não depende de motor instalado."""
    return _ler_de_mentira(monkeypatch)


@pytest.fixture(scope="session")
def arquivo_cbz(tmp_path_factory) -> Path:
    caminho = tmp_path_factory.mktemp("revista") / "farol-07.cbz"
    with zipfile.ZipFile(caminho, "w") as z:
        for i, img in enumerate(_paginas()[0], 1):
            z.writestr(f"pag{i}.jpg", jpeg(img))
    return caminho


@pytest.fixture(scope="session")
def _biblioteca_pronta(tmp_path_factory, arquivo_cbz) -> Path:
    pasta = tmp_path_factory.mktemp("biblioteca")
    with pytest.MonkeyPatch.context() as m, Biblioteca(pasta) as b:
        _ler_de_mentira(m)
        b.importar(arquivo_cbz, "O Farol", "7", arco="Maré", processos=1)
        b.classificar("7/p002", "historia", "1")
        b.classificar("7/p003", "historia", "2")
        b.classificar("7/p004", "anuncio")
        for quadro, ficha in FICHAS.items():
            b.descrever(quadro, **ficha, por="teste")
    return pasta


@pytest.fixture
def biblioteca(_biblioteca_pronta, tmp_path) -> Biblioteca:
    """Cópia própria de cada teste: mudar aqui não atrapalha os outros."""
    shutil.copytree(_biblioteca_pronta, tmp_path / "biblioteca")
    with Biblioteca(tmp_path / "biblioteca") as b:
        yield b


@pytest.fixture
def projeto(biblioteca, tmp_path) -> Projeto:
    """Sete falas, uma por cena, com o quadro certo em cada uma."""
    n = tempo.estimar(ROTEIRO)
    p = Projeto("farol", "O Farol", narracao=n.para_json(), roteiro=ROTEIRO, edicoes=["7"], pasta=tmp_path)
    p.video = {"largura": 640, "altura": 360, "fps": 10}
    decupar(p)
    assert len(p.cenas) == len(ESCOLHAS), [c.narracao for c in p.cenas]
    importar_correspondencia(p, biblioteca, [{"cena": c.id, "quadro": f"7/{q}"} for c, q in zip(p.cenas, ESCOLHAS)], "teste")
    p.salvar()
    return p


def png(img: np.ndarray) -> bytes:
    saida = io.BytesIO()
    Image.fromarray(img[:, :, ::-1]).save(saida, "PNG")
    return saida.getvalue()
