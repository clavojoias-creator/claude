"""Abertura dos arquivos: ordem das páginas, bytes originais intactos e recusa do que está quebrado."""

import hashlib
import io
import zipfile

import numpy as np
import pytest
from conftest import arte, jpeg, png
from PIL import Image

from hqaberta.leitura import fontes
from hqaberta.leitura.fontes import ErroDeLeitura, abrir, ordem_natural


def imagens(n, largura=300, altura=450):
    return [arte(largura, altura, i) for i in range(n)]


def cbz(caminho, arquivos):
    with zipfile.ZipFile(caminho, "w") as z:
        for nome, dados in arquivos:
            z.writestr(nome, dados)
    return caminho


def test_ordem_natural():
    nomes = ["p10.jpg", "p2.jpg", "P1.jpg", "!capa.jpg"]
    assert sorted(nomes, key=ordem_natural) == ["!capa.jpg", "P1.jpg", "p2.jpg", "p10.jpg"]


def test_cbz_guarda_os_bytes_e_ignora_o_que_nao_e_pagina(tmp_path):
    a, b, c = map(jpeg, imagens(3))
    arq = cbz(tmp_path / "x.cbz", [("v/p10.jpg", c), ("v/p2.jpg", b), ("v/p1.jpg", a), ("__MACOSX/v/._p1.jpg", b"lixo"),
                                   ("v/.oculto.jpg", b"lixo"), ("leia.txt", b"oi")])  # fmt: skip
    antes = hashlib.sha256(arq.read_bytes()).hexdigest()
    r = abrir(arq)
    ps = list(r.paginas())
    assert (r.formato, r.total) == ("cbz", 3)
    assert [p.dados for p in ps] == [a, b, c]
    assert [p.numero for p in ps] == [1, 2, 3]
    assert {p.metodo for p in ps} == {"original"} and ps[0].largura == 300 and ps[0].altura == 450
    assert hashlib.sha256(arq.read_bytes()).hexdigest() == antes


def test_cbr_que_na_verdade_e_zip(tmp_path):
    assert abrir(cbz(tmp_path / "x.cbr", [("1.png", png(imagens(1)[0]))])).formato == "cbz"


def test_metadados_do_catalogo(tmp_path):
    xml = "<ComicInfo><Series>O Farol</Series><Number>7</Number><Writer>Alguém</Writer></ComicInfo>".encode()
    r = abrir(cbz(tmp_path / "x.cbz", [("1.jpg", jpeg(imagens(1)[0])), ("ComicInfo.xml", xml)]))
    assert r.metadados == {"serie": "O Farol", "numero": "7", "roteiro": "Alguém"}


def test_metadado_malicioso_e_ignorado(tmp_path):
    xml = b'<!DOCTYPE x [<!ENTITY a "aaaa">]><ComicInfo><Series>&a;</Series></ComicInfo>'
    assert abrir(cbz(tmp_path / "x.cbz", [("1.jpg", jpeg(imagens(1)[0])), ("ComicInfo.xml", xml)])).metadados == {}


@pytest.mark.parametrize("formato", ["png", "webp", "tiff", "jpg"])
def test_pasta_de_imagens(tmp_path, formato):
    for i, img in enumerate(imagens(2), 1):
        Image.fromarray(img[:, :, ::-1]).save(tmp_path / f"{i}.{formato}")
    ps = list(abrir(tmp_path).paginas())
    assert len(ps) == 2 and ps[1].pixels().shape == (450, 300, 3)


def test_tiff_de_varias_paginas(tmp_path):
    a, *resto = [Image.fromarray(i[:, :, ::-1]) for i in imagens(3)]
    a.save(tmp_path / "x.tif", save_all=True, append_images=resto)
    ps = list(abrir(tmp_path / "x.tif").paginas())
    assert len(ps) == 3
    assert np.abs(ps[2].pixels().astype(int) - imagens(3)[2]).max() == 0


def _pdf(caminho, paginas, qualidade=90):
    ims = [Image.fromarray(i[:, :, ::-1]) for i in paginas]
    ims[0].save(caminho, "PDF", save_all=True, append_images=ims[1:], quality=qualidade)
    return caminho


def test_pdf_de_paginas_escaneadas_sai_sem_recomprimir(tmp_path):
    r = abrir(_pdf(tmp_path / "x.pdf", imagens(2, 800, 1200)))
    ps = list(r.paginas())
    assert r.formato == "pdf" and [p.metodo for p in ps] == ["original"] * 2
    assert all(p.dados.startswith(b"\xff\xd8") and (p.largura, p.altura) == (800, 1200) for p in ps)
    assert ps[0].dados in (tmp_path / "x.pdf").read_bytes()  # os mesmos bytes que estão no arquivo


def test_pdf_sem_imagem_unica_e_renderizado_em_alta(tmp_path):
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument.new()
    doc.new_page(400, 600)
    doc.save(tmp_path / "x.pdf")
    p = next(iter(abrir(tmp_path / "x.pdf").paginas()))
    assert p.metodo == "renderizada" and p.largura >= 1920


def test_nome_enganoso_nao_confunde(tmp_path):
    arq = _pdf(tmp_path / "x.cbz", imagens(1))
    assert abrir(arq).formato == "pdf"


@pytest.mark.parametrize("dados", [b"PK\x03\x04quebrado", b"%PDF-1.4 quebrado", b"qualquer coisa"])
def test_arquivo_quebrado_da_erro_claro(tmp_path, dados):
    (tmp_path / "x.cbz").write_bytes(dados)
    with pytest.raises(ErroDeLeitura):
        abrir(tmp_path / "x.cbz")


def test_pagina_quebrada_diz_qual(tmp_path):
    arq = cbz(tmp_path / "x.cbz", [("1.jpg", jpeg(imagens(1)[0])), ("2.jpg", b"nao e imagem")])
    with pytest.raises(ErroDeLeitura, match="Página 2"):
        list(abrir(arq).paginas())


def test_sem_pagina_ou_sem_arquivo(tmp_path):
    with pytest.raises(ErroDeLeitura):
        abrir(tmp_path / "nada.pdf")
    with pytest.raises(ErroDeLeitura):
        abrir(tmp_path)
    with pytest.raises(ErroDeLeitura):
        abrir(cbz(tmp_path / "x.cbz", [("leia.txt", b"oi")]))


def test_rar_sem_programa_explica_o_que_fazer(tmp_path, monkeypatch):
    monkeypatch.setattr(fontes, "_extratores", lambda: [])
    (tmp_path / "x.cbr").write_bytes(b"Rar!\x1a\x07\x00" + io.BytesIO(b"\0" * 50).read())
    with pytest.raises(ErroDeLeitura, match="7-Zip"):
        abrir(tmp_path / "x.cbr")
