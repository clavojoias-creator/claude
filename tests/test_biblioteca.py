"""Biblioteca: endereços estáveis, descrições preservadas, autorização separada da existência do arquivo."""

import json
import sqlite3
import zipfile

import pytest
from conftest import ALTURA, FICHAS, LARGURA, PAGINA_2, PAGINA_3, _paginas, jpeg, norma

from hqaberta.biblioteca import Biblioteca, ErroDeBiblioteca
from hqaberta.leitura import fichas
from hqaberta.leitura.quadros import iou


def test_importar_acha_quadros_e_falas(biblioteca):
    r = biblioteca.resumo("7")
    assert (r["paginas"], r["textos"], r["descritos"]) == (4, 3, len(FICHAS))
    for pagina, certos, altura in (("7/p002", PAGINA_2, ALTURA + 2), ("7/p003", PAGINA_3, ALTURA + 4)):
        achados = biblioteca.quadros(pagina=pagina)
        assert [q["id"] for q in achados] == [f"{pagina}/q{i}" for i in range(1, len(certos) + 1)]
        assert all(iou(q["caixa"], norma(c, (LARGURA, altura))) > 0.95 for q, c in zip(achados, certos))
    assert {t["quadro"] for t in biblioteca.textos("7/p002")} == {"7/p002/q1", "7/p002/q2"}


def test_paginas_guardam_os_bytes_originais(biblioteca, arquivo_cbz):
    with zipfile.ZipFile(arquivo_cbz) as z:
        for p in biblioteca.paginas("7"):
            assert (biblioteca.pasta / p["arquivo"]).read_bytes() == z.read(p["nome_original"])


def test_importar_de_novo_nao_refaz_nem_apaga(biblioteca, arquivo_cbz, falso_ocr, monkeypatch):
    antes = biblioteca.quadros(edicao="7")
    monkeypatch.setattr("hqaberta.biblioteca._ler_pagina", lambda *_: pytest.fail("não era para ler de novo"))
    biblioteca.importar(arquivo_cbz, "O Farol", "7", processos=1)
    assert biblioteca.quadros(edicao="7") == antes


def test_pagina_trocada_e_relida_e_as_outras_ficam(biblioteca, tmp_path, falso_ocr):
    paginas = _paginas()[0]
    paginas[1][200:260, 700:760] = 0  # retoque pequeno na página 2, que tem descrições
    novo = tmp_path / "novo.cbz"
    with zipfile.ZipFile(novo, "w") as z:
        for i, img in enumerate(paginas, 1):
            z.writestr(f"pag{i}.jpg", jpeg(img))
    lidas = []
    biblioteca.importar(novo, "O Farol", "7", processos=1, progresso=lambda f, t: lidas.append((f, t)))
    assert lidas == [(1, 1)]
    assert biblioteca.quadro("7/p002/q1")["descricao"] == FICHAS["7/p002/q1"]["descricao"]


def test_mesma_edicao_de_outra_revista_e_recusada(biblioteca, arquivo_cbz):
    with pytest.raises(ErroDeBiblioteca, match="O Farol"):
        biblioteca.importar(arquivo_cbz, "Outra Revista", "7", processos=1)


def test_autorizacao_comeca_sem_confirmar_e_exige_fundamento(biblioteca):
    assert biblioteca.edicao("7")["autorizacao"] == "nao_confirmada"
    with pytest.raises(ErroDeBiblioteca, match="fundamento"):
        biblioteca.autorizar("7", "confirmada", "   ")
    with pytest.raises(sqlite3.IntegrityError):  # nem por fora da interface
        biblioteca.db.execute("UPDATE edicoes SET autorizacao='confirmada' WHERE id='7'")
    biblioteca.autorizar("7", "confirmada", "Licença por escrito da autora")
    assert "Licença por escrito" in biblioteca.edicao("7")["fundamento"]


def test_busca_ignora_acento_e_conhece_as_falas(biblioteca):
    assert biblioteca.buscar("diario")[0][0]["id"] == "7/p003/q3"
    assert biblioteca.buscar("capitão jura")[0][0]["id"] == "7/p003/q1"
    assert "7/p002/q1" in [q["id"] for q, _ in biblioteca.buscar("cadê mundo")]
    assert biblioteca.buscar('"; DROP TABLE quadros; --') == [] and biblioteca.buscar("a") == []
    assert biblioteca.buscar("diario", edicoes=["99"]) == []


def test_corrigir_quadros_a_mao(biblioteca):
    certas = [q["caixa"] for q in biblioteca.quadros(pagina="7/p002")]
    x, y, w, h = certas[2]
    biblioteca.corrigir_quadros("7/p002", [*certas[:2], [x, y, w, h / 2], [x, y + h / 2, w, h / 2]])
    q = biblioteca.quadros(pagina="7/p002")
    assert len(q) == 4 and q[0]["descricao"] and not q[2]["descricao"]  # o quadro mudou: a descrição antiga não serve
    assert not biblioteca.pagina("7/p002")["revisar"]
    with pytest.raises(ErroDeBiblioteca):
        biblioteca.corrigir_quadros("7/p002", [[0.5, 0.5, 0.9, 0.1]])


def test_quadros_repetidos(biblioteca, tmp_path, arquivo_cbz, falso_ocr):
    biblioteca.importar(arquivo_cbz, "O Farol", "8", processos=1)
    pares = {(a, b) for a, b, _ in biblioteca.parecidos(2)}
    assert ("7/p002/q1", "8/p002/q1") in pares


def test_consultas_ao_que_nao_existe(biblioteca):
    for f, x in ((biblioteca.quadro, "7/p002/q9"), (biblioteca.pagina, "7/p099"), (biblioteca.edicao, "99")):
        with pytest.raises(ErroDeBiblioteca):
            f(x)
    with pytest.raises(ErroDeBiblioteca):
        biblioteca.descrever("7/p002/q9", descricao="x", por="teste")
    with pytest.raises(ErroDeBiblioteca):
        biblioteca.classificar("7/p002", "propaganda")


def test_leitura_em_varios_processos_da_o_mesmo_resultado(biblioteca, arquivo_cbz, tmp_path):
    with Biblioteca(tmp_path / "outra") as b:
        b.importar(arquivo_cbz, "O Farol", "7", com_texto=False, processos=2)
        a = [q["caixa"] for q in b.quadros(edicao="7")]
    with Biblioteca(tmp_path / "mais-uma") as b:
        b.importar(arquivo_cbz, "O Farol", "7", com_texto=False, processos=1)
        assert a == [q["caixa"] for q in b.quadros(edicao="7")]


def test_fichas_vao_e_voltam(biblioteca, tmp_path):
    arquivo = fichas.exportar(biblioteca, "7", tmp_path / "fichas")
    dados = json.loads(arquivo.read_text(encoding="utf-8"))
    assert [p["pagina"] for p in dados["paginas"]] == [f"7/p{i:03d}" for i in range(1, 5)]
    assert all((arquivo.parent / p["imagem"]).stat().st_size > 10_000 for p in dados["paginas"])
    assert dados["paginas"][1]["quadros"][0]["falas_lidas"] == ["Cadê todo mundo?"]
    dados["paginas"][1]["quadros"][1]["descricao"] = "O sino parado"
    dados["paginas"][1]["recorte_conferido"] = True
    arquivo.write_text(json.dumps(dados, ensure_ascii=False), encoding="utf-8")
    r = fichas.importar(biblioteca, arquivo, "Quem leu")
    assert r["descritos"] == len(FICHAS) and set(r["sem_descricao"]) == {"7/p001/q1", "7/p004/q1"}
    q = biblioteca.quadro("7/p002/q2")
    assert (q["descricao"], q["descrito_por"]) == ("O sino parado", "Quem leu")
    with pytest.raises(fichas.ErroDeFicha):
        fichas.importar(biblioteca, arquivo, " ")
