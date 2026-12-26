"""Painel local: o que ele aceita, o que ele recusa e o que nunca sai do computador."""

import http.client
import json
import threading
import time

import pytest

from hqaberta import render
from hqaberta.painel import servidor


@pytest.fixture
def painel(projeto):
    s = servidor.criar(projeto.pasta, 0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s
    s.shutdown()
    s.server_close()
    s.painel.biblioteca.fechar()


def pedir(s, metodo, caminho, corpo=None, **cabecalhos):
    c = http.client.HTTPConnection("127.0.0.1", s.server_address[1], timeout=60)
    cab = {"X-Painel": "1", **{k.replace("_", "-"): v for k, v in cabecalhos.items()}} if metodo == "POST" or cabecalhos else {}
    cab = {k: v for k, v in cab.items() if v is not None}
    c.request(metodo, caminho, None if corpo is None else json.dumps(corpo), cab)
    r = c.getresponse()
    dados = r.read()
    tipo = r.getheader("Content-Type") or ""
    c.close()
    return r.status, json.loads(dados) if "json" in tipo else dados


def cena(s, id_, acao, **dados):
    return pedir(s, "POST", f"/api/cena/{id_}", {"acao": acao, **dados})


def test_estado_traz_a_tabela_completa(painel):
    codigo, e = pedir(painel, "GET", "/api/projeto")
    assert codigo == 200 and len(e["cenas"]) == 7
    for campo in ("inicio", "termino", "narracao", "quadro", "origem", "movimento", "situacao", "justificativa", "descricao"):
        assert all(campo in c for c in e["cenas"])
    assert e["edicoes"][0]["autorizacao"] == "nao_confirmada" and e["tempo_real"] is False


def test_paginas_e_imagens(painel):
    codigo, html = pedir(painel, "GET", "/")
    assert codigo == 200 and b"<html" in html
    for caminho in ("/img/cena/c001/ini", "/img/cena/c001/fim", "/img/mini/7/p002", "/img/quadro/7/p002/q1"):
        codigo, img = pedir(painel, "GET", caminho)
        assert codigo == 200 and img[:2] == b"\xff\xd8", caminho


def test_so_este_computador_e_so_a_propria_pagina(painel):
    porta = painel.server_address[1]
    assert painel.server_address[0] == "127.0.0.1"
    assert pedir(painel, "GET", "/api/projeto", Host="site-qualquer.com")[0] == 403
    assert pedir(painel, "POST", "/api/cena/c001", {"acao": "aprovar"}, X_Painel=None)[0] == 403
    assert pedir(painel, "POST", "/api/cena/c001", {"acao": "aprovar"}, Origin="https://site-qualquer.com")[0] == 403
    assert pedir(painel, "POST", "/api/cena/c001", {"acao": "aprovar"}, Origin=f"http://127.0.0.1:{porta}")[0] == 200


@pytest.mark.parametrize("caminho", ["/midia/saida/..%2f..%2fprojeto.json", "/midia/saida/projeto.json", "/midia/cena/%2e%2e%2fprojeto.json",
                                     "/midia/outra/x.mp4", "/midia/audio/x", "/projeto.json"])  # fmt: skip
def test_nao_entrega_arquivo_fora_do_combinado(painel, caminho):
    assert pedir(painel, "GET", caminho)[0] in (400, 404)


def test_trocar_imagem_aprovar_e_desfazer(painel):
    antes = pedir(painel, "GET", "/api/projeto")[1]
    codigo, e = cena(painel, "c003", "trocar_imagem", quadro="7/p003/q5")
    assert codigo == 200 and e["cenas"][2]["quadro"] == "7/p003/q5" and e["desfazer"] == 1
    assert [c["quadro"] for i, c in enumerate(e["cenas"]) if i != 2] == [
        c["quadro"] for i, c in enumerate(antes["cenas"]) if i != 2
    ]
    assert cena(painel, "c003", "aprovar")[1]["cenas"][2]["situacao"] == "aprovada"
    codigo, erro = cena(painel, "c003", "trocar_imagem", quadro="7/p002/q1")
    assert codigo == 400 and "aprovada" in erro["erro"]
    pedir(painel, "POST", "/api/desfazer", {})
    e = pedir(painel, "POST", "/api/desfazer", {})[1]
    assert e["cenas"][2]["quadro"] == antes["cenas"][2]["quadro"] and e["desfazer"] == 0
    assert pedir(painel, "POST", "/api/desfazer", {})[0] == 400


def test_enquadrar_mudar_camera_e_voltar_ao_automatico(painel):
    e = cena(painel, "c002", "enquadrar", inicial=[0.3, 0.65, 1.0], final=[0.3, 0.6, 0.6])[1]["cenas"][1]
    assert e["ajuste_manual"] and e["movimento"] == "aproximar" and e["enquadramento_final"] == [0.3, 0.6, 0.6]
    e = cena(painel, "c002", "automatico")[1]["cenas"][1]
    assert not e["ajuste_manual"] and e["enquadramento_final"] != [0.3, 0.6, 0.6]
    assert cena(painel, "c002", "camera", movimento="aproximar")[0] == 400  # falta dizer aproximar do quê
    codigo, e = cena(
        painel, "c002", "camera", regiao_interesse=[0.2, 0.7, 0.2, 0.1], movimento="revelar", palavra_movimento="sozinho"
    )
    assert codigo == 200 and e["cenas"][1]["movimento"] == "revelar"


def test_corte_divisao_e_acerto_fino(painel):
    e = pedir(painel, "GET", "/api/projeto")[1]
    primeira = e["cenas"][1]["palavras"][0]
    e = cena(painel, "c002", "corte", palavra=primeira + 1)[1]
    assert e["cenas"][1]["palavras"][0] == primeira + 1 and e["cenas"][0]["termino"] == e["cenas"][1]["inicio"]
    e = cena(painel, "c002", "dividir", palavra=primeira + 6)[1]
    assert len(e["cenas"]) == 8
    assert cena(painel, "c002", "ajustar_inicio", segundos=0.2)[0] == 200
    assert cena(painel, "c002", "ajustar_inicio", segundos=9)[0] == 400


@pytest.mark.parametrize("corpo", [{"acao": "apagar"}, {"acao": "corte"}, {"acao": "corte", "palavra": "3"}, {"acao": "enquadrar", "inicial": [9, 9, 9]},
                                   {"acao": "trocar_imagem", "quadro": "7/p999/q1"}, {}])  # fmt: skip
def test_pedido_invalido_nao_deixa_o_projeto_pela_metade(painel, corpo):
    antes = painel.painel.projeto.em_json()
    codigo, r = pedir(painel, "POST", "/api/cena/c002", corpo)
    assert codigo == 400 and r["erro"]
    assert painel.painel.projeto.em_json() == antes


def test_aprovar_o_projeto_exige_todas_as_cenas(painel):
    assert pedir(painel, "POST", "/api/aprovar", {})[0] == 400
    for c in painel.painel.projeto.cenas:
        cena(painel, c.id, "aprovar")
    codigo, e = pedir(painel, "POST", "/api/aprovar", {})
    assert codigo == 200 and e["situacao"] == "aprovado"
    e = cena(painel, "c001", "reabrir")[1]
    assert e["situacao"] == "rascunho"  # mexeu, precisa aprovar de novo


def test_versoes_antigas_podem_voltar(painel):
    cena(painel, "c001", "comentar", comentario="primeira")
    e = cena(painel, "c001", "comentar", comentario="segunda")[1]
    com_a_primeira = e["versoes"][0]["nome"]
    e = pedir(painel, "POST", "/api/restaurar", {"nome": com_a_primeira})[1]
    assert e["cenas"][0]["comentario"] == "primeira"
    assert pedir(painel, "POST", "/api/restaurar", {"nome": "../projeto.json"})[0] == 400


@pytest.mark.skipif(not render.disponivel(), reason="precisa do ffmpeg")
def test_montar_ver_e_julgar_o_video(painel, monkeypatch, tmp_path):
    monkeypatch.setattr(render.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(render, "_outro_ffmpeg", lambda: False)
    monkeypatch.setattr(render, "ProcessPoolExecutor", None)
    original = render.montar
    monkeypatch.setattr(render, "montar", lambda p, **k: original(p, **{**k, "processos": 1}))
    codigo, erro = pedir(painel, "POST", "/api/montar", {"qualidade": "final"})
    assert codigo == 400 and "estimados" in erro["erro"]
    assert pedir(painel, "POST", "/api/montar", {"qualidade": "previa"})[0] == 200
    fim = time.time() + 90
    while (a := pedir(painel, "GET", "/api/andamento")[1])["rodando"] and time.time() < fim:
        time.sleep(0.3)
    assert not a["erro"] and a["arquivo"], a
    (v,) = pedir(painel, "GET", "/api/projeto")[1]["videos"]
    assert v["mudaram"] == [] and v["folha"] and v["conferencia"]
    codigo, trecho = pedir(painel, "GET", f"/midia/saida/{v['nome']}", Range="bytes=0-99")
    assert codigo == 206 and len(trecho) == 100
    codigo, erro = pedir(painel, "POST", f"/api/video/{v['nome']}", {"situacao": "aprovado"})
    assert codigo == 400 and "prévia" in erro["erro"]
    assert pedir(painel, "POST", f"/api/video/{v['nome']}", {"situacao": "reprovado", "comentario": "zoom perto"})[0] == 200
    cena(painel, "c002", "trocar_imagem", quadro="7/p003/q5")
    assert "c002" in pedir(painel, "GET", "/api/projeto")[1]["videos"][0]["mudaram"]


def test_video_final_so_e_aprovado_com_autorizacao(painel):
    """O arquivo existir não quer dizer que ele pode ser publicado."""
    saida = painel.painel.projeto.pasta / "saida"
    saida.mkdir()
    (saida / "farol_v001.mp4").write_bytes(b"x")
    ficha = {"qualidade": "final", "tecnica": False, "cenas": [["c001", 0, 4, "7/p002/q1", None, None]]}
    (saida / "farol_v001.json").write_text(json.dumps(ficha), encoding="utf-8")
    codigo, r = pedir(painel, "POST", "/api/video/farol_v001.mp4", {"situacao": "aprovado"})
    assert codigo == 400 and "autorização" in r["erro"]
    assert pedir(painel, "POST", "/api/autorizar/7", {"situacao": "confirmada"})[0] == 400  # sem fundamento não vale
    assert pedir(painel, "POST", "/api/autorizar/7", {"situacao": "confirmada", "fundamento": "Licença X"})[0] == 200
    assert pedir(painel, "POST", "/api/video/farol_v001.mp4", {"situacao": "aprovado"})[0] == 200
