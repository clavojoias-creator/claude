"""Lista de escolhas: enquadramento que mostra o quadro inteiro, não corta balão e nunca corre."""

import json

import numpy as np
import pytest
from conftest import FICHAS

from hqaberta import exportar as ex
from hqaberta.__main__ import main
from hqaberta.decupagem import Projeto

RAZAO = 1.5
VISTA = 1 / (ex.TELA * RAZAO)
"""Altura da página que cabe na tela quando a largura inteira aparece."""


def janela(j, razao=RAZAO):
    cx, cy, largura = j
    altura = largura / (ex.TELA * razao)
    return cx - largura / 2, cy - altura / 2, cx + largura / 2, cy + altura / 2


def falas(*textos, passo=0.5):
    """Uma palavra a cada `passo` segundos, com meio passo de folga entre as falas."""
    saida, t = [], 0.0
    for texto in textos:
        palavras = []
        for p in texto.split():
            palavras.append([p, round(t, 3), round(t + passo * 0.8, 3)])
            t += passo
        saida.append({"palavras": palavras})
        t += passo / 2
    return saida, t


# ---------------------------------------------------------------- a lista


def test_lista_entende_comentarios_e_todas_as_opcoes():
    lista = ex.ler_lista(
        "# abertura\n\n1 um_navio 7:1:1-2 desce @.1-.6 corta  # o porto\n2 a_capa 7:capa\n3 fim 7:p003:1,3-4 solto apoio\n"
    )
    assert lista[0] == ex.Escolha(1, "um navio", "7", "1", (1, 2), "desce", (0.1, 0.6), corta=True)
    assert lista[1] == ex.Escolha(2, "a capa", "7", "capa")
    assert lista[2] == ex.Escolha(3, "fim", "7", "p003", (1, 3, 4), solto=True, apoio=True)


@pytest.mark.parametrize(
    "linha, motivo",
    [
        ("1 navio 7:1:1 gira", "opção desconhecida: gira"),
        ("1 navio 7:1:1 @.6-.2", "faixa fora da página"),
        ("1 navio 7:1 solto", "quadro solto"),
        ("um navio 7:1:1", "linha 2"),
        ("1 navio", "linha 2"),
    ],
)
def test_linha_errada_diz_qual_e(linha, motivo):
    with pytest.raises(ex.ErroDeLista, match=motivo) as erro:
        ex.ler_lista("1 certa 7:1:1\n" + linha)
    assert "linha 2" in str(erro.value)


def test_palavra_e_achada_como_a_voz_disse():
    ditas, _ = falas("Ele para, e volta pra casa", "Outra fala")
    assert ex.quando(ditas, 1, "ele pra") == 0.0  # “para” e “pra” são a mesma
    assert ex.quando(ditas, 1, "PARA casa") == pytest.approx(2.0)
    assert ex.quando(ditas, 2, "fala") == pytest.approx(3.75)
    with pytest.raises(ex.ErroDeLista, match="não achei “navio”"):
        ex.quando(ditas, 1, "navio")
    with pytest.raises(ex.ErroDeLista, match="não tem a fala 3"):
        ex.quando(ditas, 3, "fala")


@pytest.mark.parametrize("texto", ["", "[]", "{}", '{"falas": [], "total": 3}', '{"falas": [{"palavras": [["a"]]}], "total": 3}'])
def test_tempos_em_outro_formato_sao_recusados(texto):
    with pytest.raises(ex.ErroDeLista, match="falas"):
        ex.ler_falas(texto)


# ---------------------------------------------------------------- enquadramento


def test_quadro_que_cabe_aparece_inteiro_e_a_janela_fica_na_pagina():
    acaso = np.random.default_rng(5)
    for _ in range(300):
        y0 = acaso.uniform(0, 0.7)
        alvo = [0.05, y0, 0.95, min(1.0, y0 + acaso.uniform(0.08, VISTA * 0.99))]
        baloes = [[x, y, x + 0.2, y + 0.07] for x, y in acaso.uniform(0, 0.8, (4, 2))]
        r = ex.enquadrar(alvo, baloes, RAZAO, acaso.uniform(1, 9))
        _, topo, _, baixo = janela(r["de"])
        assert r["cabe"] and topo <= alvo[1] + 1e-4 and baixo >= alvo[3] - 1e-4
        for j in (r["de"], r["ate"]):
            x0, y0_, x1, y1_ = janela(j)
            assert x0 >= -1e-4 and y0_ >= -1e-4 and x1 <= 1 + 1e-4 and y1_ <= 1 + 1e-4
        assert 0.8 <= r["legenda_y"] <= 0.93


def test_borda_da_tela_desvia_do_balao():
    alvo, balao = [0.05, 0.40, 0.95, 0.60], [0.1, 0.62, 0.9, 0.72]
    r = ex.enquadrar(alvo, [balao], RAZAO)
    _, topo, _, baixo = janela(r["de"])
    dentro = (min(baixo, balao[3]) - max(topo, balao[1])) / (balao[3] - balao[1])
    assert dentro <= 0.03 or dentro >= 0.97
    assert r["corte"] == 0


def test_legenda_sai_de_cima_do_texto():
    alvo = [0.0, 0.30, 1.0, 0.30 + VISTA]  # ocupa a tela toda: só a legenda pode sair do lugar
    y = 0.30 + ex.LEGENDA * VISTA
    r = ex.enquadrar(alvo, [[0.3, y - 0.012, 0.7, y + 0.012]], RAZAO, movimento="fica")
    _, topo, _, _ = janela(r["de"])
    assert abs(topo + r["legenda_y"] * VISTA - y) > 0.012
    assert r["de"] == r["ate"]


def test_janela_anda_para_a_legenda_achar_lugar_limpo():
    alvo, texto = [0.05, 0.40, 0.95, 0.55], [0.3, 0.585, 0.7, 0.662]  # na janela ideal, o texto toma toda a faixa da legenda
    r = ex.enquadrar(alvo, [texto], RAZAO, movimento="fica")
    _, topo, _, baixo = janela(r["de"])
    y, meia = topo + r["legenda_y"] * VISTA, ex.MEIA_LEGENDA[1] * VISTA
    assert y + meia <= texto[1] + 1e-3 or y - meia >= texto[3] - 1e-3
    assert topo <= alvo[1] + 1e-4 and baixo >= alvo[3] - 1e-4


@pytest.mark.parametrize("segundos", [1.0, 3.0, 12.0])
def test_quadro_alto_e_percorrido_sem_correr(segundos):
    alvo = [0.0, 0.05, 1.0, 0.95]
    desce = ex.enquadrar(alvo, [], RAZAO, segundos)
    sobe = ex.enquadrar(alvo, [], RAZAO, segundos, "sobe")
    parada = ex.enquadrar(alvo, [], RAZAO, segundos, "fica")
    assert not desce["cabe"]
    assert 0 < desce["ate"][1] - desce["de"][1] <= ex.PASSO * segundos + 0.061
    assert 0 < sobe["de"][1] - sobe["ate"][1] <= ex.PASSO * segundos + 0.061
    assert parada["de"] == parada["ate"]


def test_pagina_deitada_cabe_inteira_e_pagina_dupla_chega_perto():
    assert ex.enquadrar([0, 0, 1, 1], [], 0.5)["de"] == [0.5, 0.5, 1.0]
    r = ex.enquadrar([0.60, 0.10, 0.95, 0.60], [], 0.78, dupla=True)
    x0, topo, x1, baixo = janela(r["de"], 0.78)
    assert 0.58 <= r["de"][2] < 1
    assert x0 <= 0.60 and x1 >= 0.95 and topo <= 0.10 + 1e-4 and baixo >= 0.60 - 1e-4


def test_vizinho_continua_de_onde_parou_e_quadro_longe_troca_de_imagem():
    antes = ex.enquadrar([0, 0.10, 1, 0.40], [], RAZAO)
    perto, longe = [0, 0.22, 1, 0.50], [0, 0.60, 1, 0.95]
    r = ex.continuar(antes, ex.enquadrar(perto, [], RAZAO), perto, RAZAO, 4.0)
    assert r["de"] == antes["ate"] and r["ate"][1] > r["de"][1]
    assert ex.continuar(antes, ex.enquadrar(longe, [], RAZAO), longe, RAZAO, 4.0) is None
    assert ex.continuar(antes, ex.enquadrar(perto, [], RAZAO), perto, RAZAO, 0.5) is None  # não dá tempo


# ---------------------------------------------------------------- com a revista

TEXTOS = ("um navio sai do porto", "o sino toca sozinho agora", "o navio volta vazio", "alguém escreve um nome")
LISTA = "1 um 7:capa\n1 porto 7:1:1\n2 sino 7:1:2\n3 volta 7:1:3\n4 alguém 7:2:4 solto\n"


def test_planos_saem_na_ordem_com_origem_e_duracao(biblioteca):
    ditas, total = falas(*TEXTOS)
    planos = ex.planejar(biblioteca, ex.ler_lista(LISTA), ditas, total)
    assert [p["tipo"] for p in planos] == ["capa", "cheio", "cheio", "cheio", "solto"]
    assert [p["id_pagina"] for p in planos] == ["7/p001", "7/p002", "7/p002", "7/p002", "7/p003"]
    assert planos[0]["entra"] == 0 and planos[1]["entra"] == 2.0
    assert sum(p["segundos"] for p in planos) == pytest.approx(total, abs=0.05)
    assert planos[2]["mostra"] == FICHAS["7/p002/q2"]["descricao"]
    x0, y0, x1, y1 = planos[4]["regiao"]
    q = biblioteca.quadro("7/p003/q4")["caixa"]
    assert [x0, y0, x1 - x0, y1 - y0] == pytest.approx(q, abs=2e-4)
    json.dumps(planos)  # vira arquivo sem conversão


def test_camera_continua_no_quadro_ao_lado_e_troca_quando_pedem(biblioteca):
    ditas, total = falas(*TEXTOS)
    lado_a_lado = "2 sino 7:1:2 @.34-.6\n3 volta 7:1:3 @.34-.62"
    a, b = ex.planejar(biblioteca, ex.ler_lista(lado_a_lado), ditas, total)
    assert b["segue"] and b["de"] == a["ate"] and "continua" in b["movimento"]
    a, b = ex.planejar(biblioteca, ex.ler_lista(lado_a_lado + " corta"), ditas, total)
    assert not b["segue"] and b["de"] != a["ate"]


@pytest.mark.parametrize(
    "lista, motivo",
    [
        ("1 um 7:9:1", "não tem a página 9"),
        ("1 um 8:1:1", "não tem a página 1"),
        ("1 um 7:1:8", "não tem o quadro 8"),
        ("1 um 7:1:1 @.9-.95", "fica fora do quadro"),
        ("1 porto 7:1:1\n1 navio 7:1:2", "entra antes da imagem anterior"),
        ("1 baleia 7:1:1", "não achei “baleia”"),
    ],
)
def test_escolha_impossivel_para_antes_de_montar(biblioteca, lista, motivo):
    ditas, total = falas(*TEXTOS)
    with pytest.raises(ex.ErroDeLista, match=motivo):
        ex.planejar(biblioteca, ex.ler_lista(lista), ditas, total)


def test_avisos_apontam_imagem_curta_longa_e_repetida(biblioteca):
    ditas, total = falas(*TEXTOS, "e assim a noite acaba", "mas o farol continua aceso até hoje na ilha onde ninguém mora")
    lista = "1 um 7:1:1\n1 navio 7:1:2\n2 o 7:1:1 corta\n3 volta 7:2:1\n5 e 7:1:1 corta\n"
    texto = "\n".join(ex.avisos(ex.planejar(biblioteca, ex.ler_lista(lista), ditas, total)))
    assert "0:00, fala 1 (“um”): só 0.5 s de imagem" in texto
    assert "fala 5 (“e”)" in texto and "s na mesma imagem" in texto
    assert "terceira vez da mesma imagem" in texto


def test_comando_grava_os_planos_e_nao_passa_por_cima(biblioteca, tmp_path, capsys):
    Projeto("farol", "O Farol", edicoes=["7"], pasta=tmp_path).salvar()
    ditas, total = falas(*TEXTOS)
    lista, tempos, saida = (tmp_path / n for n in ("lista.txt", "tempos.json", "planos.json"))
    tempos.write_text(json.dumps({"falas": ditas, "total": total}), encoding="utf-8")
    lista.write_text(LISTA, encoding="utf-8")
    comando = ["planos", str(tmp_path), str(lista), "--tempos", str(tempos), "--saida", str(saida)]
    assert main(comando) == 0
    assert "5 imagens de 3 página(s)" in capsys.readouterr().out
    assert len(json.loads(saida.read_text(encoding="utf-8"))) == 5
    saida.write_text("meu", encoding="utf-8")
    assert main(comando) == 1 and saida.read_text(encoding="utf-8") == "meu"
    assert "--refazer" in capsys.readouterr().err
    lista.write_text("1 baleia 7:1:1", encoding="utf-8")
    assert main([*comando, "--refazer"]) == 1 and saida.read_text(encoding="utf-8") == "meu"  # erro não estraga o que existe
