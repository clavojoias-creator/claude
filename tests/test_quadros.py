"""Detecção de quadros em páginas desenhadas, com o lugar certo de cada quadro conhecido."""

import cv2
import numpy as np
import pytest
from conftest import ALTURA, LARGURA, arte, balao, escrever, norma, pagina

from hqaberta.leitura import quadros
from hqaberta.leitura.balao import falas
from hqaberta.leitura.quadros import detectar, iou, ordenar

PRETO = (12, 12, 12)
GRADES = {
    "tres_faixas": [(40, 40, 920, 440), (40, 500, 280, 440), (340, 500, 620, 440), (40, 960, 560, 500), (620, 960, 340, 500)],
    "colunas": [(40, 40, 450, 690), (40, 750, 450, 710), (510, 40, 450, 1420)],
    "seis_iguais": [(40 + 470 * c, 40 + 480 * f, 450, 460) for f in range(3) for c in range(2)],
}


def _ceu(img, onda: int) -> None:
    """Céu quase branco, da cor da sarjeta, no alto do segundo quadro."""
    x = np.arange(43, 958)
    fim = 900 - onda * (1 + np.sin(x / 70))
    pontos = np.vstack([[(43, 623), (957, 623)], np.column_stack([x, fim])[::-1]])
    cv2.fillPoly(img, [np.int32(pontos)], (252, 250, 246))


def conferir(achado, certos, minimo=0.96, tamanho=(LARGURA, ALTURA)):
    caixas = [q.caixa for q in achado.quadros]
    assert len(caixas) == len(certos), caixas
    for i, (a, b) in enumerate(zip(caixas, certos), 1):
        assert iou(a, norma(b, tamanho)) > minimo, f"quadro {i}: {a} em vez de {norma(b, tamanho)}"


@pytest.mark.parametrize("fundo", [(255, 255, 255), PRETO, (190, 225, 240)], ids=["branco", "preto", "creme"])
@pytest.mark.parametrize("nome", GRADES)
def test_acha_os_quadros_e_a_ordem(nome, fundo):
    achado = detectar(pagina(GRADES[nome], fundo, semente=11))
    conferir(achado, GRADES[nome])
    assert [q.ordem for q in achado.quadros] == list(range(1, len(GRADES[nome]) + 1))


def test_manga_comeca_pela_direita():
    achado = detectar(pagina(GRADES["seis_iguais"], semente=12), direita_para_esquerda=True)
    esperado = [GRADES["seis_iguais"][i] for i in (1, 0, 3, 2, 5, 4)]
    conferir(achado, esperado)


def test_sarjeta_inclinada():
    cima = [(40, 40), (960, 40), (960, 560), (40, 820)]
    baixo = [(40, 845), (960, 585), (960, 1460), (40, 1460)]
    achado = detectar(pagina([cima, baixo], semente=13))
    assert len(achado.quadros) == 2
    for q, certo in zip(achado.quadros, (cima, baixo)):
        a, b = (np.zeros((ALTURA, LARGURA), np.uint8) for _ in range(2))
        cv2.fillPoly(a, [np.int32([[x * LARGURA, y * ALTURA] for x, y in q.poligono])], 1)
        cv2.fillPoly(b, [np.int32(certo)], 1)
        assert (a & b).sum() / (a | b).sum() > 0.95


def test_quadro_que_sangra_ate_a_borda():
    certos = [(0, 0, LARGURA, 640), (40, 665, 450, 795), (510, 665, 450, 795)]
    conferir(detectar(pagina(certos, semente=14)), certos)


def test_papel_escaneado_com_ruido():
    img = pagina(GRADES["tres_faixas"], (225, 235, 238), semente=15)
    ruido = np.random.default_rng(1).normal(0, 6, img.shape)
    img = np.clip(cv2.GaussianBlur(img, (3, 3), 0) + ruido, 0, 255).astype(np.uint8)
    conferir(detectar(img), GRADES["tres_faixas"], 0.94)


def test_pagina_inteira_vai_para_revisao():
    achado = detectar(arte(LARGURA, ALTURA, 5))
    assert achado.precisa_revisao


def test_pagina_em_branco_nao_quebra():
    achado = detectar(np.full((ALTURA, LARGURA, 3), 255, np.uint8))
    assert len(achado.quadros) == 1 and achado.precisa_revisao


def test_balao_sobre_a_sarjeta_nao_vira_corte():
    """Balão branco, largo, em cima do céu claro: as entrelinhas imitam sarjeta."""
    certos = [(40, 40, 920, 560), (40, 620, 920, 840)]
    img = pagina(certos, semente=16)
    _ceu(img, onda=70)
    lidas, _ = balao(img, 500, 740, ["Eu até posso combinar as", "magias pela primeira vez", "sem ninguém perceber"], 30)
    achado = detectar(img, textos=falas(lidas))
    assert len(achado.quadros) == 2
    assert achado.quadros[1].caixa[1] < 655 / ALTURA


def test_balao_sozinho_separado_como_quadro_pede_revisao():
    """Horizonte reto sob um céu quase branco: engana o corte, mas não pode passar sem aviso."""
    img = pagina([(40, 40, 920, 560), (40, 620, 920, 840)], semente=16)
    _ceu(img, onda=0)
    lidas, _ = balao(img, 500, 740, ["Eu até posso combinar as", "magias pela primeira vez", "sem ninguém perceber"], 30)
    achado = detectar(img, textos=falas(lidas))
    assert len(achado.quadros) == 2 or achado.precisa_revisao


def test_quadro_se_estica_ate_conter_a_fala():
    certos = [(40, 40, 920, 560), (40, 640, 920, 820)]
    img = pagina(certos, semente=17)
    lidas, _ = balao(img, 300, 655, ["Quem está aí?", "Responde logo!"], 26)  # o balão passa por cima da borda
    achado = detectar(img, textos=falas(lidas))
    topo = min(k.caixa[1] for k in lidas) / ALTURA
    assert achado.quadros[1].caixa[1] <= topo


def test_recordatorio_da_cor_da_sarjeta_volta_para_o_quadro():
    certos = [(40, 40, 920, 560), (40, 620, 920, 840)]
    img = pagina(certos, PRETO, semente=18, contorno=0)
    cv2.rectangle(img, (40, 1330), (960, 1460), PRETO, -1)
    cv2.rectangle(img, (40, 1330), (960, 1460), (90, 90, 90), 2)
    lidas = escrever(
        img,
        500,
        1345,
        ["Eles são pagos para matar, sabia? Então também é um", "trabalho, e isso faz de vocês todos muito parecidos."],
        27,
        (230, 230, 230),
    )
    achado = detectar(img, textos=falas(lidas))
    assert len(achado.quadros) == 2
    assert achado.quadros[1].caixa[1] + achado.quadros[1].caixa[3] > 1400 / ALTURA


def test_sarjeta_nao_entra_na_caixa():
    """A caixa de um quadro não pode levar junto uma tira branca: na tela ela acende."""
    grade = GRADES["tres_faixas"]
    img = pagina(grade, semente=19)
    for q in detectar(img).quadros:
        x, y, w, h = q.caixa
        rec = img[round(y * ALTURA) : round((y + h) * ALTURA), round(x * LARGURA) : round((x + w) * LARGURA)]
        for beira in (rec[:4], rec[-4:], rec[:, :4], rec[:, -4:]):
            assert (beira.min(axis=2) > 245).mean() < 0.9


@pytest.mark.parametrize("escala", [0.6, 2.2])
def test_resolucao_nao_muda_o_resultado(escala):
    img = pagina(GRADES["tres_faixas"], semente=20)
    img = cv2.resize(img, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA if escala < 1 else cv2.INTER_CUBIC)
    conferir(detectar(img), GRADES["tres_faixas"], 0.95)


def test_ordem_com_quadros_empilhados_ao_lado_de_um_alto():
    assert ordenar([(0.5, 0, 0.5, 1), (0, 0.5, 0.5, 0.5), (0, 0, 0.5, 0.5)]) == [2, 1, 0]
    assert ordenar([]) == []


def test_iou():
    assert iou((0, 0, 1, 1), (0, 0, 1, 1)) == 1
    assert iou((0, 0, 1, 1), (2, 2, 1, 1)) == 0
    assert quadros.intersecao((0, 0, 2, 2), (1, 1, 2, 2)) == 1
