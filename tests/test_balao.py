"""Balões, recordatórios e leitura do texto."""

import cv2
import numpy as np
import pytest
from conftest import arte, balao, escrever, norma

from hqaberta.leitura import ocr
from hqaberta.leitura.balao import falas, regioes
from hqaberta.leitura.quadros import intersecao, iou

TAM = (900, 900)


def test_balao_e_achado_inteiro_e_separado_da_arte():
    img = arte(*TAM, 31)
    lidas, caixa = balao(img, 420, 300, ["Não era isso", "que eu queria"])
    (r,) = regioes(img, lidas)
    assert r.tipo == "balao" and r.texto == "Não era isso que eu queria"
    assert iou(r.caixa, norma(caixa, TAM)) > 0.9


def test_recordatorio():
    img = arte(*TAM, 32)
    cv2.rectangle(img, (100, 80), (560, 190), (150, 225, 250), -1)
    cv2.rectangle(img, (100, 80), (560, 190), (0, 0, 0), 2)
    lidas = escrever(img, 330, 100, ["Três semanas depois,", "do outro lado da cidade"])
    (r,) = regioes(img, lidas)
    assert r.tipo == "recordatorio" and iou(r.caixa, norma((100, 80, 460, 110), TAM)) > 0.9


def test_letra_sobre_a_arte_fica_solta():
    img = arte(*TAM, 33)
    ruido = np.random.default_rng(2).integers(0, 255, (200, 500, 3)).astype(np.uint8)
    img[300:500, 200:700] = cv2.GaussianBlur(ruido, (5, 5), 0)
    lidas = escrever(img, 450, 360, ["CRÁS!"], 70, (0, 0, 255))
    (r,) = regioes(img, lidas)
    assert r.tipo == "solto"


def test_dois_baloes_afastados_nao_se_juntam():
    img = arte(*TAM, 34)
    a, _ = balao(img, 230, 200, ["Primeiro", "balão"])
    b, _ = balao(img, 640, 620, ["Segundo", "balão"])
    achados = regioes(img, a + b)
    assert [r.texto for r in achados] == ["Primeiro balão", "Segundo balão"]


def test_balao_colado_na_sarjeta_nao_escorre_por_ela():
    img = np.full((900, 900, 3), 255, np.uint8)
    img[60:840, 100:800] = arte(700, 780, 35)
    lidas, caixa = balao(img, 230, 200, ["Este encosta", "na borda"])
    img[:, :100] = 255  # a sarjeta branca corta o balão
    (r,) = regioes(img, lidas, [norma((100, 60, 700, 780), TAM)])
    assert r.caixa[0] * 900 > 95
    dentro = (max(caixa[0], 100), caixa[1], caixa[0] + caixa[2] - max(caixa[0], 100), caixa[3])
    assert intersecao(r.caixa, norma(dentro, TAM)) / (r.caixa[2] * r.caixa[3]) > 0.9


def test_palavra_solta_nao_vira_fala():
    linhas = [ocr.Linha((10, 10, 60, 20), "BUM", 0.9), ocr.Linha((300, 300, 200, 20), "Quem está aí?", 0.9)]
    assert falas(linhas) == [[(300, 300, 200, 20)]]
    assert regioes(arte(400, 400, 1), []) == []


def test_sem_motor_a_leitura_continua(monkeypatch):
    monkeypatch.setattr(ocr, "_rapid", lambda: None)
    monkeypatch.setattr(ocr, "_tem_idioma", lambda codigo: False)
    assert ocr.ler_linhas(arte(200, 200, 1)) == [] and ocr.motores() == []


@pytest.mark.skipif(len(ocr.motores("pt")) < 2, reason="precisa do RapidOCR e do Tesseract em português")
def test_leitura_com_acento():
    img = arte(*TAM, 36)
    balao(img, 420, 300, ["Você não viu a explosão", "do balão ontem à noite?"], 30)
    texto = " ".join(k.texto for k in ocr.ler_linhas(img, "pt"))
    for palavra in ("Você", "não", "explosão", "balão", "noite"):
        assert palavra in texto, texto
