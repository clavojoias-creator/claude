"""Tarjas brancas que o conversor de PDF põe dos lados da página."""

import cv2
import numpy as np
import pytest
from conftest import arte
from PIL import Image

from hqaberta import imagem
from hqaberta.biblioteca import Biblioteca
from hqaberta.leitura import aparo

FOLHA = (620, 877)  # A4
REVISTA = (572, 877)  # página encolhida até a altura da folha


def na_folha(pagina: np.ndarray) -> np.ndarray:
    """Encolhe até caber e completa com branco, como faz o conversor."""
    h, w = pagina.shape[:2]
    escala = min(FOLHA[0] / w, FOLHA[1] / h)
    novo = cv2.resize(pagina, (round(w * escala), round(h * escala)), interpolation=cv2.INTER_AREA)
    folha = np.full((FOLHA[1], FOLHA[0], 3), 255, np.uint8)
    y, x = (FOLHA[1] - novo.shape[0]) // 2, (FOLHA[0] - novo.shape[1]) // 2
    folha[y : y + novo.shape[0], x : x + novo.shape[1]] = novo
    return folha


def com_margem(largura: int, altura: int, semente: int, margem: int) -> np.ndarray:
    img = np.full((altura, largura, 3), 255, np.uint8)
    img[margem:-margem, margem:-margem] = arte(largura - 2 * margem, altura - 2 * margem, semente)
    return img


@pytest.fixture
def folhas():
    """Cinco páginas que sangram, uma com margem própria e uma dupla."""
    paginas = [arte(*REVISTA, i) for i in range(5)] + [com_margem(*REVISTA, 9, 40), arte(1144, 877, 10)]
    return [na_folha(p) for p in paginas]


def medir(folhas):
    return aparo.cortes([aparo.margens(f) for f in folhas], [f.shape[1::-1] for f in folhas])


def test_tira_a_tarja_e_deixa_a_margem_da_revista(folhas):
    cortes = medir(folhas)
    for folha, corte in zip(folhas[:5], cortes):
        cortada = aparo.aplicar(folha, corte)
        assert abs(cortada.shape[1] - REVISTA[0]) <= 1 and cortada.shape[0] == FOLHA[1]
        assert max(aparo.margens(cortada)) == 0
    margem = aparo.margens(aparo.aplicar(folhas[5], cortes[5]))
    assert all(37 <= m <= 41 for m in margem)


def test_pagina_dupla_perde_o_branco_de_cima_e_de_baixo(folhas):
    dupla = aparo.aplicar(folhas[6], medir(folhas)[6])
    assert dupla.shape[1] == FOLHA[0]
    assert dupla.shape[1] / dupla.shape[0] == pytest.approx(1144 / 877, rel=0.01)


def test_folha_deitada_com_sobra_em_cima_e_embaixo(folhas):
    deitadas = [cv2.rotate(f, cv2.ROTATE_90_CLOCKWISE) for f in folhas]
    for folha, corte in zip(deitadas[:5], medir(deitadas)):
        assert corte[:2] == (0, 0) and corte[2] > 0 and corte[3] > 0
        assert max(aparo.margens(aparo.aplicar(folha, corte))) == 0


def test_revista_com_margem_propria_nao_e_cortada():
    paginas = [com_margem(*FOLHA, i, 30) for i in range(8)]
    assert set(medir(paginas)) == {aparo.NADA}


@pytest.mark.parametrize("caso", ["poucas", "tamanhos", "um_lado", "tarja_larga"])
def test_na_duvida_nao_corta(folhas, caso):
    if caso == "poucas":
        folhas = folhas[:4]
    elif caso == "tamanhos":
        folhas[0] = folhas[0][:-10]
    elif caso == "um_lado":
        folhas = [np.roll(f, 12, axis=1) for f in folhas[:6]]
    else:
        folhas = [na_folha(arte(200, 877, i)) for i in range(6)]
    assert set(medir(folhas)) == {aparo.NADA}


def test_pagina_toda_branca_nao_some(folhas):
    folhas[2] = np.full_like(folhas[2], 255)
    cortes = medir(folhas)
    assert aparo.aplicar(folhas[2], cortes[2]).size > 0 and cortes[0] != aparo.NADA


@pytest.fixture
def pdf(folhas, tmp_path):
    arquivo = tmp_path / "revista convertida.pdf"
    primeira, *resto = [Image.fromarray(f[:, :, ::-1]) for f in folhas]
    primeira.save(arquivo, save_all=True, append_images=resto, quality=95)
    return arquivo


def test_importar_guarda_a_pagina_sem_tarja(pdf, tmp_path):
    original = pdf.read_bytes()
    with Biblioteca(tmp_path / "b") as b:
        b.importar(pdf, "Convertida", "1", com_texto=False, processos=1)
        lida = b.pagina("1/p001")
        assert abs(lida["largura"] - REVISTA[0]) <= 2 and lida["arquivo"].endswith(".png")
        assert imagem.ler(b.pasta / lida["arquivo"]).shape[:2] == (lida["altura"], lida["largura"])
        assert b.pagina("1/p007")["dupla"] == 1
        assert b.resumo("1")["tarjas_retiradas"] == 7
        feitas = []
        b.importar(pdf, "Convertida", "1", com_texto=False, processos=1, progresso=lambda *a: feitas.append(a))
        assert not feitas, "nada mudou: não pode ler de novo"
        b.importar(pdf, "Convertida", "1", com_texto=False, processos=1, aparar=False)
        inteira = b.pagina("1/p001")
        assert (inteira["largura"], inteira["altura"]) == FOLHA
        assert not list((b.pasta / "paginas" / "1").glob("p001.png")), "a cópia sem tarja ficou para trás"
    assert pdf.read_bytes() == original
