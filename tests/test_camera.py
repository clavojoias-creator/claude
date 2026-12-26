"""Regras do padrão HQ ABERTA, medidas no movimento real, fotograma a fotograma."""

import copy
import dataclasses

import pytest

from hqaberta import camera, conferencia
from hqaberta.camera import Formato, Vista, contem, cortados, interpolar, medir, planejar, regioes_do_quadro, suave
from hqaberta.decupagem import sincronizar, usar_quadro


def _no_ritmo(projeto, fator: float) -> None:
    """A mesma fala, mais lenta ou mais rápida."""
    n = projeto.tempos
    for i, x in enumerate(n.palavras):
        n.palavras[i] = type(x)(x.texto, fator * x.inicio, fator * x.fim)
    n.duracao *= fator
    projeto.narracao = n.para_json()
    sincronizar(projeto)


def retrato(tomadas):
    return [(t.entra, t.sai, t.transicao, t.movimentos, t.folhas, t.base) for t in tomadas]


def test_planejar_de_novo_nao_muda_nada(projeto, biblioteca):
    a = retrato(planejar(projeto, biblioteca))
    json = projeto.em_json()
    for _ in range(3):
        assert retrato(planejar(projeto, biblioteca)) == a and projeto.em_json() == json


def test_quadro_inteiro_aparece_antes_de_qualquer_aproximacao(projeto, biblioteca):
    tomadas = planejar(projeto, biblioteca)
    assert any(t.cena.movimento == "aproximar" for t in tomadas)
    for t in tomadas:
        chegada = max(t.cena.inicio, t.entra + t.tempo_transicao) + 0.1
        assert contem(t.vista(chegada), t.cena.caixa_quadro, t.formato, 0.012), t.cena.id


def test_quadro_largo_mantem_a_pagina_aberta(projeto, biblioteca):
    t = planejar(projeto, biblioteca)[0]
    assert t.vista(t.entra).largura >= 1.0


def test_limites_de_velocidade_e_de_zoom(projeto, biblioteca):
    for t in planejar(projeto, biblioteca):
        m = medir(t, 30)
        limite = camera.VELOCIDADE_ENTRE_QUADROS if t.transicao == "mesma_pagina" else camera.VELOCIDADE_NO_QUADRO
        assert m["pan"] <= limite * 1.15 and m["zoom"] <= 0.75
        assert m["menor_largura"] >= camera.INTERESSE_MAIS_PERTO * 0.95


def test_aproximacao_preserva_o_entorno(projeto, biblioteca):
    """Perto demais é o defeito mais comum: a tela mostra ao menos 60% do que cabia no quadro inteiro."""
    projeto.cenas[4].regiao_interesse = [0.70, 0.35, 0.02, 0.02]  # um ponto minúsculo não justifica fechar nele
    _no_ritmo(projeto, 2.5)  # com tempo de sobra, só a regra segura a câmera
    perto = [t for t in planejar(projeto, biblioteca) if t.cena.movimento == "aproximar"]
    assert perto
    for t in perto:
        inteiro = camera.vista_do_quadro(t.cena.caixa_quadro, t.formato, 0).largura
        assert t.cena.enquadramento_final[2] >= 0.58 * inteiro, t.cena.id


def test_emenda_entre_cenas_nao_da_tranco(projeto, biblioteca):
    tomadas = planejar(projeto, biblioteca)
    juntas = [(a, b) for a, b in zip(tomadas, tomadas[1:]) if b.transicao == "mesma_pagina"]
    assert juntas
    for a, b in juntas:
        assert camera.tranco(a, b) < 0.03, b.cena.id


def test_movimento_chega_com_a_palavra(projeto, biblioteca):
    n = projeto.tempos
    for t in planejar(projeto, biblioteca):
        if t.cena.movimento == "aproximar" and t.cena.palavra_movimento and t.movimentos:
            dita = camera.instante(t.cena, n)
            m = t.movimentos[-1]
            assert dita is not None and m.t0 <= t.cena.termino and m.t1 <= t.cena.termino + 0.01


def test_justificativa_em_todo_movimento(projeto, biblioteca):
    planejar(projeto, biblioteca)
    assert all(c.justificativa for c in projeto.cenas)
    assert not [a for a in conferencia.conferir_plano(projeto, biblioteca) if a.regra == "sem_motivo"]


def test_nenhum_balao_cortado_quando_a_camera_para(projeto, biblioteca):
    for t in planejar(projeto, biblioteca):
        f = t.formato
        regioes = regioes_do_quadro(biblioteca, biblioteca.quadro(t.cena.quadro), f.razao_pagina)
        assert not cortados(t.vista(t.sai - 0.05), regioes, f), t.cena.id


def test_balao_no_caminho_segura_a_camera(projeto, biblioteca):
    """O balão ocupa metade do quadro: ou a câmera abre para ele caber, ou fica parada."""
    c = projeto.cenas[1]
    c.regiao_interesse, c.palavra_movimento = [0.06, 0.80, 0.2, 0.1], "sozinho"
    for t in planejar(projeto, biblioteca):
        if t.cena is c:
            regioes = regioes_do_quadro(biblioteca, biblioteca.quadro(c.quadro), t.formato.razao_pagina)
            assert regioes and not cortados(t.vista(t.sai - 0.05), regioes, t.formato)


def test_frase_sem_contorno_de_balao_tambem_e_protegida(biblioteca):
    q = biblioteca.quadro("7/p002/q3")
    biblioteca.db.execute(
        "INSERT INTO textos(pagina,quadro,caixa,poligono,texto,tipo,confianca) VALUES(?,?,?,?,?,?,?)",
        ("7/p002", q["id"], "[0.6,0.5,0.2,0.05]", "[]", "Quem está aí fora?", "solto", 0.9),
    )
    (r,) = regioes_do_quadro(biblioteca, q, 1.5)
    assert r["caixa"][0] < 0.6 and r["caixa"][2] > 0.2


def test_segredo_fica_coberto_ate_a_hora(projeto, biblioteca):
    tomadas = planejar(projeto, biblioteca)
    segredo = tuple(tuple(p) for p in biblioteca.quadro("7/p003/q4")["poligono"])
    for t in tomadas:
        if t.folhas[0][1].pagina == "7/p003":
            coberto = [segredo in f.cobertos for _, f in t.folhas]
            assert all(coberto) if t.cena.quadro != "7/p003/q4" else not any(coberto)
    assert not [a for a in conferencia.conferir_plano(projeto, biblioteca) if a.regra == "revelacao_antecipada"]


def test_conferencia_acusa_segredo_descoberto_mesmo_se_a_camera_errar(projeto, biblioteca, monkeypatch):
    """A conferência não confia na câmera: refaz a conta pelo lado de quem assiste."""

    def sem_cobrir(p, b):
        tomadas = planejar(p, b)
        for t in tomadas:
            t.folhas = [(quando, dataclasses.replace(f, cobertos=())) for quando, f in t.folhas]
        return tomadas

    monkeypatch.setattr(camera, "planejar", sem_cobrir)
    achados = [a for a in conferencia.conferir_plano(projeto, biblioteca) if a.regra == "revelacao_antecipada"]
    assert achados and all(a.nivel == "erro" for a in achados)


def test_revelar_cobre_o_ponto_ate_a_palavra(projeto, biblioteca):
    c = projeto.cenas[4]
    c.movimento_pedido = "revelar"
    t = next(t for t in planejar(projeto, biblioteca) if t.cena is c)
    assert len(t.folhas) == 2 and t.folhas[0][1].dentro and not t.folhas[1][1].dentro
    dita = camera.instante(c, projeto.tempos)
    assert abs(t.folhas[1][0] - dita) <= 0.2 or t.folhas[1][0] == pytest.approx(t.entra + 0.8)


def test_cena_aprovada_nao_muda_quando_as_vizinhas_mudam(projeto, biblioteca):
    planejar(projeto, biblioteca)
    c = projeto.cenas[4]
    c.situacao = "aprovada"
    antes = copy.deepcopy((c.enquadramento_inicial, c.enquadramento_final, c.movimento, c.justificativa))
    usar_quadro(projeto, projeto.cenas[3], biblioteca, "7/p002/q2")
    usar_quadro(projeto, projeto.cenas[5], biblioteca, "7/p003/q5")
    planejar(projeto, biblioteca)
    assert (c.enquadramento_inicial, c.enquadramento_final, c.movimento, c.justificativa) == antes


def test_enquadramento_manual_e_respeitado(projeto, biblioteca):
    c = projeto.cenas[2]
    c.enquadramento_inicial, c.enquadramento_final, c.ajuste_manual = [0.7, 0.6, 0.9], [0.7, 0.7, 0.7], True
    planejar(projeto, biblioteca)
    assert (c.enquadramento_inicial, c.enquadramento_final) == ([0.7, 0.6, 0.9], [0.7, 0.7, 0.7])


def test_trecho_curto_nao_acelera_a_camera(projeto, biblioteca):
    _no_ritmo(projeto, 0.62)
    for t in planejar(projeto, biblioteca):
        limite = camera.VELOCIDADE_ENTRE_QUADROS if t.transicao == "mesma_pagina" else camera.VELOCIDADE_NO_QUADRO
        assert medir(t, 30)["pan"] <= limite * 1.15


def test_movimento_manual_longo_demais_encolhe_e_avisa(projeto, biblioteca):
    c = projeto.cenas[0]
    c.enquadramento_inicial, c.enquadramento_final, c.ajuste_manual = [0.5, 0.2, 1.0], [0.5, 0.9, 0.5], True
    t = planejar(projeto, biblioteca)[0]
    assert medir(t, 30)["pan"] <= camera.VELOCIDADE_NO_QUADRO * 1.15
    assert "movimento_encurtado" in c.extra and c.enquadramento_final == [0.5, 0.9, 0.5]


def test_cena_pendente_nao_quebra_o_plano(projeto, biblioteca):
    projeto.cenas[3].quadro = None
    tomadas = planejar(projeto, biblioteca)
    assert not tomadas[3].folhas and tomadas[3].sai == tomadas[4].entra


def test_curva_comeca_e_termina_parada():
    e = 1e-3
    assert suave(0) == 0 and suave(1) == 1 and suave(0.5) == pytest.approx(0.5)
    assert suave(e) / e < 1e-3 and (1 - suave(1 - e)) / e < 1e-3
    valores = [suave(i / 100) for i in range(101)]
    assert valores == sorted(valores)


def test_zoom_mantem_o_ponto_fixo():
    a, b = Vista(0.5, 0.5, 1.0), Vista(0.7, 0.4, 0.5)
    x = (a.cx - b.cx * a.largura / b.largura) / (1 - a.largura / b.largura)  # ponto da página que não se move na tela
    na_tela = [(x - v.cx) / v.largura for v in (interpolar(a, b, s / 10) for s in range(11))]
    assert max(na_tela) - min(na_tela) < 1e-9


def test_proporcao_da_tela():
    f = Formato(1.5, 16 / 9)
    x, y, w, h = f.retangulo(Vista(0.5, 0.5, 1.0))
    assert w * 1000 / (h * 1500) == pytest.approx(16 / 9)
