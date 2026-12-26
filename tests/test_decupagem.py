"""Decupagem: a narração manda no tempo, e cada cena pode ser trocada sem mexer nas outras."""

import copy
import json

import pytest
from conftest import ESCOLHAS, ROTEIRO

from hqaberta import tempo
from hqaberta.decupagem import (
    DURACAO_MINIMA,
    ErroDeDecupagem,
    Projeto,
    avaliar,
    decupar,
    dividir,
    importar_correspondencia,
    mover_corte,
    segmentar,
    sincronizar,
    sugerir,
    usar_quadro,
)


def coerente(p: Projeto) -> None:
    """Sem buraco, sem sobreposição e cobrindo a narração inteira."""
    assert p.cenas[0].inicio == 0 and p.cenas[-1].termino == pytest.approx(p.tempos.duracao, abs=0.002)
    assert " ".join(c.narracao for c in p.cenas) == " ".join(x.texto for x in p.tempos.palavras)
    for a, b in zip(p.cenas, p.cenas[1:]):
        assert a.termino == b.inicio and a.palavras[1] == b.palavras[0]


def test_divisao_respeita_sentido_e_minimo(projeto):
    coerente(projeto)
    assert all(c.duracao >= DURACAO_MINIMA for c in projeto.cenas)
    assert all(c.narracao[-1] in ".!?" for c in projeto.cenas)
    assert len({c.duracao for c in projeto.cenas}) > 4  # nada de intervalos iguais


def test_frase_longa_e_dividida_na_conjuncao():
    texto = ("O capitão passou a noite inteira andando de um lado para o outro no convés do navio "
             "enquanto a tripulação dormia sem saber que a lanterna do porto já tinha apagado fazia muito tempo.")  # fmt: skip
    n = tempo.estimar(texto)
    cortes = segmentar(n, texto)
    assert len(cortes) >= 2 and "enquanto" in [n.palavras[a].texto for a, _ in cortes]


def test_paragrafos_nao_se_misturam():
    texto = ("Ele saiu de casa naquela noite, sem falar nada com ninguém\n\n"
             "Três anos depois a cidade inteira ainda falava do mesmo assunto, sempre baixinho.")  # fmt: skip
    n = tempo.estimar(texto)
    comecos = [n.palavras[a].texto for a, _ in segmentar(n, texto)]
    assert "Três" in comecos


def test_corte_segue_o_tempo_real_da_fala(projeto):
    """Trocar os tempos estimados pelos reais move os cortes e mantém as imagens."""
    antes = [c.quadro for c in projeto.cenas]
    n = projeto.tempos
    for i, x in enumerate(n.palavras):  # a voz real começa 0,5 s depois e fala mais devagar
        n.palavras[i] = type(x)(x.texto, 0.5 + 1.2 * x.inicio, 0.5 + 1.2 * x.fim)
    n.duracao = 1.2 * n.duracao + 1
    projeto.narracao = n.para_json()
    sincronizar(projeto)
    coerente(projeto)
    assert [c.quadro for c in projeto.cenas] == antes
    for c in projeto.cenas[1:]:
        assert 0 <= n.palavras[c.palavras[0]].inicio - c.inicio <= 0.13


def test_dividir_e_mover_corte(projeto):
    c = projeto.cenas[0]
    meio = c.palavras[0] + 6
    nova = dividir(projeto, c.id, meio)
    assert nova.id == "c001b" and nova.quadro == c.quadro
    coerente(projeto)
    mover_corte(projeto, "c001b", meio - 2)
    assert nova.palavras[0] == meio - 2
    coerente(projeto)
    for errado in (0, 10_000):
        with pytest.raises(ErroDeDecupagem):
            dividir(projeto, "c002", errado)
    with pytest.raises(ErroDeDecupagem):
        mover_corte(projeto, "c001", 3)


def test_dividir_leva_o_ponto_citado_para_quem_diz_a_palavra(projeto):
    c = projeto.cenas[4]
    onde = next(i for i in range(*c.palavras) if projeto.tempos.palavras[i].texto.startswith("lanterna"))
    nova = dividir(projeto, c.id, onde - 1)
    assert c.regiao_interesse is None and not c.palavra_movimento
    assert nova.regiao_interesse and nova.palavra_movimento.startswith("lanterna")


def test_origem_completa_e_so_uma_cena_muda(projeto, biblioteca):
    antes = copy.deepcopy(projeto.cenas)
    usar_quadro(projeto, projeto.cenas[2], biblioteca, "7/p003/q5")
    c = projeto.cenas[2]
    assert c.origem == "O Farol #7, p. 3 (impressa 2), quadro 5"
    assert (c.arco, c.pagina_arquivo, c.pagina_impressa, c.numero_quadro) == ("Maré", 3, "2", 5)
    assert c.ordem_leitura == 9 and c.situacao == "sugerida"
    assert [x for i, x in enumerate(projeto.cenas) if i != 2] == [x for i, x in enumerate(antes) if i != 2]


def test_quadro_de_outra_revista_e_recusado(projeto, biblioteca, arquivo_cbz, falso_ocr):
    biblioteca.importar(arquivo_cbz, "O Farol", "8", processos=1)
    with pytest.raises(ErroDeDecupagem, match="só aceita"):
        usar_quadro(projeto, projeto.cenas[0], biblioteca, "8/p002/q1")


def test_camera_vai_para_o_que_a_narracao_cita(projeto):
    lanterna = projeto.cenas[4]
    assert lanterna.palavra_movimento.startswith("lanterna") and lanterna.regiao_interesse == [0.66, 0.30, 0.14, 0.12]


def test_sugestao_acha_o_acontecimento(projeto, biblioteca):
    for c in projeto.cenas:
        c.quadro, c.situacao = None, "pendente"
    sugerir(projeto, biblioteca)
    certas = sum(c.quadro == f"7/{q}" for c, q in zip(projeto.cenas, ESCOLHAS))
    assert certas >= 6, [c.quadro for c in projeto.cenas]
    assert all(c.revisao_humana and c.situacao != "aprovada" for c in projeto.cenas)
    assert not any((c.quadro or "").startswith("7/p004") for c in projeto.cenas)  # anúncio nunca entra


def test_sugestao_nao_toca_no_que_foi_aprovado(projeto, biblioteca):
    projeto.cenas[1].situacao = "aprovada"
    projeto.cenas[1].quadro = "7/p003/q5"
    antes = copy.deepcopy(projeto.cenas[1])
    sugerir(projeto, biblioteca, refazer=True)
    assert projeto.cenas[1] == antes
    with pytest.raises(ErroDeDecupagem):
        importar_correspondencia(projeto, biblioteca, [{"cena": "c002", "quadro": "7/p002/q1"}], "teste")
    with pytest.raises(ErroDeDecupagem):
        decupar(projeto)


def test_so_o_personagem_nao_basta(projeto, biblioteca):
    """Regra da direção: mesmo personagem não é a mesma cena."""
    c = copy.deepcopy(projeto.cenas[3])
    c.narracao = "O capitão mergulhou atrás da lancha"
    nota, motivos = avaliar(c, biblioteca.quadro("7/p003/q1"))
    assert nota < 0.4 and "personagem" in motivos[0]
    nota, motivos = avaliar(projeto.cenas[3], biblioteca.quadro("7/p003/q1"))
    assert nota > 0.75 and not motivos


def test_quadro_sem_descricao_nao_ganha_confianca(projeto, biblioteca):
    nota, motivos = avaliar(projeto.cenas[0], biblioteca.quadro("7/p001/q1"))
    assert nota <= 0.2 and motivos


def test_cena_pendente_diz_o_que_falta(projeto, biblioteca):
    c = projeto.cenas[5]
    c.quadro = None
    importar_correspondencia(
        projeto, biblioteca, [{"cena": c.id, "necessidade": "Diário aberto", "origem": "O Farol #8"}], "teste"
    )
    assert projeto.pendencias() == [c] and c.necessidade == "Diário aberto"
    assert 0.7 < projeto.cobertura() < 0.95


def test_arquivo_guarda_versoes_e_campos_de_outros_sistemas(projeto):
    dados = json.loads(projeto.em_json())
    dados["cenas"][0]["campo_antigo"] = {"a": 1}
    dados["thumb"] = "capa.png"
    p = Projeto.ler(json.dumps(dados), projeto.pasta)
    p.salvar("teste de versão")
    lido = Projeto.abrir(projeto.pasta)
    assert lido.extra["thumb"] == "capa.png" and lido.cenas[0].extra["campo_antigo"] == {"a": 1}
    assert lido.em_json() == p.em_json()
    (versao,) = p.versoes()
    assert versao["nome"] == "v0001-teste-de-versao.json"
    p.salvar("nada mudou")
    assert len(p.versoes()) == 1


def test_projeto_mais_novo_que_o_programa_e_recusado(tmp_path):
    with pytest.raises(ErroDeDecupagem):
        Projeto.ler('{"id":"x","titulo":"x","formato":99}', tmp_path)


def test_narracao_vazia():
    with pytest.raises((ErroDeDecupagem, tempo.ErroDeTempo)):
        segmentar(tempo.estimar(""))


def test_roteiro_do_teste_tem_uma_cena_por_frase():
    assert len(segmentar(tempo.estimar(ROTEIRO), ROTEIRO)) == 7
