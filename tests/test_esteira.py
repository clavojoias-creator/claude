"""A esteira: o que pode andar junto, o que espera, e o que sobra quando algo dá errado."""

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from hqaberta import esteira
from hqaberta.__main__ import main
from hqaberta.esteira import ErroDeEsteira, Esteira, expandir


def grava(arquivo: str, texto: str = "pronto", espera: float = 0) -> list[str]:
    """Comando que escreve um arquivo, para fazer o papel de um programa de verdade."""
    codigo = (
        f"import time, pathlib; time.sleep({espera}); p = pathlib.Path({arquivo!r}); p.parent.mkdir(parents=True, exist_ok=True)"
    )
    return ["{python}", "-c", f"{codigo}; p.write_text({texto!r})"]


def receita() -> dict:
    return {
        "agentes": 3,
        "limites": ["Não publica nada."],
        "relatorio": "Responda em até dez linhas.",
        "frentes": [
            {"id": "ler", "titulo": "Ler a revista {revista}", "quem": "leitor", "para_cada": "revista", "minutos": 10,
             "escreve": ["leitura/{revista}.md"], "confere": ["leitura/{revista}.md"], "pedido": "Leia a revista {revista} inteira."},
            {"id": "texto", "titulo": "Escrever", "quem": "roteirista", "depois_de": ["ler"], "minutos": 20,
             "escreve": ["texto.md"], "confere": ["texto.md"]},
            {"id": "aprovar-texto", "titulo": "Aprovar o texto", "quem": "pessoa", "depois_de": ["texto"], "minutos": 5},
            {"id": "voz", "titulo": "Voz em {lingua}", "quem": "voz", "para_cada": "lingua", "depois_de": ["aprovar-texto"],
             "minutos": 10, "escreve": ["{lingua}/voz.txt"], "confere": ["{lingua}/voz.txt"]},
            {"id": "baloes", "titulo": "Balões da {revista} em {lingua}", "quem": "letrista", "para_cada": ["lingua", "revista"],
             "depois_de": ["ler:{revista}"], "minutos": 15, "escreve": ["{lingua}/paginas/{revista}"],
             "confere": ["{lingua}/paginas/{revista}/*.txt"]},
            {"id": "montar", "titulo": "Montar em {lingua}", "quem": "programa", "para_cada": "lingua", "pesada": True,
             "depois_de": ["voz:{lingua}", "baloes:{lingua}-*"], "minutos": 30, "comando": grava("{lingua}/video.txt"),
             "confere": ["{lingua}/video.txt"]},
            {"id": "aprovar-video", "titulo": "Assistir e aprovar", "quem": "pessoa", "depois_de": ["montar"], "minutos": 15},
        ],
    }  # fmt: skip


LISTAS = {"revista": ["7", "8"], "lingua": ["pt", "es"]}


@pytest.fixture
def e(tmp_path) -> Esteira:
    return Esteira.criar(tmp_path / "farol", receita(), LISTAS)


def entregar(e: Esteira, *ids: str) -> None:
    """Faz o papel do agente: começa, escreve o que a receita pede e termina."""
    for i in ids:
        if e.situacao(i) == "livre":
            e.comecar(i)
        for x in e.frente(i).confere:
            f = e.raiz / x.replace("*", "p001")
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(i, encoding="utf-8")
        e.terminar(i)


MARCA = "import time, sys; a = time.time(); time.sleep(.6); open(sys.argv[1], 'w').write(str(a) + ' ' + str(time.time()))"
"""Programa que anota quando começou e quando acabou."""


def nomes(frentes) -> set[str]:
    return {f.id for f in frentes}


# ---------------------------------------------------------------- receita


def test_uma_frente_para_cada_item_e_dependencia_so_do_que_precisa(e):
    assert {"ler:7", "ler:8", "baloes:pt-7", "baloes:es-8", "montar:es"} <= set(e.frentes)
    assert set(e.frentes["texto"].depois_de) == {"ler:7", "ler:8"}
    assert e.frentes["baloes:pt-8"].depois_de == ("ler:8",)
    assert set(e.frentes["montar:pt"].depois_de) == {"voz:pt", "baloes:pt-7", "baloes:pt-8"}
    assert e.frentes["montar:pt"].comando[0] == sys.executable


@pytest.mark.parametrize(
    ("muda", "trecho"),
    [
        (lambda r: r["frentes"][1].update(depois_de=["leitura"]), "não existe na receita"),
        (lambda r: r["frentes"][0].update(depois_de=["aprovar-video"]), "em círculo"),
        (lambda r: r["frentes"][0].update(titulo="Ler {capitulo}"), "{capitulo}"),
        (lambda r: r["frentes"][3].update(id="texto", para_cada=[]), "repetida"),
        (lambda r: r["frentes"][3].update(escreve=["voz"]), "escrevem no mesmo lugar"),
        (lambda r: r["frentes"][5].update(comando=[]), "comando"),
        (lambda r: r["frentes"][1].update(comando=["ls"]), "comando"),
        (lambda r: r["frentes"][1].pop("titulo"), "titulo"),
        (lambda r: r.update(frentes=[]), "nenhuma frente"),
    ],
)
def test_receita_com_defeito_nao_vira_esteira(tmp_path, muda, trecho):
    r = receita()
    muda(r)
    with pytest.raises(ErroDeEsteira, match=trecho):
        Esteira.criar(tmp_path / "x", r, LISTAS)
    assert not (tmp_path / "x").exists()


def test_lista_que_falta_e_lista_que_sobra(tmp_path):
    with pytest.raises(ErroDeEsteira, match="lingua"):
        Esteira.criar(tmp_path / "x", receita(), {"revista": ["7"]})
    with pytest.raises(ErroDeEsteira, match="short"):
        Esteira.criar(tmp_path / "x", receita(), {**LISTAS, "short": ["1"]})


def test_lista_vazia_tira_as_frentes_e_quem_dependia_delas_segue(tmp_path):
    r = receita()
    r["frentes"].insert(1, {"id": "animar", "titulo": "Animar {cena}", "quem": "animador", "para_cada": "cena"})
    r["frentes"][2]["depois_de"].append("animar")
    e = Esteira.criar(tmp_path / "x", r, {**LISTAS, "cena": []})
    assert set(e.frentes["texto"].depois_de) == {"ler:7", "ler:8"}


def test_dois_so_dividem_a_pasta_se_um_vem_depois_do_outro():
    f = [
        {"id": "a", "titulo": "A", "quem": "x", "escreve": ["voz/pt"]},
        {"id": "b", "titulo": "B", "quem": "y", "escreve": ["voz"]},
    ]
    with pytest.raises(ErroDeEsteira, match="mesmo lugar"):
        expandir({"frentes": f}, {}, {})
    f[1]["depois_de"] = ["a"]
    assert set(expandir({"frentes": f}, {}, {})) == {"a", "b"}


# ---------------------------------------------------------------- andamento


def test_o_fluxo_inteiro_para_nas_duas_aprovacoes(e):
    assert nomes(e.agora()["comecar"]) == {"ler:7", "ler:8"}
    entregar(e, "ler:7")
    assert nomes(e.agora()["comecar"]) == {"ler:8", "baloes:pt-7", "baloes:es-7"}  # os balões da 7 não esperam a 8
    entregar(e, "ler:8", "texto")
    assert nomes(e.agora()["pessoa"]) == {"aprovar-texto"}
    assert "voz:pt" not in nomes(e.agora()["comecar"])
    entregar(e, "baloes:pt-7", "baloes:pt-8", "baloes:es-7", "baloes:es-8")
    e.aprovar("aprovar-texto", "pode gravar")
    entregar(e, "voz:pt", "voz:es")
    assert e.rodar() == []
    assert (e.pasta / "pt/video.txt").read_text() == "pronto"
    e.recarregar()
    assert nomes(e.agora()["pessoa"]) == {"aprovar-video"} and not e.agora()["comecar"]
    e.aprovar("aprovar-video", "ficou bom")
    assert "15 de 15" not in e.quadro() and "13 de 13 frentes prontas" in e.quadro() and "“ficou bom”" in e.quadro()


def test_so_a_pessoa_aprova(e):
    entregar(e, "ler:7", "ler:8")
    with pytest.raises(ErroDeEsteira, match="ainda não há o que aprovar"):
        e.aprovar("aprovar-texto", "pode")
    entregar(e, "texto")
    for tentar in (
        lambda: e.comecar("aprovar-texto"),
        lambda: e.terminar("aprovar-texto"),
        lambda: e.dispensar("aprovar-texto", "x"),
    ):
        with pytest.raises(ErroDeEsteira, match="da pessoa"):
            tentar()
    with pytest.raises(ErroDeEsteira, match="palavras"):
        e.aprovar("aprovar-texto", "  ")
    with pytest.raises(ErroDeEsteira, match="não é uma aprovação"):
        e.aprovar("texto", "pode")
    assert e.situacao("aprovar-texto") == "livre"


def test_so_termina_com_a_entrega_na_pasta(e):
    e.comecar("ler:7")
    with pytest.raises(ErroDeEsteira, match="não achei leitura/7.md"):
        e.terminar("ler:7")
    (e.pasta / "leitura").mkdir()
    (e.pasta / "leitura/7.md").write_text("")
    with pytest.raises(ErroDeEsteira, match="vazio"):
        e.terminar("ler:7")
    (e.pasta / "leitura/7.md").write_text("li")
    assert e.terminar("ler:7") == ""
    with pytest.raises(ErroDeEsteira, match="está pronta"):
        e.terminar("ler:7")


def test_avisa_quando_o_agente_diz_que_fez_e_nada_mudou(e):
    entregar(e, "ler:7")
    antigo = time.time() - 600
    os.utime(e.pasta / "leitura/7.md", (antigo, antigo))
    e.refazer("ler:7")
    e.comecar("ler:7")
    assert "nenhum arquivo" in e.terminar("ler:7")


def test_a_prova_pode_recusar(tmp_path):
    f = {"id": "a", "titulo": "A", "quem": "x", "confere": ["a.txt"],
         "prova": ["{python}", "-c", "import sys; print('faltam 3 falas'); sys.exit(1)"]}  # fmt: skip
    e = Esteira.criar(tmp_path / "x", {"frentes": [f]}, {})
    (e.pasta / "a.txt").write_text("a")
    e.comecar("a")
    with pytest.raises(ErroDeEsteira, match="faltam 3 falas"):
        e.terminar("a")
    assert e.situacao("a") == "fazendo"


def test_limite_de_agentes_e_um_pesado_por_vez(e):
    entregar(e, "ler:7", "ler:8")
    assert len(e.agora()["comecar"]) == 3 and len(e.agora()["fila"]) == 2
    abertas = e.abrir()
    assert len(abertas) == 3 and not e.abrir()
    assert abertas[0].id == "texto"  # quem segura mais trabalho vai na frente
    with pytest.raises(ErroDeEsteira, match="agentes demais"):
        e.comecar(e.agora()["fila"][0].id)
    f = [{"id": x, "titulo": x, "quem": "programa", "pesada": True, "comando": ["x"]} for x in "ab"]
    p = Esteira.criar(e.pasta.parent / "pesado", {"frentes": f}, {})
    p.comecar("a")
    with pytest.raises(ErroDeEsteira, match="pesado"):
        p.comecar("b")


def test_refazer_leva_junto_o_que_foi_feito_em_cima(e):
    entregar(e, "ler:7", "ler:8", "texto", "baloes:pt-7", "baloes:pt-8")
    e.aprovar("aprovar-texto", "pode")
    entregar(e, "voz:pt")
    assert set(e.refazer("texto", "trocar o começo")) == {"texto", "aprovar-texto", "voz:pt"}
    assert e.situacao("texto") == "livre" and e.situacao("aprovar-texto") == "espera" and e.situacao("baloes:pt-7") == "pronta"
    assert "trocar o começo" in e.pedido("texto")
    assert "pode" not in e.quadro(), "as palavras da aprovação antiga saem junto"
    entregar(e, "texto")
    assert e.situacao("aprovar-texto") == "livre", "aprovação antiga não vale para o texto novo"
    assert e.refazer("ler:7", so_esta=True) == ["ler:7"] and e.situacao("texto") == "pronta"
    with pytest.raises(ErroDeEsteira, match="ainda não foi feita"):
        e.refazer("montar:pt")


def test_travada_e_dispensada(e):
    e.travar("ler:7", "PDF com senha")
    assert e.situacao("texto") == "espera" and "PDF com senha" in e.quadro()
    e.refazer("ler:7")
    e.dispensar("ler:7", "vai ficar de fora")
    entregar(e, "ler:8")
    assert e.situacao("texto") == "livre"


def test_o_pedido_diz_tudo_a_quem_nao_viu_a_conversa(e):
    entregar(e, "ler:7", "ler:8")
    e.comecar("baloes:pt-7", "texto")
    p = e.pedido("texto")
    assert "leitura/7.md" in p and "Escreva só aqui:\n- texto.md" in p and "Não publica nada." in p and "dez linhas" in p
    assert "nestes lugares, não toque" in p and "pt/paginas/7" in p and str(e.raiz) in p
    with pytest.raises(ErroDeEsteira, match="baloes:pt-7"):
        e.pedido("baloes:pt")


def test_muitos_avisando_ao_mesmo_tempo_e_nada_se_perde(tmp_path):
    f = [{"id": f"f{i}", "titulo": str(i), "quem": "x"} for i in range(12)]
    e = Esteira.criar(tmp_path / "x", {"agentes": 12, "frentes": f}, {})
    e.abrir()
    turma = [threading.Thread(target=lambda i=i: Esteira(e.pasta).terminar(f"f{i}")) for i in range(12)]
    [t.start() for t in turma]
    [t.join() for t in turma]
    e.recarregar()
    assert len(e.em("pronta")) == 12 and not (e.pasta / esteira.TRAVA).exists()


def test_trava_esquecida_nao_prende_para_sempre(e):
    trava = e.pasta / esteira.TRAVA
    trava.touch()
    os.utime(trava, (time.time() - 120,) * 2)
    e.comecar("ler:7")
    trava.touch()
    with pytest.raises(ErroDeEsteira, match="ocupado"), esteira._trava(e.pasta, espera=0.1):
        pass
    trava.unlink()


# ---------------------------------------------------------------- programas


def programas(tmp_path, *frentes: dict, **mais) -> Esteira:
    completas = [{"titulo": f["id"], "quem": "programa", **f} for f in frentes]
    return Esteira.criar(tmp_path / "p", {"frentes": completas}, {}, **mais)


def test_leves_juntos_pesados_um_por_vez(tmp_path):
    f = [{"id": x, "comando": ["{python}", "-c", MARCA, x], "confere": [x], "pesada": x in "cd"} for x in "abcd"]
    e = programas(tmp_path, *f)
    assert e.rodar() == []
    t = {x: [float(y) for y in (e.pasta / x).read_text().split()] for x in "abcd"}
    assert t["a"][0] < t["b"][1] and t["b"][0] < t["a"][1], "os leves andam juntos"
    assert t["c"][1] <= t["d"][0] or t["d"][1] <= t["c"][0], "os pesados, um de cada vez"
    assert not (e.raiz / esteira.PESADO).exists() and not (e.pasta / esteira.RODANDO).exists()


def test_falha_trava_so_aquela_frente_e_diz_por_que(tmp_path):
    e = programas(
        tmp_path,
        {"id": "ruim", "comando": ["{python}", "-c", "print('sem memória'); raise SystemExit(3)"]},
        {"id": "some", "comando": ["{python}", "-c", "pass"], "confere": ["nada.txt"]},
        {"id": "inexistente", "comando": ["programa-que-nao-existe"]},
        {"id": "boa", "comando": grava("b.txt"), "confere": ["b.txt"]},
        {"id": "depois", "comando": grava("d.txt"), "depois_de": ["ruim"]},
    )
    assert set(e.rodar()) == {"ruim", "some", "inexistente"}
    e.recarregar()
    assert e.situacao("boa") == "pronta" and e.situacao("depois") == "espera"
    assert "código 3: sem memória" in e.dados["frentes"]["ruim"]["nota"]
    assert "não achei nada.txt" in e.dados["frentes"]["some"]["nota"]
    assert "não abriu" in e.dados["frentes"]["inexistente"]["nota"]


def test_vigiar_espera_o_agente_liberar_o_proximo_programa(tmp_path):
    e = programas(
        tmp_path,
        {"id": "agente", "quem": "x", "confere": ["a.txt"]},
        {"id": "programa", "depois_de": ["agente"], "comando": grava("p.txt"), "confere": ["p.txt"]},
    )
    assert e.rodar() == [] and e.situacao("programa") == "espera"  # sem vigiar, não fica parado esperando

    def agente():
        time.sleep(0.5)
        (e.pasta / "a.txt").write_text("a")
        Esteira(e.pasta).terminar("agente")

    t = threading.Thread(target=agente)
    t.start()
    assert e.rodar(vigiar=1) == []
    t.join()
    e.recarregar()
    assert e.situacao("programa") == "pronta"


def test_depois_de_uma_queda_o_trabalho_volta_para_a_fila(tmp_path):
    e = programas(tmp_path, {"id": "p", "comando": grava("p.txt"), "confere": ["p.txt"]}, {"id": "a", "quem": "x"})
    e.comecar("p", "a")
    (e.pasta / esteira.RODANDO).touch()
    with pytest.raises(ErroDeEsteira, match="Já há uma esteira"):
        e.rodar()
    assert e.retomar() == ["a"], "programa com dono vivo não volta"
    for x in (e.pasta / esteira.RODANDO, e.raiz / esteira.PESADO):
        x.touch()
        os.utime(x, (time.time() - 90,) * 2)
    assert "continue dali" in e.pedido("a")
    assert e.rodar() == []
    e.recarregar()
    assert e.situacao("p") == "pronta"


def test_um_pesado_por_vez_no_computador_mesmo_com_dois_videos(tmp_path):
    f = {
        "frentes": [
            {"id": "m", "titulo": "M", "quem": "programa", "pesada": True, "comando": ["{python}", "-c", MARCA, "{video}.txt"]}
        ]
    }
    videos = [Esteira.criar(tmp_path / x, f, {}, raiz=tmp_path) for x in ("um", "dois")]
    turma = [threading.Thread(target=v.rodar) for v in videos]
    [t.start() for t in turma]
    [t.join() for t in turma]
    a, b = ([float(y) for y in (tmp_path / f"{x}.txt").read_text().split()] for x in ("um", "dois"))
    assert a[1] <= b[0] or b[1] <= a[0]


# ---------------------------------------------------------------- tempo e saída


def test_previsao_conta_o_que_anda_junto(e):
    p = e.prever()
    assert p["soma"] == 2 * 10 + 20 + 5 + 2 * 10 + 4 * 15 + 2 * 30 + 15
    # ler 10, texto 20 com dois balões ao lado, aprovar 5, vozes 10, duas montagens de 30 em fila, assistir 15
    assert p["relogio"] == 10 + 20 + 5 + 10 + 30 + 30 + 15
    assert e.prever(agentes=1)["relogio"] > p["relogio"]
    entregar(e, "ler:7", "ler:8")
    assert e.prever()["relogio"] == p["relogio"] - 10 and e.prever(do_zero=True)["relogio"] == p["relogio"]


def test_o_proximo_video_parte_do_tempo_medido(e, tmp_path):
    entregar(e, "ler:7", "ler:8")
    for i, minutos in (("ler:7", 4), ("ler:8", 8)):
        e.refazer(i, so_esta=True)
        e.dados["frentes"][i]["rodadas"] = []
        esteira._gravar(e.pasta / esteira.ARQUIVO, json.dumps(e.dados))
        e.comecar(i)
        e.terminar(i, minutos=minutos)
    novo = Esteira.criar(tmp_path / "novo", receita(), LISTAS, sem=["baloes:es-*"], tempos_de=[e.pasta])
    assert novo.frentes["ler:7"].minutos == 6 and novo.frentes["texto"].minutos == 20
    assert novo.situacao("baloes:es-7") == "fora" and novo.situacao("baloes:pt-7") == "espera"
    with pytest.raises(ErroDeEsteira, match="baloes:fr"):
        Esteira.criar(tmp_path / "erro", receita(), LISTAS, sem=["baloes:fr"])
    with pytest.raises(ErroDeEsteira, match="Aprovação"):
        Esteira.criar(tmp_path / "erro", receita(), LISTAS, sem=["aprovar-video"])
    assert not (tmp_path / "erro").exists()


def test_listas_de_fabrica_e_dependencia_que_nem_toda_lingua_tem(tmp_path):
    r = receita()
    r["listas"] = {"revista": ["1"], "lingua": ["pt", "en"], "balao": ["pt"]}
    r["frentes"][4].update(titulo="Balões", para_cada=["balao", "revista"], escreve=["{balao}/{numero}/{revista}"], confere=[])
    e = Esteira.criar(tmp_path / "010-farol", r, {"revista": ["7", "8"]})
    assert e.frentes["montar:en"].depois_de == ("voz:en",), "a página em inglês não precisa de tradução"
    assert set(e.frentes["montar:pt"].depois_de) == {"voz:pt", "baloes:pt-7", "baloes:pt-8"}
    assert e.frentes["baloes:pt-8"].escreve == ("pt/010/8",)


def test_pagina_do_andamento_nao_quebra_com_texto_estranho(tmp_path):
    e = Esteira.criar(tmp_path / "a & b", {"frentes": [{"id": "x", "titulo": "Ler <b> & {{aspas}}", "quem": "y"}]}, {})
    e.travar("x", "<script>alert(1)</script>")
    pagina = (e.pasta / esteira.QUADRO).read_text(encoding="utf-8")
    assert (
        "<script>" not in pagina
        and "Ler &lt;b&gt; &amp; {aspas}" in pagina
        and "a &amp; b" in pagina
        and "http-equiv=refresh" in pagina
    )


def test_comandos(tmp_path, capsys):
    r = tmp_path / "receita.json"
    r.write_text(json.dumps(receita()), encoding="utf-8")
    pasta = str(tmp_path / "farol")
    novo = ["esteira", "novo", pasta, "--receita", str(r), "--lista", "revista=7, 8", "--lista", "lingua=pt"]
    assert main(["esteira", "ver", pasta]) == 1
    assert main(novo) == 0 and main(novo) == 1  # não passa por cima da que existe
    assert main(["esteira", "abrir", pasta]) == 0
    saida = capsys.readouterr().out
    assert "===== ler:7 | agente: leitor" in saida and "2 agente(s) para abrir ao mesmo tempo" in saida
    assert main(["esteira", "terminar", pasta, "ler:7"]) == 1
    assert "não achei" in capsys.readouterr().err
    (tmp_path / "farol/leitura").mkdir()
    (tmp_path / "farol/leitura/7.md").write_text("li")
    assert main(["esteira", "terminar", pasta, "ler:7", "--nota", "tudo lido"]) == 0
    assert "Dá para começar já: baloes:pt-7" in capsys.readouterr().out
    for acao in ("ver", "agora", "prever", "tempos", "retomar"):
        assert main(["esteira", acao, pasta]) == 0
    assert "tudo lido" in capsys.readouterr().out
    assert main(["esteira", "comecar", pasta, "nada"]) == 1
    assert main(["esteira", "novo", pasta + "2", "--receita", str(r), "--lista", "revista"]) == 1


def test_o_arquivo_funciona_sozinho(tmp_path):
    """É assim que ele vai para dentro de outro projeto: um arquivo só, sem instalar nada."""
    sozinho = tmp_path / "ferramentas" / "esteira.py"
    sozinho.parent.mkdir()
    shutil.copy(esteira.__file__, sozinho)
    (tmp_path / "r.json").write_text(json.dumps({"frentes": [{"id": "a", "titulo": "Á", "quem": "x"}]}), encoding="utf-8")
    for x in (["novo", "v", "--receita", "r.json"], ["ver", "v"]):
        p = subprocess.run([sys.executable, "-I", str(sozinho), *x], cwd=tmp_path, capture_output=True, encoding="utf-8")
        assert p.returncode == 0, p.stderr
    assert "0 de 1 frentes prontas" in p.stdout and Path(tmp_path / "v" / esteira.QUADRO).exists()
