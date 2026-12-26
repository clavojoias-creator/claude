"""O fluxo inteiro pela linha de comando, como uma pessoa faria."""

import json

import pytest
from conftest import ESCOLHAS, FICHAS, ROTEIRO

from hqaberta import render
from hqaberta.__main__ import main
from hqaberta.decupagem import Projeto


@pytest.fixture
def roteiro(tmp_path):
    (tmp_path / "roteiro.txt").write_text(ROTEIRO, encoding="utf-8")
    return str(tmp_path / "roteiro.txt")


def test_do_arquivo_a_decupagem(tmp_path, arquivo_cbz, roteiro, falso_ocr, capsys):
    pasta = str(tmp_path / "proj")
    assert main(["novo", pasta, "--titulo", "O Farol"]) == 0
    assert main(["novo", pasta, "--titulo", "De novo"]) == 1  # não passa por cima do que existe
    assert main(["ler", pasta, str(arquivo_cbz), "--revista", "O Farol", "--numero", "7", "--processos", "1"]) == 0
    assert "não confirmada" in capsys.readouterr().out
    assert main(["paginas", pasta, "7", "2-3", "--tipo", "historia", "--impressa-desconto", "1"]) == 0
    assert main(["paginas", pasta, "7"]) == 0
    assert "impressa 2" in capsys.readouterr().out
    assert main(["fichas", pasta, "7"]) == 0
    arquivo = tmp_path / "proj" / "fichas" / "7" / "fichas.json"
    dados = json.loads(arquivo.read_text(encoding="utf-8"))
    for p in dados["paginas"]:
        for q in p["quadros"]:
            q.update(FICHAS.get(q["quadro"], {}))
    arquivo.write_text(json.dumps(dados, ensure_ascii=False), encoding="utf-8")
    assert main(["fichas", pasta, "--importar", str(arquivo), "--por", "Quem leu"]) == 0
    assert main(["narracao", pasta, "--roteiro", roteiro]) == 0
    assert main(["sugerir", pasta]) == 0
    p = Projeto.abrir(pasta)
    assert p.edicoes == ["7"] and p.cobertura() == 1
    assert sum(c.quadro == f"7/{q}" for c, q in zip(p.cenas, ESCOLHAS)) >= 6
    assert main(["conferir", pasta]) == 0
    assert "autorização de uso não confirmada" in capsys.readouterr().out
    if render.disponivel():
        assert main(["montar", pasta, "--final"]) == 1  # tempo estimado não vira vídeo final
        assert not (tmp_path / "proj" / "saida").exists()


def test_novo_audio_do_mesmo_texto_mantem_as_escolhas(projeto, roteiro, tmp_path):
    antes = [c.quadro for c in projeto.cenas]
    n = projeto.tempos
    dados = {"words": [{"word": x.texto, "start": 1.1 * x.inicio + 0.2, "end": 1.1 * x.fim + 0.2} for x in n.palavras]}
    (tmp_path / "voz.json").write_text(json.dumps(dados), encoding="utf-8")
    assert main(["narracao", str(projeto.pasta), "--roteiro", roteiro, "--tempos", str(tmp_path / "voz.json")]) == 0
    p = Projeto.abrir(projeto.pasta)
    assert [c.quadro for c in p.cenas] == antes and p.tempos.real and p.tempos.duracao > n.duracao


def test_texto_novo_nao_apaga_aprovacao(projeto, tmp_path, capsys):
    projeto.cenas[0].situacao = "aprovada"
    projeto.salvar()
    (tmp_path / "outro.txt").write_text("Outra história, completamente diferente da primeira que foi contada.", encoding="utf-8")
    assert main(["narracao", str(projeto.pasta), "--roteiro", str(tmp_path / "outro.txt")]) == 1
    assert "aprovadas" in capsys.readouterr().err
    assert Projeto.abrir(projeto.pasta).cenas[0].situacao == "aprovada"


@pytest.mark.parametrize(
    "comando", [["sugerir", "nao-existe"], ["ler", "nao-existe", "x.pdf", "--revista", "x", "--numero", "1"]]
)
def test_erro_vira_mensagem_e_nao_pilha_de_codigo(comando, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(comando) == 1
    assert capsys.readouterr().err.startswith("Erro: ")


def test_verificar_diz_o_que_falta(monkeypatch, capsys):
    monkeypatch.setattr(render, "disponivel", lambda: True)
    assert main(["verificar"]) == 0
    assert "ok     ffmpeg e ffprobe" in capsys.readouterr().out
    monkeypatch.setattr(render, "disponivel", lambda: False)
    assert main(["verificar"]) == 1
    assert "FALTA  ffmpeg e ffprobe: sem eles" in capsys.readouterr().out


def test_lista_declarada_e_lista_fechada(tmp_path, arquivo_cbz, falso_ocr, capsys):
    """Ler outra revista por engano não pode fazer o projeto passar a aceitá-la."""
    pasta = str(tmp_path / "proj")
    assert main(["novo", pasta, "--titulo", "O Farol", "--edicoes", "7", "Anual 1"]) == 0
    ler = ["ler", pasta, str(arquivo_cbz), "--revista", "O Farol", "--processos", "1", "--numero"]
    assert main([*ler, "8"]) == 1
    assert "só aceita as edições 7, anual-1" in capsys.readouterr().err
    assert Projeto.abrir(pasta).edicoes == ["7", "anual-1"] and not list((tmp_path / "proj").glob("biblioteca/paginas/*"))
    assert main([*ler, "Anual 1"]) == 0
    assert main([*ler, "8", "--incluir"]) == 0
    assert Projeto.abrir(pasta).edicoes == ["7", "anual-1", "8"]


def test_sem_lista_valem_as_edicoes_lidas(tmp_path, arquivo_cbz, falso_ocr):
    pasta = str(tmp_path / "proj")
    main(["novo", pasta, "--titulo", "O Farol"])
    for numero in ("7", "8"):
        assert main(["ler", pasta, str(arquivo_cbz), "--revista", "O Farol", "--processos", "1", "--numero", numero]) == 0
    assert Projeto.abrir(pasta).edicoes == ["7", "8"]
