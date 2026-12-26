"""Tempos da narração. O áudio dos testes é ruído com duração conhecida: nenhuma voz é gerada."""

import json

import numpy as np
import pytest

from hqaberta import tempo

TAXA = 16000
ROTEIRO = """O navio saiu do porto numa manhã de chuva. Ninguém viu quem estava no leme,
mas todo mundo ouviu o sino. Três dias depois, ele voltou vazio.

O capitão jurou que não tinha passado por ali. Só que a lanterna continuava acesa,
e o diário estava aberto na última página. Alguém tinha escrito um nome: o dele.

Foi quando a cidade começou a desconfiar. Primeiro sumiu o faroleiro; depois, a filha do dono do bar.
E toda noite, na mesma hora, o sino tocava outra vez."""


def fala_sintetica(roteiro: str, semente: int, ritmo: float = 5.6, engolir: float = 0.25):
    """Ruído no lugar da voz. Devolve as amostras e o tempo verdadeiro de cada palavra."""
    rng = np.random.default_rng(semente)
    palavras, forcas = tempo.separar(roteiro)
    pausa = [0.0, 0.16, 0.24, 0.42, 0.75]
    trechos, tempos = [np.zeros(int(0.35 * TAXA))], []
    t = 0.35
    for texto, forca in zip(palavras, forcas):
        dur = tempo.silabas(texto) / ritmo * rng.lognormal(0, 0.18) + 0.05
        n = int(dur * TAXA)
        envelope = 0.55 + 0.45 * np.sin(np.linspace(0, np.pi * max(2, tempo.silabas(texto) * 2), n)) ** 2
        trechos.append(0.12 * envelope * rng.standard_normal(n))
        tempos.append((t, t + n / TAXA))
        t += n / TAXA
        silencio = pausa[forca] * rng.uniform(0.75, 1.3)
        if forca in (1, 2) and rng.random() < engolir:
            silencio = 0.0  # vírgula lida sem pausa
        elif forca == 0 and rng.random() < 0.02:
            silencio = 0.18  # respiro fora da pontuação
        n = int(silencio * TAXA)
        trechos.append(np.zeros(n))
        t += n / TAXA
    trechos.append(np.zeros(int(0.5 * TAXA)))
    audio = np.concatenate(trechos) + 0.0006 * rng.standard_normal(sum(map(len, trechos)))
    return audio.astype(np.float32), tempos


def test_separar_reconhece_pontuacao_e_paragrafo():
    palavras, forcas = tempo.separar('Ele disse: "Não!" — e saiu, calado.\n\nFim')
    assert palavras == ["Ele", "disse:", '"Não!"', "e", "saiu,", "calado.", "Fim"]
    assert forcas == [0, 2, 3, 0, 1, 4, 4]


def test_caracteres_da_sintese_ignoram_marcas_de_pausa():
    texto = 'Oi, <break time="1.0s" /> mundo.'
    inicios = [i * 0.1 for i in range(len(texto))]
    bloco = {
        "characters": list(texto),
        "character_start_times_seconds": inicios,
        "character_end_times_seconds": [i + 0.1 for i in inicios],
    }
    n = tempo.interpretar({"audio_base64": "x", "alignment": bloco})
    assert [p.texto for p in n.palavras] == ["Oi,", "mundo."]
    assert n.palavras[0].inicio == 0.0 and n.palavras[0].fim == pytest.approx(0.3)
    assert n.palavras[1].inicio == pytest.approx(texto.index("m", 20) * 0.1)
    assert n.origem == "síntese" and n.real


def test_caracteres_com_listas_desiguais_sao_recusados():
    with pytest.raises(tempo.ErroDeTempo):
        tempo.interpretar({"characters": ["a"], "character_start_times_seconds": [], "character_end_times_seconds": [0.1]})


def test_whisperx_sem_tempo_no_numero_e_encaixado():
    n = tempo.interpretar(
        {
            "word_segments": [
                {"word": "Em", "start": 1.0, "end": 1.2, "score": 0.9},
                {"word": "1994"},
                {"word": "aconteceu.", "start": 2.6, "end": 3.1, "score": 0.8},
            ]
        }
    )
    assert n.palavras[1].inicio == pytest.approx(1.2) and n.palavras[1].fim == pytest.approx(2.6)
    assert n.palavras[1].confianca == 0.5 and n.avisos


def test_faster_whisper_e_alinhamento_forcado():
    n = tempo.interpretar({"segments": [{"words": [{"word": " Oi", "start": 0, "end": 0.4, "probability": 0.7}]}]})
    assert (n.palavras[0].texto, n.palavras[0].confianca) == ("Oi", 0.7)
    n = tempo.interpretar({"loss": 0.1, "characters": [], "words": [{"text": "Oi", "start": 0, "end": 0.4, "loss": 0.1}]})
    assert n.origem == "alinhamento forçado"


@pytest.mark.parametrize("cabecalho,sep", [("", ","), ("WEBVTT\n\n", ".")])
def test_legenda(tmp_path, cabecalho, sep):
    f = tmp_path / "ção.srt"
    f.write_text(
        f"{cabecalho}1\n00:00:01{sep}000 --> 00:00:03{sep}000\nUma <i>frase</i> aqui.\n\n"
        f"2\n00:01:00{sep}500 --> 00:01:02{sep}000\nOutra.\n",
        encoding="utf-8",
    )
    n = tempo.carregar(f)
    assert n.texto == "Uma frase aqui. Outra."
    assert n.palavras[0].inicio == 1.0 and n.palavras[2].fim == pytest.approx(3.0)
    assert n.palavras[3].inicio == 60.5 and n.avisos


def test_arquivo_desconhecido_explica_o_erro(tmp_path):
    f = tmp_path / "x.json"
    f.write_text('{"nada": 1}', encoding="utf-8")
    with pytest.raises(tempo.ErroDeTempo, match="não reconhecido"):
        tempo.carregar(f)
    f.write_text("isto não é json", encoding="utf-8")
    with pytest.raises(tempo.ErroDeTempo, match="não é JSON"):
        tempo.carregar(f)


def test_vai_e_volta_em_json():
    n = tempo.estimar(ROTEIRO)
    assert not n.real
    m = tempo.interpretar(json.loads(json.dumps(n.para_json())))
    assert m.texto == n.texto and m.origem == "estimado" and m.duracao == pytest.approx(n.duracao, abs=0.001)


def test_casar_roteiro_mede_a_cobertura():
    ouvido = tempo.interpretar(
        [{"word": w, "start": i, "end": i + 0.8} for i, w in enumerate("o navio saiu do porto numa manha de chuvas".split())]
    )
    n, cobertura = tempo.casar_roteiro("O navio saiu do porto, numa manhã de chuva.", ouvido)
    assert [p.texto for p in n.palavras][4] == "porto," and n.palavras[4].inicio == 4
    assert cobertura == pytest.approx(8 / 9) and n.avisos
    with pytest.raises(tempo.ErroDeTempo, match="nenhuma palavra"):
        tempo.casar_roteiro("Texto completamente diferente", tempo.interpretar([{"word": "xis", "start": 0, "end": 1}]))


def test_juntar_blocos_usa_a_duracao_real():
    a = tempo.Narracao([tempo.Palavra("um", 0, 0.5)], 0.5, "síntese")
    n = tempo.juntar([(a, 1.25), (a, 1.0)])
    assert [p.inicio for p in n.palavras] == [0, 1.25] and n.duracao == 2.25
    with pytest.raises(tempo.ErroDeTempo, match="passam da duração"):
        tempo.juntar([(a, 0.1)])


def test_pausas_de_um_audio_conhecido():
    rng = np.random.default_rng(1)
    audio = 0.1 * rng.standard_normal(4 * TAXA)
    audio[TAXA : int(1.5 * TAXA)] = 0
    audio[int(3 * TAXA) : int(3.3 * TAXA)] = 0
    achadas = tempo.pausas(audio.astype(np.float32))
    assert np.allclose(achadas, [(1.0, 1.5), (3.0, 3.3)], atol=0.03)


@pytest.mark.parametrize("semente", range(4))
def test_alinhamento_por_pausas_acerta_as_frases(semente):
    audio, verdade = fala_sintetica(ROTEIRO, semente)
    n = tempo.por_pausas(ROTEIRO, audio)
    assert len(n.palavras) == len(verdade)
    inicios = [abs(n.palavras[a].inicio - verdade[a][0]) for a, _ in tempo.frases(n)]
    assert np.median(inicios) < 0.05 and max(inicios) < 0.6
    erro = [abs(p.inicio - v[0]) for p, v in zip(n.palavras, verdade)]
    assert np.percentile(erro, 90) < 0.6
    tempos = [t for p in n.palavras for t in (p.inicio, p.fim)]
    assert all(b >= a - 1e-6 for a, b in zip(tempos, tempos[1:]))


def test_por_pausas_avisa_quando_o_audio_nao_tem_as_pausas_do_roteiro():
    audio = (0.1 * np.random.default_rng(0).standard_normal(20 * TAXA)).astype(np.float32)
    n = tempo.por_pausas(ROTEIRO, audio)
    assert any("confira" in a for a in n.avisos)


def test_localizar_ignora_acento_e_pontuacao_e_respeita_a_posicao():
    n = tempo.estimar("O sino tocou. Depois, o sino parou.")
    assert tempo.localizar(n, "o SINO") == (0, 2)
    assert tempo.localizar(n, "o sino", apos=2) == (4, 6)
    with pytest.raises(tempo.ErroDeTempo, match="não encontrado"):
        tempo.localizar(n, "a lanterna")
