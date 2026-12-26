"""Montagem e conferência do arquivo pronto. Vídeo pequeno e curto, para rodar em segundos."""

import json
import os
import shutil
import subprocess
import wave

import cv2
import numpy as np
import pytest

from hqaberta import conferencia, imagem, render
from hqaberta.camera import planejar
from hqaberta.decupagem import sincronizar, usar_quadro
from hqaberta.render import ErroDeMontagem, Trava, montar

pytestmark = pytest.mark.skipif(not render.disponivel(), reason="precisa do ffmpeg")


@pytest.fixture(autouse=True)
def trava_propria(tmp_path, monkeypatch):
    """A trava é do computador inteiro: o teste usa outra, para não disputar com uma montagem de verdade."""
    monkeypatch.setattr(render.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(render, "_outro_ffmpeg", lambda: False)


def regras(achados, nivel="erro"):
    return {a.regra for a in achados if a.nivel == nivel}


def com_voz(p, segundos_a_mais: float = 0.0):
    """Tom contínuo com pausas entre as frases, no lugar da narração."""
    n = p.tempos
    taxa = 48000
    som = np.zeros(int((n.duracao + segundos_a_mais) * taxa), np.float32)
    for x in n.palavras:
        a, b = int(x.inicio * taxa), int(x.fim * taxa)
        som[a:b] = 0.2 * np.sin(2 * np.pi * 220 * np.arange(b - a) / taxa) * np.hanning(b - a)
    with wave.open(str(p.pasta / "voz.wav"), "wb") as w:
        w.setparams((1, 2, taxa, 0, "NONE", ""))
        w.writeframes((som * 32767).astype("<i2").tobytes())
    p.audio, n.fonte = "voz.wav", "elevenlabs"
    p.narracao = n.para_json()
    sincronizar(p)
    p.salvar()
    return p


@pytest.fixture
def curto(projeto, biblioteca):
    """Só as três primeiras cenas."""
    n = projeto.tempos
    fim = projeto.cenas[2].palavras[1]
    n.duracao, n.palavras = projeto.cenas[2].termino, n.palavras[:fim]
    projeto.narracao, projeto.cenas = n.para_json(), projeto.cenas[:3]
    return com_voz(projeto)


def test_video_sai_com_a_duracao_exata_e_passa_na_conferencia(curto, biblioteca):
    biblioteca.autorizar("7", "confirmada", "Desenho feito para o teste")
    video = montar(curto, qualidade="previa", processos=1)
    m = conferencia.medidas_do_arquivo(video)
    assert m["video"]["fotogramas"] == round(curto.tempos.duracao * 10)
    assert m["audio"]["canais"] == 2 and m["video"]["cor"] == "bt709"
    achados = conferencia.conferir_arquivo(curto, biblioteca, video)
    assert not regras(achados), [str(a) for a in achados]
    r = conferencia.registrar(curto, biblioteca, video, False)
    assert json.loads(video.with_suffix(".json").read_text(encoding="utf-8"))["conferencia"] == r
    assert imagem.ler(video.with_name(video.stem + "_folha.jpg")).shape[1] > 900


def test_versao_pronta_nunca_e_sobrescrita(curto):
    a = montar(curto, qualidade="previa", processos=1)
    antes = a.read_bytes()
    b = montar(curto, qualidade="previa", processos=1)
    assert a.name.endswith("_v001_previa.mp4") and b.name.endswith("_v002_previa.mp4") and a.read_bytes() == antes


def test_trocar_uma_imagem_refaz_so_o_que_mudou(curto, biblioteca):
    montar(curto, qualidade="previa", processos=1)
    pasta = curto.pasta / "cache" / "segmentos"
    antes = {p.name for p in pasta.glob("*.mp4")}
    curto.cenas[2].enquadramento_final, curto.cenas[2].ajuste_manual = [0.7, 0.8, 0.9], True
    video = montar(curto, qualidade="previa", processos=1)
    novos = {p.name for p in pasta.glob("*.mp4")} - antes
    assert len(antes) == 3 and len(novos) == 1
    assert "imagem_diferente" not in regras(conferencia.conferir_arquivo(curto, biblioteca, video))
    usar_quadro(curto, curto.cenas[1], biblioteca, "7/p003/q5")
    video = montar(curto, qualidade="previa", processos=1)
    assert "imagem_diferente" not in regras(conferencia.conferir_arquivo(curto, biblioteca, video))


def test_montagem_final_recusa_pendencia_e_tempo_estimado(projeto):
    with pytest.raises(ErroDeMontagem, match="estimados"):
        montar(projeto, processos=1)
    com_voz(projeto)
    projeto.cenas[1].quadro = None
    with pytest.raises(ErroDeMontagem, match="c002"):
        montar(projeto, processos=1)
    assert not (projeto.pasta / "saida").exists()


def test_so_uma_montagem_por_vez(tmp_path, monkeypatch):
    with Trava():
        with pytest.raises(ErroDeMontagem, match="andamento"), Trava():
            pass
    (tmp_path / "hqaberta-montagem.lock").write_text("999999999")  # sobra de uma queda de energia
    monkeypatch.setattr(render, "_vivo", lambda pid: pid == os.getpid())
    with Trava():
        pass
    monkeypatch.setattr(render, "_outro_ffmpeg", lambda: True)
    with pytest.raises(ErroDeMontagem, match="ffmpeg"), Trava():
        pass
    assert not (tmp_path / "hqaberta-montagem.lock").exists()


def test_previa_tecnica_mostra_cartao_no_lugar_da_imagem_que_falta(curto, biblioteca):
    curto.cenas[1].quadro, curto.cenas[1].necessidade = None, "O sino do cais"
    video = montar(curto, qualidade="previa", tecnica=True, processos=1)
    achados = conferencia.conferir_arquivo(curto, biblioteca, video, tecnica=True)
    assert not regras(achados), [str(a) for a in achados]


def test_previa_de_uma_cena_leva_o_som_certo(curto):
    v = conferencia.medidas_do_arquivo(render.previa_da_cena(curto, "c002"))
    assert v["audio"] and abs(v["audio"]["duracao"] - v["video"]["duracao"]) < 0.12


# ------------------------------------------------------- defeito de propósito


def _remendar(video, *filtros):
    novo = video.with_name("defeito.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(video), *filtros, str(novo)], check=True)
    return novo


COR = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_range", "tv"]


def test_conferencia_pega_defeitos_no_arquivo(curto, biblioteca):
    video = montar(curto, qualidade="previa", processos=1)

    def achar(*filtros):
        return regras(conferencia.conferir_arquivo(curto, biblioteca, _remendar(video, *filtros)))

    assert "preto" in achar("-vf", "drawbox=c=black:t=fill:enable='between(t,2,3)'", *COR, "-c:a", "copy")
    assert "imagem_diferente" in achar("-vf", "hflip", *COR, "-c:a", "copy")
    assert "audio_ausente" in achar("-an", "-c:v", "copy")
    assert "duracao" in achar("-t", "6", "-c", "copy")
    mudo = conferencia.conferir_arquivo(
        curto, biblioteca, _remendar(video, "-c:v", "copy", "-af", "volume=0:enable='between(t,4,8)'")
    )
    assert "silencio" in regras(mudo, "aviso")


def test_imagem_deformada_e_acusada(curto, biblioteca):
    video = montar(curto, qualidade="previa", processos=1)
    ruim = _remendar(video, "-vf", "crop=iw*0.7:ih,scale=iw/0.7:ih,setsar=1", *COR, "-c:a", "copy")
    assert "imagem_diferente" in regras(conferencia.conferir_arquivo(curto, biblioteca, ruim))


def test_arquivo_corrompido_ou_ausente(curto, biblioteca, tmp_path):
    (tmp_path / "x.mp4").write_bytes(b"nao e video")
    assert regras(conferencia.conferir_arquivo(curto, biblioteca, tmp_path / "x.mp4")) == {"arquivo"}
    assert regras(conferencia.conferir_arquivo(curto, biblioteca, tmp_path / "nada.mp4")) == {"arquivo"}


# ------------------------------------------------------------------- plano


def test_plano_acusa_revista_errada_falta_de_imagem_e_repeticao(projeto, biblioteca, arquivo_cbz, falso_ocr):
    limpo = conferencia.conferir_plano(projeto, biblioteca)
    assert regras(limpo) == {"autorizacao"}, [str(a) for a in limpo]
    biblioteca.importar(arquivo_cbz, "O Farol", "8", processos=1)
    projeto.cenas[0].quadro = "8/p002/q1"  # imagem de outra edição, posta por fora do sistema
    projeto.cenas[1].quadro = None
    usar_quadro(projeto, projeto.cenas[2], biblioteca, "7/p003/q4")  # mostra o nome antes da hora
    projeto.cenas[2].revelacao = False
    projeto.cenas[3].situacao = "reprovada"
    achados = conferencia.conferir_plano(projeto, biblioteca)
    assert {"outra_revista", "imagem_pendente", "reprovada"} <= regras(achados)
    assert {"repeticao"} <= regras(achados, "aviso")


def test_plano_acusa_cena_curta_e_pagina_alterada(projeto, biblioteca):
    projeto.cenas[1].ajuste_inicio = 1.4
    n = projeto.tempos
    for i, x in enumerate(n.palavras):
        n.palavras[i] = type(x)(x.texto, 0.5 * x.inicio, 0.5 * x.fim)
    n.duracao *= 0.5
    projeto.narracao = n.para_json()
    arquivo = biblioteca.pasta / biblioteca.pagina("7/p002")["arquivo"]
    arquivo.write_bytes(arquivo.read_bytes() + b"x")
    os.utime(arquivo, (1, 1))
    assert {"duracao_minima", "arquivo_da_pagina"} <= regras(conferencia.conferir_plano(projeto, biblioteca))


def test_zoom_exagerado_feito_a_mao_vira_aviso(projeto, biblioteca):
    c = projeto.cenas[0]
    c.enquadramento_inicial, c.enquadramento_final, c.ajuste_manual = [0.4, 0.15, 0.2], [0.4, 0.15, 0.2], True
    achados = conferencia.conferir_plano(projeto, biblioteca)
    assert {"zoom", "quadro_inteiro"} <= {a.regra for a in achados if a.cena == "c001"}


# ------------------------------------------------------------------ desenho


def test_fotograma_mantem_proporcao_e_cor(projeto, biblioteca):
    """Um quadrado na página continua quadrado na tela, com a mesma cor."""
    pagina = np.full((1500, 1000, 3), 60, np.uint8)
    pagina[600:800, 400:600] = (30, 60, 220)
    fundo = np.zeros((360, 640, 3), np.uint8)
    img = render.desenhar(render.piramide(pagina), render.Vista(0.5, 700 / 1500, 0.8), 1.5, 640, 360, fundo)
    vermelho = np.abs(img.astype(int) - (30, 60, 220)).max(axis=2) < 25
    ys, xs = np.nonzero(vermelho)
    assert abs((xs.max() - xs.min()) - (ys.max() - ys.min())) <= 2
    assert np.abs(img[180, 320].astype(int) - (30, 60, 220)).max() <= 2


def test_cor_do_arquivo_e_a_da_pagina(tmp_path):
    """O vermelho não pode mudar de tom entre a revista e o vídeo."""
    for cor in ((30, 30, 215), (40, 200, 60), (210, 90, 30)):
        img = np.full((180, 320, 3), cor, np.uint8)
        render._codificar(iter([img] * 5), tmp_path / "x.mp4", 320, 180, 10, render.QUALIDADES["final"], 1)
        (lido,) = conferencia._fotogramas(tmp_path / "x.mp4", [2], 320, 180)
        assert np.abs(lido[90, 160].astype(int) - cor).max() <= 4, (cor, lido[90, 160])


def test_regiao_secreta_fica_irreconhecivel():
    rng = np.random.default_rng(3)
    pagina = cv2.resize(rng.integers(0, 255, (60, 40, 3)).astype(np.uint8), (800, 1200), interpolation=cv2.INTER_CUBIC)
    caixa = ((0.5, 0.5), (0.9, 0.5), (0.9, 0.9), (0.5, 0.9))
    folha = render.Folha("x", ((0.05, 0.05), (0.45, 0.05), (0.45, 0.45), (0.05, 0.45)), (caixa,))
    img = render.compor_folha(pagina, folha)
    antes, depois = (cv2.cvtColor(x[620:1060, 420:700], cv2.COLOR_BGR2GRAY).astype(float) for x in (pagina, img))
    assert depois.std() < 0.2 * antes.std()
    assert np.array_equal(img[200:400, 100:300], pagina[200:400, 100:300])  # o quadro ativo não é tocado


def test_vertical_para_shorts(projeto, biblioteca):
    projeto.video = {"largura": 360, "altura": 640, "fps": 10, "minimo_quadro": 0.40, "minimo_interesse": 0.32}
    planejar(projeto, biblioteca)
    img = render.fotograma_em(projeto, biblioteca, 1.0, 360)
    assert img.shape == (640, 360, 3) and img.std() > 10


def test_disponivel():
    assert render.disponivel() == bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
