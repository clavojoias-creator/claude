"""Linha de comando. Cada passo do fluxo é um comando, e todos podem ser repetidos sem perder nada.

python -m hqaberta verificar
python -m hqaberta ler PASTA revista.pdf --revista "Nome" --numero 12
python -m hqaberta fichas PASTA 12            (e depois: --importar fichas.json --por "Quem leu")
python -m hqaberta narracao PASTA --roteiro roteiro.txt --audio voz.mp3 --tempos voz.json
python -m hqaberta sugerir PASTA
python -m hqaberta planos PASTA lista.txt --tempos tempos.json --saida planos.json
python -m hqaberta painel PASTA
python -m hqaberta montar PASTA [--final]
python -m hqaberta esteira novo|ver|abrir|rodar... PASTA      (o vídeo inteiro, com vários agentes ao mesmo tempo)
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import webbrowser
from pathlib import Path

from . import __version__, camera, conferencia, decupagem, esteira, exportar, render, tempo
from .biblioteca import AUTORIZACOES, Biblioteca, ErroDeBiblioteca, id_da_edicao
from .decupagem import ErroDeDecupagem, Projeto
from .leitura import fichas, fontes, ocr
from .leitura.fontes import ErroDeLeitura
from .leitura.ocr import IDIOMAS

ERROS = (
    ErroDeBiblioteca, ErroDeDecupagem, ErroDeLeitura, exportar.ErroDeLista, fichas.ErroDeFicha, tempo.ErroDeTempo,
    render.ErroDeMontagem,
)  # fmt: skip


def _abrir(pasta: str) -> tuple[Projeto, Biblioteca]:
    if not (Path(pasta) / "projeto.json").exists():
        raise ErroDeDecupagem(f'Não há projeto em {pasta}. Comece com: python -m hqaberta novo {pasta} --titulo "..."')
    p = Projeto.abrir(pasta)
    return p, Biblioteca(p.pasta / p.biblioteca)


def _barra(feito: int, total: int) -> None:
    if total and sys.stdout.isatty():
        print(f"\r  {feito} de {total}", end="" if feito < total else "\n", flush=True)


def novo(a) -> None:
    pasta = Path(a.pasta)
    if (pasta / "projeto.json").exists():
        raise ErroDeDecupagem("Já existe um projeto nesta pasta. Nada foi alterado.")
    video = {"largura": 1080, "altura": 1920, "fps": 30, "minimo_quadro": 0.40, "minimo_interesse": 0.32} if a.vertical else None
    edicoes = [id_da_edicao(x) for x in a.edicoes or []]
    p = Projeto(a.id or pasta.resolve().name, a.titulo, a.idioma, edicoes, bool(edicoes), creditos=a.creditos, pasta=pasta)
    if video:
        p.video = video
    p.salvar()
    print(f"Projeto criado em {pasta / 'projeto.json'}")


def ler(a) -> None:
    p, b = _abrir(a.pasta)
    with b:
        t, e = time.time(), id_da_edicao(a.numero)
        if p.lista_fechada and e not in p.edicoes and not a.incluir:
            aceitas = ", ".join(p.edicoes)
            raise ErroDeDecupagem(
                f"Este projeto só aceita as edições {aceitas}. A {e} não foi lida. Para aceitar, use --incluir."
            )
        b.importar(
            a.arquivo, a.revista, a.numero, arco=a.arco, idioma=a.idioma or p.idioma, direita_para_esquerda=a.manga,
            com_texto=not a.sem_texto, aparar=not a.sem_aparar, processos=a.processos, progresso=_barra,
        )  # fmt: skip
        r = b.resumo(e)
        print(f"{a.revista} #{a.numero}: {r['paginas']} páginas, {r['quadros']} quadros, {r['textos']} textos,"
              f" {r['a_revisar']} página(s) para conferir o recorte. {time.time() - t:.0f} s")  # fmt: skip
        if r["tarjas_retiradas"]:
            print(f"Tarjas brancas do conversor retiradas em {r['tarjas_retiradas']} página(s).")
        ampliacao = p.video["largura"] / r["largura"] if r["largura"] else 0
        if ampliacao > 1.4:
            print(
                f"Página com {r['largura']} px de largura: em largura cheia ela é ampliada {ampliacao:.1f}×".replace(".", ",")
                + ". Se tiver o arquivo original (CBR ou CBZ), ele fica mais nítido."
            )
        if e not in p.edicoes:
            p.edicoes.append(e)
        p.salvar("ler edição")
        if b.edicao(e)["autorizacao"] != "confirmada":
            print("Autorização de uso: não confirmada, até alguém registrar o fundamento.")
        repetidos = [x for x in b.parecidos(4) if x[0].split("/")[0] != x[1].split("/")[0] or x[2] <= 2]
        if repetidos:
            print(f"{len(repetidos)} par(es) de quadros quase iguais. O primeiro: {repetidos[0][0]} e {repetidos[0][1]}")


def fichas_(a) -> None:
    p, b = _abrir(a.pasta)
    with b:
        if a.importar:
            r = fichas.importar(b, a.importar, a.por or "")
            print(f"{r['descritos']} quadro(s) descritos. Sem descrição: {len(r['sem_descricao'])}")
        else:
            destino = Path(a.destino) if a.destino else p.pasta / "fichas" / a.edicao
            print(f"Fichas em {fichas.exportar(b, a.edicao, destino)}")


def paginas(a) -> None:
    """Classifica páginas: `--tipo anuncio 7 8 20-22`."""
    p, b = _abrir(a.pasta)
    with b:
        if not a.numeros:
            for x in b.paginas(a.edicao):
                n = len(b.quadros(pagina=x["id"]))
                marca = " | conferir recorte" if x["revisar"] else ""
                print(f"{x['numero']:3d}  {x['tipo']:14s} impressa {x['impressa'] or '-':4s} {n} quadro(s){marca}")
            return
        numeros: list[int] = []
        for t in a.numeros:
            de, _, ate = t.partition("-")
            numeros += range(int(de), int(ate or de) + 1)
        for n in numeros:
            impressa = str(n - a.impressa_desconto) if a.impressa_desconto is not None else None
            b.classificar(f"{a.edicao}/p{n:03d}", a.tipo, impressa)
        print(f"{len(numeros)} página(s) marcadas como {a.tipo}")


def autorizar(a) -> None:
    _, b = _abrir(a.pasta)
    with b:
        b.autorizar(a.edicao, a.situacao, a.fundamento)
        print(f"Edição {a.edicao}: {b.edicao(a.edicao)['autorizacao']}. {b.edicao(a.edicao)['fundamento']}")


def narracao(a) -> None:
    p, b = _abrir(a.pasta)
    b.fechar()
    roteiro = Path(a.roteiro).read_text(encoding="utf-8-sig")
    amostras = tempo.ler_audio(a.audio) if a.audio else None
    if a.tempos:
        n, cobertura = tempo.casar_roteiro(roteiro, tempo.carregar(a.tempos))
        print(f"Tempos de {Path(a.tempos).name}: {cobertura:.0%} das palavras do roteiro foram achadas.")
    elif a.audio:
        n = tempo.por_pausas(roteiro, amostras)
        print("Sem arquivo de tempos: usei as pausas do áudio. Confira a sincronia no painel.")
    else:
        n = tempo.estimar(roteiro)
        print("Sem áudio: tempos estimados. Serve para planejar, não para a montagem final.")
    if amostras is not None:
        dura = len(amostras) / 16000
        if n.palavras[-1].fim > dura + 1:
            raise tempo.ErroDeTempo(
                f"Os tempos vão até {n.palavras[-1].fim:.1f} s, mas o áudio tem {dura:.1f} s. Os dois são da mesma gravação?"
            )
        n.duracao = max(n.duracao, dura)
    aprovadas = [c.id for c in p.cenas if c.situacao == "aprovada"]
    if p.cenas and [tempo.chave(x.texto) for x in n.palavras] == [tempo.chave(x[0]) for x in p.narracao["palavras"]]:
        p.narracao = n.para_json()
        decupagem.sincronizar(p)
        print("Mesmo texto: as cenas e as imagens foram mantidas, só os tempos mudaram.")
    elif aprovadas and not a.refazer:
        raise ErroDeDecupagem(f"O texto mudou e há {len(aprovadas)} cena(s) aprovadas. Use --refazer para dividir de novo.")
    else:
        for c in p.cenas:
            c.situacao = "sugerida"
        p.narracao, p.roteiro = n.para_json(), roteiro
        decupagem.decupar(p)
    p.roteiro = roteiro
    if a.audio:
        destino = p.pasta / Path(a.audio).name
        if destino.resolve() != Path(a.audio).resolve():
            if destino.exists() and destino.read_bytes() != Path(a.audio).read_bytes():
                raise ErroDeDecupagem(f"Já existe outro {destino.name} no projeto. Renomeie o áudio novo.")
            shutil.copy2(a.audio, destino)
        p.audio = destino.name
    p.salvar("narração")
    print(f"{len(n.palavras)} palavras, {n.duracao:.1f} s, {len(p.cenas)} cenas.")


def sugerir(a) -> None:
    p, b = _abrir(a.pasta)
    with b:
        if a.escolhas:
            escolhas = json.loads(Path(a.escolhas).read_text(encoding="utf-8-sig"))
            print(f"{decupagem.importar_correspondencia(p, b, escolhas, a.por or 'arquivo de escolhas')} cena(s) preenchidas.")
        else:
            print(f"{decupagem.sugerir(p, b, refazer=a.refazer)} cena(s) com sugestão. Todas pedem conferência.")
        camera.planejar(p, b)
        p.salvar("sugerir imagens")
        print(f"Cobertura visual: {p.cobertura():.0%}. Sem imagem: {len(p.pendencias())}")


def planos(a) -> None:
    """Lista de escolhas -> janelas de câmera, para um motor de vídeo que já existe."""
    destino = Path(a.saida)
    if destino.exists() and not a.refazer:
        raise exportar.ErroDeLista(f"{destino} já existe e nada foi alterado. Use --refazer para trocar.")
    escolhas = exportar.ler_lista(Path(a.lista).read_text(encoding="utf-8-sig"))
    if not escolhas:
        raise exportar.ErroDeLista("a lista está vazia")
    falas, total = exportar.ler_falas(Path(a.tempos).read_text(encoding="utf-8-sig"))
    with _abrir(a.pasta)[1] as b:
        prontos = exportar.planejar(b, escolhas, falas, total)
    destino.write_text(json.dumps(prontos, ensure_ascii=False, indent=1), encoding="utf-8")
    for x in exportar.avisos(prontos):
        print(f"  {x}")
    paginas = len({x["id_pagina"] for x in prontos})
    print(f"{len(prontos)} imagens de {paginas} página(s), {total / len(prontos):.1f} s em média: {destino}")


def painel(a) -> None:
    from .painel import servidor

    s = servidor.criar(a.pasta, a.porta)
    endereco = f"http://127.0.0.1:{s.server_address[1]}/"
    print(f"Painel aberto em {endereco}\nEle só responde neste computador. Feche com Ctrl+C.")
    if not a.sem_navegador:
        webbrowser.open(endereco)
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        print("\nPainel fechado.")


def montar(a) -> None:
    p, b = _abrir(a.pasta)
    with b:
        plano = conferencia.conferir_plano(p, b)
        impede = conferencia.impedimentos(plano)
        if a.final and impede:
            print("\n".join(str(x) for x in impede[:12]))
            raise render.ErroDeMontagem(f"Montagem final recusada: {len(impede)} erro(s) para resolver.")
        p.salvar("planejar câmera")
        t = time.time()
        destino = render.montar(
            p, qualidade="final" if a.final else "previa", tecnica=a.tecnica, processos=a.processos, progresso=_barra
        )
        print(f"{destino} em {time.time() - t:.0f} s. Conferindo o arquivo…")
        _mostrar(conferencia.registrar(p, b, destino, a.tecnica))
        print(f"Folha visual: {destino.with_name(destino.stem + '_folha.jpg')}\nAssista antes de aprovar.")


def conferir(a) -> None:
    p, b = _abrir(a.pasta)
    with b:
        if a.video:
            _mostrar(conferencia.registrar(p, b, Path(a.video), "_previa" in Path(a.video).name and a.tecnica))
        else:
            _mostrar(conferencia.relatorio(conferencia.conferir_plano(p, b)))


def verificar(a) -> None:
    """O que este computador tem e o que falta para cada parte."""
    itens = [("ffmpeg e ffprobe", render.disponivel(), "sem eles não há montagem nem leitura do áudio")]
    itens.append(("RapidOCR", "rapidocr" in ocr.motores(), "sem ele muito balão sobre arte escura passa batido"))
    for sigla, codigo in IDIOMAS.items():
        itens.append(
            (f"Tesseract em {sigla}", "tesseract" in ocr.motores(sigla), f"sem {codigo}.traineddata a acentuação sai errada")
        )
    itens.append(("Abrir CBR", fontes.abre_rar(), "instale o 7-Zip ou converta para CBZ; PDF e CBZ não precisam disso"))
    for nome, tem, falta in itens:
        print(f"  {'ok   ' if tem else 'FALTA'}  {nome}{'' if tem else ': ' + falta}")
    if not itens[0][1]:
        raise render.ErroDeMontagem("Falta o ffmpeg.")


def _mostrar(r: dict) -> None:
    for x in sorted(r["achados"], key=lambda x: x["nivel"] != "erro"):
        print(f"  [{x['nivel']}] {x['cena'] + ': ' if x['cena'] else ''}{x['detalhe']}")
    print(f"{r['erros']} erro(s), {r['avisos']} aviso(s).")


def _argumentos() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("hqaberta", description="Lê a revista, liga cada fala a um quadro e monta o vídeo.")
    p.add_argument("--version", action="version", version=__version__)
    s = p.add_subparsers(dest="comando", required=True, metavar="comando")

    def cmd(nome, funcao, ajuda):
        x = s.add_parser(nome, help=ajuda, description=ajuda)
        x.set_defaults(funcao=funcao)
        x.add_argument("pasta", help="pasta do projeto")
        return x

    x = s.add_parser("verificar", help="Mostra o que está instalado e o que falta neste computador")
    x.set_defaults(funcao=verificar)
    s.add_parser("esteira", help="Organiza as frentes do vídeo entre vários agentes. Veja: esteira --help")
    x = cmd("novo", novo, "Cria um projeto vazio")
    x.add_argument("--titulo", required=True)
    x.add_argument("--id")
    x.add_argument("--idioma", default="pt", choices=sorted(IDIOMAS))
    x.add_argument("--edicoes", nargs="*", help="únicas edições aceitas neste projeto; sem isso, valem as que forem lidas")
    x.add_argument("--creditos", default="")
    x.add_argument("--vertical", action="store_true", help="vídeo 1080×1920")
    x = cmd("ler", ler, "Lê uma edição: páginas, quadros, balões e falas")
    x.add_argument("arquivo", help="PDF, CBZ, CBR ou pasta de imagens")
    x.add_argument("--revista", required=True)
    x.add_argument("--numero", required=True)
    x.add_argument("--arco", default="")
    x.add_argument("--idioma", choices=sorted(IDIOMAS), help="idioma dos balões")
    x.add_argument("--manga", action="store_true", help="leitura da direita para a esquerda")
    x.add_argument("--sem-texto", action="store_true", help="não lê os balões (mais rápido)")
    x.add_argument("--sem-aparar", action="store_true", help="mantém as tarjas brancas postas pelo conversor de PDF")
    x.add_argument("--incluir", action="store_true", help="aceita uma edição fora da lista declarada no projeto")
    x.add_argument("--processos", type=int)
    x = cmd("paginas", paginas, "Lista ou classifica páginas (capa, historia, anuncio, creditos, outro)")
    x.add_argument("edicao")
    x.add_argument("numeros", nargs="*", help="ex.: 7 8 20-22")
    x.add_argument("--tipo", default="historia")
    x.add_argument("--impressa-desconto", type=int, help="página impressa = página do arquivo menos este número")
    x = cmd("fichas", fichas_, "Gera as fichas para descrever os quadros, ou importa as preenchidas")
    x.add_argument("edicao", nargs="?", default="")
    x.add_argument("--destino")
    x.add_argument("--importar", metavar="fichas.json")
    x.add_argument("--por", help="quem olhou as páginas e descreveu")
    x = cmd("autorizar", autorizar, "Registra a situação da autorização de uso de uma edição")
    x.add_argument("edicao")
    x.add_argument("situacao", choices=AUTORIZACOES)
    x.add_argument("--fundamento", default="")
    x = cmd("narracao", narracao, "Liga roteiro, áudio e tempos, e divide a narração em cenas")
    x.add_argument("--roteiro", required=True)
    x.add_argument("--audio")
    x.add_argument("--tempos", help="JSON do ElevenLabs ou do WhisperX, SRT ou VTT")
    x.add_argument("--refazer", action="store_true", help="refaz a divisão mesmo com cenas aprovadas")
    x = cmd("sugerir", sugerir, "Sugere um quadro para cada fala, ou aplica escolhas prontas")
    x.add_argument("--refazer", action="store_true", help="refaz também as sugestões já feitas (nunca as aprovadas)")
    x.add_argument("--escolhas", metavar="escolhas.json")
    x.add_argument("--por")
    x = cmd("planos", planos, "Transforma uma lista de escolhas em planos de câmera para outro motor de vídeo")
    x.add_argument("lista", help="uma imagem por linha: fala, palavra que chama, edição:página:quadros")
    x.add_argument("--tempos", required=True, help="JSON com as falas e o segundo de cada palavra")
    x.add_argument("--saida", required=True, metavar="planos.json")
    x.add_argument("--refazer", action="store_true", help="troca o arquivo de saída que já existe")
    x = cmd("painel", painel, "Abre o painel de decupagem neste computador")
    x.add_argument("--porta", type=int, default=8770)
    x.add_argument("--sem-navegador", action="store_true")
    x = cmd("montar", montar, "Monta uma versão nova do vídeo e confere o arquivo")
    x.add_argument("--final", action="store_true", help="qualidade máxima; recusa se houver erro no plano")
    x.add_argument("--tecnica", action="store_true", help="com a fala e a origem de cada imagem embaixo")
    x.add_argument("--processos", type=int, default=2)
    x = cmd("conferir", conferir, "Confere o plano ou um vídeo pronto")
    x.add_argument("--video")
    x.add_argument("--tecnica", action="store_true", help="o vídeo é uma prévia técnica")
    return p


def main(argumentos: list[str] | None = None) -> int:
    argumentos = sys.argv[1:] if argumentos is None else argumentos
    if argumentos[:1] == ["esteira"]:
        return esteira.main(argumentos[1:])
    for saida in (sys.stdout, sys.stderr):
        # O terminal do Windows nem sempre é UTF-8, e um acento não pode derrubar o comando.
        if hasattr(saida, "reconfigure"):
            saida.reconfigure(encoding="utf-8", errors="replace")
    a = _argumentos().parse_args(argumentos)
    try:
        a.funcao(a)
    except (*ERROS, FileNotFoundError, PermissionError) as e:
        print(f"Erro: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
