"""Servidor do painel: só responde a este computador e só entrega arquivos do projeto.

Usa a biblioteca padrão. Cada mudança grava uma versão do projeto, então dá para voltar.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import sys
import threading
import traceback
from dataclasses import asdict
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import cv2

from .. import camera, conferencia, decupagem, imagem, render
from ..arquivo import trocar
from ..biblioteca import Biblioteca, ErroDeBiblioteca
from ..decupagem import MOVIMENTOS, TRANSICOES, Cena, ErroDeDecupagem, Projeto

PAGINA = Path(__file__).with_name("painel.html")
LADO_DA_MINIATURA = 480
TIPOS = {".mp4": "video/mp4", ".jpg": "image/jpeg", ".mp3": "audio/mpeg", ".wav": "audio/wav", ".m4a": "audio/mp4", ".ogg": "audio/ogg",
         ".flac": "audio/flac"}  # fmt: skip


NOMES = {
    "aprovar": "aprovar", "reprovar": "reprovar", "reabrir": "reabrir", "comentar": "comentar",
    "trocar_imagem": "trocar a imagem de", "enquadrar": "enquadrar", "automatico": "voltar ao automático",
    "camera": "mudar a câmera de", "corte": "mover o corte de", "dividir": "dividir", "ajustar_inicio": "acertar o início de",
}  # fmt: skip


class Pedido(ValueError):
    """Pedido inválido, com mensagem para a pessoa."""


class Painel:
    """Estado compartilhado entre as requisições. Tudo que lê ou muda o projeto passa pela trava."""

    def __init__(self, pasta: str | Path):
        self.trava = threading.RLock()
        self.projeto = Projeto.abrir(Path(pasta).resolve())
        self.biblioteca = Biblioteca(self.projeto.pasta / self.projeto.biblioteca)
        self.guardadas = self.projeto.pasta / "cache" / "painel"
        self.guardadas.mkdir(parents=True, exist_ok=True)
        self.pilha: list[str] = []
        """Estados anteriores desta sessão, para desfazer várias vezes seguidas."""
        self.andamento: dict = {"rodando": False, "etapa": "", "feito": 0, "total": 0, "erro": "", "arquivo": ""}
        self._recalcular()

    def _recalcular(self) -> None:
        p = self.projeto
        self.tomadas, self.pintor = [], None
        if p.cenas and p.narracao:
            decupagem.sincronizar(p)
            self.tomadas = camera.planejar(p, self.biblioteca)
            escala = LADO_DA_MINIATURA / max(p.video["largura"], p.video["altura"])
            self.pintor = render.Pintor(p, self.biblioteca, self.tomadas, escala, False)

    # ------------------------------------------------------------- leitura

    def estado(self) -> dict:
        with self.trava:
            p = self.projeto
            achados = conferencia.conferir_plano(p, self.biblioteca) if self.tomadas else []
            cenas = []
            for i, c in enumerate(p.cenas):
                d = asdict(c)
                d["marca"] = self._marca(i)
                d["avisos"] = [asdict(a) for a in achados if a.cena == c.id]
                cenas.append(d)
            return {
                "id": p.id, "titulo": p.titulo, "idioma": p.idioma, "situacao": p.situacao, "roteiro": p.roteiro,
                "duracao": p.tempos.duracao if p.narracao else 0, "tempo_real": bool(p.narracao) and p.tempos.real,
                "tem_audio": bool(p.audio), "video": p.video, "creditos": p.creditos, "cenas": cenas,
                "palavras": p.narracao["palavras"] if p.narracao else [],
                "cobertura": p.cobertura(), "pendentes": len(p.pendencias()),
                "aprovadas": sum(c.situacao == "aprovada" for c in p.cenas),
                "gerais": [asdict(a) for a in achados if not a.cena],
                "edicoes": [{k: e[k] for k in ("id", "revista", "numero", "arco", "autorizacao", "fundamento", "total")}
                            for e in self.biblioteca.edicoes() if not p.edicoes or e["id"] in p.edicoes],
                "videos": self.videos(), "versoes": p.versoes()[:40], "desfazer": len(self.pilha),
                "andamento": self.andamento,
            }  # fmt: skip

    def _pontas(self, i: int) -> tuple[float, float]:
        """Instantes das miniaturas: logo depois da transição de entrada e no fim da cena."""
        t = self.tomadas[i]
        return max(t.cena.inicio, t.entra + t.tempo_transicao) + 0.05, t.sai - 0.05

    def _marca(self, i: int) -> str:
        """Muda sempre que a imagem da cena muda, inclusive por causa das vizinhas."""
        if i >= len(self.tomadas):
            return "vazia"
        t = self.tomadas[i]
        c = t.cena
        dados = [render.VERSAO, [t.vista(x).lista() for x in self._pontas(i)], [f for _, f in t.folhas],
                 [self.biblioteca.pagina(f.pagina)["sha256"] for _, f in t.folhas], c.necessidade, c.acontecimento, c.origem]  # fmt: skip
        return hashlib.sha256(repr(dados).encode()).hexdigest()[:16]

    def _guardada(self, chave: str, fazer) -> bytes:
        """Imagem do cache em disco. A chave descreve o conteúdo, então nunca fica velha."""
        arquivo = self.guardadas / f"{chave}.jpg"
        if not arquivo.exists():
            parcial = arquivo.with_suffix(f".{threading.get_ident()}.tmp")
            parcial.write_bytes(imagem.codificar(fazer(), 86))
            trocar(parcial, arquivo)
        return arquivo.read_bytes()

    def miniatura(self, id_: str, ponta: str) -> bytes:
        with self.trava:
            i = self.projeto.cenas.index(self.projeto.cena(id_))
            quando = self._pontas(i)[ponta == "fim"]
            return self._guardada(f"cena-{ponta}-{self._marca(i)}", lambda: self.pintor.fotograma(i, quando))

    def pagina(self, pagina: str, lado: int) -> bytes:
        with self.trava:
            dados = self.biblioteca.pagina(pagina)
            arquivo = self.biblioteca.pasta / dados["arquivo"]
            return self._guardada(f"pagina-{lado}-{dados['sha256'][:20]}", lambda: imagem.limitar(imagem.ler(arquivo), lado)[0])

    def recorte(self, quadro: str) -> bytes:
        with self.trava:
            q = self.biblioteca.quadro(quadro)
            dados = self.biblioteca.pagina(q["pagina"])
            x, y, lw, lh = q["caixa"]

            def fazer():
                img = imagem.ler(self.biblioteca.pasta / dados["arquivo"])
                h, w = img.shape[:2]
                rec = img[int(max(y, 0) * h) : int((y + lh) * h) + 1, int(max(x, 0) * w) : int((x + lw) * w) + 1]
                e = min(1.0, 360 / rec.shape[1], 300 / rec.shape[0])
                return cv2.resize(rec, None, fx=e, fy=e, interpolation=cv2.INTER_AREA)

            lugar = hashlib.sha256(repr([dados["sha256"], q["caixa"]]).encode()).hexdigest()[:16]
            return self._guardada(f"quadro-{lugar}", fazer)

    def detalhe_da_pagina(self, pagina: str) -> dict:
        with self.trava:
            p = self.biblioteca.pagina(pagina)
            return {**p, "quadros": self.biblioteca.quadros(pagina=pagina), "textos": self.biblioteca.textos(pagina)}

    def paginas(self) -> list[dict]:
        with self.trava:
            existentes = [e["id"] for e in self.biblioteca.edicoes()]
            return [
                {k: p[k] for k in ("id", "edicao", "numero", "tipo", "impressa")}
                for e in existentes if not self.projeto.edicoes or e in self.projeto.edicoes
                for p in self.biblioteca.paginas(e)
            ]  # fmt: skip

    def buscar(self, texto: str) -> list[dict]:
        with self.trava:
            return [q for q, _ in self.biblioteca.buscar(texto, self.projeto.edicoes, 24)]

    # -------------------------------------------------------------- vídeos

    def videos(self) -> list[dict]:
        pasta = self.projeto.pasta / "saida"
        prontos = [v for v in pasta.glob("*.mp4") if ".parcial" not in v.name] if pasta.exists() else []
        agora = {c.id: _resumo(c) for c in self.projeto.cenas}
        lista = []
        for v in sorted(prontos, key=render.numero_da_versao, reverse=True):
            f = _ficha(v)
            antes = {c[0]: c[1:] for c in f.get("cenas", [])}
            lista.append({
                "nome": v.name, "quando": f.get("quando", ""), "final": f.get("qualidade") == "final" and not f.get("tecnica"),
                "tecnica": bool(f.get("tecnica")), "aprovacao": f.get("aprovacao"), "conferencia": f.get("conferencia"),
                "megabytes": round(v.stat().st_size / 1e6, 1), "cenas": {k: c[:2] for k, c in antes.items()},
                "mudaram": [k for k, c in agora.items() if antes.get(k) != c],
                "folha": (pasta / f"{v.stem}_folha.jpg").exists(),
            })  # fmt: skip
        return lista

    def _video(self, nome: str) -> Path:
        """O nome só vale se for de um arquivo que está mesmo na pasta: nunca vira caminho."""
        for v in (self.projeto.pasta / "saida").glob("*.mp4"):
            if v.name == nome:
                return v
        raise Pedido("Vídeo não encontrado")

    def comparar(self, a: str, b: str) -> list[dict]:
        antes, depois = ({c[0]: c[1:] for c in _ficha(self._video(x)).get("cenas", [])} for x in (a, b))
        saida = []
        for id_ in sorted({*antes, *depois}, key=lambda k: (depois.get(k) or antes[k])[0]):
            x, y = antes.get(id_), depois.get(id_)
            if x == y:
                continue
            if not x or not y:
                o_que = ["só existe em um dos dois"]
            else:
                o_que = [
                    n
                    for n, mudou in (("imagem", x[2] != y[2]), ("enquadramento", x[3:] != y[3:]), ("tempo", x[:2] != y[:2]))
                    if mudou
                ]
            saida.append({"id": id_, "a": x and x[0], "b": y and y[0], "mudou": o_que})
        return saida

    def julgar_video(self, nome: str, situacao: str, comentario: str) -> None:
        with self.trava:
            video = self._video(nome)
            f = _ficha(video)
            if situacao == "aprovado":
                if f.get("qualidade") != "final" or f.get("tecnica"):
                    raise Pedido("Isto é uma prévia. Só a montagem final pode ser aprovada.")
                usadas = sorted({c[3].split("/")[0] for c in f["cenas"] if c[3]})
                faltam = [e for e in usadas if self.biblioteca.edicao(e)["autorizacao"] != "confirmada"]
                if faltam:
                    raise Pedido(f"Falta registrar o fundamento da autorização de uso da edição {', '.join(faltam)}.")
            elif situacao != "reprovado":
                raise Pedido("Situação desconhecida")
            f["aprovacao"] = {
                "situacao": situacao,
                "quando": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "comentario": comentario[:600],
            }
            video.with_suffix(".json").write_text(json.dumps(f, ensure_ascii=False, indent=1), encoding="utf-8")

    def previa(self, id_: str) -> str:
        with self.trava:
            self.projeto.cena(id_)
            copia = copy.deepcopy(self.projeto)
        return render.previa_da_cena(copia, id_).name

    def montar(self, qualidade: str) -> None:
        if qualidade not in ("previa", "tecnica", "final"):
            raise Pedido("Qualidade desconhecida")
        with self.trava:
            if self.andamento["rodando"]:
                raise Pedido("Já existe uma montagem em andamento.")
            if qualidade == "final":
                if motivo := render.recusa_final(self.projeto):
                    raise Pedido(motivo)
                impede = conferencia.impedimentos(conferencia.conferir_plano(self.projeto, self.biblioteca))
                if impede:
                    raise Pedido(f"Montagem final recusada, {len(impede)} erro(s) para resolver. O primeiro: {impede[0]}")
            self.andamento = {"rodando": True, "etapa": "Montando", "feito": 0, "total": 0, "erro": "", "arquivo": ""}
            copia = copy.deepcopy(self.projeto)
        threading.Thread(target=self._montar, args=(copia, qualidade), daemon=True).start()

    def _montar(self, projeto: Projeto, qualidade: str) -> None:
        tecnica = qualidade == "tecnica"
        try:
            destino = render.montar(
                projeto,
                qualidade="final" if qualidade == "final" else "previa",
                tecnica=tecnica,
                progresso=lambda feito, total: self.andamento.update(feito=feito, total=total),
            )
            self.andamento.update(etapa="Conferindo o arquivo")
            with Biblioteca(projeto.pasta / projeto.biblioteca) as b:
                conferencia.registrar(projeto, b, destino, tecnica)
            self.andamento["arquivo"] = destino.name
        except Exception as e:  # o erro precisa chegar à tela, seja qual for
            traceback.print_exc()
            self.andamento["erro"] = str(e) or type(e).__name__
        finally:
            self.andamento["rodando"] = False

    def midia(self, tipo: str, nome: str) -> Path:
        """Só devolve arquivo que o projeto conhece."""
        p = self.projeto
        if tipo == "audio" and p.audio:
            return p.pasta / p.audio
        pasta = {"saida": p.pasta / "saida", "cena": p.pasta / "cache", "segmento": p.pasta / "cache" / "segmentos"}.get(tipo)
        for x in pasta.iterdir() if pasta and pasta.exists() else ():
            if x.name == nome and x.suffix in (".mp4", ".jpg"):
                return x
        raise Pedido("Arquivo não encontrado")

    # ------------------------------------------------------------ mudanças

    def mudar(self, id_: str, dados: dict) -> None:
        with self.trava:
            p, c, acao = self.projeto, self.projeto.cena(id_), str(dados.get("acao"))
            fazer = getattr(self, f"_acao_{acao}", None)
            if acao not in NOMES or fazer is None:
                raise Pedido(f"Ação desconhecida: {acao}")
            if c.situacao == "aprovada" and acao not in ("reprovar", "comentar", "reabrir"):
                raise Pedido("Esta cena já foi aprovada. Reabra antes de mudar.")
            antes = p.em_json()
            try:
                fazer(c, dados)
                if acao != "comentar":
                    p.situacao = "rascunho"
                self._recalcular()
            except Exception:
                # Pedido recusado no meio não pode deixar o projeto pela metade.
                self._voltar_ao(antes)
                raise
            self._gravar(f"{NOMES[acao]} {id_}", antes)
            self.pilha = [*self.pilha[-99:], antes]

    def _gravar(self, motivo: str, antes: str) -> None:
        """Se o disco recusar, a tela volta junto: o que se vê e o que está gravado nunca diferem."""
        try:
            self.projeto.salvar(motivo)
        except OSError:
            self._voltar_ao(antes)
            raise

    def desfazer(self) -> None:
        with self.trava:
            if not self.pilha:
                raise Pedido("Não há mudança desta sessão para desfazer. Versões antigas ficam em Vídeos e versões.")
            antes = self.projeto.em_json()
            self._voltar_ao(self.pilha[-1])
            self._gravar("desfazer", antes)
            self.pilha.pop()

    def _voltar_ao(self, texto: str) -> None:
        pasta = self.projeto.pasta
        self.projeto = Projeto.ler(texto, pasta)
        self._recalcular()

    def _acao_aprovar(self, c: Cena, _: dict) -> None:
        if not c.quadro:
            raise Pedido("Cena sem imagem não pode ser aprovada.")
        c.situacao, c.revisao_humana, c.motivos = "aprovada", False, []

    def _acao_reprovar(self, c: Cena, dados: dict) -> None:
        c.situacao, c.revisao_humana = "reprovada", True
        self._acao_comentar(c, dados)

    def _acao_reabrir(self, c: Cena, _: dict) -> None:
        c.situacao = "sugerida" if c.quadro else "pendente"

    def _acao_comentar(self, c: Cena, dados: dict) -> None:
        c.comentario = str(dados.get("comentario", ""))[:600]

    def _acao_trocar_imagem(self, c: Cena, dados: dict) -> None:
        decupagem.usar_quadro(self.projeto, c, self.biblioteca, str(dados.get("quadro")))
        c.extra["escolhido_por"] = "painel"

    def _acao_enquadrar(self, c: Cena, dados: dict) -> None:
        if not c.quadro:
            raise Pedido("Escolha a imagem antes do enquadramento.")
        ini, fim = _vista(dados.get("inicial")), _vista(dados.get("final"))
        c.enquadramento_inicial, c.enquadramento_final, c.ajuste_manual = ini, fim, True
        c.movimento = _nome_do_movimento(ini, fim)
        c.justificativa = str(dados.get("justificativa") or "Enquadramento definido no painel.")[:300]
        c.extra.pop("justificativa_automatica", None)
        self._tocada(c)

    def _acao_automatico(self, c: Cena, _: dict) -> None:
        c.ajuste_manual, c.justificativa, c.movimento_pedido = False, "", ""
        self._tocada(c)

    def _acao_camera(self, c: Cena, dados: dict) -> None:
        if "transicao" in dados:
            if dados["transicao"] not in ("", *TRANSICOES):
                raise Pedido("Transição desconhecida")
            c.extra.pop("transicao_manual", None)
            if dados["transicao"]:
                c.transicao, c.extra["transicao_manual"] = dados["transicao"], True
        if "palavra_movimento" in dados:
            c.palavra_movimento = str(dados["palavra_movimento"])[:60]
        if "regiao_interesse" in dados:
            c.regiao_interesse = _caixa(dados["regiao_interesse"]) if dados["regiao_interesse"] else None
            c.ajuste_manual = False
        if "movimento" in dados:
            if dados["movimento"] not in ("", *MOVIMENTOS):
                raise Pedido("Movimento desconhecido")
            if dados["movimento"] in ("aproximar", "afastar", "revelar") and not c.regiao_interesse:
                raise Pedido("Marque primeiro o ponto de interesse na página: é para ele que a câmera vai.")
            if dados["movimento"] == "entre_personagens" and c.quadro:
                rostos = [x for x in self.biblioteca.quadro(c.quadro)["interesse"] if x.get("tipo") == "rosto"]
                if len(rostos) < 2:
                    raise Pedido("Para ir de um personagem ao outro, a ficha do quadro precisa ter dois rostos marcados.")
            c.movimento_pedido, c.ajuste_manual = dados["movimento"], False
        if "justificativa" in dados:
            c.justificativa = str(dados["justificativa"])[:300]
            c.extra.pop("justificativa_automatica", None)
        self._tocada(c)

    def _acao_corte(self, c: Cena, dados: dict) -> None:
        decupagem.mover_corte(self.projeto, c.id, _inteiro(dados.get("palavra")))

    def _acao_dividir(self, c: Cena, dados: dict) -> None:
        decupagem.dividir(self.projeto, c.id, _inteiro(dados.get("palavra")))

    def _acao_ajustar_inicio(self, c: Cena, dados: dict) -> None:
        valor = dados.get("segundos")
        if not isinstance(valor, (int, float)) or isinstance(valor, bool) or abs(valor) > 1.5:
            raise Pedido("O acerto fino vai até 1,5 segundo. Para mais que isso, mude a palavra de início.")
        if self.projeto.cenas[0] is c:
            raise Pedido("A primeira cena começa sempre no início.")
        c.ajuste_inicio = round(float(valor), 2)

    def _tocada(self, c: Cena) -> None:
        if c.situacao == "reprovada":
            c.situacao = "sugerida"

    def aprovar_projeto(self) -> None:
        with self.trava:
            faltam = [c.id for c in self.projeto.cenas if c.situacao != "aprovada"]
            if faltam or not self.projeto.cenas:
                raise Pedido(f"Faltam {len(faltam)} cena(s) para aprovar: {', '.join(faltam[:8])}")
            antes = self.projeto.em_json()
            self.projeto.situacao = "aprovado"
            self._gravar("aprovar a decupagem", antes)
            self.pilha.append(antes)

    def restaurar(self, nome: str) -> None:
        with self.trava:
            if nome not in {v["nome"] for v in self.projeto.versoes()}:
                raise Pedido("Versão inexistente")
            texto, antes = (self.projeto.pasta / "versoes" / nome).read_text(encoding="utf-8"), self.projeto.em_json()
            self._voltar_ao(texto)
            self._gravar(f"voltar para {nome[:5]}", antes)
            self.pilha.append(antes)

    def autorizar(self, edicao: str, dados: dict) -> None:
        with self.trava:
            self.biblioteca.autorizar(edicao, str(dados.get("situacao")), str(dados.get("fundamento", ""))[:600])


def _resumo(c: Cena) -> list:
    """O que a montagem registra de cada cena, para saber se ela mudou depois."""
    return [c.inicio, c.termino, c.quadro, c.enquadramento_inicial, c.enquadramento_final]


def _ficha(video: Path) -> dict:
    ficha = video.with_suffix(".json")
    return json.loads(ficha.read_text(encoding="utf-8")) if ficha.exists() else {}


def _nome_do_movimento(ini: list[float], fim: list[float]) -> str:
    if fim[2] < ini[2] * 0.97:
        return "aproximar"
    if fim[2] > ini[2] * 1.03:
        return "afastar"
    dx, dy = abs(fim[0] - ini[0]), abs(fim[1] - ini[1])
    if max(dx, dy) < 0.02:
        return "parado"
    return "diagonal" if min(dx, dy) > 0.4 * max(dx, dy) else "pan_horizontal" if dx > dy else "pan_vertical"


def _inteiro(v) -> int:
    if not isinstance(v, int) or isinstance(v, bool):
        raise Pedido("Palavra inválida")
    return v


def _vista(v) -> list[float]:
    if not (isinstance(v, list) and len(v) == 3 and all(isinstance(x, (int, float)) for x in v)):
        raise Pedido("Enquadramento inválido")
    cx, cy, largura = map(float, v)
    if not (-0.2 <= cx <= 1.2 and -0.2 <= cy <= 1.2 and 0.15 <= largura <= 6):
        raise Pedido("Enquadramento fora da página")
    return [round(cx, 5), round(cy, 5), round(largura, 5)]


def _caixa(v) -> list[float]:
    if not (isinstance(v, list) and len(v) == 4 and all(isinstance(x, (int, float)) for x in v)):
        raise Pedido("Região inválida")
    x, y, w, h = (float(a) for a in v)
    if w <= 0.005 or h <= 0.005 or x < -0.01 or y < -0.01 or x + w > 1.01 or y + h > 1.01:
        raise Pedido("Região fora da página")
    return [round(a, 5) for a in (x, y, w, h)]


def _tratador(painel: Painel, porta: int):
    hosts = {f"127.0.0.1:{porta}", f"localhost:{porta}"}

    class Tratador(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def _permitido(self) -> bool:
            # Host conferido: outro site aberto no navegador não alcança o painel por apelido de DNS.
            return self.headers.get("Host", "") in hosts

        def _enviar(self, corpo: bytes, tipo: str, codigo: int = 200, guardar: bool = False) -> None:
            self.send_response(codigo)
            self.send_header("Content-Type", tipo)
            self.send_header("Content-Length", str(len(corpo)))
            self.send_header("Cache-Control", "private, max-age=86400" if guardar else "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            if tipo.startswith("text/html"):
                self.send_header(
                    "Content-Security-Policy",
                    "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; frame-ancestors 'none'",
                )
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(corpo)

        def _json(self, dados, codigo: int = 200) -> None:
            self._enviar(json.dumps(dados, ensure_ascii=False).encode(), "application/json; charset=utf-8", codigo)

        def _arquivo(self, caminho: Path) -> None:
            """Entrega vídeo e áudio com avanço (Range), senão o navegador não pula na linha do tempo."""
            total = caminho.stat().st_size
            de, ate, codigo = 0, total - 1, 200
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            if m and (m[1] or m[2]):
                de = int(m[1]) if m[1] else max(0, total - int(m[2]))
                ate = min(int(m[2]), total - 1) if m[1] and m[2] else total - 1
                codigo = 206
                if de > ate:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{total}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
            self.send_response(codigo)
            self.send_header("Content-Type", TIPOS.get(caminho.suffix.lower(), "application/octet-stream"))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(ate - de + 1))
            self.send_header("Cache-Control", "no-store")
            if codigo == 206:
                self.send_header("Content-Range", f"bytes {de}-{ate}/{total}")
            self.end_headers()
            if self.command == "HEAD":
                return
            with caminho.open("rb") as f:
                f.seek(de)
                falta = ate - de + 1
                while falta > 0 and (bloco := f.read(min(1 << 18, falta))):
                    self.wfile.write(bloco)
                    falta -= len(bloco)

        def _tratar(self, funcao) -> None:
            try:
                if not self._permitido():
                    self.close_connection = True
                    self._json({"erro": "Acesso só por este computador"}, 403)
                    return
                funcao()
            except ConnectionError:
                pass  # o navegador desistiu do arquivo no meio
            except (Pedido, ErroDeDecupagem, ErroDeBiblioteca, render.ErroDeMontagem, PermissionError) as e:
                self._json({"erro": str(e)}, 400)
            except Exception as e:
                traceback.print_exc()
                self._json({"erro": f"Erro interno: {e}"}, 500)

        def do_GET(self):
            self._tratar(self._ler)

        do_HEAD = do_GET

        def do_POST(self):
            self._tratar(self._mudar)

        def _ler(self) -> None:
            url = urlparse(self.path)
            partes = [unquote(x) for x in url.path.split("/") if x]
            consulta = {k: v[0] for k, v in parse_qs(url.query).items()}
            match partes:
                case []:
                    self._enviar(PAGINA.read_bytes(), "text/html; charset=utf-8")
                case ["api", "projeto"]:
                    self._json(painel.estado())
                case ["api", "andamento"]:
                    self._json(painel.andamento)
                case ["api", "paginas"]:
                    self._json(painel.paginas())
                case ["api", "buscar"]:
                    self._json(painel.buscar(consulta.get("q", "")[:200]))
                case ["api", "comparar"]:
                    self._json(painel.comparar(consulta.get("a", ""), consulta.get("b", "")))
                case ["api", "pagina", edicao, pagina]:
                    self._json(painel.detalhe_da_pagina(f"{edicao}/{pagina}"))
                case ["img", "cena", id_, ("ini" | "fim") as ponta]:
                    self._enviar(painel.miniatura(id_, ponta), "image/jpeg", guardar=True)
                case ["img", ("pagina" | "mini") as qual, edicao, pagina]:
                    lado = 1500 if qual == "pagina" else 260
                    self._enviar(painel.pagina(f"{edicao}/{pagina}", lado), "image/jpeg", guardar=True)
                case ["img", "quadro", edicao, pagina, quadro]:
                    self._enviar(painel.recorte(f"{edicao}/{pagina}/{quadro}"), "image/jpeg")
                case ["midia", tipo, nome]:
                    self._arquivo(painel.midia(tipo, nome))
                case _:
                    self._json({"erro": "Endereço inexistente"}, 404)

        def _mudar(self) -> None:
            tamanho = int(self.headers.get("Content-Length") or 0)
            if tamanho > 1 << 20:
                self.close_connection = True
                raise Pedido("Pedido grande demais")
            corpo = self.rfile.read(tamanho)
            origem = self.headers.get("Origin")
            # O cabeçalho próprio obriga o navegador a pedir licença antes: outro site não consegue mandar.
            if self.headers.get("X-Painel") != "1" or (origem and urlparse(origem).netloc not in hosts):
                self._json({"erro": "Pedido recusado"}, 403)
                return
            try:
                dados = json.loads(corpo or b"{}")
            except ValueError:
                raise Pedido("Dados ilegíveis") from None
            if not isinstance(dados, dict):
                raise Pedido("Dados ilegíveis")
            match [unquote(x) for x in urlparse(self.path).path.split("/") if x]:
                case ["api", "cena", id_]:
                    painel.mudar(id_, dados)
                    self._json(painel.estado())
                case ["api", "previa", id_]:
                    nome = painel.previa(id_)
                    self._json({"url": f"/midia/{'cena' if nome.startswith('cena-') else 'segmento'}/{nome}"})
                case ["api", "montar"]:
                    painel.montar(str(dados.get("qualidade", "")))
                    self._json(painel.andamento)
                case ["api", "aprovar"]:
                    painel.aprovar_projeto()
                    self._json(painel.estado())
                case ["api", "desfazer"]:
                    painel.desfazer()
                    self._json(painel.estado())
                case ["api", "restaurar"]:
                    painel.restaurar(str(dados.get("nome", "")))
                    self._json(painel.estado())
                case ["api", "video", nome]:
                    painel.julgar_video(nome, str(dados.get("situacao", "")), str(dados.get("comentario", "")))
                    self._json(painel.estado())
                case ["api", "autorizar", edicao]:
                    painel.autorizar(edicao, dados)
                    self._json(painel.estado())
                case _:
                    self._json({"erro": "Endereço inexistente"}, 404)

    return Tratador


class _Servidor(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address) -> None:
        # Navegador que fecha a conexão no meio é rotina, não é erro para mostrar no terminal.
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


def criar(pasta: str | Path, porta: int = 8770) -> ThreadingHTTPServer:
    """Prepara o servidor. `porta` 0 escolhe uma livre."""
    painel = Painel(pasta)
    servidor = _Servidor(("127.0.0.1", porta), BaseHTTPRequestHandler)
    servidor.RequestHandlerClass = _tratador(painel, servidor.server_address[1])
    servidor.painel = painel
    return servidor
