"""Biblioteca pesquisável das revistas lidas.

Uma pasta com `biblioteca.db` (SQLite) e as páginas nos bytes originais. Cada quadro tem
um endereço estável, como `065/p004/q2`, que a decupagem usa como referência.

Ter o arquivo não é ter autorização. A edição entra como "nao_confirmada" e só passa a
"confirmada" com o fundamento escrito por alguém.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path

from . import imagem
from .leitura import aparo, balao, fontes, ocr, quadros

VERSAO_DA_LEITURA = 2
TIPOS_DE_PAGINA = ("capa", "historia", "anuncio", "creditos", "outro", "a_classificar")
AUTORIZACOES = ("nao_confirmada", "confirmada", "negada")

_ESQUEMA = """
CREATE TABLE IF NOT EXISTS edicoes(
  id TEXT PRIMARY KEY, revista TEXT NOT NULL, numero TEXT NOT NULL, arco TEXT, idioma TEXT NOT NULL,
  arquivo TEXT NOT NULL, formato TEXT NOT NULL, total INTEGER NOT NULL, metadados TEXT NOT NULL,
  autorizacao TEXT NOT NULL DEFAULT 'nao_confirmada'
    CHECK(autorizacao IN ('nao_confirmada','confirmada','negada')),
  fundamento TEXT NOT NULL DEFAULT '',
  CHECK(autorizacao <> 'confirmada' OR length(trim(fundamento)) > 0));
CREATE TABLE IF NOT EXISTS paginas(
  id TEXT PRIMARY KEY, edicao TEXT NOT NULL REFERENCES edicoes(id), numero INTEGER NOT NULL, impressa TEXT,
  tipo TEXT NOT NULL, dupla INTEGER NOT NULL, largura INTEGER NOT NULL, altura INTEGER NOT NULL,
  arquivo TEXT NOT NULL, nome_original TEXT NOT NULL, obtida TEXT NOT NULL, sha256 TEXT NOT NULL,
  confianca REAL NOT NULL, revisar INTEGER NOT NULL, avisos TEXT NOT NULL, leitura INTEGER NOT NULL,
  UNIQUE(edicao, numero));
CREATE TABLE IF NOT EXISTS quadros(
  id TEXT PRIMARY KEY, pagina TEXT NOT NULL REFERENCES paginas(id) ON DELETE CASCADE, ordem INTEGER NOT NULL,
  caixa TEXT NOT NULL, poligono TEXT NOT NULL, confianca REAL NOT NULL, metodo TEXT NOT NULL,
  digital TEXT NOT NULL, descricao TEXT NOT NULL DEFAULT '', personagens TEXT NOT NULL DEFAULT '[]',
  objetos TEXT NOT NULL DEFAULT '[]', acontecimento TEXT NOT NULL DEFAULT '', emocao TEXT NOT NULL DEFAULT '',
  interesse TEXT NOT NULL DEFAULT '[]', revelacao INTEGER NOT NULL DEFAULT 0, descrito_por TEXT NOT NULL DEFAULT '');
CREATE TABLE IF NOT EXISTS textos(
  id INTEGER PRIMARY KEY, pagina TEXT NOT NULL REFERENCES paginas(id) ON DELETE CASCADE, quadro TEXT,
  caixa TEXT NOT NULL, poligono TEXT NOT NULL, texto TEXT NOT NULL, tipo TEXT NOT NULL,
  confianca REAL NOT NULL, traducao TEXT NOT NULL DEFAULT '');
CREATE VIRTUAL TABLE IF NOT EXISTS busca USING fts5(
  quadro UNINDEXED, descricao, personagens, acontecimento, emocao, objetos, falas,
  tokenize="unicode61 remove_diacritics 2");
"""


class ErroDeBiblioteca(ValueError):
    pass


def _ler_pagina(tarefa: tuple[str, str, bool, bool]) -> dict:
    """Quadros, falas e impressão digital de uma página. Roda em processo separado."""
    import cv2

    caminho, idioma, com_texto, manga = tarefa
    cv2.setNumThreads(1)
    ocr.FIOS = 1
    img = imagem.ler(caminho)
    linhas = ocr.ler_linhas(img, idioma) if com_texto else []
    det = quadros.detectar(img, direita_para_esquerda=manga, textos=balao.falas(linhas))
    altura, largura = img.shape[:2]
    lista = []
    for q in det.quadros:
        x, y, lw, lh = q.caixa
        recorte = img[int(y * altura) : max(int((y + lh) * altura), 1), int(x * largura) : max(int((x + lw) * largura), 1)]
        lista.append({**asdict(q), "digital": f"{imagem.digital(recorte):016x}"})
    regioes = [asdict(r) for r in balao.regioes(img, linhas, [q.caixa for q in det.quadros])]
    return {
        "quadros": lista,
        "textos": regioes,
        "confianca": det.confianca,
        "revisar": det.precisa_revisao,
        "avisos": det.avisos,
    }


def _tarjas(origem: fontes.Revista) -> dict[int, aparo.Corte]:
    """Páginas com tarja do conversor e quanto tirar de cada borda."""
    numeros, medidas, tamanhos = [], [], []
    for p in origem.paginas():
        numeros.append(p.numero)
        medidas.append(aparo.margens(p.pixels()))
        tamanhos.append((p.largura, p.altura))
    return {n: c for n, c in zip(numeros, aparo.cortes(medidas, tamanhos)) if c != aparo.NADA}


def id_da_edicao(numero: str) -> str:
    """'Anual 1' vira 'anual-1'. É o começo do endereço de cada quadro."""
    edicao = re.sub(r"[^a-z0-9]+", "-", str(numero).lower()).strip("-")
    if not edicao:
        raise ErroDeBiblioteca("Número da edição vazio")
    return edicao


class Biblioteca:
    def __init__(self, pasta: str | Path):
        self.pasta = Path(pasta)
        self.pasta.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.pasta / "biblioteca.db", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(_ESQUEMA)

    def fechar(self) -> None:
        self.db.close()

    def __enter__(self) -> Biblioteca:
        return self

    def __exit__(self, *_) -> None:
        self.fechar()

    # ------------------------------------------------------------- entrada

    def importar(
        self,
        caminho: str | Path,
        revista: str,
        numero: str,
        *,
        arco: str = "",
        idioma: str = "pt",
        direita_para_esquerda: bool = False,
        com_texto: bool = True,
        aparar: bool = True,
        processos: int | None = None,
        progresso: Callable[[int, int], None] = lambda feito, total: None,
    ) -> str:
        """Lê uma edição inteira. Rodar de novo só refaz páginas novas ou alteradas.

        Descrições, tipo de página e autorização já registrados são preservados.
        """
        edicao = id_da_edicao(numero)
        ja = self.db.execute("SELECT revista FROM edicoes WHERE id=?", (edicao,)).fetchone()
        if ja and ja["revista"] != revista:
            raise ErroDeBiblioteca(f"A edição {edicao} já pertence à revista {ja['revista']!r} nesta biblioteca")
        origem = fontes.abrir(caminho)
        destino = self.pasta / "paginas" / edicao
        destino.mkdir(parents=True, exist_ok=True)
        if ocr.IDIOMAS.get(idioma) is None:
            raise ErroDeBiblioteca(f"Idioma não previsto: {idioma}")
        cortes = _tarjas(origem) if aparar and origem.formato == "pdf" else {}
        metadados = {**origem.metadados, **({"tarjas_retiradas": len(cortes)} if cortes else {})}
        with self.db:
            self.db.execute(
                "INSERT INTO edicoes(id,revista,numero,arco,idioma,arquivo,formato,total,metadados)"
                " VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET arco=excluded.arco,"
                " idioma=excluded.idioma, arquivo=excluded.arquivo, formato=excluded.formato,"
                " total=excluded.total, metadados=excluded.metadados",
                (
                    edicao,
                    revista,
                    str(numero),
                    arco,
                    idioma,
                    Path(caminho).name,
                    origem.formato,
                    origem.total,
                    json.dumps(metadados, ensure_ascii=False),
                ),
            )
        fila = []
        for p in origem.paginas():
            pid = f"{edicao}/p{p.numero:03d}"
            antes = self.db.execute("SELECT sha256, leitura FROM paginas WHERE id=?", (pid,)).fetchone()
            corte = cortes.get(p.numero)
            # O corte faz parte da identidade da página: mudou o corte, a página é lida de novo.
            chave = p.sha256 + ("-" + "-".join(map(str, corte)) if corte else "")
            arquivo = destino / f"p{p.numero:03d}{'.png' if corte else p.extensao}"
            if antes and antes["sha256"] == chave and antes["leitura"] == VERSAO_DA_LEITURA and arquivo.exists():
                continue
            largura, altura = p.largura, p.altura
            if corte:
                pixels = aparo.aplicar(p.pixels(), corte)
                altura, largura = pixels.shape[:2]
                imagem.gravar(arquivo, pixels)  # PNG: sem recomprimir a arte
            else:
                arquivo.write_bytes(p.dados)
            for outro in destino.glob(f"p{p.numero:03d}.*"):
                if outro != arquivo:
                    outro.unlink()  # cópia anterior da mesma página, feita por este programa
            obtida = p.metodo + (", sem as tarjas do conversor" if corte else "")
            fila.append((pid, p.numero, p.nome, obtida, chave, largura, altura, arquivo))
        feitos = 0
        tarefas = [(str(f[-1]), idioma, com_texto, direita_para_esquerda) for f in fila]
        processos = processos or max(1, min(4, (os.cpu_count() or 2) - 1))
        if processos == 1 or len(fila) < 2:
            for item, lido in zip(fila, map(_ler_pagina, tarefas)):
                self._guardar(edicao, item, lido)
                feitos += 1
                progresso(feitos, len(fila))
        else:
            with ProcessPoolExecutor(processos, mp_context=get_context("spawn")) as equipe:
                for item, lido in zip(fila, equipe.map(_ler_pagina, tarefas)):
                    self._guardar(edicao, item, lido)
                    feitos += 1
                    progresso(feitos, len(fila))
        return edicao

    def _guardar(self, edicao: str, item: tuple, lido: dict) -> None:
        pid, numero, nome, obtida, sha, largura, altura, arquivo = item
        antigos = {linha["ordem"]: dict(linha) for linha in self.db.execute("SELECT * FROM quadros WHERE pagina=?", (pid,))}
        antes = self.db.execute("SELECT tipo, impressa FROM paginas WHERE id=?", (pid,)).fetchone()
        tipo = antes["tipo"] if antes else ("capa" if numero == 1 else "a_classificar")
        with self.db:
            self.db.execute("DELETE FROM textos WHERE pagina=?", (pid,))
            self.db.execute("DELETE FROM busca WHERE quadro LIKE ?", (pid + "/%",))
            self.db.execute("DELETE FROM quadros WHERE pagina=?", (pid,))
            self.db.execute(
                "INSERT OR REPLACE INTO paginas VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    pid,
                    edicao,
                    numero,
                    antes["impressa"] if antes else None,
                    tipo,
                    int(largura > 1.1 * altura),
                    largura,
                    altura,
                    arquivo.relative_to(self.pasta).as_posix(),
                    nome,
                    obtida,
                    sha,
                    lido["confianca"],
                    int(lido["revisar"]),
                    json.dumps(lido["avisos"], ensure_ascii=False),
                    VERSAO_DA_LEITURA,
                ),
            )
            for q in lido["quadros"]:
                antigo = antigos.get(q["ordem"])
                # A descrição só é mantida se o quadro continua no mesmo lugar.
                fica = antigo if antigo and quadros.iou(json.loads(antigo["caixa"]), q["caixa"]) > 0.8 else {}
                self.db.execute(
                    "INSERT INTO quadros VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        f"{pid}/q{q['ordem']}",
                        pid,
                        q["ordem"],
                        json.dumps(q["caixa"]),
                        json.dumps(q["poligono"]),
                        q["confianca"],
                        q["metodo"],
                        q["digital"],
                        fica.get("descricao", ""),
                        fica.get("personagens", "[]"),
                        fica.get("objetos", "[]"),
                        fica.get("acontecimento", ""),
                        fica.get("emocao", ""),
                        fica.get("interesse", "[]"),
                        fica.get("revelacao", 0),
                        fica.get("descrito_por", ""),
                    ),
                )
            for t in lido["textos"]:
                self.db.execute(
                    "INSERT INTO textos(pagina,quadro,caixa,poligono,texto,tipo,confianca) VALUES(?,?,?,?,?,?,?)",
                    (
                        pid,
                        _dono(pid, lido["quadros"], t["caixa"]),
                        json.dumps(t["caixa"]),
                        json.dumps(t["poligono"]),
                        t["texto"],
                        t["tipo"],
                        t["confianca"],
                    ),
                )
            for q in lido["quadros"]:
                self._indexar(f"{pid}/q{q['ordem']}")

    def _indexar(self, quadro: str) -> None:
        q = self.db.execute("SELECT * FROM quadros WHERE id=?", (quadro,)).fetchone()
        falas = " ".join(
            t["texto"] + " " + t["traducao"]
            for t in self.db.execute("SELECT texto, traducao FROM textos WHERE quadro=? ORDER BY id", (quadro,))
        )
        self.db.execute("DELETE FROM busca WHERE quadro=?", (quadro,))
        self.db.execute(
            "INSERT INTO busca VALUES(?,?,?,?,?,?,?)",
            (
                quadro,
                q["descricao"],
                " ".join(json.loads(q["personagens"])),
                q["acontecimento"],
                q["emocao"],
                " ".join(json.loads(q["objetos"])),
                falas,
            ),
        )

    # ------------------------------------------------------------ registros

    def descrever(
        self,
        quadro: str,
        *,
        descricao: str = "",
        personagens: Iterable[str] = (),
        acontecimento: str = "",
        emocao: str = "",
        objetos: Iterable[str] = (),
        interesse: Iterable[dict] = (),
        revelacao: bool = False,
        por: str,
    ) -> None:
        """Descrição semântica de um quadro, feita por quem olhou a imagem (`por`)."""
        interesse = list(interesse)
        for ponto in interesse:
            _conferir_caixa(ponto.get("caixa"), f"{quadro}: região de interesse {ponto.get('nome', '')!r}")
        with self.db:
            mudou = self.db.execute(
                "UPDATE quadros SET descricao=?, personagens=?, acontecimento=?, emocao=?, objetos=?, interesse=?,"
                " revelacao=?, descrito_por=? WHERE id=?",
                (descricao, _j(personagens), acontecimento, emocao, _j(objetos), _j(interesse), int(revelacao), por, quadro),
            ).rowcount
            if not mudou:
                raise ErroDeBiblioteca(f"Quadro inexistente: {quadro}")
            self._indexar(quadro)

    def corrigir_quadros(self, pagina: str, caixas: list[list[float]]) -> None:
        """Troca a detecção automática de uma página pelas caixas dadas, em ordem de leitura."""
        dados = self.pagina(pagina)
        for i, c in enumerate(caixas, 1):
            _conferir_caixa(c, f"{pagina}: quadro {i}")
        img = imagem.ler(self.pasta / dados["arquivo"])
        altura, largura = img.shape[:2]
        antigos = {q["ordem"]: q for q in self.quadros(pagina=pagina)}
        with self.db:
            self.db.execute("DELETE FROM busca WHERE quadro LIKE ?", (pagina + "/%",))
            self.db.execute("DELETE FROM quadros WHERE pagina=?", (pagina,))
            novos = []
            for ordem, (x, y, lw, lh) in enumerate(caixas, 1):
                rec = img[int(y * altura) : int((y + lh) * altura) + 1, int(x * largura) : int((x + lw) * largura) + 1]
                a = antigos.get(ordem)
                a = a if a and quadros.iou(a["caixa"], (x, y, lw, lh)) > 0.8 else {}
                poligono = [[x, y], [x + lw, y], [x + lw, y + lh], [x, y + lh]]
                self.db.execute(
                    "INSERT INTO quadros VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        f"{pagina}/q{ordem}",
                        pagina,
                        ordem,
                        _j([x, y, lw, lh]),
                        _j(poligono),
                        1.0,
                        "manual",
                        f"{imagem.digital(rec):016x}",
                        a.get("descricao", ""),
                        _j(a.get("personagens", [])),
                        _j(a.get("objetos", [])),
                        a.get("acontecimento", ""),
                        a.get("emocao", ""),
                        _j(a.get("interesse", [])),
                        int(a.get("revelacao", False)),
                        a.get("descrito_por", ""),
                    ),
                )
                novos.append({"ordem": ordem, "caixa": (x, y, lw, lh)})
            for t in self.db.execute("SELECT id, caixa FROM textos WHERE pagina=?", (pagina,)).fetchall():
                self.db.execute("UPDATE textos SET quadro=? WHERE id=?", (_dono(pagina, novos, json.loads(t["caixa"])), t["id"]))
            self.db.execute("UPDATE paginas SET revisar=0, confianca=1, avisos='[]' WHERE id=?", (pagina,))
            for q in novos:
                self._indexar(f"{pagina}/q{q['ordem']}")

    def confirmar_recorte(self, pagina: str) -> None:
        """Alguém olhou a página: os quadros e a ordem estão certos."""
        with self.db:
            self.db.execute("UPDATE paginas SET revisar=0 WHERE id=?", (pagina,))

    def classificar(self, pagina: str, tipo: str, impressa: str | None = None) -> None:
        if tipo not in TIPOS_DE_PAGINA:
            raise ErroDeBiblioteca(f"Tipo de página inválido: {tipo}")
        with self.db:
            if not self.db.execute(
                "UPDATE paginas SET tipo=?, impressa=coalesce(?, impressa) WHERE id=?", (tipo, impressa, pagina)
            ).rowcount:
                raise ErroDeBiblioteca(f"Página inexistente: {pagina}")

    def autorizar(self, edicao: str, situacao: str, fundamento: str = "") -> None:
        if situacao not in AUTORIZACOES:
            raise ErroDeBiblioteca(f"Situação inválida: {situacao}")
        if situacao == "confirmada" and not fundamento.strip():
            raise ErroDeBiblioteca("Autorização confirmada exige o fundamento por escrito")
        quando = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        texto = f"{fundamento.strip()} (registrado em {quando})" if fundamento.strip() else ""
        with self.db:
            if not self.db.execute(
                "UPDATE edicoes SET autorizacao=?, fundamento=? WHERE id=?", (situacao, texto, edicao)
            ).rowcount:
                raise ErroDeBiblioteca(f"Edição inexistente: {edicao}")

    # ------------------------------------------------------------- consulta

    def edicao(self, edicao: str) -> dict:
        linha = self.db.execute("SELECT * FROM edicoes WHERE id=?", (edicao,)).fetchone()
        if not linha:
            raise ErroDeBiblioteca(f"Edição inexistente: {edicao}")
        return {**dict(linha), "metadados": json.loads(linha["metadados"])}

    def edicoes(self) -> list[dict]:
        return [self.edicao(r["id"]) for r in self.db.execute("SELECT id FROM edicoes ORDER BY id")]

    def pagina(self, pagina: str) -> dict:
        linha = self.db.execute("SELECT * FROM paginas WHERE id=?", (pagina,)).fetchone()
        if not linha:
            raise ErroDeBiblioteca(f"Página inexistente: {pagina}")
        return {**dict(linha), "avisos": json.loads(linha["avisos"])}

    def paginas(self, edicao: str) -> list[dict]:
        return [self.pagina(r["id"]) for r in self.db.execute("SELECT id FROM paginas WHERE edicao=? ORDER BY numero", (edicao,))]

    def quadro(self, quadro: str) -> dict:
        linha = self.db.execute("SELECT * FROM quadros WHERE id=?", (quadro,)).fetchone()
        if not linha:
            raise ErroDeBiblioteca(f"Quadro inexistente: {quadro}")
        return _quadro(linha)

    def quadros(self, edicao: str | None = None, pagina: str | None = None) -> list[dict]:
        onde, valor = ("q.pagina=?", pagina) if pagina else ("p.edicao=?", edicao)
        consulta = f"SELECT q.* FROM quadros q JOIN paginas p ON p.id=q.pagina WHERE {onde} ORDER BY p.numero, q.ordem"
        return [_quadro(r) for r in self.db.execute(consulta, (valor,))]

    def textos(self, pagina: str) -> list[dict]:
        linhas = self.db.execute("SELECT * FROM textos WHERE pagina=? ORDER BY id", (pagina,))
        return [{**dict(r), "caixa": json.loads(r["caixa"]), "poligono": json.loads(r["poligono"])} for r in linhas]

    def buscar(self, texto: str, edicoes: Iterable[str] = (), limite: int = 20) -> list[tuple[dict, float]]:
        """Quadros que falam do assunto, do melhor para o pior."""
        termos = re.findall(r"\w{3,}", texto, re.UNICODE)
        if not termos:
            return []
        consulta = " OR ".join(f'"{t}"*' if len(t) > 4 else f'"{t}"' for t in termos)
        edicoes = list(edicoes)
        filtro = f" AND p.edicao IN ({','.join('?' * len(edicoes))})" if edicoes else ""
        linhas = self.db.execute(
            "SELECT q.*, bm25(busca, 0, 4, 3, 4, 1, 2, 2) AS nota FROM busca JOIN quadros q ON q.id=busca.quadro"
            f" JOIN paginas p ON p.id=q.pagina WHERE busca MATCH ?{filtro} ORDER BY nota LIMIT ?",
            (consulta, *edicoes, limite),
        )
        return [(_quadro(r), -r["nota"]) for r in linhas]

    def parecidos(self, limite: int = 7) -> list[tuple[str, str, int]]:
        """Pares de quadros quase iguais (repetição, capa reaproveitada, recordação)."""
        itens = [(r["id"], int(r["digital"], 16)) for r in self.db.execute("SELECT id, digital FROM quadros ORDER BY id")]
        pares = []
        for i, (a, da) in enumerate(itens):
            for b, db in itens[i + 1 :]:
                d = (da ^ db).bit_count()
                if d <= limite:
                    pares.append((a, b, d))
        return sorted(pares, key=lambda p: p[2])

    def resumo(self, edicao: str) -> dict:
        um = lambda sql: self.db.execute(sql, (edicao,)).fetchone()[0]  # noqa: E731
        tipos = self.db.execute("SELECT tipo, count(*) n FROM paginas WHERE edicao=? GROUP BY tipo", (edicao,))
        return {
            "paginas": um("SELECT count(*) FROM paginas WHERE edicao=?"),
            "por_tipo": {r["tipo"]: r["n"] for r in tipos},
            "quadros": um("SELECT count(*) FROM quadros q JOIN paginas p ON p.id=q.pagina WHERE p.edicao=?"),
            "descritos": um(
                "SELECT count(*) FROM quadros q JOIN paginas p ON p.id=q.pagina WHERE p.edicao=? AND q.descricao<>''"
            ),
            "a_revisar": um("SELECT count(*) FROM paginas WHERE edicao=? AND revisar=1"),
            "textos": um("SELECT count(*) FROM textos t JOIN paginas p ON p.id=t.pagina WHERE p.edicao=?"),
            "largura": um("SELECT coalesce(min(largura), 0) FROM paginas WHERE edicao=? AND dupla=0"),
            "tarjas_retiradas": self.edicao(edicao)["metadados"].get("tarjas_retiradas", 0),
        }


def _j(valor) -> str:
    return json.dumps(valor if isinstance(valor, (list, dict)) else list(valor), ensure_ascii=False)


def _quadro(linha: sqlite3.Row) -> dict:
    d = dict(linha)
    d.pop("nota", None)
    for campo in ("caixa", "poligono", "personagens", "objetos", "interesse"):
        d[campo] = json.loads(d[campo])
    d["revelacao"] = bool(d["revelacao"])
    return d


def _dono(pagina: str, lista: list[dict], caixa) -> str | None:
    """Quadro que contém a maior parte de uma caixa de texto."""
    melhor = max(lista, key=lambda q: quadros.intersecao(q["caixa"], caixa), default=None)
    if melhor is None or quadros.intersecao(melhor["caixa"], caixa) <= 0:
        return None
    return f"{pagina}/q{melhor['ordem']}"


def _conferir_caixa(caixa, onde: str) -> None:
    ok = isinstance(caixa, (list, tuple)) and len(caixa) == 4 and all(isinstance(v, (int, float)) for v in caixa)
    if ok:
        x, y, w, h = caixa
        ok = w > 0 and h > 0 and x >= -0.001 and y >= -0.001 and x + w <= 1.001 and y + h <= 1.001
    if not ok:
        raise ErroDeBiblioteca(f"{onde}: caixa inválida, use [x, y, largura, altura] entre 0 e 1")
