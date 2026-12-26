"""Esteira: quem faz o quê num vídeo, em que ordem, e o que pode andar ao mesmo tempo.

A receita lista as frentes de um vídeo (ler a revista, escrever, traduzir balões, montar...): quem faz cada uma, do que
ela depende, onde ela escreve e o que precisa existir para valer como pronta. O andamento fica na pasta do vídeo. A
esteira responde sempre a mesma pergunta: o que dá para começar agora, sem ninguém esperar à toa e sem dois mexerem no
mesmo arquivo?

    novo PASTA --receita receita.json --lista revista=7,8      cria o andamento do vídeo
    ver PASTA                                                  o que está pronto, andando e esperando
    agora PASTA                                                o que dá para começar já
    abrir PASTA                                                marca os agentes livres como começados e entrega os pedidos
    retomar PASTA                                              devolve à fila o que ficou pela metade quando tudo caiu
    pedido PASTA FRENTE                                        só o texto do pedido, sem marcar nada
    comecar / terminar / travar / refazer / dispensar PASTA FRENTE
    aprovar PASTA FRENTE --disse "palavras da pessoa"          só isto abre uma porta que é de gente
    rodar PASTA [--vigiar MINUTOS]                             roda os programas: os leves juntos, um pesado por vez
    prever PASTA [--agentes N]   e   tempos PASTA              quanto deve levar, e quanto levou

Quem faz é o nome de um agente, `programa` (a esteira roda o comando), `coordenador` (quem abre os agentes faz com as
próprias mãos) ou `pessoa` (só a pessoa aprova). Os caminhos da receita valem a partir da raiz do projeto. Usa apenas a
biblioteca padrão: este arquivo pode ser copiado sozinho e rodado com `python esteira.py`.
"""

from __future__ import annotations

import argparse
import contextlib
import fnmatch
import glob
import html
import itertools
import json
import os
import re
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

ARQUIVO, QUADRO, TRAVA, REGISTROS = "esteira.json", "esteira.html", "esteira.lock", "esteira-registros"
RODANDO, PESADO = "esteira-rodando.lock", "esteira-pesado.lock"
"""Sinais de vida, renovados a cada volta: uma esteira por vídeo e um trabalho pesado por computador."""
VELHA = 30.0
"""Segundos sem sinal de vida até considerar que o programa caiu."""
PROGRAMA, PESSOA, COORDENADOR = "programa", "pessoa", "coordenador"
FEITAS = {"pronta", "fora"}
MINUTOS = 10.0
"""Duração suposta de uma frente que ninguém mediu ainda."""


class ErroDeEsteira(ValueError):
    """Receita que não fecha, ou um passo que ainda não pode ser dado."""


@dataclass(frozen=True)
class Frente:
    id: str
    titulo: str
    quem: str
    fase: str = ""
    item: str = ""
    depois_de: tuple[str, ...] = ()
    le: tuple[str, ...] = ()
    escreve: tuple[str, ...] = ()
    confere: tuple[str, ...] = ()
    comando: tuple[str, ...] = ()
    prova: tuple[str, ...] = ()
    pesada: bool = False
    minutos: float = MINUTOS
    pedido: str = ""

    @property
    def agente(self) -> bool:
        return self.quem not in (PROGRAMA, PESSOA, COORDENADOR)


# ---------------------------------------------------------------- receita


def _troca(texto: str, valores: dict[str, str], onde: str) -> str:
    """Troca `{nome}` pelo valor. Chave de verdade se escreve dobrada, `{{` e `}}`."""

    def um(m: re.Match) -> str:
        if m[0] in ("{{", "}}"):
            return m[0][0]
        if m[1] not in valores:
            raise ErroDeEsteira(f"{onde}: não sei o que é {{{m[1]}}}. Conheço: {', '.join(sorted(valores))}.")
        return valores[m[1]]

    return re.sub(r"\{\{|\}\}|\{(\w+)\}", um, texto)


def _casam(ids: Iterable[str], padroes: Iterable[str]) -> list[str]:
    """`leitura` vale por todas as leituras; `leitura:7`, só por essa; `leitura:*-pt`, pelas que combinam."""
    ids, s = list(ids), []
    for x in padroes:
        achadas = [i for i in ids if i == x or i.split(":")[0] == x or fnmatch.fnmatchcase(i, x)]
        s += [i for i in achadas if i not in s]
    return s


def _dependencias(pedidas: list[str], valores: dict[str, str], eu: str, ids: list[str], bases: set[str]) -> tuple[str, ...]:
    s: list[str] = []
    for d in pedidas:
        d = _troca(d, valores, eu)
        achadas = _casam(ids, [d])
        base = d.split(":")[0]
        if not achadas and (base not in bases or ("*" not in d and any(i.split(":")[0] == base for i in ids))):
            raise ErroDeEsteira(f"{eu} depende de {d}, que não existe na receita.")
        s += [i for i in achadas if i != eu and i not in s]
    return tuple(s)


def _mesmo_lugar(a: str, b: str) -> bool:
    a, b = a.replace("\\", "/").rstrip("/"), b.replace("\\", "/").rstrip("/")
    return a == b or a.startswith(b + "/") or b.startswith(a + "/") or fnmatch.fnmatch(a, b) or fnmatch.fnmatch(b, a)


def expandir(receita: dict, listas: dict[str, list[str]], fixos: dict[str, str]) -> dict[str, Frente]:
    """Receita + listas do vídeo -> frentes, já conferidas: sem círculo, sem dependência perdida, um dono por pasta."""
    brutas = []
    for r in receita.get("frentes", []):
        if not re.fullmatch(r"[\w-]+", r.get("id", "")) or not r.get("quem") or not r.get("titulo"):
            raise ErroDeEsteira(
                f"Toda frente precisa de id (sem espaço), titulo e quem: {json.dumps(r, ensure_ascii=False)[:120]}"
            )
        nomes = r.get("para_cada") or []
        nomes = [nomes] if isinstance(nomes, str) else nomes
        for n in nomes:
            if n not in listas:
                raise ErroDeEsteira(f'A receita pede a lista "{n}". Diga com --lista {n}=um,dois (ou {n}= para nenhum)')
        for itens in itertools.product(*(listas[n] for n in nomes)):
            item = "-".join(itens)
            brutas.append((f"{r['id']}:{item}" if nomes else r["id"], r, {**fixos, **dict(zip(nomes, itens)), "item": item}))
    ids = [i for i, *_ in brutas]
    if len(set(ids)) != len(ids):
        raise ErroDeEsteira(f"Frente repetida na receita: {next(i for i in ids if ids.count(i) > 1)}")
    if not ids:
        raise ErroDeEsteira("A receita não tem nenhuma frente.")
    bases, s = {r["id"] for r in receita["frentes"]}, {}
    for i, r, v in brutas:

        def lista(campo: str, i=i, r=r, v=v) -> tuple[str, ...]:
            return tuple(_troca(x, v, i) for x in r.get(campo, []))

        s[i] = Frente(
            i, _troca(r["titulo"], v, i), r["quem"], r.get("fase", ""), v["item"],
            _dependencias(r.get("depois_de", []), v, i, ids, bases), lista("le"), lista("escreve"), lista("confere"),
            lista("comando"), lista("prova"), bool(r.get("pesada")), float(r.get("minutos", MINUTOS)),
            _troca(r.get("pedido", ""), v, i),
        )  # fmt: skip
        if (s[i].quem == PROGRAMA) != bool(s[i].comando):
            raise ErroDeEsteira(f'{i}: "comando" é para as frentes feitas por "{PROGRAMA}", e só para elas.')
    antes = _anteriores(s)
    for a, b in itertools.combinations(s.values(), 2):
        if a.id not in antes[b.id] and b.id not in antes[a.id]:
            for x, y in itertools.product(a.escreve, b.escreve):
                if _mesmo_lugar(x, y):
                    raise ErroDeEsteira(f"{a.id} e {b.id} podem andar juntas e escrevem no mesmo lugar: {x}")
    return s


def _anteriores(frentes: dict[str, Frente]) -> dict[str, set[str]]:
    """Tudo o que vem antes de cada frente, na ordem em que dá para fazer."""
    s: dict[str, set[str]] = {}

    def visita(i: str, caminho: tuple[str, ...]) -> None:
        if i in caminho:
            raise ErroDeEsteira("Uma espera a outra em círculo: " + " > ".join((*caminho[caminho.index(i) :], i)))
        if i not in s:
            for d in frentes[i].depois_de:
                visita(d, (*caminho, i))
            s[i] = {x for d in frentes[i].depois_de for x in (d, *s[d])}

    for i in frentes:
        visita(i, ())
    return s


# ---------------------------------------------------------------- andamento


def _pegar(f: Path, velha: float) -> bool:
    """Cria o arquivo-trava. Se já existe e ninguém mexe nele há `velha` segundos, o dono caiu e a vez é de quem pede."""
    for _ in range(2):
        try:
            os.close(os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            return True
        except (FileExistsError, PermissionError):
            with contextlib.suppress(OSError):
                if time.time() - f.stat().st_mtime > velha:
                    f.unlink()
                    continue
            return False
    return False


def _soltar(f: Path) -> None:
    with contextlib.suppress(OSError):
        f.unlink()


@contextlib.contextmanager
def _trava(pasta: Path, espera: float = 15) -> Iterator[None]:
    """Dois agentes podem avisar ao mesmo tempo que terminaram: um grava de cada vez."""
    f, fim = pasta / TRAVA, time.time() + espera
    while not _pegar(f, 60):
        if time.time() > fim:
            raise ErroDeEsteira(f"O andamento está ocupado há {espera:.0f} s. Se nada estiver rodando, apague {f}")
        time.sleep(0.05)
    try:
        yield
    finally:
        _soltar(f)


def _insistir(fazer: Callable):
    """No Windows, abrir ou trocar um arquivo que outro programa está usando falha por um instante."""
    for tentativa in range(20):
        try:
            return fazer()
        except PermissionError:
            if tentativa == 19:
                raise
            time.sleep(0.1)


def _gravar(destino: Path, texto: str) -> None:
    novo = destino.with_suffix(destino.suffix + f".{os.getpid()}.novo")
    novo.write_text(texto, encoding="utf-8")
    _insistir(lambda: os.replace(novo, destino))


def _hora() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _entre(a: str, b: str) -> float:
    return (datetime.fromisoformat(b) - datetime.fromisoformat(a)).total_seconds() / 60


def duracao(minutos: float) -> str:
    m = round(minutos)
    return "menos de 1 min" if minutos < 1 else f"{m} min" if m < 60 else f"{m // 60} h {m % 60:02d} min"


class Esteira:
    def __init__(self, pasta: str | Path):
        self.pasta = Path(pasta).resolve()
        if not (self.pasta / ARQUIVO).exists():
            raise ErroDeEsteira(f"Não há esteira em {self.pasta}. Comece com: novo {pasta} --receita receita.json")
        self.recarregar()

    @classmethod
    def criar(
        cls, pasta: str | Path, receita: dict, listas: dict[str, list[str]], raiz: str | Path = "",
        sem: Iterable[str] = (), tempos_de: Iterable[str | Path] = (),
    ) -> Esteira:  # fmt: skip
        p = Path(pasta).resolve()
        if (p / ARQUIVO).exists():
            raise ErroDeEsteira(f"{p} já tem esteira. Nada foi alterado.")
        listas = {**receita.get("listas", {}), **listas}
        medidos: dict[str, list[float]] = {}
        for x in tempos_de:
            for base, minutos in cls(x).medidos().items():
                medidos.setdefault(base, []).extend(minutos)
        frentes = [
            {**r, "minutos": round(statistics.median(medidos[r["id"]]), 1)} if r.get("id") in medidos else r
            for r in receita.get("frentes", [])
        ]
        dados = {"receita": {**receita, "frentes": frentes}, "listas": listas, "raiz": str(Path(raiz).resolve() if raiz else p)}
        dados |= {"criada": _hora(), "frentes": {}}
        prontas = expandir(dados["receita"], listas, _fixos(p, dados["raiz"]))  # receita com defeito não vira esteira
        sobra = set(listas) - {n for r in receita.get("frentes", []) for n in _nomes(r)}
        if sobra:
            raise ErroDeEsteira(f"A receita não usa a lista {', '.join(sorted(sobra))}.")
        fora = _casam(prontas, sem)
        for x in sem:
            if not _casam(prontas, [x]):
                raise ErroDeEsteira(f"Não existe a frente {x}, que era para ficar de fora.")
        if any(prontas[i].quem == PESSOA for i in fora):
            raise ErroDeEsteira("Aprovação não fica de fora.")
        p.mkdir(parents=True, exist_ok=True)
        _gravar(p / ARQUIVO, json.dumps(dados, ensure_ascii=False, indent=1))
        e = cls(p)
        with e.editar():
            pass
        for i in fora:
            e.dispensar(i, "não entra neste vídeo")
        return e

    def recarregar(self) -> None:
        self.dados = json.loads(_insistir(lambda: (self.pasta / ARQUIVO).read_text(encoding="utf-8")))
        self.receita, self.raiz = self.dados["receita"], Path(self.dados["raiz"])
        self.frentes = expandir(self.receita, self.dados["listas"], _fixos(self.pasta, self.dados["raiz"]))
        self.antes = _anteriores(self.frentes)
        self.agentes, self.pesadas = int(self.receita.get("agentes", 6)), int(self.receita.get("pesadas", 1))
        self._resta: dict[str, float] = {}
        for i in sorted(self.frentes, key=lambda i: -len(self.antes[i])):
            depois = [self._resta[x.id] for x in self.frentes.values() if i in x.depois_de]
            self._resta[i] = self.frentes[i].minutos + max(depois, default=0)

    @contextlib.contextmanager
    def editar(self) -> Iterator[None]:
        with _trava(self.pasta):
            self.recarregar()
            yield
            _gravar(self.pasta / ARQUIVO, json.dumps(self.dados, ensure_ascii=False, indent=1))
            _gravar(self.pasta / QUADRO, self.pagina())

    # ------------------------------------------------------------ perguntas

    def frente(self, i: str) -> Frente:
        if i not in self.frentes:
            perto = [x for x in self.frentes if x.split(":")[0] == i.split(":")[0]]
            raise ErroDeEsteira(f"Não existe a frente {i}. " + (f"Existem: {', '.join(perto)}" if perto else "Use: ver"))
        return self.frentes[i]

    def situacao(self, i: str) -> str:
        """`livre`, `espera`, `fazendo`, `pronta`, `travada` ou `fora`."""
        e = self.dados["frentes"].get(i, {}).get("estado")
        return e or ("livre" if all(self.situacao(d) in FEITAS for d in self.frentes[i].depois_de) else "espera")

    def em(self, *situacoes: str) -> list[Frente]:
        """As frentes nessa situação; na frente, as que seguram mais trabalho."""
        return sorted((f for f in self.frentes.values() if self.situacao(f.id) in situacoes), key=lambda f: -self._resta[f.id])

    def agora(self) -> dict[str, list[Frente]]:
        """O que começa já, o que espera a vez (pesada ou agentes demais) e o que só a pessoa resolve."""
        fazendo, s = self.em("fazendo"), {"comecar": [], "fila": [], "pessoa": []}
        agentes, pesadas = sum(f.agente for f in fazendo), sum(f.pesada for f in fazendo)
        for f in self.em("livre"):
            if f.quem == PESSOA:
                s["pessoa"].append(f)
            elif (f.pesada and pesadas >= self.pesadas) or (f.agente and agentes >= self.agentes):
                s["fila"].append(f)
            else:
                s["comecar"].append(f)
                agentes, pesadas = agentes + f.agente, pesadas + f.pesada
        return s

    def problemas(self, f: Frente) -> list[str]:
        """O que falta para a frente valer como pronta."""
        s = []
        for x in f.confere:
            if not self._arquivos(x):
                s.append(f"não achei {x}, ou está vazio")
        if f.prova and not s:
            r = subprocess.run(f.prova, cwd=self.raiz, capture_output=True, timeout=1800, env=_ambiente())
            if r.returncode:
                fala = (r.stdout + r.stderr).decode("utf-8", "replace").strip().splitlines()
                s.append("a conferência recusou: " + (" / ".join(fala[-4:]) or f"código {r.returncode}"))
        return s

    def _arquivos(self, padrao: str) -> list[Path]:
        """Arquivos com conteúdo que casam com o padrão; pasta vale pelos arquivos de dentro."""
        achados = [Path(x) for x in glob.glob(os.path.join(glob.escape(str(self.raiz)), padrao), recursive=True)]
        achados += [y for x in achados if x.is_dir() for y in x.iterdir()]
        return [x for x in achados if x.is_file() and x.stat().st_size]

    def pedido(self, i: str) -> str:
        """O pedido inteiro para um agente que não viu nada da conversa."""
        f, v = self.frente(i), self.pasta.name
        partes = [f'Frente "{f.titulo}" do vídeo {v}. Os caminhos abaixo começam em {self.raiz}', f.pedido]
        prontos = [
            f"- {self.frentes[d].titulo}: {', '.join(self.frentes[d].confere)}" for d in f.depois_de if self.frentes[d].confere
        ]
        outras = [f"- {x.titulo}: {', '.join(x.escreve)}" for x in self.em("fazendo") if x.id != i and x.escreve]
        for titulo, linhas in (
            ("Leia primeiro", [f"- {x}" for x in f.le]),
            ("Já está pronto para você usar", prontos),
            ("Escreva só aqui", [f"- {x}" for x in f.escreve]),
            ("Só vale como pronto quando existir", [f"- {x}" for x in f.confere]),
            ("Outros agentes estão escrevendo nestes lugares, não toque", outras),
            ("Limites", [f"- {x}" for x in self.receita.get("limites", [])]),
        ):
            if linhas:
                partes.append(f"{titulo}:\n" + "\n".join(linhas))
        nota = self.dados["frentes"].get(i, {}).get("nota")
        if nota:
            partes.append(f"Recado da rodada anterior: {nota}")
        partes.append(self.receita.get("relatorio", ""))
        return "\n\n".join(x for x in partes if x)

    # ------------------------------------------------------------ passos

    def comecar(self, *ids: str) -> None:
        with self.editar():
            for i in ids:
                self._comecar(self.frente(i))

    def _comecar(self, f: Frente) -> None:
        if f.quem == PESSOA:
            raise ErroDeEsteira(f"{f.id} é da pessoa: só existe aprovar.")
        s = self.situacao(f.id)
        if s != "livre":
            falta = [d for d in f.depois_de if self.situacao(d) not in FEITAS]
            raise ErroDeEsteira(
                f"{f.id} está {s}" + (f": espera {', '.join(falta)}" if falta else ". Para refazer, use: refazer")
            )
        if f not in self.agora()["comecar"]:
            raise ErroDeEsteira(
                f"{f.id} espera a vez: já há {'um trabalho pesado' if f.pesada else 'agentes demais'} em andamento."
            )
        e = self.dados["frentes"].setdefault(f.id, {})
        e["estado"] = "fazendo"
        e.setdefault("rodadas", []).append({"comecou": _hora()})

    def abrir(self, limite: int = 0) -> list[Frente]:
        """Marca como começados todos os agentes livres. Quem chama abre todos de uma vez, com o `pedido` de cada um."""
        with self.editar():
            s = [f for f in self.agora()["comecar"] if f.agente][: limite or None]
            for f in s:
                self._comecar(f)
        return s

    def terminar(self, i: str, nota: str = "", minutos: float | None = None) -> str:
        """Fecha a frente se a entrega existe e passa na conferência. Devolve um aviso se nada mudou nesta rodada."""
        f = self.frente(i)
        if f.quem == PESSOA:
            raise ErroDeEsteira(f"{i} é da pessoa: use aprovar, com as palavras dela.")
        s = self.situacao(i)
        if s not in ("fazendo", "livre"):
            raise ErroDeEsteira(f"{i} está {s}, não dá para terminar.")
        falta = self.problemas(f)
        if falta:
            raise ErroDeEsteira(f"{i} ainda não está pronta: " + "; ".join(falta))
        comecou = next((r["comecou"] for r in self.dados["frentes"].get(i, {}).get("rodadas", [])[-1:] if "comecou" in r), "")
        self._fechar(i, "pronta", nota=nota, minutos=minutos)
        arquivos = [y.stat().st_mtime for x in f.confere for y in self._arquivos(x)]
        if comecou and arquivos and max(arquivos) < datetime.fromisoformat(comecou).timestamp() - 2:
            return f"Atenção: nenhum arquivo de {i} mudou desde que ela começou. Confira se o trabalho foi feito mesmo."
        return ""

    def aprovar(self, i: str, disse: str) -> None:
        f = self.frente(i)
        if f.quem != PESSOA:
            raise ErroDeEsteira(f"{i} não é uma aprovação.")
        if self.situacao(i) != "livre":
            raise ErroDeEsteira(f"{i} está {self.situacao(i)}: ainda não há o que aprovar, ou já foi aprovada.")
        if not disse.strip():
            raise ErroDeEsteira("Aprovação só com as palavras da pessoa, em --disse.")
        self._fechar(i, "pronta", disse=disse.strip())

    def travar(self, i: str, motivo: str) -> None:
        self.frente(i)
        self._fechar(i, "travada", nota=motivo)

    def dispensar(self, i: str, motivo: str) -> None:
        if self.frente(i).quem == PESSOA:
            raise ErroDeEsteira(f"{i} é da pessoa: aprovação não se dispensa.")
        self._fechar(i, "fora", nota=motivo)

    def _fechar(self, i: str, estado: str, minutos: float | None = None, **campos: str) -> None:
        with self.editar():
            e = self.dados["frentes"].setdefault(i, {})
            e.update({"estado": estado, **{k: v for k, v in campos.items() if v}})
            r = e.setdefault("rodadas", [])
            if r and "terminou" not in r[-1]:
                r[-1]["terminou"] = _hora()
            elif estado == "pronta":
                r.append({"terminou": _hora()})
            if minutos is not None and r:
                r[-1]["minutos"] = minutos

    def refazer(self, i: str, motivo: str = "", so_esta: bool = False) -> list[str]:
        """Volta a frente para a fila, e com ela tudo o que foi feito em cima dela, aprovações incluídas."""
        self.frente(i)
        with self.editar():
            if self.situacao(i) in ("livre", "espera"):
                raise ErroDeEsteira(f"{i} ainda não foi feita.")
            volta = [i] if so_esta else [x for x in self.frentes if x == i or i in self.antes[x]]
            volta = [x for x in volta if "estado" in self.dados["frentes"].get(x, {})]
            for x in volta:
                e = self.dados["frentes"][x]
                e.pop("estado")
                e.pop("disse", None)
                if e.get("rodadas") and "terminou" not in e["rodadas"][-1]:
                    e["rodadas"][-1]["terminou"] = _hora()
            if motivo:
                self.dados["frentes"][i]["nota"] = motivo
        return volta

    def retomar(self) -> list[str]:
        """O computador caiu no meio: o que estava andando volta para a fila, com o recado de aproveitar o que já existe."""
        vivo = self._vivo()
        volta = [f.id for f in self.em("fazendo") if not (vivo and f.quem == PROGRAMA)]
        for i in volta:
            self.refazer(i, "A rodada anterior foi interrompida. Veja o que já está na pasta e continue dali.", so_esta=True)
        return volta

    # ------------------------------------------------------------ programas

    def _vivo(self) -> bool:
        with contextlib.suppress(OSError):
            return time.time() - (self.pasta / RODANDO).stat().st_mtime < VELHA
        return False

    def _executar(self, f: Frente) -> str:
        """Roda o comando de uma frente e a fecha. Devolve o erro, se houver."""
        destino = self.pasta / REGISTROS / (f.id.replace(":", "_") + ".log")
        destino.parent.mkdir(exist_ok=True)
        with destino.open("ab") as saida:
            saida.write(f"\n### {_hora()} {' '.join(f.comando)}\n".encode())
            saida.flush()
            try:
                codigo = subprocess.run(
                    f.comando, cwd=self.raiz, stdout=saida, stderr=subprocess.STDOUT, env=_ambiente()
                ).returncode
                erro = f"saiu com código {codigo}: " if codigo else ""
            except OSError as e:
                codigo, erro = -1, f"o comando não abriu: {e}"
        if codigo > 0 or codigo < -1:
            erro += destino.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1][:200] + f" (tudo em {destino})"
        eu = Esteira(self.pasta)  # cada comando numa linha de execução: ninguém divide o mesmo andamento em memória
        if not erro:
            try:
                eu.terminar(f.id)
            except ErroDeEsteira as e:
                erro = str(e)
        if erro:
            eu.travar(f.id, erro)
        return erro

    def rodar(self, vigiar: float = 0) -> list[str]:
        """Roda os programas livres e os que forem sendo liberados. Devolve as frentes que falharam."""
        if not _pegar(self.pasta / RODANDO, VELHA):
            raise ErroDeEsteira("Já há uma esteira rodando os programas deste vídeo.")
        for f in self.em("fazendo"):
            if f.quem == PROGRAMA:  # sobrou de quando o computador caiu
                self.refazer(f.id, so_esta=True)
        falhas: list[str] = []
        soltos: dict[Future, Frente] = {}
        fim, pesado = time.time() + vigiar * 60, self.raiz / PESADO
        with ThreadPoolExecutor(max_workers=max(2, (os.cpu_count() or 4) // 2)) as turma:
            try:
                while True:
                    os.utime(self.pasta / RODANDO)
                    if any(f.pesada for f in soltos.values()):
                        os.utime(pesado)
                    self.recarregar()
                    esperando = False
                    for f in self.agora()["comecar"]:
                        if f.quem != PROGRAMA:
                            continue
                        if f.pesada and not any(x.pesada for x in soltos.values()) and not _pegar(pesado, VELHA):
                            esperando = True  # outro vídeo está com o trabalho pesado do computador
                            continue
                        self.comecar(f.id)
                        print(f"{time.strftime('%H:%M')} começou {f.id}", flush=True)
                        soltos[turma.submit(self._executar, f)] = f
                    if soltos:
                        for x in wait(soltos, timeout=2, return_when=FIRST_COMPLETED).done:
                            f = soltos.pop(x)
                            if f.pesada and not any(y.pesada for y in soltos.values()):
                                _soltar(pesado)
                            erro = x.result()
                            if erro:
                                falhas.append(f.id)
                            print(
                                f"{time.strftime('%H:%M')} {f'FALHOU {f.id}: {erro}' if erro else f'pronta {f.id}'}", flush=True
                            )
                    elif esperando or (time.time() < fim and any(f.quem == PROGRAMA for f in self.em("livre", "espera"))):
                        time.sleep(1)
                    else:
                        return falhas
            finally:
                wait(soltos)
                if any(f.pesada for f in soltos.values()):
                    _soltar(pesado)
                _soltar(self.pasta / RODANDO)

    # ------------------------------------------------------------ tempo

    def medido(self, i: str) -> float | None:
        """Minutos de trabalho de uma frente, somando as rodadas. None se ninguém mediu."""
        t = []
        for r in self.dados["frentes"].get(i, {}).get("rodadas", []):
            if "minutos" in r:
                t.append(r["minutos"])
            elif "comecou" in r:
                t.append(_entre(r["comecou"], r.get("terminou") or _hora()))
        return sum(t) if t else None

    def medidos(self) -> dict[str, list[float]]:
        """Minutos de cada tipo de frente que já terminou, para a previsão do próximo vídeo partir do que aconteceu."""
        s: dict[str, list[float]] = {}
        for i in self.frentes:
            if self.situacao(i) == "pronta" and (m := self.medido(i)) is not None:
                s.setdefault(i.split(":")[0], []).append(m)
        return s

    def prever(self, agentes: int = 0, do_zero: bool = False) -> dict:
        """Simula o relógio: quanto leva com N agentes, um pesado por vez e uma resposta da pessoa por vez."""
        agentes = agentes or self.agentes
        feitas = set() if do_zero else {i for i in self.frentes if self.situacao(i) in FEITAS}
        falta, andando, relogio = [i for i in self.frentes if i not in feitas], [], 0.0
        soma, linha = sum(self.frentes[i].minutos for i in falta), []
        while falta or andando:
            for i in sorted(falta, key=lambda i: -self._resta[i]):
                f, juntos = self.frentes[i], [self.frentes[x] for _, x in andando]
                cheio = (
                    (f.pesada and sum(x.pesada for x in juntos) >= self.pesadas)
                    or (f.agente and sum(x.agente for x in juntos) >= agentes)
                    or (f.quem == PESSOA and any(x.quem == PESSOA for x in juntos))
                )
                if not cheio and all(d in feitas for d in f.depois_de):
                    andando.append((relogio + f.minutos, i))
                    linha.append((i, relogio, relogio + f.minutos))
                    falta.remove(i)
            relogio, i = min(andando)
            andando.remove((relogio, i))
            feitas.add(i)
        return {"relogio": relogio, "soma": soma, "linha": linha}

    # ------------------------------------------------------------ texto e página

    def quadro(self) -> str:
        """O andamento em texto."""
        prontas, total = len(self.em(*FEITAS)), len(self.frentes)
        s = [f"{self.pasta.name}: {prontas} de {total} frentes prontas"]
        agora = self.agora()
        grupos = (
            ("FAZENDO AGORA", self.em("fazendo")), ("TRAVADAS", self.em("travada")), ("DÁ PARA COMEÇAR JÁ", agora["comecar"]),
            ("ESPERANDO A PESSOA", agora["pessoa"]), ("NA FILA", agora["fila"]), ("DEPOIS", self.em("espera")),
            ("PRONTAS", self.em(*FEITAS)),
        )  # fmt: skip
        largo = max(len(i) for i in self.frentes) + 2
        for nome, fs in grupos:
            if fs:
                s.append(f"\n{nome}")
            for f in fs:
                s.append(f"  {f.id:{largo}s}{f.titulo}" + "".join(f" | {x}" for x in self._detalhes(f)))
        return "\n".join(s)

    def _detalhes(self, f: Frente) -> list[str]:
        e, s, m = self.dados["frentes"].get(f.id, {}), self.situacao(f.id), self.medido(f.id)
        x = [] if f.quem == PESSOA else [f.quem + (", pesado" if f.pesada else "")]
        if s == "espera":
            x.append("espera " + ", ".join(d for d in f.depois_de if self.situacao(d) not in FEITAS))
        if m is not None and s != "travada":
            x.append(("há " if s == "fazendo" else "") + duracao(m))
        if s == "fora":
            x.append("dispensada")
        if e.get("disse"):
            x.append(f"“{e['disse']}”")
        elif e.get("nota"):
            x.append(e["nota"])
        return x

    def pagina(self) -> str:
        """O mesmo andamento numa página que se atualiza sozinha, para deixar aberta ao lado."""
        agora = self.agora()
        colunas = (
            ("agora", "Fazendo agora", self.em("fazendo", "travada")), ("voce", "Esperando você", agora["pessoa"]),
            ("depois", "Depois", [*agora["comecar"], *agora["fila"], *self.em("espera")]), ("pronto", "Pronto", self.em(*FEITAS)),
        )  # fmt: skip
        corpo = []
        for classe, nome, fs in colunas:
            itens = "".join(
                f"<li{' class=travada' if self.situacao(f.id) == 'travada' else ''}><b>{html.escape(f.titulo)}</b>"
                f"<small>{html.escape(' · '.join(self._detalhes(f)))}</small></li>"
                for f in fs
            )
            corpo.append(
                f"<section class={classe}><h2>{nome} <i>{len(fs)}</i></h2><ul>{itens or '<li class=vazio>nada</li>'}</ul></section>"
            )
        feitas, total = len(self.em(*FEITAS)), len(self.frentes)
        return MOLDE.format(
            nome=html.escape(self.pasta.name), feitas=feitas, total=total, parte=round(100 * feitas / total),
            hora=time.strftime("%H:%M"), corpo="".join(corpo),
        )  # fmt: skip


def _nomes(r: dict) -> list[str]:
    n = r.get("para_cada") or []
    return [n] if isinstance(n, str) else n


def _fixos(pasta: Path, raiz: str) -> dict[str, str]:
    numero = re.match(r"\d+", pasta.name)
    return {
        "pasta": str(pasta), "video": pasta.name, "numero": numero[0] if numero else pasta.name, "raiz": raiz,
        "python": sys.executable,
    }  # fmt: skip


def _ambiente() -> dict[str, str]:
    return {**os.environ, "PYTHONUTF8": "1"}


MOLDE = """<!doctype html><html lang=pt-BR><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<meta http-equiv=refresh content=15><title>{feitas}/{total} {nome}</title><style>
:root{{--papel:#f7f5f0;--tinta:#1d1b18;--fraco:#6b655c;--linha:#d9d3c7;--agora:#1f6feb;--voce:#b45309;--pronto:#2e7d4f}}
@media(prefers-color-scheme:dark){{:root{{--papel:#191815;--tinta:#efeae0;--fraco:#a49d90;--linha:#3a3630;--agora:#6ea8ff;--voce:#f0a44b;--pronto:#6fc393}}}}
*{{box-sizing:border-box}}body{{margin:0;padding:24px;background:var(--papel);color:var(--tinta);font:16px/1.45 system-ui,sans-serif}}
h1{{font-size:22px;margin:0 0 4px}}p{{margin:0 0 14px;color:var(--fraco)}}.barra{{height:8px;background:var(--linha);margin-bottom:22px}}
.barra div{{height:8px;background:var(--pronto)}}main{{display:grid;gap:22px;grid-template-columns:repeat(auto-fit,minmax(250px,1fr))}}
h2{{font-size:16px;margin:0 0 8px;padding-top:8px;border-top:3px solid var(--linha)}}h2 i{{font-style:normal;color:var(--fraco)}}
.agora h2{{border-color:var(--agora)}}.voce h2{{border-color:var(--voce)}}.pronto h2{{border-color:var(--pronto)}}
ul{{list-style:none;margin:0;padding:0}}li{{padding:9px 0;border-bottom:1px solid var(--linha);overflow-wrap:anywhere}}
li b{{display:block;font-weight:600}}small{{color:var(--fraco);font-size:13.5px}}.vazio{{color:var(--fraco)}}.travada b{{color:var(--voce)}}
</style><h1>{nome}</h1><p>{feitas} de {total} frentes prontas. Atualizado às {hora}.</p>
<div class=barra><div style="width:{parte}%"></div></div><main>{corpo}</main></html>"""


# ---------------------------------------------------------------- comandos


def _argumentos() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("esteira", description="Quem faz o quê num vídeo, em que ordem, e o que anda ao mesmo tempo.")
    s = p.add_subparsers(dest="acao", required=True, metavar="ação")

    def acao(nome: str, ajuda: str, frente: str = "") -> argparse.ArgumentParser:
        x = s.add_parser(nome, help=ajuda, description=ajuda)
        x.add_argument("pasta", help="pasta do vídeo")
        if frente:
            x.add_argument("frente", nargs=frente if frente == "+" else None)
        return x

    x = acao("novo", "Cria o andamento de um vídeo a partir de uma receita")
    x.add_argument("--receita", required=True, metavar="receita.json")
    x.add_argument("--lista", action="append", default=[], metavar="nome=a,b,c", help="ex.: revista=065,066")
    x.add_argument("--raiz", default="", help="pasta do projeto, de onde partem os caminhos; sem isso, a pasta do vídeo")
    x.add_argument("--sem", action="append", default=[], metavar="FRENTE", help="frente que não entra neste vídeo")
    x.add_argument("--tempos-de", action="append", default=[], metavar="PASTA", help="aprende os tempos de um vídeo já feito")
    acao("ver", "Mostra o que está pronto, andando e esperando")
    acao("agora", "Mostra só o que dá para começar já")
    x = acao("abrir", "Marca os agentes livres como começados e entrega o pedido de cada um")
    x.add_argument("--limite", type=int, default=0, help="no máximo tantos agentes desta vez")
    acao("retomar", "Devolve à fila o que ficou pela metade quando o computador caiu")
    acao("pedido", "Mostra o pedido de uma frente, sem marcar nada", "1")
    acao("comecar", "Marca que começou", "+")
    x = acao("terminar", "Confere a entrega e marca como pronta", "1")
    x.add_argument("--nota", default="")
    x.add_argument("--minutos", type=float, help="tempo medido por fora")
    x = acao("aprovar", "Registra a aprovação da pessoa, com as palavras dela", "1")
    x.add_argument("--disse", required=True)
    for nome, ajuda in (("travar", "Marca que parou, e por quê"), ("dispensar", "Tira a frente deste vídeo")):
        acao(nome, ajuda, "1").add_argument("--motivo", required=True)
    x = acao("refazer", "Devolve a frente para a fila, com tudo o que foi feito em cima dela", "1")
    x.add_argument("--motivo", default="", help="vai junto no próximo pedido")
    x.add_argument("--so-esta", action="store_true", help="não mexe no que veio depois")
    x = acao("rodar", "Roda os programas livres: os leves juntos, um pesado por vez")
    x.add_argument("--vigiar", type=float, default=0, metavar="MINUTOS", help="espera os agentes liberarem os próximos")
    x = acao("prever", "Calcula quanto o vídeo deve levar")
    x.add_argument("--agentes", type=int, default=0)
    x.add_argument("--do-zero", action="store_true", help="conta também o que já está pronto")
    acao("tempos", "Mostra quanto cada frente levou")
    return p


def _listas(pedidas: list[str]) -> dict[str, list[str]]:
    s = {}
    for x in pedidas:
        nome, igual, itens = x.partition("=")
        if not igual:
            raise ErroDeEsteira(f"Não entendi a lista {x}. O jeito é nome=um,dois")
        s[nome.strip()] = [y.strip() for y in itens.split(",") if y.strip()]
    return s


def executar(a: argparse.Namespace) -> None:
    if a.acao == "novo":
        receita = json.loads(Path(a.receita).read_text(encoding="utf-8-sig"))
        e = Esteira.criar(a.pasta, receita, _listas(a.lista), a.raiz, a.sem, a.tempos_de)
        print(f"Esteira criada com {len(e.frentes)} frentes. Andamento: {e.pasta / QUADRO}")
        return
    e = Esteira(a.pasta)
    if a.acao == "ver":
        print(e.quadro())
    elif a.acao == "agora":
        for nome, fs in e.agora().items():
            for f in fs:
                print(f"{ {'comecar': 'começar', 'fila': 'na fila', 'pessoa': 'pessoa'}[nome]:8s} {f.id}  {f.titulo} | {f.quem}")
    elif a.acao == "abrir":
        abertas = e.abrir(a.limite)
        for f in abertas:
            print(f"===== {f.id} | agente: {f.quem} | {f.titulo}\n{e.pedido(f.id)}\n===== fim de {f.id}\n")
        print(f"{len(abertas)} agente(s) para abrir ao mesmo tempo." if abertas else "Nenhum agente livre agora. Veja: ver")
    elif a.acao == "pedido":
        print(e.pedido(a.frente))
    elif a.acao == "comecar":
        e.comecar(*a.frente)
    elif a.acao == "terminar":
        print(e.terminar(a.frente, a.nota, a.minutos) or f"{a.frente} pronta.")
    elif a.acao == "retomar":
        print("Voltaram para a fila: " + (", ".join(e.retomar()) or "nada estava pela metade") + ".")
    elif a.acao == "aprovar":
        e.aprovar(a.frente, a.disse)
    elif a.acao == "travar":
        e.travar(a.frente, a.motivo)
    elif a.acao == "dispensar":
        e.dispensar(a.frente, a.motivo)
    elif a.acao == "refazer":
        print("Voltaram para a fila: " + ", ".join(e.refazer(a.frente, a.motivo, a.so_esta)))
    elif a.acao == "rodar":
        falhas = e.rodar(a.vigiar)
        if falhas:
            raise ErroDeEsteira(f"{len(falhas)} frente(s) falharam: {', '.join(falhas)}")
    elif a.acao == "prever":
        p = e.prever(a.agentes, a.do_zero)
        n = a.agentes or e.agentes
        print(f"Com até {n} agente(s): {duracao(p['relogio'])}. Uma coisa de cada vez: {duracao(p['soma'])}.")
        for i, de, ate in p["linha"]:
            print(f"  {duracao(de) if de else 'já':>15s}  {e.frentes[i].titulo} ({duracao(ate - de)})")
    elif a.acao == "tempos":
        t = {i: m for i in e.frentes if (m := e.medido(i)) is not None}
        for i in sorted(t, key=t.get, reverse=True):
            print(f"  {duracao(t[i]):>15s}  {e.frentes[i].titulo}")
        print(f"Trabalho somado: {duracao(sum(t.values()))}.")
    if a.acao in ("comecar", "terminar", "aprovar", "travar", "dispensar", "refazer", "retomar"):
        prox = e.agora()
        print(f"Dá para começar já: {', '.join(f.id for f in prox['comecar']) or 'nada'}."
              + (f" Esperando a pessoa: {', '.join(f.id for f in prox['pessoa'])}." if prox["pessoa"] else ""))  # fmt: skip


def main(argumentos: list[str] | None = None) -> int:
    for saida in (sys.stdout, sys.stderr):
        if hasattr(saida, "reconfigure"):
            saida.reconfigure(encoding="utf-8", errors="replace")
    a = _argumentos().parse_args(argumentos)
    try:
        executar(a)
    except (ErroDeEsteira, FileNotFoundError, PermissionError, json.JSONDecodeError) as e:
        print(f"Erro: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
