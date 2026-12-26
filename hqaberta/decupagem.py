"""Decupagem: o plano que liga cada trecho da narração a um quadro da revista.

O projeto é um JSON legível. Cada cena traz a origem da imagem, a posição na narração,
o enquadramento e o motivo dele, e pode ser trocada sem mexer nas outras.

A correspondência de sentido é trabalho de quem leu a revista (pessoa ou Claude, pelas
fichas). O código sugere, impõe as regras e diz onde não confia: `sugerir` compara o
texto da narração com as descrições dos quadros e respeita a ordem da história. Ter só o
mesmo personagem na imagem não basta e nunca passa de confiança baixa.
"""

from __future__ import annotations

import copy
import json
import math
import re
import shutil
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from pathlib import Path

from . import tempo
from .arquivo import trocar

FORMATO = 1
SITUACOES = ("sugerida", "pendente", "aprovada", "reprovada")
MOVIMENTOS = {
    "parado": "câmera parada",
    "aproximar": "aproxima",
    "afastar": "abre o quadro",
    "pan_horizontal": "percorre na horizontal",
    "pan_vertical": "percorre na vertical",
    "diagonal": "percorre na diagonal",
    "entre_personagens": "vai de um personagem ao outro",
    "revelar": "revela o que estava coberto",
}
TRANSICOES = ("corte", "mesma_pagina", "fusao", "deslizar", "escurecer")
DURACAO_MINIMA = 3.0
ANTECIPACAO = 0.12
"""A imagem troca este tanto antes da palavra: o olho precisa chegar junto com o som."""


class ErroDeDecupagem(ValueError):
    pass


@dataclass
class Cena:
    id: str
    # Posição na narração: palavras [de, ate) e tempos calculados a partir delas.
    palavras: list[int]
    narracao: str = ""
    palavra_gatilho: str = ""
    inicio: float = 0.0
    termino: float = 0.0
    duracao: float = 0.0
    ajuste_inicio: float = 0.0
    """Acerto fino do corte, em segundos, quando a palavra certa ainda não basta."""
    # Origem do recurso.
    quadro: str | None = None
    arco: str = ""
    revista: str = ""
    edicao: str = ""
    pagina_arquivo: int | None = None
    pagina_impressa: str | None = None
    numero_quadro: int | None = None
    ordem_leitura: int | None = None
    arquivo_imagem: str | None = None
    origem: str = ""
    disponibilidade: str = "pendente"
    necessidade: str = ""
    """Para cena pendente: o que a imagem precisa mostrar e onde procurar."""
    # O que se vê.
    descricao: str = ""
    personagens: list[str] = field(default_factory=list)
    acontecimento: str = ""
    emocao: str = ""
    # Câmera. Caixas em [x, y, largura, altura] de 0 a 1 na página.
    caixa_quadro: list[float] | None = None
    regiao_interesse: list[float] | None = None
    palavra_movimento: str = ""
    """Palavra que dispara o movimento em direção à região de interesse."""
    movimento: str = "parado"
    """O que a câmera faz de fato, calculado no planejamento."""
    movimento_pedido: str = ""
    """O que alguém pediu. Vazio: a câmera decide pelas regras."""
    justificativa: str = ""
    curva: str = "suave"
    enquadramento_inicial: list[float] | None = None
    enquadramento_final: list[float] | None = None
    ajuste_manual: bool = False
    """Verdadeiro quando alguém definiu os enquadramentos à mão: a câmera não recalcula."""
    revelacao: bool = False
    """O quadro conta algo que não pode aparecer antes desta cena."""
    transicao: str = "corte"
    efeito_sonoro: str = ""
    # Conferência.
    confianca: float = 0.0
    revisao_humana: bool = True
    motivos: list[str] = field(default_factory=list)
    situacao: str = "sugerida"
    comentario: str = ""
    extra: dict = field(default_factory=dict)
    """Campos de outros sistemas, preservados sem interpretar."""


_CAMPOS = {f.name for f in fields(Cena)}


@dataclass
class Projeto:
    id: str
    titulo: str
    idioma: str = "pt"
    edicoes: list[str] = field(default_factory=list)
    """Únicas edições que podem aparecer. Quadro de fora é erro, não aviso."""
    lista_fechada: bool = False
    """Verdadeiro quando as edições foram declaradas na criação: ler outra revista não a inclui."""
    biblioteca: str = "biblioteca"
    audio: str | None = None
    roteiro: str = ""
    narracao: dict | None = None
    video: dict = field(default_factory=lambda: {"largura": 1920, "altura": 1080, "fps": 30})
    cenas: list[Cena] = field(default_factory=list)
    situacao: str = "rascunho"
    creditos: str = ""
    extra: dict = field(default_factory=dict)
    formato: int = FORMATO
    pasta: Path = field(default=Path("."), repr=False)

    # ------------------------------------------------------------ arquivo

    @classmethod
    def abrir(cls, caminho: str | Path) -> Projeto:
        caminho = Path(caminho)
        arquivo = caminho / "projeto.json" if caminho.is_dir() else caminho
        return cls.ler(arquivo.read_text(encoding="utf-8"), arquivo.parent)

    @classmethod
    def ler(cls, texto: str, pasta: Path) -> Projeto:
        dados = json.loads(texto)
        if dados.get("formato", 1) > FORMATO:
            raise ErroDeDecupagem("Projeto gravado por uma versão mais nova do sistema")
        cenas = [_cena(c) for c in dados.pop("cenas", [])]
        conhecidos = {f.name for f in fields(cls)} - {"pasta", "cenas"}
        extra = {**dados.pop("extra", {}), **{k: dados.pop(k) for k in list(dados) if k not in conhecidos}}
        return cls(**dados, cenas=cenas, extra=extra, pasta=pasta)

    def salvar(self, motivo: str = "") -> Path:
        """Grava o projeto. A versão anterior vai para `versoes/` antes de ser trocada."""
        self.pasta.mkdir(parents=True, exist_ok=True)
        arquivo = self.pasta / "projeto.json"
        texto = self.em_json()
        if arquivo.exists():
            if arquivo.read_text(encoding="utf-8") == texto:
                return arquivo
            versoes = self.pasta / "versoes"
            versoes.mkdir(exist_ok=True)
            numero = max((int(p.name[1:5]) for p in versoes.glob("v[0-9][0-9][0-9][0-9]*.json")), default=0) + 1
            rotulo = re.sub(r"\W+", "-", _sem_acento(motivo)).strip("-")[:40]
            shutil.copy2(arquivo, versoes / f"v{numero:04d}{'-' + rotulo if rotulo else ''}.json")
        novo = arquivo.with_suffix(".tmp")
        novo.write_text(texto, encoding="utf-8")
        trocar(novo, arquivo)
        return arquivo

    def em_json(self) -> str:
        dados = {k: v for k, v in self.__dict__.items() if k not in ("pasta", "cenas")}
        dados["cenas"] = [asdict(c) for c in self.cenas]
        return json.dumps(dados, ensure_ascii=False, indent=1)

    def versoes(self) -> list[dict]:
        saida = []
        for p in sorted((self.pasta / "versoes").glob("v*.json"), reverse=True):
            quando = datetime.fromtimestamp(p.stat().st_mtime).strftime("%d/%m %H:%M:%S")
            saida.append({"nome": p.name, "quando": quando})
        return saida

    # ------------------------------------------------------------ consulta

    @property
    def tempos(self) -> tempo.Narracao:
        if not self.narracao:
            raise ErroDeDecupagem("O projeto ainda não tem os tempos da narração")
        return tempo.Narracao.de_json(self.narracao)

    def cena(self, id_: str) -> Cena:
        for c in self.cenas:
            if c.id == id_:
                return c
        raise ErroDeDecupagem(f"Cena inexistente: {id_}")

    def cobertura(self) -> float:
        """Parte do tempo da narração que já tem imagem (0 a 1)."""
        total = sum(c.duracao for c in self.cenas)
        return sum(c.duracao for c in self.cenas if c.quadro) / total if total else 0.0

    def pendencias(self) -> list[Cena]:
        return [c for c in self.cenas if not c.quadro]


def _cena(dados: dict) -> Cena:
    dados = dict(dados)
    extra = {**dados.pop("extra", {}), **{k: dados.pop(k) for k in list(dados) if k not in _CAMPOS}}
    return Cena(**dados, extra=extra)


# --------------------------------------------------------------------- tempo


def sincronizar(projeto: Projeto) -> None:
    """Recalcula início e fim de todas as cenas a partir dos tempos da narração."""
    n = projeto.tempos
    total = len(n.palavras)
    cenas = projeto.cenas
    if not cenas:
        return
    if cenas[0].palavras[0] != 0 or cenas[-1].palavras[1] != total:
        raise ErroDeDecupagem("As cenas não cobrem a narração inteira")
    for a, b in zip(cenas, cenas[1:]):
        if a.palavras[1] != b.palavras[0]:
            raise ErroDeDecupagem(f"Buraco ou sobreposição de texto entre {a.id} e {b.id}")
    cortes = [0.0]
    for c in cenas[1:]:
        p = n.palavras[c.palavras[0]]
        antes = n.palavras[c.palavras[0] - 1]
        # Nunca corta em cima da palavra anterior, a não ser que as duas estejam coladas.
        corte = max(p.inicio - ANTECIPACAO, min(antes.fim, p.inicio)) + c.ajuste_inicio
        cortes.append(max(corte, cortes[-1] + 0.1))
    cortes.append(n.duracao)
    if cortes[-2] >= n.duracao:
        raise ErroDeDecupagem("Os tempos das palavras passam do fim da narração")
    for c, a, b in zip(cenas, cortes, cortes[1:]):
        trecho = n.palavras[c.palavras[0] : c.palavras[1]]
        c.narracao = " ".join(p.texto for p in trecho)
        c.palavra_gatilho = trecho[0].texto
        c.inicio, c.termino, c.duracao = round(a, 3), round(b, 3), round(b - a, 3)


def segmentar(
    narracao: tempo.Narracao, roteiro: str = "", minimo: float = DURACAO_MINIMA, maximo: float = 7.5
) -> list[tuple[int, int]]:
    """Divide a narração em unidades visuais, sempre em fronteira de sentido.

    O corte cai em pausa, pontuação ou conjunção que abre outra ideia. Nenhum trecho fica
    menor que `minimo`; intervalos iguais nunca são impostos. O roteiro, quando dado,
    informa os parágrafos: misturar dois na mesma imagem custa caro.
    """
    p = narracao.palavras
    n = len(p)
    if not n:
        raise ErroDeDecupagem("Narração sem palavras")
    inicio = [0.0] + [max(p[i].inicio - ANTECIPACAO, p[i - 1].fim) for i in range(1, n)] + [narracao.duracao]
    escritas, forcas = tempo.separar(roteiro)
    if [tempo.chave(x) for x in escritas] != [tempo.chave(x.texto) for x in p]:
        forcas = [tempo.forca_da_pausa(x.texto) for x in p]
    custo_corte = [0.0] * (n + 1)
    emendas = [0.0] * (n + 1)  # custo acumulado de NÃO cortar em cada fronteira
    for i in range(1, n + 1):
        emendas[i] = emendas[i - 1] + {3: 0.35, 4: 3.0}.get(forcas[i - 1], 0.0)
    for i in range(1, n):
        forca = min(forcas[i - 1], 3)
        pausa = max(0.0, p[i].inicio - p[i - 1].fim)
        abre = tempo.chave(p[i].texto) in _ABRE_IDEIA
        custo_corte[i] = max(0.0, [6.0, 1.6, 0.7, 0.0][forca] - 1.5 * min(pausa, 0.8) - (1.2 if abre and not forca else 0))
    melhor = [math.inf] * (n + 1)
    volta = [0] * (n + 1)
    melhor[0] = 0.0
    for j in range(1, n + 1):
        for i in range(j - 1, -1, -1):
            dur = inicio[j] - inicio[i]
            if dur > maximo * 2.2 and j - i > 1:
                break
            if melhor[i] == math.inf:
                continue
            pena = 40 * (minimo - dur) if dur < minimo else 0.0
            pena += 1.1 * max(0.0, dur - maximo) ** 1.5 + 0.10 * abs(dur - 4.8)
            pena += emendas[j - 1] - emendas[i]
            valor = melhor[i] + custo_corte[j] + pena
            if valor < melhor[j]:
                melhor[j], volta[j] = valor, i
    cortes = [n]
    while cortes[-1]:
        cortes.append(volta[cortes[-1]])
    cortes.reverse()
    return list(zip(cortes, cortes[1:]))


_ABRE_IDEIA = set(
    "mas porem entao quando enquanto ate porque so agora depois ai e "
    "but then when while until because so now after and "
    "pero entonces cuando mientras hasta porque ahora despues y".split()
)


def decupar(projeto: Projeto) -> None:
    """Cria as cenas do projeto, todas pendentes de imagem."""
    if any(c.situacao == "aprovada" for c in projeto.cenas):
        raise ErroDeDecupagem("Há cenas aprovadas: refazer a divisão apagaria a aprovação")
    projeto.cenas = [
        Cena(id=f"c{i:03d}", palavras=[a, b], situacao="pendente")
        for i, (a, b) in enumerate(segmentar(projeto.tempos, projeto.roteiro), 1)
    ]
    sincronizar(projeto)


def dividir(projeto: Projeto, id_: str, palavra: int) -> Cena:
    """Divide uma cena na palavra dada (índice na narração). Devolve a nova."""
    c = projeto.cena(id_)
    if not c.palavras[0] < palavra < c.palavras[1]:
        raise ErroDeDecupagem("O ponto de divisão está fora da cena")
    nova = copy.deepcopy(c)
    usados = {x.id for x in projeto.cenas}
    nova.id = next(f"{id_}{letra}" for letra in "bcdefghijklmnopqrstuvwxyz" if f"{id_}{letra}" not in usados)
    nova.palavras, c.palavras = [palavra, c.palavras[1]], [c.palavras[0], palavra]
    for x in (c, nova):
        x.situacao = "sugerida" if x.quadro else "pendente"
        x.enquadramento_inicial = x.enquadramento_final = None
        x.ajuste_manual = False
    nova.ajuste_inicio = 0.0
    projeto.cenas.insert(projeto.cenas.index(c) + 1, nova)
    sincronizar(projeto)
    _conferir_ponto(c, nova)
    return nova


def _conferir_ponto(*cenas: Cena) -> None:
    """O ponto citado só vale na cena que ainda diz a palavra."""
    for x in cenas:
        dito = [tempo.chave(p) for p in x.narracao.split()]
        if not all(tempo.chave(p) in dito for p in x.palavra_movimento.split()):
            x.regiao_interesse, x.palavra_movimento, x.movimento_pedido = None, "", ""


def mover_corte(projeto: Projeto, id_: str, palavra: int) -> None:
    """Muda a palavra em que a cena começa, ajustando a anterior."""
    i = projeto.cenas.index(projeto.cena(id_))
    if i == 0:
        raise ErroDeDecupagem("A primeira cena começa sempre no início")
    antes, c = projeto.cenas[i - 1], projeto.cenas[i]
    if not antes.palavras[0] < palavra < c.palavras[1]:
        raise ErroDeDecupagem("O corte deixaria uma das cenas sem texto")
    antes.palavras[1] = c.palavras[0] = palavra
    c.ajuste_inicio = 0.0
    for x in (antes, c):
        if x.situacao == "aprovada":
            x.situacao = "sugerida"
    sincronizar(projeto)
    _conferir_ponto(antes, c)


# -------------------------------------------------------------------- imagem


def usar_quadro(projeto: Projeto, cena: Cena, biblioteca, quadro: str) -> None:
    """Liga um quadro à cena e copia a origem completa. Só mexe nesta cena."""
    q = biblioteca.quadro(quadro)
    p = biblioteca.pagina(q["pagina"])
    e = biblioteca.edicao(p["edicao"])
    if projeto.edicoes and e["id"] not in projeto.edicoes:
        permitidas = ", ".join(projeto.edicoes)
        raise ErroDeDecupagem(f"{quadro} é da edição {e['numero']}; este projeto só aceita {permitidas}")
    ordem = [x["id"] for x in biblioteca.quadros(edicao=e["id"])].index(quadro) + 1
    cena.quadro = quadro
    cena.arco, cena.revista, cena.edicao = e["arco"] or "", e["revista"], e["numero"]
    cena.pagina_arquivo, cena.pagina_impressa = p["numero"], p["impressa"]
    cena.numero_quadro, cena.ordem_leitura = q["ordem"], ordem
    cena.arquivo_imagem = p["arquivo"]
    impressa = f" (impressa {p['impressa']})" if p["impressa"] else ""
    cena.origem = f"{e['revista']} #{e['numero']}, p. {p['numero']}{impressa}, quadro {q['ordem']}"
    cena.disponibilidade = "disponivel"
    cena.descricao, cena.personagens = q["descricao"], list(q["personagens"])
    cena.acontecimento, cena.emocao = q["acontecimento"], q["emocao"]
    cena.caixa_quadro, cena.revelacao = [round(float(v), 5) for v in q["caixa"]], q["revelacao"]
    cena.regiao_interesse, cena.palavra_movimento = None, ""
    cena.enquadramento_inicial = cena.enquadramento_final = None
    cena.ajuste_manual, cena.movimento_pedido, cena.movimento = False, "", "parado"
    cena.justificativa = ""  # o motivo antigo falava da imagem antiga
    cena.extra.pop("justificativa_automatica", None)
    cena.situacao = "sugerida"
    cena.confianca, cena.motivos = avaliar(cena, q)
    cena.revisao_humana = cena.confianca < 0.75 or bool(cena.motivos)
    _apontar(cena, q)


def _apontar(cena: Cena, q: dict) -> None:
    """Se a narração cita algo que tem região marcada no quadro, a câmera sabe para onde ir."""
    falado = [(_raiz(tempo.chave(t)), t) for t in cena.narracao.split()]
    melhor = None
    for ponto in q["interesse"]:
        nomes = {_raiz(r) for r in _tokens(ponto.get("nome", "")) if r not in _VAZIAS}
        onde = next((i for i, (r, _) in enumerate(falado) if r in nomes), None)
        if onde is not None and (melhor is None or onde > melhor[0]):
            melhor = (onde, ponto)
    if melhor:
        cena.regiao_interesse = list(melhor[1]["caixa"])
        cena.palavra_movimento = falado[melhor[0]][1]


def avaliar(cena: Cena, q: dict, comuns: set[str] = frozenset()) -> tuple[float, list[str]]:
    """Confiança (0 a 1) de que o quadro mostra o que a narração conta, e os motivos de dúvida."""
    motivos = []
    if not (q["descricao"] or q["acontecimento"]):
        return 0.2, ["Quadro sem descrição: ninguém conferiu o que ele mostra."]
    dito = {_raiz(t) for t in _tokens(cena.narracao)} - _VAZIAS - comuns
    nomes = {_raiz(t) for p in q["personagens"] for t in _tokens(p)}
    visto = {_raiz(t) for t in _tokens(f"{q['descricao']} {q['acontecimento']} {' '.join(q['objetos'])}")} - _VAZIAS
    acao = (dito & visto) - nomes
    personagem = dito & nomes
    nota = 0.25 + 0.22 * min(len(acao), 3) + (0.12 if personagem else 0)
    if not acao:
        nota = min(nota, 0.35)
        motivos.append(
            "Só o personagem coincide; o acontecimento não aparece na descrição."
            if personagem
            else "A descrição do quadro não tem nada do que a narração diz."
        )
    if q["confianca"] < 0.6:
        motivos.append("O recorte do quadro foi detectado com pouca certeza.")
    return round(min(nota, 0.95), 2), motivos


def sugerir(projeto: Projeto, biblioteca, *, refazer: bool = False) -> int:
    """Escolhe um quadro para cada cena sem imagem. Cena aprovada nunca é tocada.

    Programação dinâmica: a semelhança de sentido pesa mais, e a ordem da história
    desempata. Voltar atrás é permitido, com custo, porque a narração pode recordar.
    """
    candidatos = []
    for edicao in projeto.edicoes or [e["id"] for e in biblioteca.edicoes()]:
        tipos = {p["id"]: p["tipo"] for p in biblioteca.paginas(edicao)}
        for q in biblioteca.quadros(edicao=edicao):
            if q["descricao"] and tipos[q["pagina"]] not in ("anuncio", "creditos"):
                candidatos.append(q)
    if not candidatos:
        raise ErroDeDecupagem("Nenhum quadro descrito nas edições do projeto. Preencha as fichas primeiro.")
    documentos = [_saco(q) for q in candidatos]
    presenca = Counter(t for d in documentos for t in d)
    idf = {t: math.log(1 + len(candidatos) / (1 + c)) for t, c in presenca.items()}
    livres = [c for c in projeto.cenas if refazer and c.situacao != "aprovada" or not c.quadro]
    if not livres:
        return 0
    m = len(candidatos)
    posicao = {q["id"]: i for i, q in enumerate(candidatos)}
    notas, fixas = [], []
    for c in projeto.cenas:
        dito = Counter(_raiz(t) for t in _tokens(c.narracao) if _raiz(t) not in _VAZIAS)
        norma = math.sqrt(sum((idf.get(t, 0) * v) ** 2 for t, v in dito.items())) or 1
        linha = []
        for d in documentos:
            comum = sum(idf[t] ** 2 * dito[t] * d[t] for t in dito.keys() & d.keys())
            linha.append(comum / (norma * (math.sqrt(sum((idf[t] * v) ** 2 for t, v in d.items())) or 1)))
        notas.append(linha)
        fixas.append(posicao.get(c.quadro) if c not in livres else None)
    # Viterbi sobre a sequência de quadros.
    melhor = [-math.inf] * m
    voltas: list[list[int]] = []
    n = len(projeto.cenas)
    for i in range(n):
        esperado = i / max(n - 1, 1) * (m - 1)
        atual, volta = [-math.inf] * m, [0] * m
        for j in range(m):
            if fixas[i] is not None and fixas[i] != j:
                continue
            base = 3.2 * notas[i][j] - 0.25 * abs(j - esperado) / m
            if i == 0:
                atual[j] = base
                continue
            for k in range(m):
                if melhor[k] == -math.inf:
                    continue
                salto = j - k
                custo = 0.30 if salto == 0 else 0.02 * min(salto - 1, 25) if salto > 0 else 0.45 + 0.03 * min(-salto, 25)
                if melhor[k] + base - custo > atual[j]:
                    atual[j], volta[j] = melhor[k] + base - custo, k
        melhor = atual
        voltas.append(volta)
    j = max(range(m), key=lambda x: melhor[x])
    caminho = [j]
    for i in range(n - 1, 0, -1):
        j = voltas[i][j]
        caminho.append(j)
    caminho.reverse()
    comuns = {t for t, c in presenca.items() if c > 0.4 * m}
    for c, j, linha in zip(projeto.cenas, caminho, notas):
        if c not in livres:
            continue
        if linha[j] < 0.03:
            c.quadro, c.situacao, c.disponibilidade = None, "pendente", "pendente"
            c.confianca, c.motivos = 0.0, ["Nenhum quadro descrito corresponde a este trecho."]
            continue
        usar_quadro(projeto, c, biblioteca, candidatos[j]["id"])
        c.confianca, c.motivos = avaliar(c, candidatos[j], comuns)
        c.revisao_humana = True
    return sum(1 for c in livres if c.quadro)


# ----------------------------------------------------------- texto em português


_VAZIAS_TEXTO = """a o as os um uma uns umas de da do das dos em na no nas nos por pela pelo para pra com sem e ou mas
que se ele ela eles elas seu sua seus suas isso isto esse essa este esta aquele aquela ja nao sim so tambem muito mais
menos como quando onde enquanto ate depois antes entao ai la ali aqui foi era ser estava esta estao tinha tem ter havia
ha vai ia ao aos lhe me te nos quem qual cada todo toda todos todas outro outra mesmo mesma ainda sobre entre
the of to in on at for with and or but that he she they his her their this is was were be been has had not it its as an
el la los las un una unos y en con por para que su sus se lo le es era fue no ya muy mas pero""".split()


def _sem_acento(texto: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn")


def _tokens(texto: str) -> list[str]:
    return re.findall(r"[a-z0-9]{2,}", _sem_acento(texto.casefold()))


_FINS = (
    "amentos amento imentos imento acoes acao ando endo indo aram eram iram avam iam aria eria iria ados adas ido idos "
    "ada ado idas ida ava ou eu iu ar er ir as os es am em a o e s ing ed ly"
).split()


def _raiz(t: str) -> str:
    """Radical aproximado: junta 'explodiu', 'explode' e 'explosão' só em parte, sem dicionário."""
    for fim in _FINS:
        if t.endswith(fim) and len(t) - len(fim) >= 4:
            return t[: -len(fim)][:7]
    return t[:7]


_VAZIAS = {_raiz(t) for t in _VAZIAS_TEXTO}


def _saco(q: dict) -> Counter:
    saco: Counter = Counter()
    for texto, peso in (
        (q["acontecimento"], 1.5),
        (q["descricao"], 1.0),
        (" ".join(q["objetos"]), 1.0),
        (" ".join(q["personagens"]), 0.4),
        (q["emocao"], 0.3),
    ):
        for t in _tokens(texto):
            r = _raiz(t)
            if r not in _VAZIAS:
                saco[r] += peso
    return saco


def importar_correspondencia(projeto: Projeto, biblioteca, escolhas: Iterable[dict], por: str) -> int:
    """Aplica escolhas feitas por quem leu a revista: [{cena, quadro, justificativa, ...}].

    Item sem `quadro` descreve o que falta: acontecimento, necessidade, origem provável e movimento previsto.
    """
    n = 0
    for e in escolhas:
        c = projeto.cena(e["cena"])
        if c.situacao == "aprovada":
            raise ErroDeDecupagem(f"{c.id} já foi aprovada; reprove antes de trocar")
        campos = [
            "justificativa",
            "palavra_movimento",
            "regiao_interesse",
            "transicao",
            "revelacao",
            "efeito_sonoro",
            "emocao",
            "confianca",
        ]
        if e.get("quadro"):
            usar_quadro(projeto, c, biblioteca, e["quadro"])
        elif c.quadro:
            raise ErroDeDecupagem(f"{c.id} já tem imagem; diga qual quadro entra no lugar")
        else:
            campos += ["acontecimento", "necessidade", "origem", "personagens"]
        for campo in campos:
            if campo in e:
                setattr(c, campo, e[campo])
        c.movimento_pedido = e.get("movimento", "")
        if c.movimento_pedido not in ("", *MOVIMENTOS) or c.transicao not in TRANSICOES:
            raise ErroDeDecupagem(f"{c.id}: movimento ou transição desconhecidos")
        if "transicao" in e:
            c.extra["transicao_manual"] = True
        c.extra["escolhido_por"] = por
        if "confianca" in e:
            c.motivos = []
        c.revisao_humana = c.confianca < 0.75 or bool(c.motivos)
        n += 1
    return n
