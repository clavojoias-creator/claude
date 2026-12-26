"""Tempo de cada palavra da narração.

O áudio manda no ritmo. Este módulo devolve sempre a mesma estrutura, seja qual for a
origem dos tempos, e registra o quanto dá para confiar nela:

1. caractere a caractere, gravado pela própria síntese (ElevenLabs with-timestamps);
2. alinhamento forçado (ElevenLabs Forced Alignment, WhisperX);
3. transcrição com tempo por palavra (faster-whisper, Whisper);
4. legenda SRT/VTT: tempo real só no começo e no fim de cada bloco;
5. só o áudio e o roteiro: encaixa a pontuação nas pausas reais da voz;
6. só o roteiro: estimativa, que nunca deve ser usada na montagem final.

Nenhuma função aqui gera voz nem chama serviço externo.
"""

from __future__ import annotations

import json
import re
import subprocess
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

SILABAS_POR_SEGUNDO = 5.8
FORCA = {",": 1, ";": 2, ":": 2, "—": 2, "–": 2, ".": 3, "!": 3, "?": 3, "…": 3}


class ErroDeTempo(ValueError):
    pass


@dataclass(frozen=True)
class Palavra:
    texto: str
    inicio: float
    fim: float
    confianca: float = 1.0


@dataclass
class Narracao:
    palavras: list[Palavra]
    duracao: float
    origem: str
    avisos: list[str] = field(default_factory=list)

    @property
    def real(self) -> bool:
        """Falso quando os tempos são estimativa sem áudio."""
        return self.origem != "estimado"

    @property
    def texto(self) -> str:
        return " ".join(p.texto for p in self.palavras)

    def deslocar(self, segundos: float) -> Narracao:
        novas = [replace(p, inicio=p.inicio + segundos, fim=p.fim + segundos) for p in self.palavras]
        return Narracao(novas, self.duracao + segundos, self.origem, list(self.avisos))

    def para_json(self) -> dict:
        return {
            "origem": self.origem,
            "duracao": round(self.duracao, 3),
            "avisos": self.avisos,
            "palavras": [[p.texto, round(p.inicio, 3), round(p.fim, 3), round(p.confianca, 2)] for p in self.palavras],
        }

    @classmethod
    def de_json(cls, d: dict) -> Narracao:
        return cls([Palavra(*p) for p in d["palavras"]], d["duracao"], d["origem"], list(d.get("avisos", [])))


# ----------------------------------------------------------------------- texto


def chave(texto: str) -> str:
    """Forma de comparação: minúscula, sem acento e sem pontuação."""
    sem = unicodedata.normalize("NFD", texto.casefold())
    return "".join(c for c in sem if c.isalnum())


def silabas(palavra: str) -> float:
    """Peso aproximado de uma palavra na fala. Vale para português, espanhol e inglês."""
    digitos = sum(c.isdigit() for c in palavra)
    limpa = "".join(c for c in unicodedata.normalize("NFD", palavra.casefold()) if c.isalpha())
    grupos = len(re.findall(r"[aeiouy]+", limpa))
    return max(1.0, grupos + 2.3 * digitos)


def forca_da_pausa(palavra: str) -> int:
    """0 se não há pontuação no fim da palavra; de 1 (vírgula) a 3 (ponto)."""
    fim = palavra.rstrip("\"'”’»)]*_")
    if fim.endswith("..."):
        return 3
    return FORCA.get(fim[-1:], 0)


def separar(roteiro: str) -> tuple[list[str], list[int]]:
    """Palavras do roteiro e a força da pausa depois de cada uma (4 = fim de parágrafo)."""
    palavras: list[str] = []
    forcas: list[int] = []
    for paragrafo in re.split(r"\n\s*\n", re.sub(r"<[^>]*>", " ", roteiro)):
        antes = len(palavras)
        for bruta in paragrafo.split():
            if chave(bruta):
                palavras.append(bruta)
                forcas.append(forca_da_pausa(bruta))
            elif palavras and len(palavras) > antes:
                forcas[-1] = max(forcas[-1], forca_da_pausa(bruta))  # travessão ou reticências soltas
        if len(palavras) > antes:
            forcas[-1] = 4
    return palavras, forcas


# ----------------------------------------------------------- leitura de tempos


def carregar(caminho: str | Path) -> Narracao:
    """Lê os tempos de um arquivo JSON, SRT ou VTT, reconhecendo o formato."""
    caminho = Path(caminho)
    texto = caminho.read_text(encoding="utf-8-sig")
    if caminho.suffix.lower() in (".srt", ".vtt") or "-->" in texto[:400]:
        return _de_legenda(texto)
    try:
        dados = json.loads(texto)
    except json.JSONDecodeError as erro:
        raise ErroDeTempo(f"{caminho.name}: não é JSON, SRT nem VTT válido ({erro})") from erro
    narracao = interpretar(dados)
    if narracao is None:
        raise ErroDeTempo(f"{caminho.name}: formato de tempos não reconhecido")
    return narracao


def interpretar(dados: dict | list) -> Narracao | None:
    if isinstance(dados, list):
        if dados and all(isinstance(d, dict) and ("word" in d or "text" in d) and "start" in d for d in dados):
            return _de_palavras(dados, "transcricao")
        return None
    if "palavras" in dados and "origem" in dados:
        return Narracao.de_json(dados)
    for campo in ("alignment", "normalized_alignment"):
        bloco = dados.get(campo)
        if bloco and "character_start_times_seconds" in bloco:
            return _de_caracteres(
                bloco["characters"],
                bloco["character_start_times_seconds"],
                bloco["character_end_times_seconds"],
            )
    if "character_start_times_seconds" in dados:
        return _de_caracteres(dados["characters"], dados["character_start_times_seconds"], dados["character_end_times_seconds"])
    if dados.get("words") and "segments" not in dados:
        return _de_palavras(dados["words"], "alinhamento forçado" if "loss" in dados else "transcricao")
    if dados.get("word_segments"):
        return _de_palavras(dados["word_segments"], "whisperx")
    segmentos = dados.get("segments")
    if segmentos:
        palavras = [p for s in segmentos for p in s.get("words", [])]
        if palavras:
            return _de_palavras(palavras, "transcricao")
        return _de_blocos([(s["start"], s["end"], s["text"]) for s in segmentos])
    return None


def _de_caracteres(letras: list[str], inicios: list[float], fins: list[float]) -> Narracao:
    if not len(letras) == len(inicios) == len(fins):
        raise ErroDeTempo("Listas de caracteres e de tempos com tamanhos diferentes")
    palavras: list[Palavra] = []
    atual, ini, fim, em_marca = "", 0.0, 0.0, False
    for letra, a, b in [*zip(letras, inicios, fins), (" ", 0.0, 0.0)]:
        if letra == "<":
            em_marca = True
        if em_marca or letra.isspace():
            em_marca = em_marca and letra != ">"
            if chave(atual):
                palavras.append(Palavra(atual, ini, fim))
            atual = ""
            continue
        if not atual:
            ini = float(a)
        atual, fim = atual + letra, float(b)
    return Narracao(palavras, float(max(fins, default=0.0)), "síntese")


def _de_palavras(itens: list[dict], origem: str) -> Narracao:
    """Aceita as variações word/text e score/probability/loss. Palavra sem tempo é
    encaixada entre as vizinhas (o WhisperX não dá tempo a números)."""
    textos, tempos, notas = [], [], []
    for item in itens:
        texto = str(item.get("word", item.get("text", ""))).strip()
        if item.get("type") in ("spacing", "audio_event") or not chave(texto):
            continue
        a, b = item.get("start"), item.get("end")
        textos.append(texto)
        tempos.append((float(a), float(b)) if a is not None and b is not None else None)
        nota = item.get("score", item.get("probability"))
        notas.append(float(nota) if nota is not None else 1.0)
    if not any(tempos):
        raise ErroDeTempo("Nenhuma palavra com tempo no arquivo")
    completos, sem = _interpolar(textos, tempos)
    palavras = [
        Palavra(t, a, b, min(1.0, max(0.0, n)) if tempos[i] else 0.5)
        for i, (t, (a, b), n) in enumerate(zip(textos, completos, notas))
    ]
    avisos = [f"{sem} palavra(s) sem tempo próprio foram encaixadas entre as vizinhas."] if sem else []
    return Narracao(palavras, palavras[-1].fim, origem, avisos)


def _interpolar(textos: list[str], tempos: list[tuple[float, float] | None]) -> tuple[list[tuple[float, float]], int]:
    """Preenche os buracos repartindo o espaço livre pelo peso das palavras."""
    saida = list(tempos)
    sem = 0
    i = 0
    while i < len(saida):
        if saida[i] is not None:
            i += 1
            continue
        j = i
        while j < len(saida) and tempos[j] is None:
            j += 1
        pesos = [silabas(t) for t in textos[i:j]]
        natural = sum(pesos) / SILABAS_POR_SEGUNDO
        if i > 0 and j < len(saida):
            a, b = saida[i - 1][1], tempos[j][0]
            b = max(b, a + 0.01)
        elif i > 0:
            a = saida[i - 1][1]
            b = a + natural
        else:
            b = tempos[j][0]
            a = max(0.0, b - natural)
        passos = np.concatenate([[0.0], np.cumsum(pesos)]) / sum(pesos)
        for k in range(i, j):
            saida[k] = (a + (b - a) * passos[k - i], a + (b - a) * passos[k - i + 1])
        sem += j - i
        i = j
    return saida, sem


_MARCA = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{1,2})[.,](\d{1,3})\s*-->\s*(?:(\d+):)?(\d{1,2}):(\d{1,2})[.,](\d{1,3})")


def _de_legenda(texto: str) -> Narracao:
    blocos = []
    atual: list | None = None
    for linha in [*texto.splitlines(), ""]:
        achou = _MARCA.search(linha)
        if achou:
            h1, m1, s1, d1, h2, m2, s2, d2 = achou.groups()

            def seg(h, m, s, d) -> float:
                return int(h or 0) * 3600 + int(m) * 60 + int(s) + int(d.ljust(3, "0")) / 1000

            atual = [seg(h1, m1, s1, d1), seg(h2, m2, s2, d2), ""]
        elif not linha.strip():
            if atual and atual[2]:
                blocos.append(tuple(atual))
            atual = None
        elif atual is not None:
            atual[2] = f"{atual[2]} {re.sub(r'<[^>]*>', '', linha)}".strip()
    if not blocos:
        raise ErroDeTempo("Legenda sem nenhum bloco de texto")
    return _de_blocos(blocos)


def _de_blocos(blocos: Iterable[tuple[float, float, str]]) -> Narracao:
    palavras = []
    for a, b, texto in blocos:
        itens = [t for t in texto.split() if chave(t)]
        if not itens:
            continue
        passos = np.concatenate([[0.0], np.cumsum([silabas(t) for t in itens])])
        passos = a + (b - a) * passos / passos[-1]
        palavras += [Palavra(t, float(p), float(q), 0.6) for t, p, q in zip(itens, passos, passos[1:])]
    if not palavras:
        raise ErroDeTempo("Nenhum texto com tempo no arquivo")
    aviso = "Tempo real só por bloco; dentro do bloco as palavras foram repartidas."
    return Narracao(palavras, palavras[-1].fim, "legenda", [aviso])


def juntar(partes: list[tuple[Narracao, float]]) -> Narracao:
    """Une narrações gravadas em blocos. Cada item traz a duração real do seu áudio."""
    palavras, avisos, inicio = [], [], 0.0
    for narracao, duracao in partes:
        if narracao.palavras and narracao.palavras[-1].fim > duracao + 0.25:
            raise ErroDeTempo(f"Os tempos passam da duração do áudio ({narracao.palavras[-1].fim:.2f} s de {duracao:.2f} s)")
        palavras += narracao.deslocar(inicio).palavras
        avisos += narracao.avisos
        inicio += duracao
    origens = {n.origem for n, _ in partes}
    return Narracao(palavras, inicio, origens.pop() if len(origens) == 1 else "mista", avisos)


# ---------------------------------------------------------- roteiro e transcrição


def casar_roteiro(roteiro: str, narracao: Narracao) -> tuple[Narracao, float]:
    """Passa os tempos da transcrição para as palavras exatas do roteiro.

    Devolve também a cobertura (0 a 1): a parte do roteiro que foi de fato ouvida.
    Cobertura baixa quer dizer que o áudio não é deste roteiro.
    """
    palavras, _ = separar(roteiro)
    if not palavras:
        raise ErroDeTempo("Roteiro vazio")
    ouvidas = narracao.palavras
    comparador = SequenceMatcher(None, [chave(p) for p in palavras], [chave(p.texto) for p in ouvidas], autojunk=False)
    tempos: list[tuple[float, float] | None] = [None] * len(palavras)
    notas = [0.5] * len(palavras)
    for bloco in comparador.get_matching_blocks():
        for k in range(bloco.size):
            p = ouvidas[bloco.b + k]
            tempos[bloco.a + k] = (p.inicio, p.fim)
            notas[bloco.a + k] = p.confianca
    achadas = sum(t is not None for t in tempos)
    cobertura = achadas / len(palavras)
    if not achadas:
        raise ErroDeTempo("O áudio não corresponde a este roteiro: nenhuma palavra coincide")
    completos, _ = _interpolar(palavras, tempos)
    novas = [Palavra(t, a, b, n) for t, (a, b), n in zip(palavras, completos, notas)]
    avisos = list(narracao.avisos)
    if cobertura < 0.9:
        avisos.append(f"Só {cobertura:.0%} das palavras do roteiro foram encontradas no áudio.")
    return Narracao(novas, max(narracao.duracao, novas[-1].fim), narracao.origem, avisos), cobertura


# --------------------------------------------------------------- pausas reais


def ler_audio(caminho: str | Path, taxa: int = 16000) -> np.ndarray:
    """Amostras mono em ponto flutuante, por meio do ffmpeg."""
    comando = ["ffmpeg", "-v", "error", "-i", str(caminho), "-ac", "1", "-ar", str(taxa), "-f", "s16le", "-"]
    processo = subprocess.run(comando, capture_output=True)
    if processo.returncode or not processo.stdout:
        raise ErroDeTempo(f"Áudio ilegível: {processo.stderr.decode('utf-8', 'replace').strip()[:300]}")
    return np.frombuffer(processo.stdout, np.int16).astype(np.float32) / 32768


def pausas(amostras: np.ndarray, taxa: int = 16000, minimo: float = 0.12) -> list[tuple[float, float]]:
    """Silêncios da voz (início e fim em segundos), com limiar relativo à gravação."""
    passo = taxa // 100
    n = len(amostras) // passo
    if n < 10:
        return []
    quadros = amostras[: n * passo].reshape(n, passo)
    db = 20 * np.log10(np.sqrt((quadros**2).mean(axis=1)) + 1e-6)
    voz, fundo = float(np.percentile(db, 85)), float(np.percentile(db, 4))
    limiar = float(np.clip(fundo + 0.35 * (voz - fundo), voz - 38, voz - 16))
    # Média de 30 ms: um estalo no meio do silêncio não divide a pausa.
    suave = np.convolve(db, np.ones(3) / 3, mode="same")
    quieto = np.concatenate([[False], suave < limiar, [False]]).astype(np.int8)
    bordas = np.flatnonzero(np.diff(quieto))
    return [(float(a) / 100, float(b) / 100) for a, b in zip(bordas[::2], bordas[1::2]) if (b - a) / 100 >= minimo]


def por_pausas(roteiro: str, amostras: np.ndarray, taxa: int = 16000) -> Narracao:
    """Alinha o roteiro ao áudio encaixando a pontuação nas pausas da voz.

    Serve quando não há tempos gravados nem alinhador instalado. Entre duas pausas as
    palavras são repartidas pelo número de sílabas, então a precisão é de frase.
    """
    palavras, forcas = separar(roteiro)
    if not palavras:
        raise ErroDeTempo("Roteiro vazio")
    duracao = len(amostras) / taxa
    silencios = pausas(amostras, taxa)
    inicio, fim = 0.0, duracao
    if silencios and silencios[0][0] <= 0.05:
        inicio = silencios.pop(0)[1]
    if silencios and silencios[-1][1] >= duracao - 0.05:
        fim = silencios.pop()[0]
    # Tempo de fala acumulado, sem contar os silêncios.
    dur = np.array([b - a for a, b in silencios])
    fala = np.array([a for a, _ in silencios]) - inicio - np.concatenate([[0.0], np.cumsum(dur)])[: len(dur)]
    total = fim - inicio - dur.sum()
    if total <= 0.2:
        raise ErroDeTempo("O áudio não tem fala suficiente para alinhar")
    pesos = np.array([silabas(p) + 0.35 for p in palavras])
    acumulado = np.cumsum(pesos)
    ritmo = total / acumulado[-1]
    marcas = _encaixar(fala, dur, acumulado, np.array(forcas), ritmo, total)

    pontos_fala = [0.0, *(float(fala[j]) for _, j in marcas), float(total)]
    pontos_peso = [0.0, *(float(acumulado[k]) for k, _ in marcas), float(acumulado[-1])]
    ini_fala = np.interp(np.concatenate([[0.0], acumulado[:-1]]), pontos_peso, pontos_fala)
    fim_fala = np.interp(acumulado, pontos_peso, pontos_fala)

    def relogio(t: float, depois: bool) -> float:
        """Do tempo de fala para o tempo do áudio, somando os silêncios anteriores."""
        margem = 1e-6 if depois else -1e-6
        return float(inicio + t + dur[: np.searchsorted(fala, t + margem)].sum())

    saida = []
    ritmos = np.diff(pontos_fala) / np.maximum(np.diff(pontos_peso), 1e-6) / ritmo
    for i, texto in enumerate(palavras):
        trecho = min(int(np.searchsorted(pontos_peso, acumulado[i] - 1e-6)) - 1, len(ritmos) - 1)
        desvio = abs(np.log(max(ritmos[trecho], 1e-3)))
        nota = float(np.clip(0.85 - 0.9 * desvio, 0.2, 0.8))
        saida.append(Palavra(texto, relogio(ini_fala[i], True), relogio(fim_fala[i], False), nota))
    fortes = [i for i, f in enumerate(forcas[:-1]) if f >= 3]
    presas = {k for k, _ in marcas}
    avisos = ["Tempos por pausa da voz: a precisão é de frase, não de palavra."]
    if fortes and sum(i in presas for i in fortes) < 0.7 * len(fortes):
        avisos.append("Muitos finais de frase sem pausa correspondente: confira se o áudio é deste roteiro.")
    return Narracao(saida, duracao, "pausas", avisos)


def _encaixar(
    fala: np.ndarray, dur: np.ndarray, acumulado: np.ndarray, forcas: np.ndarray, ritmo: float, total: float
) -> list[tuple[int, int]]:
    """Programação dinâmica: pares (palavra que termina na pausa, pausa)."""
    pular = np.array([0.0, 0.35, 0.9, 2.2, 3.2])[forcas]
    pular[-1] = 0.0
    pulo_ate = np.concatenate([[0.0], np.cumsum(pular)])  # custo de ignorar as pontuações 0..k-1
    base = np.array([3.4, 0.5, 0.2, 0.0, 0.0])[forcas]
    ignorar = 0.5 + 4.0 * np.minimum(dur, 0.9)
    ig_ate = np.concatenate([[0.0], np.cumsum(ignorar)])
    janela = max(5.0, 0.07 * total)
    # Estado inicial: palavra -1, fala 0.
    estados: list[tuple[np.ndarray, np.ndarray, list]] = [(np.array([-1]), np.array([0.0]), [None])]
    tempos = [0.0]
    ordem = [-1]
    for j in range(len(fala)):
        ks = np.flatnonzero(np.abs(acumulado * ritmo - fala[j]) <= janela)
        ks = ks[ks < len(acumulado) - 1]
        custo = np.full(len(ks), np.inf)
        volta: list = [None] * len(ks)
        for e in range(max(0, len(estados) - 6), len(estados)):
            ks0, c0, _ = estados[e]
            if not len(ks) or not len(ks0):
                continue
            peso0 = np.where(ks0 >= 0, acumulado[np.maximum(ks0, 0)], 0.0)
            esperado = (acumulado[ks][:, None] - peso0[None]) * ritmo
            observado = fala[j] - tempos[e]
            sigma = 0.13 * np.maximum(esperado, 0.0) + 0.09
            erro = (observado - esperado) / sigma
            passo = c0[None] + 0.5 * erro**2 + 0.35 * np.log(sigma / 0.09)
            passo += pulo_ate[ks][:, None] - pulo_ate[ks0 + 1][None]
            passo += ig_ate[j] - ig_ate[ordem[e] + 1]
            passo = np.where(ks[:, None] > ks0[None], passo, np.inf)
            melhor = passo.argmin(axis=1)
            valor = passo[np.arange(len(ks)), melhor]
            troca = valor < custo
            custo = np.where(troca, valor, custo)
            for i in np.flatnonzero(troca):
                volta[i] = (e, int(melhor[i]))
        # Pausa longa combina com ponto final; curta combina com vírgula.
        ajuste = np.where(forcas[ks] >= 3, 1.2 * max(0.0, 0.30 - dur[j]) / 0.30, 1.4 * max(0.0, dur[j] - 0.55))
        estados.append((ks, custo + base[ks] + ajuste, volta))
        tempos.append(float(fala[j]))
        ordem.append(j)
    # Final: da última pausa casada até o fim do texto.
    melhor_fim, onde = np.inf, None
    for e in range(len(estados)):
        ks0, c0, _ = estados[e]
        if not len(ks0):
            continue
        peso0 = np.where(ks0 >= 0, acumulado[np.maximum(ks0, 0)], 0.0)
        esperado = (acumulado[-1] - peso0) * ritmo
        sigma = 0.13 * np.maximum(esperado, 0.0) + 0.09
        custo = c0 + 0.5 * ((total - tempos[e] - esperado) / sigma) ** 2 + 0.35 * np.log(sigma / 0.09)
        custo += pulo_ate[-1] - pulo_ate[ks0 + 1] + ig_ate[-1] - ig_ate[ordem[e] + 1]
        i = int(np.argmin(custo))
        if custo[i] < melhor_fim:
            melhor_fim, onde = float(custo[i]), (e, i)
    marcas = []
    while onde and onde[0] > 0:
        e, i = onde
        marcas.append((int(estados[e][0][i]), ordem[e]))
        onde = estados[e][2][i]
    return marcas[::-1]


# ------------------------------------------------------------------ estimativa


def estimar(roteiro: str, silabas_por_segundo: float = SILABAS_POR_SEGUNDO) -> Narracao:
    """Tempos aproximados, para planejar antes de existir narração."""
    palavras, forcas = separar(roteiro)
    if not palavras:
        raise ErroDeTempo("Roteiro vazio")
    descanso = [0.0, 0.18, 0.28, 0.45, 0.70]
    t, saida = 0.0, []
    for texto, forca in zip(palavras, forcas):
        fim = t + silabas(texto) / silabas_por_segundo
        saida.append(Palavra(texto, t, fim, 0.3))
        t = fim + descanso[forca]
    aviso = "Tempos estimados, sem áudio. Não usar na montagem final."
    return Narracao(saida, t, "estimado", [aviso])


# ----------------------------------------------------------------------- busca


def localizar(narracao: Narracao, trecho: str, apos: int = 0) -> tuple[int, int]:
    """Índices (primeira palavra, última + 1) de um trecho falado, a partir de `apos`."""
    alvo = [chave(t) for t in trecho.split() if chave(t)]
    if not alvo:
        raise ErroDeTempo("Trecho vazio")
    falado = [chave(p.texto) for p in narracao.palavras]
    for i in range(apos, len(falado) - len(alvo) + 1):
        if falado[i : i + len(alvo)] == alvo:
            return i, i + len(alvo)
    raise ErroDeTempo(f"Trecho não encontrado na narração: {trecho!r}")


def frases(narracao: Narracao) -> list[tuple[int, int]]:
    """Intervalos de palavras de cada frase, pela pontuação forte."""
    saida, inicio = [], 0
    for i, p in enumerate(narracao.palavras):
        if forca_da_pausa(p.texto) >= 3:
            saida.append((inicio, i + 1))
            inicio = i + 1
    if inicio < len(narracao.palavras):
        saida.append((inicio, len(narracao.palavras)))
    return saida
