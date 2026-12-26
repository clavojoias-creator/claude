"""Fichas de leitura: a página numerada e o formulário para descrever cada quadro.

É o passo em que alguém entende a história. A imagem traz os quadros numerados e uma régua
de 0 a 1 nas bordas; o JSON traz os campos vazios e as falas já lidas. Quem preenche pode
ser uma pessoa ou o Claude olhando a imagem. Nada é inventado pelo código.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .. import imagem

LADO = 1700
MARGEM = 46
CORES = {"balao": (0, 170, 0), "recordatorio": (220, 120, 0), "solto": (200, 0, 200)}


class ErroDeFicha(ValueError):
    pass


def desenhar(biblioteca, pagina: str) -> np.ndarray:
    dados = biblioteca.pagina(pagina)
    img, _ = imagem.limitar(imagem.ler(biblioteca.pasta / dados["arquivo"]), LADO)
    h, w = img.shape[:2]
    for t in biblioteca.textos(pagina):
        cv2.polylines(img, [np.int32([[x * w, y * h] for x, y in t["poligono"]])], True, CORES[t["tipo"]], 2, cv2.LINE_AA)
    for q in biblioteca.quadros(pagina=pagina):
        pontos = np.int32([[x * w, y * h] for x, y in q["poligono"]])
        cv2.polylines(img, [pontos], True, (0, 0, 255), 4, cv2.LINE_AA)
        x, y = int(q["caixa"][0] * w) + 8, int(q["caixa"][1] * h) + 8
        rotulo = str(q["ordem"])
        largura = 26 + 26 * len(rotulo)
        cv2.rectangle(img, (x, y), (x + largura, y + 50), (0, 0, 255), -1)
        cv2.putText(img, rotulo, (x + 11, y + 39), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (255, 255, 255), 3, cv2.LINE_AA)
    folha = cv2.copyMakeBorder(img, MARGEM, 0, MARGEM, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    for i in range(21):
        v = i / 20
        x, y = MARGEM + int(v * (w - 1)), MARGEM + int(v * (h - 1))
        traco = 14 if i % 2 == 0 else 7
        cv2.line(folha, (x, MARGEM - traco), (x, MARGEM), (0, 0, 0), 2)
        cv2.line(folha, (MARGEM - traco, y), (MARGEM, y), (0, 0, 0), 2)
        if i % 2 == 0:
            cv2.putText(folha, f"{v:.1f}", (min(x - 14, MARGEM + w - 32), 26), 0, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(folha, f"{v:.1f}", (2, min(y + 6, MARGEM + h - 4)), 0, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return folha


def exportar(biblioteca, edicao: str, pasta: str | Path) -> Path:
    """Grava uma imagem por página e um `fichas.json`. Descrições já feitas vêm preenchidas."""
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    paginas = []
    for p in biblioteca.paginas(edicao):
        nome = p["id"].replace("/", "-") + ".jpg"
        imagem.gravar(pasta / nome, desenhar(biblioteca, p["id"]), 88)
        falas: dict = {}
        for t in biblioteca.textos(p["id"]):
            falas.setdefault(t["quadro"], []).append(t["texto"])
        paginas.append(
            {
                "pagina": p["id"],
                "imagem": nome,
                "tipo": p["tipo"],
                "impressa": p["impressa"],
                "duvidas_no_recorte": p["avisos"] if p["revisar"] else [],
                # Quem olhou a imagem marca true se os números e a ordem estão certos.
                "recorte_conferido": not p["revisar"],
                "corrigir_quadros": None,
                "quadros": [
                    {
                        "quadro": q["id"],
                        **{k: q[k] for k in ("descricao", "personagens", "acontecimento", "emocao", "objetos")},
                        "interesse": q["interesse"],
                        "revelacao": q["revelacao"],
                        "falas_lidas": falas.get(q["id"], []),
                    }
                    for q in biblioteca.quadros(pagina=p["id"])
                ],
            }
        )
    arquivo = pasta / "fichas.json"
    arquivo.write_text(json.dumps({"edicao": edicao, "paginas": paginas}, ensure_ascii=False, indent=1), encoding="utf-8")
    return arquivo


def importar(biblioteca, arquivo: str | Path, por: str) -> dict:
    """Leva as fichas preenchidas para a biblioteca. Devolve o que entrou e o que falta."""
    if not por.strip():
        raise ErroDeFicha("Informe quem descreveu os quadros")
    dados = json.loads(Path(arquivo).read_text(encoding="utf-8-sig"))
    feitos, vazios = 0, []
    for p in dados["paginas"]:
        biblioteca.classificar(p["pagina"], p["tipo"], p.get("impressa"))
        if p.get("corrigir_quadros"):
            biblioteca.corrigir_quadros(p["pagina"], p["corrigir_quadros"])
        elif p.get("recorte_conferido"):
            biblioteca.confirmar_recorte(p["pagina"])
        for q in p["quadros"]:
            if not (q.get("descricao") or q.get("acontecimento")):
                vazios.append(q["quadro"])
                continue
            biblioteca.descrever(
                q["quadro"],
                descricao=q.get("descricao", ""),
                personagens=q.get("personagens", []),
                acontecimento=q.get("acontecimento", ""),
                emocao=q.get("emocao", ""),
                objetos=q.get("objetos", []),
                interesse=q.get("interesse", []),
                revelacao=bool(q.get("revelacao")),
                por=por,
            )
            feitos += 1
    return {"descritos": feitos, "sem_descricao": vazios}
