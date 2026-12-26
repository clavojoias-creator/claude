"""Troca de arquivo que nunca deixa o destino pela metade."""

from __future__ import annotations

import time
from pathlib import Path


def trocar(novo: Path, destino: Path, espera: float = 2.0) -> None:
    """Põe `novo` no lugar de `destino`.

    No Windows a troca é recusada enquanto outro programa (antivírus, editor, navegador)
    estiver com o destino aberto. Quase sempre isso dura décimos de segundo, então vale insistir.
    """
    limite = time.monotonic() + espera
    while True:
        try:
            novo.replace(destino)
            return
        except PermissionError as erro:
            if time.monotonic() >= limite:
                raise PermissionError(f"Outro programa está usando {destino.name}. Feche-o e tente de novo.") from erro
            time.sleep(0.05)
