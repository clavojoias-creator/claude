"""Leitura e gravação de imagens.

No Windows, cv2.imread/imwrite falham em silêncio quando o caminho tem acento
("Edição especial", "Colección"). Aqui o arquivo é lido como bytes e só depois decodificado,
então qualquer caminho funciona.
"""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

# Páginas de quadrinhos em alta passam fácil do limite padrão do Pillow (89 MP).
Image.MAX_IMAGE_PIXELS = 400_000_000


def decodificar(dados: bytes) -> np.ndarray:
    """Bytes de imagem -> matriz BGR de 8 bits, já com a rotação EXIF aplicada."""
    with Image.open(io.BytesIO(dados)) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
            img = img.convert("RGBA")
            fundo = Image.new("RGBA", img.size, (255, 255, 255, 255))
            img = Image.alpha_composite(fundo, img)
        elif img.mode.startswith("I;16") or img.mode in ("I", "F"):
            m = np.asarray(img, dtype=np.float32)
            topo = 65535.0 if m.max() > 255 else 255.0
            img = Image.fromarray(np.clip(m / topo * 255, 0, 255).astype(np.uint8))
        rgb = np.asarray(img.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def dimensoes(dados: bytes) -> tuple[int, int]:
    """(largura, altura) sem decodificar os pixels, já considerando a rotação EXIF."""
    with Image.open(io.BytesIO(dados)) as img:
        largura, altura = img.size
        if img.getexif().get(0x0112) in (5, 6, 7, 8):
            largura, altura = altura, largura
    return largura, altura


def ler(caminho: str | Path) -> np.ndarray:
    return decodificar(Path(caminho).read_bytes())


def codificar(imagem: np.ndarray, qualidade: int = 92, ext: str = ".jpg") -> bytes:
    opcoes = {
        ".jpg": [cv2.IMWRITE_JPEG_QUALITY, qualidade],
        ".jpeg": [cv2.IMWRITE_JPEG_QUALITY, qualidade],
        ".webp": [cv2.IMWRITE_WEBP_QUALITY, qualidade],
    }.get(ext, [])
    ok, buf = cv2.imencode(ext, imagem, opcoes)
    if not ok:
        raise ValueError(f"Não foi possível codificar a imagem como {ext}")
    return buf.tobytes()


def gravar(caminho: str | Path, imagem: np.ndarray, qualidade: int = 92) -> Path:
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_bytes(codificar(imagem, qualidade, caminho.suffix.lower() or ".png"))
    return caminho


def limitar(imagem: np.ndarray, maior_lado: int) -> tuple[np.ndarray, float]:
    """Reduz para caber em maior_lado. Devolve (imagem, escala aplicada)."""
    h, w = imagem.shape[:2]
    escala = min(1.0, maior_lado / max(h, w))
    if escala == 1.0:
        return imagem, 1.0
    novo = (max(1, round(w * escala)), max(1, round(h * escala)))
    return cv2.resize(imagem, novo, interpolation=cv2.INTER_AREA), escala


def digital(img: np.ndarray) -> int:
    """Impressão digital de 64 bits: imagens parecidas diferem em poucos bits."""
    cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    pequena = cv2.resize(cinza, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    baixas = cv2.dct(pequena)[:8, :8].ravel()
    bits = baixas > np.median(baixas[1:])
    return int(np.packbits(bits).view(">u8")[0])
