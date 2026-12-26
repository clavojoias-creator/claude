"""Troca de arquivo quando outro programa está com ele aberto (acontece no Windows)."""

from pathlib import Path

import pytest

from hqaberta.arquivo import trocar


@pytest.fixture
def ocupado(monkeypatch):
    """Faz as primeiras trocas falharem, como faz o Windows com um arquivo aberto."""

    def ocupar(vezes: int):
        original, falhas = Path.replace, []

        def replace(self, destino):
            if len(falhas) < vezes:
                falhas.append(destino)
                raise PermissionError(13, "em uso")
            return original(self, destino)

        monkeypatch.setattr(Path, "replace", replace)
        return falhas

    return ocupar


def test_insiste_ate_o_arquivo_ser_liberado(tmp_path, ocupado):
    (tmp_path / "a").write_text("velho")
    (tmp_path / "b").write_text("novo")
    falhas = ocupado(3)
    trocar(tmp_path / "b", tmp_path / "a")
    assert len(falhas) == 3 and (tmp_path / "a").read_text() == "novo" and not (tmp_path / "b").exists()


def test_se_nao_liberar_explica_e_nao_perde_nada(tmp_path, ocupado):
    (tmp_path / "a").write_text("velho")
    (tmp_path / "b").write_text("novo")
    ocupado(10**6)
    with pytest.raises(PermissionError, match="Outro programa está usando a"):
        trocar(tmp_path / "b", tmp_path / "a", espera=0.2)
    assert (tmp_path / "a").read_text() == "velho" and (tmp_path / "b").read_text() == "novo"


def test_painel_volta_atras_se_nao_conseguir_gravar(projeto, ocupado):
    """O que está na tela e o que está no disco não podem ficar diferentes."""
    from hqaberta.painel import servidor

    p = servidor.Painel(projeto.pasta)
    p.mudar("c001", {"acao": "comentar", "comentario": "antes"})
    estado = lambda: (p.projeto.em_json(), (projeto.pasta / "projeto.json").read_bytes(), len(p.pilha))  # noqa: E731
    antes = estado()
    ocupado(10**6)
    for mudanca in (lambda: p.mudar("c001", {"acao": "comentar", "comentario": "depois"}), p.desfazer):
        with pytest.raises(PermissionError):
            mudanca()
        assert estado() == antes
    p.biblioteca.fechar()
