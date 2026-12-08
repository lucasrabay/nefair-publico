"""Registro de sistemas e guarda contra mistura de saídas (`nefair.sistemas`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nefair.sistemas import SISTEMAS, checar_coerencia, ler_transcricoes, resolver


def test_sem_flag_nenhum_e_o_large_v3_de_sempre():
    r = resolver(None, criar_saidas=False)
    assert r.chave == "large_v3"
    assert r.model_key == "large_v3"
    assert r.transcricoes == Path("outputs/asr/transcricoes_informante_largev3.jsonl")
    assert r.saidas == Path("outputs")


def test_system_preenche_os_tres_caminhos():
    r = resolver("bp400_xlsr", criar_saidas=False)
    s = SISTEMAS["bp400_xlsr"]
    assert (r.transcricoes, r.saidas, r.model_key) == (s.transcricoes, s.saidas, s.model_key)


def test_flag_explicito_que_contradiz_o_registro_e_erro():
    with pytest.raises(ValueError, match="incoerente"):
        resolver("bp400_xlsr", saidas=Path("outputs"), criar_saidas=False)


def test_transcricao_de_outro_sistema_na_pasta_do_large_v3_e_erro():
    with pytest.raises(ValueError, match="incoerente"):
        checar_coerencia(SISTEMAS["azure"].transcricoes, SISTEMAS["large_v3"].saidas, "large_v3")


def test_rotulo_de_um_sistema_com_caminhos_de_outro_e_erro():
    with pytest.raises(ValueError, match="incoerente"):
        checar_coerencia(SISTEMAS["large_v3"].transcricoes, SISTEMAS["large_v3"].saidas, "azure")


def test_default_parcial_sem_system_e_erro():
    with pytest.raises(ValueError, match="juntos"):
        resolver(None, transcricoes=Path("x.jsonl"), criar_saidas=False)


def test_sistema_desconhecido_lista_os_registrados():
    with pytest.raises(ValueError, match="large_v3"):
        resolver("nada", criar_saidas=False)


def test_caminhos_fora_do_registro_sao_aceitos_e_a_pasta_e_criada(tmp_path):
    saidas = tmp_path / "a" / "b"
    r = resolver(None, transcricoes=tmp_path / "t.jsonl", saidas=saidas, model_key="teste")
    assert r.chave is None
    assert saidas.is_dir()


def _jsonl(path: Path, linhas: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(x) for x in linhas) + "\n", encoding="utf-8")
    return path


def test_ler_transcricoes_devolve_o_dicionario(tmp_path):
    p = _jsonl(
        tmp_path / "t.jsonl", [{"window_id": "a", "text": "x"}, {"window_id": "b", "text": ""}]
    )
    assert ler_transcricoes(p) == {"a": "x", "b": ""}


def test_ler_transcricoes_recusa_window_id_repetido(tmp_path):
    p = _jsonl(
        tmp_path / "t.jsonl", [{"window_id": "a", "text": "x"}, {"window_id": "a", "text": "y"}]
    )
    with pytest.raises(ValueError, match="repetido"):
        ler_transcricoes(p)


def test_ler_transcricoes_recusa_text_nulo(tmp_path):
    p = _jsonl(tmp_path / "t.jsonl", [{"window_id": "a", "text": None}])
    with pytest.raises(ValueError, match="não é string"):
        ler_transcricoes(p)
