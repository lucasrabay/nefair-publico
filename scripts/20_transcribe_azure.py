#!/usr/bin/env python
"""Transcrição das 1.602 janelas com o Azure AI Speech em lote, pt-BR, brazilsouth.

Uso, nesta ordem (credenciais em `.env`; as variáveis estão em `.env.example`):
    uv run scripts/20_transcribe_azure.py models            # lista e fixa o modelo (§9)
    uv run scripts/20_transcribe_azure.py upload            # 1.602 WAVs, MD5 conferido
    uv run scripts/20_transcribe_azure.py submit --tipo principal
    uv run scripts/20_transcribe_azure.py submit --tipo det1
    uv run scripts/20_transcribe_azure.py status --tipo principal
    uv run scripts/20_transcribe_azure.py fetch  --tipo principal
    uv run scripts/20_transcribe_azure.py submit --tipo reenvio    # só se houver falhas
    uv run scripts/20_transcribe_azure.py submit --tipo det2       # >= 24 h depois do det1

Pré-registro: `docs/preregistro_familias_asr.md` (§7 falhas e determinismo, §9 modelo).
As partes determinísticas (corpo do pedido, escolha do modelo, leitura do
resultado) estão em `nefair.models.asr.azure_batch`, testadas offline.

**Segredos.** A chave e os dois tokens SAS vêm do `.env` e não saem dele: toda URL
que vai para tela, JSON ou arquivo passa por `sem_sas`, e o `source` dos resultados
brutos é limpo antes de gravar. Os JSON brutos ficam em `outputs/asr/azure_bruto/`,
fora do git.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.error
import urllib.request

# XML só da listagem de blobs do NOSSO contêiner, por HTTPS. O expat do Python 3.11
# não resolve entidade externa e tem proteção contra expansão de entidades; não
# se adiciona `defusedxml` para não mexer no `uv.lock` por uma fonte confiável.
import xml.etree.ElementTree as ET  # noqa: S405
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import quote

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from nefair.config import load_dotenv  # noqa: E402
from nefair.models.asr.azure_batch import (  # noqa: E402
    API_VERSION,
    corpo_job,
    duracao_s,
    escolher_modelo,
    md5_base64,
    motivo_exclusao,
    nome_blob,
    sem_sas,
    texto_lexical,
    window_id_de_source,
)
from nefair.models.providers import require_env  # noqa: E402

PASTA = _ROOT / "outputs" / "sistemas" / "azure"
LISTAGEM = PASTA / "modelos_base_ptbr.json"
FIXADO = PASTA / "modelo_fixado.json"
JOBS = PASTA / "jobs.json"
BRUTO = _ROOT / "outputs" / "asr" / "azure_bruto"
SAIDA = _ROOT / "outputs" / "asr" / "transcricoes_informante_azure.jsonl"
N_DET = 200
INTERVALO_DET = timedelta(hours=24)
VERSAO_STORAGE = "2021-08-06"
TIPOS = ("principal", "det1", "det2", "reenvio")


# --------------------------------------------------------------------------- #
# Ambiente e HTTP
# --------------------------------------------------------------------------- #
def _env() -> dict[str, str]:
    load_dotenv(_ROOT / ".env")
    quem = "scripts/20_transcribe_azure.py"
    e = {
        "endpoint": require_env("AZURE_SPEECH_ENDPOINT", who=quem).rstrip("/"),
        "key": require_env("AZURE_SPEECH_KEY", who=quem),
        "container": require_env("AZURE_BLOB_CONTAINER_URL", who=quem).rstrip("/"),
        "sas_upload": require_env("AZURE_SAS_UPLOAD", who=quem).lstrip("?"),
        "sas_read": require_env("AZURE_SAS_READ", who=quem).lstrip("?"),
    }
    if "?" in e["container"]:
        raise RuntimeError("AZURE_BLOB_CONTAINER_URL deve vir sem token (sem '?').")
    return e


def _http(
    metodo: str, url: str, *, corpo: bytes | None = None, cabecalhos: dict | None = None
) -> tuple[int, dict, bytes]:
    """Uma requisição, com nova tentativa em 429/5xx. Erros nunca mostram o token."""
    for tentativa in range(5):
        req = urllib.request.Request(url, data=corpo, method=metodo, headers=cabecalhos or {})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return r.status, dict(r.headers), r.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and tentativa < 4:
                time.sleep(2 ** (tentativa + 1))
                continue
            detalhe = exc.read()[:600].decode("utf-8", "replace")
            raise RuntimeError(f"{metodo} {sem_sas(url)} -> HTTP {exc.code}: {detalhe}") from None
        except urllib.error.URLError as exc:
            if tentativa < 4:
                time.sleep(2 ** (tentativa + 1))
                continue
            raise RuntimeError(f"{metodo} {sem_sas(url)} -> {exc.reason}") from None
    raise AssertionError("inalcançável")


def _speech(e: dict, metodo: str, caminho_ou_url: str, corpo: dict | None = None) -> dict:
    url = caminho_ou_url if caminho_ou_url.startswith("http") else e["endpoint"] + caminho_ou_url
    sep = "&" if "?" in url else "?"
    if "api-version=" not in url:
        url = f"{url}{sep}api-version={API_VERSION}"
    dados = json.dumps(corpo).encode("utf-8") if corpo is not None else None
    _, _, resposta = _http(
        metodo,
        url,
        corpo=dados,
        cabecalhos={"Ocp-Apim-Subscription-Key": e["key"], "Content-Type": "application/json"},
    )
    return json.loads(resposta) if resposta else {}


def _paginado(e: dict, caminho: str) -> list[dict]:
    itens, url = [], caminho
    while url:
        pagina = _speech(e, "GET", url)
        itens.extend(pagina.get("values", []))
        url = pagina.get("@nextLink")
    return itens


def _gravar_json(caminho: Path, obj) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def _jobs() -> dict:
    return json.loads(JOBS.read_text("utf-8")) if JOBS.is_file() else {}


# --------------------------------------------------------------------------- #
# Janelas
# --------------------------------------------------------------------------- #
def _janelas() -> list[tuple[str, Path, float]]:
    """(window_id, wav, duração do manifesto) das janelas elegíveis, em ordem."""
    elegiveis = pd.read_parquet(
        _ROOT / "outputs" / "windows.parquet", columns=["window_id", "region"]
    )
    ids = sorted(elegiveis.loc[elegiveis["region"].isin(["NE", "SE"]), "window_id"])
    with open(_ROOT / "outputs" / "audio_manifest.csv", encoding="utf-8") as f:
        man = {linha["window_id"]: linha for linha in csv.DictReader(f)}
    return [
        (
            w,
            _ROOT / "outputs" / man[w]["wav_path"],
            int(man[w]["n_samples"]) / int(man[w]["sample_rate"]),
        )
        for w in ids
    ]


def _listar_blobs(e: dict, sas: str) -> dict[str, str]:
    """{nome: Content-MD5} de tudo que está no contêiner."""
    blobs, marcador = {}, ""
    while True:
        url = f"{e['container']}?restype=container&comp=list&maxresults=5000&{sas}"
        if marcador:
            url += f"&marker={quote(marcador)}"
        _, _, xml = _http("GET", url, cabecalhos={"x-ms-version": VERSAO_STORAGE})
        raiz = ET.fromstring(xml)
        for b in raiz.iter("Blob"):
            nome = b.findtext("Name")
            blobs[nome] = b.findtext("Properties/Content-MD5") or ""
        marcador = raiz.findtext("NextMarker") or ""
        if not marcador:
            return blobs


# --------------------------------------------------------------------------- #
# Subcomandos
# --------------------------------------------------------------------------- #
def cmd_models(args: argparse.Namespace) -> None:
    e = _env()
    filtro = quote("locale eq 'pt-BR'")
    modelos = _paginado(e, f"/speechtotext/models/base?api-version={API_VERSION}&filter={filtro}")
    agora = datetime.now(UTC)
    _gravar_json(
        LISTAGEM, {"listado_em": agora.isoformat(), "api_version": API_VERSION, "modelos": modelos}
    )
    print(f"{len(modelos)} modelos base pt-BR -> {LISTAGEM.relative_to(_ROOT)}")
    if FIXADO.is_file() and not args.refazer:
        print(f"modelo já fixado em {FIXADO.relative_to(_ROOT)}; nada mudou (use --refazer)")
        return
    escolhido = escolher_modelo(modelos, agora)
    # Transparência: todo modelo MAIS NOVO que o escolhido, e por que ficou de fora.
    mais_novos = sorted(
        (m for m in modelos if m.get("createdDateTime", "") > escolhido["createdDateTime"]),
        key=lambda m: m["createdDateTime"],
    )
    _gravar_json(
        FIXADO,
        {
            "regra": "docs/preregistro_familias_asr.md §9",
            "fixado_em": agora.isoformat(),
            "self": escolhido["self"],
            "displayName": escolhido.get("displayName"),
            "description": escolhido.get("description"),
            "createdDateTime": escolhido.get("createdDateTime"),
            "deprecationDates": (escolhido.get("properties") or {}).get("deprecationDates"),
            "supportedOutputFormats": (escolhido.get("properties") or {})
            .get("features", {})
            .get("supportedOutputFormats"),
            "mais_novos_excluidos": [
                {
                    "displayName": m.get("displayName"),
                    "createdDateTime": m.get("createdDateTime"),
                    "locale": m.get("locale"),
                    "supportedOutputFormats": (m.get("properties") or {})
                    .get("features", {})
                    .get("supportedOutputFormats"),
                    # Informativo, fora da regra: aceita o lote (`transcriptions:submit`)?
                    "supportsTranscriptionsSubmit": (m.get("properties") or {})
                    .get("features", {})
                    .get("supportsTranscriptionsSubmit"),
                    "motivo": motivo_exclusao(m, agora),
                }
                for m in mais_novos
            ],
        },
    )
    print(f"fixado: {escolhido.get('displayName')} ({escolhido.get('createdDateTime')})")
    for m in mais_novos:
        print(f"  mais novo, excluído: {m.get('displayName')} -> {motivo_exclusao(m, agora)}")


def cmd_upload(args: argparse.Namespace) -> None:
    e = _env()
    janelas = _janelas()
    existentes = _listar_blobs(e, e["sas_upload"])
    print(f"{len(janelas)} janelas; {len(existentes)} blobs já no contêiner")
    enviados = 0
    for n, (w, wav, _) in enumerate(janelas, 1):
        dados = wav.read_bytes()
        md5 = md5_base64(dados)
        if existentes.get(nome_blob(w)) == md5:
            continue
        _http(
            "PUT",
            f"{e['container']}/{nome_blob(w)}?{e['sas_upload']}",
            corpo=dados,
            cabecalhos={
                "x-ms-blob-type": "BlockBlob",
                "x-ms-version": VERSAO_STORAGE,
                "Content-MD5": md5,
                "Content-Type": "audio/wav",
            },
        )
        enviados += 1
        if n % 100 == 0:
            print(f"  {n}/{len(janelas)}", flush=True)
    final = _listar_blobs(e, e["sas_upload"])
    esperados = {nome_blob(w): md5_base64(wav.read_bytes()) for w, wav, _ in janelas}
    extras = sorted(set(final) - set(esperados))
    faltando = sorted(set(esperados) - set(final))
    divergentes = sorted(n for n in esperados if n in final and final[n] != esperados[n])
    if extras or faltando or divergentes:
        raise RuntimeError(
            f"contêiner incoerente: {len(extras)} a mais, {len(faltando)} faltando, "
            f"{len(divergentes)} com MD5 diferente (ex.: {(extras + faltando + divergentes)[:3]}). "
            "A execução principal transcreve o contêiner INTEIRO; ele tem de ter exatamente "
            "as 1.602 janelas."
        )
    print(f"enviados agora: {enviados}; contêiner confere: {len(final)} blobs, MD5 idênticos")


def cmd_submit(args: argparse.Namespace) -> None:
    e = _env()
    if not FIXADO.is_file():
        raise RuntimeError("rode `models` antes: o modelo tem de estar fixado e commitado")
    modelo = json.loads(FIXADO.read_text("utf-8"))
    jobs = _jobs()
    if args.tipo in jobs and not args.refazer:
        raise RuntimeError(f"já existe job {args.tipo}: {jobs[args.tipo]['self']}")
    janelas = _janelas()
    if args.tipo == "principal":
        corpo = corpo_job(
            "nefair-principal", modelo["self"], container_url=f"{e['container']}?{e['sas_read']}"
        )
    elif args.tipo in ("det1", "det2"):
        if args.tipo == "det2":
            det1 = jobs.get("det1")
            if det1 is None:
                raise RuntimeError("det2 só depois do det1")
            espera = datetime.fromisoformat(det1["submetido_em"]) + INTERVALO_DET
            if datetime.now(UTC) < espera:
                raise RuntimeError(f"det2 só a partir de {espera.isoformat()} (pré-registro §7)")
        urls = [f"{e['container']}/{nome_blob(w)}?{e['sas_read']}" for w, _, _ in janelas[:N_DET]]
        corpo = corpo_job(f"nefair-{args.tipo}", modelo["self"], content_urls=urls)
    else:  # reenvio: as falhas da principal, uma vez
        execucao = SAIDA.with_suffix(".execucao.json")
        falhas = json.loads(execucao.read_text("utf-8"))["falhas"] if execucao.is_file() else []
        if not falhas:
            raise RuntimeError("não há falhas da execução principal para reenviar")
        urls = [f"{e['container']}/{nome_blob(f['window_id'])}?{e['sas_read']}" for f in falhas]
        corpo = corpo_job("nefair-reenvio", modelo["self"], content_urls=urls)
    resposta = _speech(e, "POST", "/speechtotext/transcriptions:submit", corpo)
    jobs[args.tipo] = {
        "self": sem_sas(resposta["self"]),
        "submetido_em": datetime.now(UTC).isoformat(),
        "modelo": modelo["self"],
        "n_arquivos": len(corpo.get("contentUrls", [])) or len(janelas),
    }
    _gravar_json(JOBS, jobs)
    print(f"submetido {args.tipo}: {jobs[args.tipo]['self']}")


def cmd_status(args: argparse.Namespace) -> None:
    e = _env()
    job = _speech(e, "GET", _jobs()[args.tipo]["self"])
    print(
        f"{args.tipo}: {job.get('status')} | criado {job.get('createdDateTime')} | "
        f"última ação {job.get('lastActionDateTime')}"
    )


def cmd_fetch(args: argparse.Namespace) -> None:
    e = _env()
    registro = _jobs()[args.tipo]
    job = _speech(e, "GET", registro["self"])
    if job.get("status") != "Succeeded":
        print(f"{args.tipo}: status {job.get('status')}; ainda não há o que baixar")
        sys.exit(2)
    arquivos = _paginado(e, f"{registro['self']}/files?api-version={API_VERSION}")
    pasta_bruta = BRUTO / args.tipo
    pasta_bruta.mkdir(parents=True, exist_ok=True)
    resultados: dict[str, dict] = {}
    falhas_relatorio: list[dict] = []
    for arq in arquivos:
        _, _, conteudo = _http("GET", arq["links"]["contentUrl"])
        obj = json.loads(conteudo)
        if arq.get("kind") == "Transcription":
            obj["source"] = sem_sas(obj.get("source", ""))
            w = window_id_de_source(obj["source"])
            _gravar_json(pasta_bruta / f"{w}.json", obj)
            resultados[w] = obj
        elif arq.get("kind") == "TranscriptionReport":
            for d in obj.get("details", []):
                if d.get("status") != "Succeeded":
                    falhas_relatorio.append(
                        {"source": sem_sas(d.get("source", "")), "erro": d.get("errorMessage")}
                    )
    janelas = _janelas()
    duracao = {w: dur for w, _, dur in janelas}
    if args.tipo == "principal":
        esperadas = [w for w, _, _ in janelas]
    elif args.tipo in ("det1", "det2"):
        esperadas = [w for w, _, _ in janelas[:N_DET]]
    else:
        esperadas = sorted(resultados)
    modelo = json.loads(FIXADO.read_text("utf-8"))
    registros, falhas, desvios = [], [], []
    for w in esperadas:
        if w not in resultados:
            falhas.append({"window_id": w, "erro": "sem resultado de transcrição"})
            continue
        servico = duracao_s(resultados[w])
        if servico is not None and abs(servico - duracao[w]) > 0.5:
            desvios.append({"window_id": w, "servico_s": servico, "manifesto_s": duracao[w]})
        registros.append(
            {
                "window_id": w,
                "text": texto_lexical(resultados[w]),
                "model": f"azure-batch:{modelo.get('displayName')}",
                "duracao_audio_s": duracao[w],
                "decode": {
                    "api_version": API_VERSION,
                    "modelo": modelo["self"],
                    "campo": "lexical",
                    "punctuationMode": "None",
                    "profanityFilterMode": "None",
                    "job": registro["self"],
                },
            }
        )

    if args.tipo == "reenvio":
        # Junta os reenviados à principal; quem falhou de novo fica excluído e contado.
        principal = {
            json.loads(x)["window_id"]: json.loads(x)
            for x in SAIDA.read_text("utf-8").splitlines()
            if x
        }
        for r in registros:
            principal[r["window_id"]] = r
        exec_p = SAIDA.with_suffix(".execucao.json")
        meta = json.loads(exec_p.read_text("utf-8"))
        meta["reenvio"] = {
            "job": registro["self"],
            "recuperadas": [r["window_id"] for r in registros],
        }
        meta["falhas"] = [f for f in meta["falhas"] if f["window_id"] not in principal]
        meta["n_registros"], meta["n_falhas"] = len(principal), len(meta["falhas"])
        destino = SAIDA
        registros = [principal[w] for w in sorted(principal)]
        _gravar_json(exec_p, meta)
    else:
        destino = (
            SAIDA
            if args.tipo == "principal"
            else SAIDA.with_name(f"{SAIDA.stem}_{args.tipo}{SAIDA.suffix}")
        )
        _gravar_json(
            destino.with_suffix(".execucao.json"),
            {
                "tipo": args.tipo,
                "job": registro["self"],
                "submetido_em": registro["submetido_em"],
                "status": job.get("status"),
                "criado": job.get("createdDateTime"),
                "ultima_acao": job.get("lastActionDateTime"),
                "modelo": modelo,
                "api_version": API_VERSION,
                "n_registros": len(registros),
                "n_falhas": len(falhas),
                "falhas": falhas,
                "falhas_no_relatorio": falhas_relatorio,
                "desvios_de_duracao_maiores_que_0_5s": desvios,
            },
        )
    with open(destino, "w", encoding="utf-8") as f:
        for r in sorted(registros, key=lambda r: r["window_id"]):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    vazios = sum(1 for r in registros if not r["text"])
    print(
        f"-> {destino.relative_to(_ROOT)}: {len(registros)} registros ({vazios} vazios), "
        f"{len(falhas)} falhas, {len(desvios)} desvios de duração > 0,5 s"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("models")
    p.add_argument("--refazer", action="store_true")
    sub.add_parser("upload")
    p = sub.add_parser("submit")
    p.add_argument("--tipo", required=True, choices=TIPOS)
    p.add_argument("--refazer", action="store_true")
    for nome in ("status", "fetch"):
        p = sub.add_parser(nome)
        p.add_argument("--tipo", required=True, choices=TIPOS)
    args = parser.parse_args(argv)
    {
        "models": cmd_models,
        "upload": cmd_upload,
        "submit": cmd_submit,
        "status": cmd_status,
        "fetch": cmd_fetch,
    }[args.cmd](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
