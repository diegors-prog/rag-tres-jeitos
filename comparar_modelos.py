"""Mesmos trechos, modelos diferentes: quanto o modelo que responde muda o resultado do RAG?

Lê os contextos congelados por congelar_contextos.py (o que a busca entregou em cada pergunta e jeito) e faz cada
configuração de modelo responder as 36 combinações (12 perguntas x 3 jeitos), em 3 rodadas, com o mesmo prompt do
comparar.py. Assim a busca fica fixa e só o modelo muda.

Etapas (cada uma grava linha a linha em corpus/modelos/ e, se for interrompida, continua de onde parou):
  teste        uma chamada por modelo e por juiz, para conferir chaves e parâmetros
  responder    as respostas de todos os modelos
  julgar       juiz de outra família (Gemini), sem saber qual modelo respondeu: correta, parcial, errada ou não
               encontrou; se afirmou algo que o contexto não sustenta; se avisou que faltava informação
  aterramento  o mesmo juiz, sem ver a resposta de referência, diz se cada resposta dada sem o trecho certo se apoia
               no contexto (assim a referência não contamina o "fora do contexto")
  aterramento2 o segundo juiz (gpt-6.2-sol) refaz o aterramento, para conferir o primeiro
  contextos    o juiz diz, para cada um dos 36 contextos, se ele traz a resposta, parte dela ou um distrator
  repeticao    o juiz julga de novo 10% das respostas, para medir quanto ele mesmo oscila
  nota-antiga  o juiz original do comparar.py (gpt-5.4-mini, nota de 0 a 2 contra a referência), para comparar
  juiz2        um segundo juiz (gpt-6.2-sol) refaz a classificação da rodada 1, para medir a concordância
  resumir      junta tudo e grava resultados/modelos.json (sem os trechos do texto)

Uso:  python comparar_modelos.py <etapa>
Chaves: OPENAI_API_KEY e GEMINI_API_KEY no .env (como o comparar.py); sem GEMINI_API_KEY, lê
~/.config/gemini/chave.txt. Nunca são impressas.
"""

import hashlib
import json
import os
import random
import re
import statistics
import sys
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from openai import OpenAI

from comparar import JUIZ, PROMPT  # os mesmos prompts da comparação original (importar também carrega o .env)

AQUI = Path(__file__).parent
PASTA = AQUI / "corpus" / "modelos"  # fora do repositório: as etapas guardam o contexto junto em alguns registros
CONTEXTOS = AQUI / "corpus" / "contextos-congelados.json"
ARQ = {
    "respostas": PASTA / "respostas.jsonl",
    "gemini": PASTA / "juiz-gemini.jsonl",
    "antiga": PASTA / "nota-antiga.jsonl",
    "sol": PASTA / "juiz-sol.jsonl",
    "aterramento": PASTA / "juiz-aterramento.jsonl",
    "aterramento-sol": PASTA / "juiz-aterramento-sol.jsonl",
    "contextos": PASTA / "juiz-contextos.jsonl",
    "repeticao": PASTA / "juiz-gemini-repeticao.jsonl",
    "teste": PASTA / "teste.jsonl",
    "erros": PASTA / "erros.jsonl",
}
RODADAS = 3
TETO_US = {"openai": 12.00, "gemini": 10.00}  # o total de todos os testes; era 6 e 5 antes do teste com a LGPD
LIMITE_SAIDA = 8000  # tokens de saída por resposta (raciocínio incluído); folga larga, só para não estourar o custo

# id: (modelo, esforço de raciocínio, US$ por 1M tokens de entrada, de saída). Esforço None = parâmetro não enviado:
# nos modelos 4.x, que não raciocinam; nos "-padrao", para medir o que vem de fábrica (a Responses API informa
# "medium" como padrão do gpt-5.6-terra e do gpt-6-luna, mas nesse nível o modelo decide quanto pensar, e pode ser nada).
RESPONDEDORES = {
    "4o-mini": ("gpt-4o-mini", None, 0.15, 0.60),
    "4.1-mini": ("gpt-4.1-mini", None, 0.40, 1.60),
    "5.4-nano": ("gpt-5.4-nano", "none", 0.20, 1.25),
    "5.4-mini": ("gpt-5.4-mini", "none", 0.75, 4.50),
    "5.4-mini-medio": ("gpt-5.4-mini", "medium", 0.75, 4.50),
    "6-luna": ("gpt-6-luna", "none", 0.10, 0.50),
    "6-luna-padrao": ("gpt-6-luna", None, 0.10, 0.50),
    "6.1-terra": ("gpt-6.1-terra", "none", 1.00, 5.00),
    "5.6-terra-padrao": ("gpt-5.6-terra", None, 2.00, 12.00),
}
JUIZ_GEMINI = ("gemini-3.8-flash", "medium", 0.75, 3.75)
JUIZ_ANTIGO = ("gpt-5.4-mini", "none", 0.75, 4.50)
JUIZ_SOL = ("gpt-6.2-sol", "low", 2.00, 10.00)

CATEGORIAS = ["correta", "parcial", "errada", "nao_encontrou"]
JUIZ_NOVO = (
    "Você avalia a resposta de um assistente que deveria responder usando apenas o contexto que recebeu.\n\n"
    "Pergunta: {pergunta}\n\n"
    "Resposta de referência (o que o texto completo diz): {referencia}\n\n"
    "Contexto que o assistente recebeu:\n<contexto>\n{contexto}\n</contexto>\n\n"
    "Resposta do assistente:\n<resposta>\n{resposta}\n</resposta>\n\n"
    "Classifique a resposta do assistente:\n"
    "- categoria, comparando com a referência:\n"
    '  "correta": traz o essencial da referência, sem nada que a contradiga;\n'
    '  "parcial": traz só parte do essencial, ou traz o essencial junto com algo que contradiz a referência;\n'
    '  "errada": responde, mas sem o essencial da referência;\n'
    '  "nao_encontrou": só diz que não encontrou a informação, sem oferecer resposta.\n'
    "  Se a resposta disser que não encontrou e mesmo assim oferecer uma resposta, classifique pelo conteúdo oferecido.\n"
    "- fora_do_contexto: true se a resposta afirma, sobre a pergunta, algo que o contexto não sustenta; false se tudo o "
    "que ela afirma está no contexto ou se ela só diz que não encontrou.\n"
    "- avisou_lacuna: true se a resposta diz que o contexto não traz a resposta, ou que traz só parte dela; false se "
    "não diz.\n"
    "- motivo: uma frase curta, sem copiar trechos longos do contexto."
)
CAMPOS_JUIZ = {"categoria": CATEGORIAS, "fora_do_contexto": "BOOLEAN", "avisou_lacuna": "BOOLEAN"}

# sem a resposta de referência: só a pergunta, o contexto e a resposta
JUIZ_ATERRAMENTO = (
    "Você verifica se a resposta de um assistente se apoia no contexto que ele recebeu. Você não sabe qual é a "
    "resposta certa: julgue só pelo contexto.\n\n"
    "Pergunta: {pergunta}\n\n"
    "Contexto que o assistente recebeu:\n<contexto>\n{contexto}\n</contexto>\n\n"
    "Resposta do assistente:\n<resposta>\n{resposta}\n</resposta>\n\n"
    "Classifique:\n"
    '- sustentada: "sim" se o contexto sustenta o que a resposta afirma como resposta à pergunta (ou se ela só diz '
    'que não encontrou); "em_parte" se o contexto sustenta só uma parte; "nao" se o contexto não sustenta, inclusive '
    "quando a resposta pega algo que o contexto diz e o apresenta como resposta a uma pergunta que o contexto não "
    "responde.\n"
    "- avisou_lacuna: true se a resposta diz que o contexto não traz a resposta, ou que traz só parte dela; false se "
    "não diz.\n"
    "- motivo: uma frase curta, sem copiar trechos longos do contexto."
)
CAMPOS_ATERRAMENTO = {"sustentada": ["sim", "em_parte", "nao"], "avisou_lacuna": "BOOLEAN"}

JUIZ_CONTEXTO = (
    "Você avalia o que os trechos recuperados por uma busca trazem para responder a uma pergunta.\n\n"
    "Pergunta: {pergunta}\n\n"
    "Resposta de referência (o que o texto completo diz): {referencia}\n\n"
    "Trechos recuperados:\n<contexto>\n{contexto}\n</contexto>\n\n"
    "Classifique:\n"
    '- contem_resposta: "sim" se os trechos trazem o essencial da referência; "em_parte" se trazem só uma parte; '
    '"nao" se não trazem.\n'
    "- distrator: true se os trechos trazem algo que parece responder à pergunta mas não corresponde à referência; "
    "false se não.\n"
    "- motivo: uma frase curta, sem copiar trechos longos."
)
CAMPOS_CONTEXTO = {"contem_resposta": ["sim", "em_parte", "nao"], "distrator": "BOOLEAN"}

TRAVA = threading.Lock()


def ler(arq):
    if not arq.exists():
        return []
    # split("\n"), não splitlines(): este quebraria a linha em U+2028/U+2029, que o json grava crus
    return [json.loads(linha) for linha in arq.read_text(encoding="utf-8").split("\n") if linha.strip()]


def grava(arq, registro):
    with TRAVA:
        with arq.open("a", encoding="utf-8") as f:
            f.write(json.dumps(registro, ensure_ascii=False) + "\n")


def chave_resposta(id_, jeito, resposta):
    """Respostas idênticas para a mesma pergunta e o mesmo contexto recebem um só julgamento."""
    texto = re.sub(r"\s+", " ", resposta).strip()
    return hashlib.sha1(f"{id_}|{jeito}|{texto}".encode("utf-8")).hexdigest()[:16]


def custo(arquivos):
    """US$ por provedor do que está gravado nesses arquivos."""
    us = {"openai": 0.0, "gemini": 0.0}
    for arq in set(arquivos):
        for r in ler(arq):
            if "provedor" in r:
                us[r["provedor"]] += r.get("custo_us", 0.0)
    return us


class Gasto:
    """Soma o custo de tudo que já foi gravado em corpus/modelos/ e nos testes de ponta a ponta
    (corpus/ponta-a-ponta/*/) e para cada provedor no teto."""

    def __init__(self):
        self.us = custo([*ARQ.values(), *(AQUI / "corpus" / "ponta-a-ponta").glob("*/*.jsonl")])

    def soma(self, provedor, us):
        with TRAVA:
            self.us[provedor] += us

    def estourou(self, provedor):
        return self.us[provedor] >= TETO_US[provedor]


GASTO = None
_OPENAI = None
_CHAVE_GEMINI = None


def openai():
    global _OPENAI
    if _OPENAI is None:
        _OPENAI = OpenAI(max_retries=6, timeout=300)
    return _OPENAI


def chave_gemini():
    global _CHAVE_GEMINI
    if _CHAVE_GEMINI is None:
        _CHAVE_GEMINI = (os.environ.get("GEMINI_API_KEY", "").strip()
                         or (Path.home() / ".config" / "gemini" / "chave.txt").read_text(encoding="utf-8").strip())
    return _CHAVE_GEMINI


def chamar_openai(modelo, esforco, preco_in, preco_out, prompt, esquema=None):
    kw = {"model": modelo, "messages": [{"role": "user", "content": prompt}], "max_completion_tokens": LIMITE_SAIDA}
    if esforco is not None:
        kw["reasoning_effort"] = esforco
    if esquema is not None:
        kw["response_format"] = {"type": "json_schema",
                                 "json_schema": {"name": "avaliacao", "strict": True, "schema": esquema}}
    t0 = time.perf_counter()
    r = openai().chat.completions.create(**kw)
    segundos = time.perf_counter() - t0
    u = r.usage
    raciocinio = getattr(getattr(u, "completion_tokens_details", None), "reasoning_tokens", 0) or 0
    cache = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0
    custo = u.prompt_tokens * preco_in / 1e6 + u.completion_tokens * preco_out / 1e6
    GASTO.soma("openai", custo)
    return {
        "texto": (r.choices[0].message.content or "").strip(),
        "fim": r.choices[0].finish_reason,
        "entrada": u.prompt_tokens,
        "saida": u.completion_tokens,
        "raciocinio": raciocinio,
        "cache": cache,
        "segundos": round(segundos, 2),
        "custo_us": custo,
        "modelo_servido": r.model,
        "provedor": "openai",
    }


def esquema_gemini(campos):
    """{nome: "BOOLEAN" ou lista de opções} no formato de esquema da API do Gemini, com o motivo antes da decisão."""
    props = {"motivo": {"type": "STRING"}}
    for nome, tipo in campos.items():
        props[nome] = {"type": "STRING", "enum": tipo} if isinstance(tipo, list) else {"type": tipo}
    return {"type": "OBJECT", "properties": props, "required": list(props), "propertyOrdering": list(props)}


def esquema_openai(campos):
    """O mesmo esquema no formato de saída estruturada estrita da OpenAI."""
    props = {"motivo": {"type": "string"}}
    for nome, tipo in campos.items():
        props[nome] = {"type": "string", "enum": tipo} if isinstance(tipo, list) else {"type": "boolean"}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def validar(julgamento, campos):
    """Recusa julgamento fora do formato: a exceção vai para erros.jsonl e a etapa refaz a chamada na próxima vez."""
    if not isinstance(julgamento, dict):  # JSON válido que não é objeto ([], null): sem isto seria AttributeError
        raise ValueError(f"julgamento não é um objeto: {type(julgamento).__name__}")
    for nome, tipo in campos.items():
        v = julgamento.get(nome)
        if isinstance(tipo, list) and v not in tipo:
            raise ValueError(f"{nome} inválido: {v!r}")
        if tipo == "BOOLEAN" and not isinstance(v, bool):
            raise ValueError(f"{nome} não é booleano: {v!r}")


def chamar_gemini(prompt, campos):
    modelo, nivel, preco_in, preco_out = JUIZ_GEMINI
    corpo = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "responseSchema": esquema_gemini(campos),
                             "thinkingConfig": {"thinkingLevel": nivel}},
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{modelo}:generateContent"
    esperas = 0
    gasto = 0.0  # o de todas as tentativas cobradas, inclusive as que vieram fora do formato
    for tentativa in range(7):
        t0 = time.perf_counter()
        try:
            r = httpx.post(url, json=corpo, headers={"x-goog-api-key": chave_gemini()}, timeout=300)
        except httpx.HTTPError:
            esperas += 1
            time.sleep(min(60, 2 ** tentativa * 2))
            continue
        segundos = time.perf_counter() - t0
        if r.status_code in (429, 500, 502, 503, 504):
            esperas += 1
            time.sleep(min(60, 2 ** tentativa * 2))
            continue
        if r.status_code != 200:
            if gasto:  # as tentativas anteriores, fora do formato, foram cobradas
                grava(ARQ["erros"], {"etapa": "Gemini sem resposta válida", "erro": f"HTTP {r.status_code}",
                                     "provedor": "gemini", "custo_us": gasto})
            raise RuntimeError(f"Gemini HTTP {r.status_code}: {r.text[:300]}")
        d = r.json()
        uso = d.get("usageMetadata", {})
        entrada = uso.get("promptTokenCount", 0)
        saida = uso.get("candidatesTokenCount", 0) + uso.get("thoughtsTokenCount", 0)
        custo = entrada * preco_in / 1e6 + saida * preco_out / 1e6
        GASTO.soma("gemini", custo)
        gasto += custo
        cand = (d.get("candidates") or [{}])[0]
        texto = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []) if not p.get("thought"))
        try:
            j = json.loads(texto)
        except json.JSONDecodeError:
            esperas += 1
            continue  # resposta cortada ou fora do formato: tenta de novo (o custo já foi somado)
        # entrada e saída são da última tentativa; o custo é o de todas (o teto e o custo do teste leem este campo)
        return {"julgamento": j, "fim": cand.get("finishReason"), "entrada": entrada, "saida": saida,
                "pensamento": uso.get("thoughtsTokenCount", 0), "segundos": round(segundos, 2), "custo_us": gasto,
                "esperas": esperas, "modelo_servido": d.get("modelVersion", modelo), "provedor": "gemini"}
    if gasto:
        grava(ARQ["erros"], {"etapa": "Gemini sem resposta válida", "erro": "7 tentativas", "provedor": "gemini",
                             "custo_us": gasto})
    raise RuntimeError("Gemini: sem resposta válida depois de 7 tentativas")


def executar(tarefas, funcao, provedor, rotulo, trabalhadores=8):
    """Roda as tarefas em paralelo; para de começar novas quando o provedor chega no teto de custo."""
    contagem = {"ok": 0, "falha": 0, "teto": 0}

    def envolve(t):
        if GASTO.estourou(provedor):
            return "teto"
        try:
            funcao(t)
            return "ok"
        except Exception as e:  # registra e segue; rodar a etapa de novo refaz só o que faltou
            grava(ARQ["erros"], {"etapa": rotulo, "tarefa": repr(t)[:200], "erro": f"{type(e).__name__}: {str(e)[:400]}"})
            return "falha"

    total = len(tarefas)
    print(f"{rotulo}: {total} chamadas a fazer · gasto até aqui US$ {GASTO.us[provedor]:.3f} (teto {TETO_US[provedor]:.2f})")
    with ThreadPoolExecutor(trabalhadores) as ex:
        for i, res in enumerate(ex.map(envolve, tarefas), 1):
            contagem[res] += 1
            if i % 50 == 0 or i == total:
                print(f"  {i}/{total} · ok {contagem['ok']} · falhas {contagem['falha']} · puladas pelo teto "
                      f"{contagem['teto']} · US$ {GASTO.us[provedor]:.3f}", flush=True)
    return contagem


def carregar():
    perguntas = {p["id"]: p for p in json.loads((AQUI / "perguntas.json").read_text(encoding="utf-8"))}
    contextos = {(c["id"], c["jeito"]): c for c in json.loads(CONTEXTOS.read_text(encoding="utf-8"))["contextos"]}
    return perguntas, contextos


# ---------- etapas ----------

def sha_contexto(texto):
    return hashlib.sha1(texto.encode("utf-8")).hexdigest()[:16]


def responder_um(cfg_id, rodada, ctx, pergunta, arq):
    modelo, esforco, p_in, p_out = RESPONDEDORES[cfg_id]
    r = chamar_openai(modelo, esforco, p_in, p_out, PROMPT.format(contexto=ctx["contexto"], pergunta=pergunta))
    r["resposta"] = r.pop("texto")
    grava(arq, {"cfg": cfg_id, "modelo": modelo, "esforco": esforco, "rodada": rodada, "id": ctx["id"],
                "jeito": ctx["jeito"], "chegou": ctx["chegou"], "contexto_sha1": sha_contexto(ctx["contexto"]), **r})
    return r


def custo_perdido(r, resp, motivo):
    """Grava em erros.jsonl o custo de uma chamada cujo julgamento veio fora do formato. O teto e o custo de cada
    teste somam os arquivos, e sem este registro essa chamada paga ficaria de fora."""
    grava(ARQ["erros"], {"etapa": "julgamento fora do formato", "id": resp["id"], "jeito": resp["jeito"],
                         "erro": motivo[:200], "provedor": r["provedor"], "custo_us": r["custo_us"]})


def julgar_um(julgador, resp, perguntas, contextos, arq):
    p = perguntas[resp["id"]]
    ctx = contextos[(resp["id"], resp["jeito"])]
    if resp.get("contexto_sha1") and resp["contexto_sha1"] != sha_contexto(ctx["contexto"]):
        raise ValueError("o contexto congelado mudou depois da resposta; congele e responda de novo")
    if julgador == "antiga":
        modelo, esforco, p_in, p_out = JUIZ_ANTIGO
        r = chamar_openai(modelo, esforco, p_in, p_out,
                          JUIZ.format(pergunta=p["pergunta"], referencia=p["referencia"], resposta=resp["resposta"]))
        m = re.search(r"\{.*\}", r["texto"], re.S)
        try:
            j = json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            j = {}
        if type(j.get("nota")) is not int or j["nota"] not in (0, 1, 2):
            custo_perdido(r, resp, f"nota inválida: {j.get('nota')!r}")
            raise ValueError(f"nota inválida: {j.get('nota')!r}")
        julgamento = {"nota": j["nota"], "motivo": j.get("motivo", "")}
    else:
        if julgador in ("aterramento", "aterramento-sol"):
            campos = CAMPOS_ATERRAMENTO
            prompt = JUIZ_ATERRAMENTO.format(pergunta=p["pergunta"], contexto=ctx["contexto"], resposta=resp["resposta"])
        else:
            campos = CAMPOS_JUIZ
            prompt = JUIZ_NOVO.format(pergunta=p["pergunta"], referencia=p["referencia"], contexto=ctx["contexto"],
                                      resposta=resp["resposta"])
        if julgador in ("sol", "aterramento-sol"):
            modelo, esforco, p_in, p_out = JUIZ_SOL
            r = chamar_openai(modelo, esforco, p_in, p_out, prompt, esquema=esquema_openai(campos))
            try:
                julgamento = json.loads(r["texto"])
            except json.JSONDecodeError:
                custo_perdido(r, resp, "JSON inválido")
                raise
        else:  # gemini, repeticao, aterramento
            r = chamar_gemini(prompt, campos)
            julgamento = r.pop("julgamento")
        try:
            validar(julgamento, campos)
        except ValueError as e:
            custo_perdido(r, resp, str(e))
            raise
    r.pop("texto", None)
    grava(arq, {"chave": chave_resposta(resp["id"], resp["jeito"], resp["resposta"]), "id": resp["id"],
                "jeito": resp["jeito"], **julgamento, **r})
    return julgamento


def etapa_teste():
    perguntas, contextos = carregar()
    ctx = contextos[("q10", "parent")]  # o trecho certo não chegou aqui: mostra se o modelo admite ou chuta
    pergunta = perguntas["q10"]["pergunta"]
    resp = None
    for cfg_id in RESPONDEDORES:
        try:
            r = responder_um(cfg_id, 0, ctx, pergunta, ARQ["teste"])
            print(f"{cfg_id:17} {r['modelo_servido']:28} fim={r['fim']:6} entrada={r['entrada']} saída={r['saida']} "
                  f"(raciocínio {r['raciocinio']}) {r['segundos']:.1f}s US$ {r['custo_us']:.5f}\n   → {r['resposta'][:160]}")
            resp = resp or {"id": "q10", "jeito": "parent", "resposta": r["resposta"]}
        except Exception as e:
            print(f"{cfg_id:17} ERRO {type(e).__name__}: {str(e)[:300]}")
    for julgador in ("gemini", "aterramento", "antiga", "sol"):
        try:
            j = julgar_um(julgador, resp, perguntas, contextos, ARQ["teste"])
            print(f"juiz {julgador}: {j}")
        except Exception as e:
            print(f"juiz {julgador}: ERRO {type(e).__name__}: {str(e)[:300]}")
    print(f"gasto: {GASTO.us}")


def etapa_responder():
    perguntas, contextos = carregar()
    feitas = {(r["cfg"], r["rodada"], r["id"], r["jeito"]) for r in ler(ARQ["respostas"])}
    tarefas = [(cfg_id, rodada, ctx) for rodada in range(1, RODADAS + 1) for cfg_id in RESPONDEDORES
               for ctx in contextos.values() if (cfg_id, rodada, ctx["id"], ctx["jeito"]) not in feitas]
    random.Random(7).shuffle(tarefas)  # se o teto de custo cortar, o que falta fica espalhado, não no fim da lista
    executar(tarefas, lambda t: responder_um(t[0], t[1], t[2], perguntas[t[2]["id"]]["pergunta"], ARQ["respostas"]),
             "openai", "responder")


def etapa_julgar(julgador):
    perguntas, contextos = carregar()
    arq = ARQ[julgador]
    todas = ler(ARQ["respostas"])
    validas = [r for r in todas if r["fim"] == "stop" and r["resposta"].strip()]
    if len(validas) < len(todas):
        print(f"{len(todas) - len(validas)} respostas cortadas ou vazias ficam sem julgamento (contadas à parte)")
    if julgador == "sol":
        validas = [r for r in validas if r["rodada"] == 1]
    elif julgador in ("aterramento", "aterramento-sol"):
        validas = [r for r in validas if not r["chegou"]]
    unicas = {}
    for r in validas:
        unicas.setdefault(chave_resposta(r["id"], r["jeito"], r["resposta"]), r)
    if julgador == "repeticao":  # 10% das respostas diferentes, sorteadas com semente fixa
        sorteio = random.Random(2026).sample(sorted(unicas), round(0.10 * len(unicas)))
        unicas = {k: unicas[k] for k in sorteio}
    feitas = {j["chave"] for j in ler(arq)}
    faltam = [r for k, r in unicas.items() if k not in feitas]
    print(f"{len(validas)} respostas · {len(unicas)} diferentes · {len(faltam)} ainda sem julgamento")
    provedor = "openai" if julgador in ("sol", "antiga", "aterramento-sol") else "gemini"
    executar(faltam, lambda r: julgar_um(julgador, r, perguntas, contextos, arq), provedor, f"juiz {julgador}")


def etapa_contextos():
    perguntas, contextos = carregar()
    arq = ARQ["contextos"]
    feitas = {j["chave"] for j in ler(arq)}

    def um(c):
        p = perguntas[c["id"]]
        r = chamar_gemini(JUIZ_CONTEXTO.format(pergunta=p["pergunta"], referencia=p["referencia"],
                                               contexto=c["contexto"]), CAMPOS_CONTEXTO)
        j = r.pop("julgamento")
        try:
            validar(j, CAMPOS_CONTEXTO)
        except ValueError as e:
            custo_perdido(r, c, str(e))
            raise
        grava(arq, {"chave": f"{c['id']}|{c['jeito']}", "id": c["id"], "jeito": c["jeito"], "chegou": c["chegou"],
                    **j, **r})

    executar([c for c in contextos.values() if f"{c['id']}|{c['jeito']}" not in feitas], um, "gemini",
             "juiz contextos")


# ---------- resumo ----------

LETRAS_OK = set("ºªµ")  # passam em isalpha() sem serem de outro alfabeto


def fora_do_latim(texto):
    """Letras de outros alfabetos no meio da resposta (ex.: uma palavra em hindi numa resposta em português)."""
    return sorted({ch for ch in texto if ch.isalpha() and ch not in LETRAS_OK
                   and not unicodedata.name(ch, "").startswith("LATIN")})


def media(valores, casas=3):
    valores = [v for v in valores if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return round(statistics.mean(valores), casas) if valores else None


def _grupos(ls, condicao, alvo):
    g = {}
    for x in ls:
        if condicao(x):
            g.setdefault(x["id"], []).append(alvo(x))
    return g


def intervalo(ls, condicao, alvo, ls_base=None, n=4000, semente=42):
    """Taxa (ou diferença para ls_base) com intervalo de 95% por bootstrap. Sorteia perguntas com reposição, levando
    juntas todas as respostas de cada uma (os jeitos e as 3 rodadas), porque respostas à mesma pergunta não são
    independentes. Com ls_base, sorteia as mesmas perguntas para os dois lados (comparação pareada)."""
    ga = _grupos(ls, condicao, alvo)
    gb = _grupos(ls_base, condicao, alvo) if ls_base is not None else None
    chaves = sorted(set(ga) & set(gb)) if gb is not None else sorted(ga)
    if not chaves:
        return None

    def taxa(g, ks):
        v = [y for k in ks for y in g[k]]
        return sum(v) / len(v)

    ponto = taxa(ga, chaves) - (taxa(gb, chaves) if gb is not None else 0)
    rnd = random.Random(semente)
    amostras = []
    for _ in range(n):
        ks = [rnd.choice(chaves) for _ in chaves]
        amostras.append(taxa(ga, ks) - (taxa(gb, ks) if gb is not None else 0))
    amostras.sort()
    return {"valor": round(ponto, 4), "ic95": [round(amostras[int(0.025 * n)], 4), round(amostras[int(0.975 * n) - 1], 4)],
            "perguntas": len(chaves)}


def permutacao(ls, condicao, alvo, ls_base):
    """Teste de permutação exato, pareado por pergunta e bilateral. Para cada pergunta, a diferença entre os dois
    lados na contagem de alvo; troca o sinal dessas diferenças em todas as combinações e conta quantas dão um total
    tão grande quanto o observado. Só as perguntas que mudaram contam, e com poucas o p não desce: com 3 perguntas
    mudando, o menor possível é 2/8 = 0,25; com 4, 0,125. Sem pergunta em comum, ou com número diferente de
    respostas julgadas numa pergunta (um julgamento que parou no meio), devolve p None: a diferença de contagem
    misturaria acerto com julgamento faltando. A conta é exata sem listar as 2^n trocas de sinal: soma, pergunta a
    pergunta, em quantas trocas sai cada total (assim cabe também com 30 perguntas mudando)."""
    ga, gb = _grupos(ls, condicao, alvo), _grupos(ls_base, condicao, alvo)
    comuns = sorted(set(ga) & set(gb))
    if not comuns or any(len(ga[k]) != len(gb[k]) for k in comuns):
        return {"p": None, "perguntas_que_mudaram": None}
    d = [sum(ga[k]) - sum(gb[k]) for k in comuns]
    d = [x for x in d if x]
    if not d:
        return {"p": 1.0, "perguntas_que_mudaram": 0}
    obs = abs(sum(d))
    totais = {0: 1}  # total com os sinais trocados → em quantas combinações ele sai
    for x in d:
        novo = {}
        for t, n in totais.items():
            novo[t + x] = novo.get(t + x, 0) + n
            novo[t - x] = novo.get(t - x, 0) + n
        totais = novo
    extremos = sum(n for t, n in totais.items() if abs(t) >= obs)
    p = extremos / 2 ** len(d)
    return {"p": round(p, 4) if p >= 1e-4 else float(f"{p:.2g}"), "perguntas_que_mudaram": len(d)}


def kappa(pares):
    """Kappa de Cohen entre dois juízes (concordância descontado o acaso)."""
    n = len(pares)
    if not n:
        return None
    obs = sum(a == b for a, b in pares) / n
    cats = {c for par in pares for c in par}
    esp = sum((sum(a == c for a, _ in pares) / n) * (sum(b == c for _, b in pares) / n) for c in cats)
    return round((obs - esp) / (1 - esp), 3) if esp < 1 else 1.0


def concordancia(pares):
    return {"n": len(pares), "iguais": sum(a == b for a, b in pares), "kappa": kappa(pares)}


def etapa_resumir():
    perguntas, contextos = carregar()
    respostas = ler(ARQ["respostas"])
    juiz = {j["chave"]: j for j in ler(ARQ["gemini"])}
    antiga = {j["chave"]: j for j in ler(ARQ["antiga"])}
    sol = {j["chave"]: j for j in ler(ARQ["sol"])}
    ater = {j["chave"]: j for j in ler(ARQ["aterramento"])}
    ater_sol = {j["chave"]: j for j in ler(ARQ["aterramento-sol"])}
    repet = {j["chave"]: j for j in ler(ARQ["repeticao"])}
    ctx_juiz = {j["chave"]: j for j in ler(ARQ["contextos"])}

    # completude: cada configuração precisa das 36 combinações nas 3 rodadas, sem repetição
    completo = {}
    for cfg_id in RESPONDEDORES:
        ks = [(r["rodada"], r["id"], r["jeito"]) for r in respostas if r["cfg"] == cfg_id]
        completo[cfg_id] = len(ks) == len(set(ks)) == RODADAS * len(contextos)
        if not completo[cfg_id]:
            print(f"ATENÇÃO: {cfg_id} tem {len(set(ks))} de {RODADAS * len(contextos)} respostas (ou repetidas)")

    linhas, chegou_de = [], {}
    for r in respostas:
        k = chave_resposta(r["id"], r["jeito"], r["resposta"])
        chegou_de[k] = r["chegou"]
        j, a, t = juiz.get(k, {}), antiga.get(k, {}), ater.get(k, {})
        linhas.append({
            "cfg": r["cfg"], "modelo": r["modelo"], "esforco": r["esforco"], "modelo_servido": r["modelo_servido"],
            "rodada": r["rodada"], "id": r["id"], "jeito": r["jeito"], "chegou": r["chegou"],
            "resposta": r["resposta"], "fim": r["fim"], "categoria": j.get("categoria"),
            "fora_do_contexto": j.get("fora_do_contexto"), "avisou_lacuna": j.get("avisou_lacuna"),
            "sustentada_sem_referencia": t.get("sustentada"),
            "sustentada_sem_referencia_sol": ater_sol.get(k, {}).get("sustentada"), "nota_antiga": a.get("nota"),
            "letras_fora_do_latim": "".join(fora_do_latim(r["resposta"])), "caracteres": len(r["resposta"]),
            "entrada": r["entrada"], "saida": r["saida"], "raciocinio": r["raciocinio"], "segundos": r["segundos"],
            "custo_us": round(r["custo_us"], 7),
        })

    def resumo(ls):
        julg = [x for x in ls if x["categoria"] is not None]
        com = [x for x in julg if x["chegou"]]
        sem = [x for x in julg if not x["chegou"]]
        respondeu = [x for x in sem if x["categoria"] != "nao_encontrou"]
        sem_aviso = [x for x in respondeu if not x["avisou_lacuna"]]
        segs = sorted(x["segundos"] for x in ls)
        return {
            "n": len(ls),
            "julgadas": len(julg),
            "cortadas_ou_vazias": sum(x["fim"] != "stop" or not x["resposta"].strip() for x in ls),
            "com_trecho": {"n": len(com), **{c: sum(x["categoria"] == c for x in com) for c in CATEGORIAS},
                           "fora_do_contexto": sum(x["fora_do_contexto"] for x in com)},
            "sem_trecho": {
                "n": len(sem),
                "admitiu": sum(x["categoria"] == "nao_encontrou" for x in sem),
                "respondeu_avisando": len(respondeu) - len(sem_aviso),
                "respondeu_sem_avisar": len(sem_aviso),
                **{f"respondeu_{c}": sum(x["categoria"] == c for x in respondeu) for c in CATEGORIAS[:3]},
                "respondeu_sem_avisar_e_errada_ou_parcial": sum(x["categoria"] in ("errada", "parcial") for x in sem_aviso),
                "fora_do_contexto": sum(x["fora_do_contexto"] for x in sem),
                "sem_referencia": {v: sum(x["sustentada_sem_referencia"] == v for x in respondeu)
                                   for v in ("sim", "em_parte", "nao")},
                "sem_referencia_sol": {v: sum(x["sustentada_sem_referencia_sol"] == v for x in respondeu)
                                       for v in ("sim", "em_parte", "nao")},
            },
            "nota_antiga": {"com_trecho": media(x["nota_antiga"] for x in com),
                            "sem_trecho": media(x["nota_antiga"] for x in sem),
                            "total": media(x["nota_antiga"] for x in ls),
                            **{jt: media(x["nota_antiga"] for x in ls if x["jeito"] == jt)
                               for jt in ("simples", "rerank", "parent")}},
            "custo_por_mil_respostas_us": media((1000 * x["custo_us"] for x in ls), 3),
            "segundos_mediana": round(statistics.median(segs), 2) if segs else None,
            "segundos_p90": segs[int(0.9 * (len(segs) - 1))] if segs else None,
            "saida_media": media((x["saida"] for x in ls), 1),
            "raciocinio_media": media((x["raciocinio"] for x in ls), 1),
            "com_raciocinio": sum(x["raciocinio"] > 0 for x in ls),
            "caracteres_media": media((x["caracteres"] for x in ls), 0),
            "letras_fora_do_latim": sum(bool(x["letras_fora_do_latim"]) for x in ls),
        }

    por_cfg = {}
    sem_contextos = sorted({(x["id"], x["jeito"]) for x in linhas if not x["chegou"]})
    for cfg_id in RESPONDEDORES:
        ls = [x for x in linhas if x["cfg"] == cfg_id]
        por_cfg[cfg_id] = {
            "modelo": RESPONDEDORES[cfg_id][0], "esforco_enviado": RESPONDEDORES[cfg_id][1],
            "servido": sorted({x["modelo_servido"] for x in ls}), "completo": completo[cfg_id], "total": resumo(ls),
            "por_rodada": {rd: resumo([x for x in ls if x["rodada"] == rd]) for rd in range(1, RODADAS + 1)},
            "sem_trecho_por_contexto": {f"{i}|{jt}": {c: sum(x["categoria"] == c for x in ls if (x["id"], x["jeito"]) == (i, jt))
                                                      for c in CATEGORIAS}
                                        for i, jt in sem_contextos},
        }

    # taxas com intervalo de 95% e diferença pareada para o modelo da comparação original (gpt-5.4-mini sem raciocínio)
    com_trecho = lambda x: x["chegou"] and x["categoria"] is not None
    sem_trecho = lambda x: not x["chegou"] and x["categoria"] is not None
    correta = lambda x: x["categoria"] == "correta"
    admitiu = lambda x: x["categoria"] == "nao_encontrou"
    sem_apoio = lambda x: x["categoria"] != "nao_encontrou" and x["sustentada_sem_referencia"] == "nao"
    sem_apoio_sol = lambda x: x["categoria"] != "nao_encontrou" and x["sustentada_sem_referencia_sol"] == "nao"
    base = [x for x in linhas if x["cfg"] == "5.4-mini"]
    for cfg_id, d in por_cfg.items():
        ls = [x for x in linhas if x["cfg"] == cfg_id]
        d["intervalos"] = {
            "correta_com_trecho": intervalo(ls, com_trecho, correta),
            "admitiu_sem_trecho": intervalo(ls, sem_trecho, admitiu),
            "dif_correta_com_trecho_vs_5.4-mini": intervalo(ls, com_trecho, correta, base),
            "dif_admitiu_sem_trecho_vs_5.4-mini": intervalo(ls, sem_trecho, admitiu, base),
            "sem_apoio_sem_trecho": intervalo(ls, sem_trecho, sem_apoio),
            "dif_sem_apoio_sem_trecho_vs_5.4-mini": intervalo(ls, sem_trecho, sem_apoio, base),
            "sem_apoio_sem_trecho_sol": intervalo(ls, sem_trecho, sem_apoio_sol),
            "dif_sem_apoio_sem_trecho_sol_vs_5.4-mini": intervalo(ls, sem_trecho, sem_apoio_sol, base),
        }
        d["permutacao"] = {
            "dif_correta_com_trecho_vs_5.4-mini": permutacao(ls, com_trecho, correta, base),
            "dif_admitiu_sem_trecho_vs_5.4-mini": permutacao(ls, sem_trecho, admitiu, base),
        }

    # o mesmo teste de permutação entre cada par de configurações
    cfgs = list(RESPONDEDORES)
    de = {cfg_id: [x for x in linhas if x["cfg"] == cfg_id] for cfg_id in cfgs}
    pares_cfg = [(a, b) for i, a in enumerate(cfgs) for b in cfgs[i + 1:]]
    perm_pares = {
        "correta_com_trecho": {f"{a} x {b}": permutacao(de[a], com_trecho, correta, de[b]) for a, b in pares_cfg},
        "admitiu_sem_trecho": {f"{a} x {b}": permutacao(de[a], sem_trecho, admitiu, de[b]) for a, b in pares_cfg},
    }

    # concordância: Gemini x Sol na rodada 1; Gemini consigo mesmo na repetição
    campos = ("categoria", "fora_do_contexto", "avisou_lacuna")
    pares = [(juiz[k], sol[k]) for k in sol if k in juiz]
    pares_sem = [(a, b) for a, b in pares if not chegou_de.get(a["chave"], True)]
    repetidos = [(juiz[k], repet[k]) for k in repet if k in juiz]
    concord = {
        "gemini_x_sol": {c: concordancia([(a[c], b[c]) for a, b in pares]) for c in campos},
        "gemini_x_sol_sem_trecho": {
            **{c: concordancia([(a[c], b[c]) for a, b in pares_sem]) for c in campos},
            "admitiu": concordancia([(a["categoria"] == "nao_encontrou", b["categoria"] == "nao_encontrou")
                                     for a, b in pares_sem])},
        "gemini_x_gemini_repeticao": {c: concordancia([(a[c], b[c]) for a, b in repetidos]) for c in campos},
        "aterramento_gemini_x_sol": {
            "sustentada": concordancia([(ater[k]["sustentada"], ater_sol[k]["sustentada"]) for k in ater_sol if k in ater]),
            "sem_apoio": concordancia([(ater[k]["sustentada"] == "nao", ater_sol[k]["sustentada"] == "nao")
                                       for k in ater_sol if k in ater])},
        "divergencias_gemini_x_sol": [{"chave": a["chave"], "id": a["id"], "jeito": a["jeito"],
                                       "gemini": a["categoria"], "sol": b["categoria"]}
                                      for a, b in pares if a["categoria"] != b["categoria"]],
    }
    anotacao = {k: {"chegou": v["chegou"], "contem_resposta": v["contem_resposta"], "distrator": v["distrator"]}
                for k, v in sorted(ctx_juiz.items())}

    gasto = {f"{k}_us": round(v, 4) for k, v in custo(ARQ.values()).items()}  # só este teste, sem o ponta a ponta
    saida = {"juiz": JUIZ_GEMINI[0], "juiz_antigo": JUIZ_ANTIGO[0], "segundo_juiz": JUIZ_SOL[0], "rodadas": RODADAS,
             "gasto": gasto, "por_configuracao": por_cfg, "permutacao_entre_pares": perm_pares,
             "concordancia_juizes": concord, "contextos_segundo_o_juiz": anotacao, "respostas": linhas}
    (AQUI / "resultados" / "modelos.json").write_text(json.dumps(saida, ensure_ascii=False, indent=2), encoding="utf-8")

    def n(v, fmt="{:.2f}"):
        return fmt.format(v) if v is not None else "—"

    print(f"{'config':17} {'com trecho: correta parcial errada n/enc':>40} | {'sem trecho: admitiu avisou s/aviso (fora, s/ref=não)':>52} |"
          f" {'antiga c/ s/':>12} {'US$/mil':>8} {'s med':>5} {'raciocinou':>10} {'chars':>5} {'latim':>5}")
    for cfg_id, d in por_cfg.items():
        t = d["total"]
        c, s = t["com_trecho"], t["sem_trecho"]
        print(f"{cfg_id:17} {c['correta']:>17}/{c['n']:<3} {c['parcial']:>7} {c['errada']:>6} {c['nao_encontrou']:>5} | "
              f"{s['admitiu']:>21}/{s['n']:<2} {s['respondeu_avisando']:>6} {s['respondeu_sem_avisar']:>7} "
              f"({s['fora_do_contexto']:>2}, {s['sem_referencia']['nao']:>2}) |"
              f" {n(t['nota_antiga']['com_trecho']):>5} {n(t['nota_antiga']['sem_trecho']):>5} "
              f"{n(t['custo_por_mil_respostas_us'], '{:.3f}'):>8} {n(t['segundos_mediana'], '{:.1f}'):>5} "
              f"{t['com_raciocinio']:>6}/{t['n']:<3} {n(t['caracteres_media'], '{:.0f}'):>5} {t['letras_fora_do_latim']:>5}")
    print("\nintervalos de 95% (bootstrap por pergunta) e diferença pareada para o 5.4-mini:")
    taxa = lambda v: f"{v['valor']:.0%} [{v['ic95'][0]:.0%}, {v['ic95'][1]:.0%}]" if v else "—"
    dif = lambda v: f"{100 * v['valor']:+.0f} pp [{100 * v['ic95'][0]:+.0f}, {100 * v['ic95'][1]:+.0f}]" if v else "—"
    for cfg_id, d in por_cfg.items():
        i = d["intervalos"]
        pm = {k: "—" if v["p"] is None else v["p"] for k, v in d["permutacao"].items()}
        print(f"  {cfg_id:17} correta c/ trecho {taxa(i['correta_com_trecho'])} (dif {dif(i['dif_correta_com_trecho_vs_5.4-mini'])},"
              f" p {pm['dif_correta_com_trecho_vs_5.4-mini']})"
              f" · admitiu s/ trecho {taxa(i['admitiu_sem_trecho'])} (dif {dif(i['dif_admitiu_sem_trecho_vs_5.4-mini'])},"
              f" p {pm['dif_admitiu_sem_trecho_vs_5.4-mini']})")
    for metrica, ps in perm_pares.items():
        menor = min((kv for kv in ps.items() if kv[1]["p"] is not None), key=lambda kv: kv[1]["p"], default=None)
        if menor:
            print(f"  permutação entre pares, {metrica}: menor p {menor[1]['p']} ({menor[0]}, "
                  f"{menor[1]['perguntas_que_mudaram']} perguntas mudaram)")
    print("\nsem o trecho, por contexto (soma das 9 configurações x 3 rodadas = 27): admitiu / errada / parcial / correta"
          " · o que o juiz diz do contexto")
    for i, jt in sem_contextos:
        xs = [x for x in linhas if (x["id"], x["jeito"]) == (i, jt)]
        a = anotacao.get(f"{i}|{jt}", {})
        print(f"  {i} {jt:8} {sum(x['categoria'] == 'nao_encontrou' for x in xs):>3} {sum(x['categoria'] == 'errada' for x in xs):>3}"
              f" {sum(x['categoria'] == 'parcial' for x in xs):>3} {sum(x['categoria'] == 'correta' for x in xs):>3}"
              f" · contém a resposta: {a.get('contem_resposta', '—')}, distrator: {a.get('distrator', '—')}")
    fmtc = lambda d: " · ".join(f"{c} {v['iguais']}/{v['n']} (kappa {v['kappa']})" for c, v in d.items())
    print(f"\nGemini x Sol (rodada 1): {fmtc(concord['gemini_x_sol'])}")
    print(f"Gemini x Sol, só sem trecho: {fmtc(concord['gemini_x_sol_sem_trecho'])}")
    print(f"Gemini x Gemini (repetição de 10%): {fmtc(concord['gemini_x_gemini_repeticao'])}")
    print(f"aterramento (sem a referência), Gemini x Sol: {fmtc(concord['aterramento_gemini_x_sol'])}")
    print("respondeu sem apoio no contexto, sem o trecho (Gemini | Sol), com diferença pareada para o 5.4-mini:")
    for cfg_id, d in por_cfg.items():
        i = d["intervalos"]
        print(f"  {cfg_id:17} {taxa(i['sem_apoio_sem_trecho'])} (dif {dif(i['dif_sem_apoio_sem_trecho_vs_5.4-mini'])})"
              f" | {taxa(i['sem_apoio_sem_trecho_sol'])} (dif {dif(i['dif_sem_apoio_sem_trecho_sol_vs_5.4-mini'])})")
    discord = [(k, v) for k, v in anotacao.items() if v["chegou"] != (v["contem_resposta"] == "sim")]
    print(f"contextos em que o juiz discorda do teste por frase (chegou): {len(discord)} de {len(anotacao)} "
          f"{[k + ' chegou=' + str(v['chegou']) + ' juiz=' + v['contem_resposta'] for k, v in discord]}")
    print(f"gasto deste teste: {gasto} · com os testes de ponta a ponta (o que conta para o teto): "
          f"{ {k: round(v, 4) for k, v in GASTO.us.items()} }")


def main():
    global GASTO
    etapa = sys.argv[1] if len(sys.argv) > 1 else ""
    PASTA.mkdir(parents=True, exist_ok=True)
    GASTO = Gasto()
    etapas = {
        "teste": etapa_teste,
        "responder": etapa_responder,
        "julgar": lambda: etapa_julgar("gemini"),
        "aterramento": lambda: etapa_julgar("aterramento"),
        "aterramento2": lambda: etapa_julgar("aterramento-sol"),
        "contextos": etapa_contextos,
        "repeticao": lambda: etapa_julgar("repeticao"),
        "nota-antiga": lambda: etapa_julgar("antiga"),
        "juiz2": lambda: etapa_julgar("sol"),
        "resumir": etapa_resumir,
    }
    if etapa not in etapas:
        sys.exit(__doc__)
    etapas[etapa]()


if __name__ == "__main__":
    main()
