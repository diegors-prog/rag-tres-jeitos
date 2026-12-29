"""Mesmas perguntas, buscas diferentes: trocar o embedding (ou buscar por palavra) muda o trecho que chega?

Só a busca, sem modelo respondendo. Para cada forma de busca, refaz os três jeitos do comparar.py (simples, rerank e
parent document) com os mesmos pedaços e mede, nas 12 perguntas, se o trecho certo chegou e em que posição ficou.

Buscas: text-embedding-3-small (a da comparação original), text-embedding-3-large, gemini-embedding-001,
gemini-embedding-2 (com o prefixo de pergunta de cada tarefa e com o título da seção no trecho), BM25 (palavra-chave)
e híbridas (vetor + BM25, juntadas por RRF). Antes de comparar, confere se a reimplementação reproduz a busca original
(corpus/contextos-congelados.json) com o text-embedding-3-small.

Uso:  python comparar_buscas.py
      python comparar_buscas.py --congelar <busca> [--forcar]
            grava em corpus/contextos-<busca>.json os 36 contextos de uma busca, no formato do congelado, para o
            comparar_ponta_a_ponta.py; não toca no resultados/buscas.json e só sobrescreve um arquivo que já existe
            com --forcar (as respostas do ponta a ponta dependem dele)
Chaves: OPENAI_API_KEY, COHERE_API_KEY e GEMINI_API_KEY no .env (como o comparar.py); sem GEMINI_API_KEY, lê
~/.config/gemini/chave.txt. Nunca são impressas.
"""

import hashlib
import json
import math
import os
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

import httpx
import numpy as np
from langchain_cohere import CohereRerank
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI

import comparar as c  # mesmos títulos, contexto, normalização e posição; importar também carrega o .env

AQUI = Path(__file__).parent
CACHE = AQUI / "corpus" / "buscas"  # embeddings guardados (fora do repositório: são do texto)
TETO_US = 1.00
PRECO_EMB = {"text-embedding-3-small": 0.02, "text-embedding-3-large": 0.13, "gemini-embedding-001": 0.15,
             "gemini-embedding-2": 0.20}  # US$ por 1M tokens
PRECO_RERANK = 0.002  # por busca, na chave paga (a de teste é grátis, com limite de 40 por minuto)
GASTO = {"us": 0.0}
BUSCAS = ("3-small", "3-large", "gemini-001", "gemini-2", "gemini-2-qa", "gemini-2-titulo", "bm25", "3-small+bm25",
          "gemini-2+bm25")  # os nomes aceitos pelo --congelar; o main() confere com as buscas que monta

# Prefixos do gemini-embedding-2 (ele não aceita o campo de tipo de tarefa; a documentação manda marcar no texto)
G2_PERGUNTA = {"busca": "task: search result | query: {t}", "qa": "task: question answering | query: {t}"}
G2_TRECHO = "title: {titulo} | text: {t}"


_ULTIMO_RERANK = [0.0]


def reordenar(reranker, docs, pergunta):
    """Rerank do Cohere respeitando a chave de teste (40 chamadas por minuto): espaça as chamadas e espera no 429."""
    for tentativa in range(6):
        espera = 1.6 - (time.monotonic() - _ULTIMO_RERANK[0])
        if espera > 0:
            time.sleep(espera)
        _ULTIMO_RERANK[0] = time.monotonic()
        try:
            return reranker.compress_documents(docs, pergunta)
        except Exception as e:
            if "429" not in str(e) and "TooManyRequests" not in type(e).__name__:
                raise
            time.sleep(60)
    raise RuntimeError("Cohere: limite de chamadas não liberou")


def soma(us):
    GASTO["us"] += us
    if GASTO["us"] > TETO_US:
        sys.exit(f"parei: o custo passou de US$ {TETO_US:.2f}")


# ---------- embeddings ----------

_OPENAI = None
_CHAVE_GEMINI = None


def embed_openai(modelo, textos):
    global _OPENAI
    _OPENAI = _OPENAI or OpenAI(max_retries=6, timeout=300)
    vetores = []
    for i in range(0, len(textos), 100):
        r = _OPENAI.embeddings.create(model=modelo, input=textos[i:i + 100])
        soma(r.usage.prompt_tokens * PRECO_EMB[modelo] / 1e6)
        vetores += [d.embedding for d in r.data]
    return vetores


def embed_gemini(modelo, textos, tarefa=None):
    global _CHAVE_GEMINI
    _CHAVE_GEMINI = (_CHAVE_GEMINI or os.environ.get("GEMINI_API_KEY", "").strip()
                     or (Path.home() / ".config" / "gemini" / "chave.txt").read_text(encoding="utf-8").strip())
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{modelo}:batchEmbedContents"
    vetores = []
    for i in range(0, len(textos), 100):
        lote = textos[i:i + 100]
        pedidos = [{"model": f"models/{modelo}", "content": {"parts": [{"text": t}]}, **({"taskType": tarefa} if tarefa else {})}
                   for t in lote]
        for tentativa in range(7):
            r = httpx.post(url, json={"requests": pedidos}, headers={"x-goog-api-key": _CHAVE_GEMINI}, timeout=300)
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(60, 2 ** tentativa * 2))
                continue
            if r.status_code != 200:
                raise RuntimeError(f"Gemini HTTP {r.status_code}: {r.text[:300]}")
            break
        else:
            raise RuntimeError("Gemini: sem resposta depois de 7 tentativas")
        vetores += [e["values"] for e in r.json()["embeddings"]]
        soma(sum(len(c.ENC.encode(t)) for t in lote) * PRECO_EMB[modelo] / 1e6)  # estimativa: a API não devolve o uso
    return vetores


def embeddings(modelo, textos, tarefa=None):
    """Vetores normalizados, com cache em disco por texto (rodar de novo não paga outra vez)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    arq = CACHE / f"{modelo}{'-' + tarefa if tarefa else ''}.json"
    cache = json.loads(arq.read_text(encoding="utf-8")) if arq.exists() else {}
    h = [hashlib.sha1(t.encode("utf-8")).hexdigest() for t in textos]
    faltam = sorted({k: t for k, t in zip(h, textos) if k not in cache}.items())
    if faltam:
        novos = (embed_openai(modelo, [t for _, t in faltam]) if modelo.startswith("text-") else
                 embed_gemini(modelo, [t for _, t in faltam], tarefa))
        cache.update({k: v for (k, _), v in zip(faltam, novos)})
        arq.write_text(json.dumps(cache), encoding="utf-8")
    m = np.array([cache[k] for k in h], dtype=np.float64)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


# ---------- BM25 ----------

PARADAS = set("""a o as os um uma uns umas de da do das dos em na no nas nos por para pra com sem se que e ou ao aos
pelo pela pelos pelas como mais mas nao sua seu suas seus isso essa esse esta este ja tambem ser sao foi era ha ter tem
quando onde qual quais quem ele ela eles elas lhe muito ate entre sobre so voce""".split())


def palavras(t):
    t = unicodedata.normalize("NFKD", t.lower())
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    return [w for w in re.findall(r"\w+", t) if w not in PARADAS and len(w) > 1]


class BM25:
    def __init__(self, textos, k1=1.5, b=0.75):
        self.docs = [Counter(palavras(t)) for t in textos]
        self.tam = [sum(d.values()) for d in self.docs]
        self.media = sum(self.tam) / len(self.tam)
        n = len(self.docs)
        df = Counter(w for d in self.docs for w in d)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        self.k1, self.b = k1, b

    def notas(self, pergunta):
        q = palavras(pergunta)
        return np.array([sum(self.idf.get(w, 0) * d[w] * (self.k1 + 1) /
                             (d[w] + self.k1 * (1 - self.b + self.b * tam / self.media)) for w in q if w in d)
                         for d, tam in zip(self.docs, self.tam)])


# ---------- ordenação ----------

def ordem(notas):
    return list(np.argsort(-notas, kind="stable"))


def rrf(*ordens, k=60):
    """Reciprocal rank fusion: junta rankings somando 1/(k + posição)."""
    nota = {}
    for o in ordens:
        for pos, i in enumerate(o, 1):
            nota[i] = nota.get(i, 0) + 1 / (k + pos)
    return sorted(nota, key=lambda i: (-nota[i], i))


def montar_pedacos(texto):
    pedacos = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120).split_documents(c.secoes(texto))
    pais = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200).split_documents(
        c.secoes(texto, niveis=("##",)))
    filhos = []
    filho = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    for i, pai in enumerate(pais):  # como o ParentDocumentRetriever: cada pai é fatiado à parte
        for f in filho.split_documents([pai]):
            f.metadata["pai"] = i
            filhos.append(f)
    return pedacos, pais, filhos


def argumentos(argv):
    """(busca a congelar ou None, --forcar). Qualquer outra combinação, inclusive um nome de busca vazio ou fora de
    BUSCAS, sai com o uso, antes de gastar."""
    if not argv:
        return None, False
    args = [a for a in argv if a != "--forcar"]
    if len(args) == 2 and args[0] == "--congelar" and args[1] in BUSCAS:
        return args[1], len(args) < len(argv)
    sys.exit(__doc__ + f"\nBuscas: {', '.join(BUSCAS)}")


def main():
    alvo, forcar = argumentos(sys.argv[1:])
    if alvo is not None and (AQUI / "corpus" / f"contextos-{alvo}.json").exists() and not forcar:
        sys.exit(f"corpus/contextos-{alvo}.json já existe e as respostas do ponta a ponta dependem dele; "
                 f"para refazer, use --forcar")
    texto = (AQUI / "corpus" / "primeiros-passos-ia.md").read_text(encoding="utf-8")
    perguntas = json.loads((AQUI / "perguntas.json").read_text(encoding="utf-8"))
    congelado = {(x["id"], x["jeito"]): x for x in
                 json.loads((AQUI / "corpus" / "contextos-congelados.json").read_text(encoding="utf-8"))["contextos"]}
    pedacos, pais, filhos = montar_pedacos(texto)
    print(f"{len(pedacos)} pedaços de 800 · {len(pais)} pais de até 2000 · {len(filhos)} filhos de 400")
    reranker = CohereRerank(model="rerank-v3.5", top_n=4)
    qs = [p["pergunta"] for p in perguntas]
    t_ped = [d.page_content for d in pedacos]
    t_fil = [d.page_content for d in filhos]

    # cada busca devolve, por pergunta, a ordem dos pedaços de 800 e a ordem dos filhos de 400
    def denso(modelo, doc_fmt=None, q_fmt=None, tarefa_doc=None, tarefa_q=None):
        fd = doc_fmt or (lambda d: d.page_content)
        mp = embeddings(modelo, [fd(d) for d in pedacos], tarefa_doc)
        mf = embeddings(modelo, [fd(d) for d in filhos], tarefa_doc)
        mq = embeddings(modelo, [q_fmt(q) if q_fmt else q for q in qs], tarefa_q)
        return [(ordem(mp @ v), ordem(mf @ v)) for v in mq]

    bm_p, bm_f = BM25(t_ped), BM25(t_fil)
    sem_titulo = lambda d: G2_TRECHO.format(titulo="none", t=d.page_content)
    com_titulo = lambda d: G2_TRECHO.format(titulo=c.secao(d) or "none", t=d.page_content)
    buscas = {
        "3-small": denso("text-embedding-3-small"),
        "3-large": denso("text-embedding-3-large"),
        "gemini-001": denso("gemini-embedding-001", tarefa_doc="RETRIEVAL_DOCUMENT", tarefa_q="RETRIEVAL_QUERY"),
        "gemini-2": denso("gemini-embedding-2", sem_titulo, lambda q: G2_PERGUNTA["busca"].format(t=q)),
        "gemini-2-qa": denso("gemini-embedding-2", sem_titulo, lambda q: G2_PERGUNTA["qa"].format(t=q)),
        "gemini-2-titulo": denso("gemini-embedding-2", com_titulo, lambda q: G2_PERGUNTA["busca"].format(t=q)),
        "bm25": [(ordem(bm_p.notas(q)), ordem(bm_f.notas(q))) for q in qs],
    }
    for base in ("3-small", "gemini-2"):
        buscas[f"{base}+bm25"] = [(rrf(a[0], b[0]), rrf(a[1], b[1])) for a, b in zip(buscas[base], buscas["bm25"])]
    assert tuple(buscas) == BUSCAS, f"atualize BUSCAS no topo: {list(buscas)}"
    if alvo is not None:
        if alvo not in buscas:
            sys.exit(f"busca desconhecida: {alvo} (opções: {', '.join(buscas)})")
        buscas = {alvo: buscas[alvo]}

    linhas, contextos = [], []
    for nome, ordens in buscas.items():
        for p, (o_ped, o_fil) in zip(perguntas, ordens):
            ev = [c.normaliza(e) for e in p["evidencia"]]
            # onde ficou, no ranking inteiro, o primeiro pedaço de 800 que tem a evidência (mostra o "quase")
            rank_ped = next((pos for pos, i in enumerate(o_ped, 1)
                             if ev[0] in c.normaliza(c.secao(pedacos[i]) + " " + pedacos[i].page_content)), None)
            for jeito in ("simples", "rerank", "parent"):
                if jeito == "simples":
                    docs = [pedacos[i] for i in o_ped[:4]]
                elif jeito == "rerank":
                    docs = reordenar(reranker, [pedacos[i] for i in o_ped[:10]], p["pergunta"])
                    soma(PRECO_RERANK)
                else:
                    ids = list(dict.fromkeys(filhos[i].metadata["pai"] for i in o_fil[:4]))
                    docs = [pais[i] for i in ids]
                ctx = c.contexto(docs)
                r = {"busca": nome, "id": p["id"], "jeito": jeito, "chegou": all(e in c.normaliza(ctx) for e in ev),
                     "posicao": c.posicao(docs, ev), "rank_no_indice": rank_ped, "secoes": [c.secao(d) for d in docs],
                     "trechos": len(docs), "tokens_contexto": len(c.ENC.encode(ctx))}
                if nome == "3-small":
                    o = congelado[(p["id"], jeito)]
                    r["igual_ao_original"] = ctx == o["contexto"]
                linhas.append(r)
                contextos.append({"id": p["id"], "jeito": jeito, "chegou": r["chegou"], "posicao": r["posicao"],
                                  "secoes": r["secoes"], "tokens_contexto": r["tokens_contexto"], "contexto": ctx})
        def tok(j):
            v = [x["tokens_contexto"] for x in linhas if x["busca"] == nome and x["jeito"] == j]
            return int(sum(v) / len(v) + 0.5)  # meio para cima (o round do Python leva 1.234,5 a 1.234)
        print(f"{nome:16} " + " · ".join(f"{j} {sum(x['chegou'] for x in linhas if x['busca'] == nome and x['jeito'] == j):>2}/12"
                                          f" ({tok(j):>4} tok)" for j in ("simples", "rerank", "parent"))
              + f" · US$ {GASTO['us']:.4f}", flush=True)

    if alvo is not None:  # só os contextos dessa busca, fora do repositório (são trechos do texto); o buscas.json fica como está
        saida = AQUI / "corpus" / f"contextos-{alvo}.json"
        saida.write_text(json.dumps({"busca": alvo, "contextos": contextos}, ensure_ascii=False, indent=1),
                         encoding="utf-8")
        print(f"\n{len(contextos)} contextos → {saida.relative_to(AQUI)} · custo US$ {GASTO['us']:.4f}")
        return

    iguais = [x["igual_ao_original"] for x in linhas if x["busca"] == "3-small"]
    print(f"\nreprodução da busca original com 3-small: {sum(iguais)} de {len(iguais)} contextos idênticos")
    print("\nposição do trecho certo no índice de pedaços de 800 (1 = primeiro):")
    print(f"{'pergunta':8} " + " ".join(f"{n:>15}" for n in buscas))
    for p in perguntas:
        print(f"{p['id']:8} " + " ".join(f"{next(x['rank_no_indice'] for x in linhas if x['busca'] == n and x['id'] == p['id'] and x['jeito'] == 'simples') or '-':>15}"
                                         for n in buscas))
    (AQUI / "resultados" / "buscas.json").write_text(json.dumps(
        {"custo_us": round(GASTO["us"], 4), "reproduz_original": f"{sum(iguais)}/{len(iguais)}", "linhas": linhas},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\ncusto total: US$ {GASTO['us']:.4f} → resultados/buscas.json")


if __name__ == "__main__":
    main()
