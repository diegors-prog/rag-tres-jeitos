"""O mesmo RAG, três jeitos: compara RAG simples, RAG com rerank e parent document retriever.

Mesmo texto (corpus/primeiros-passos-ia.md), mesmas 12 perguntas (perguntas.json), mesmo modelo e mesmo prompt.
Mede, por pergunta e por jeito: se o trecho certo chegou ao modelo, quantos tokens de contexto foram, quanto tempo
levou, quanto custou e se a resposta estava certa (nota de um juiz, de 0 a 2).

Uso:  python comparar.py            (as 12 perguntas)
      python comparar.py --uma      (só a primeira, para conferir custo e chaves)
As chaves vêm do .env desta pasta (veja .env.example) e nunca são impressas.
"""

import json
import re
import sys
import time
from pathlib import Path

import faiss
import tiktoken
from dotenv import load_dotenv
from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_classic.storage import InMemoryStore
from langchain_cohere import CohereRerank
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

sys.stdout.reconfigure(encoding="utf-8")
AQUI = Path(__file__).parent
load_dotenv(AQUI / ".env") or load_dotenv(AQUI.parent / "rerank-rag" / ".env")  # .env daqui; senão, o do rerank-rag

MODELO = "gpt-5.4-mini"
EMBEDDING = "text-embedding-3-small"
PRECO = {"entrada": 0.75 / 1e6, "saida": 4.50 / 1e6, "embedding": 0.02 / 1e6, "rerank": 0.002}  # US$, dez/2026
TETO_US = 0.40
ENC = tiktoken.get_encoding("cl100k_base")

PROMPT = (
    "Responda à pergunta usando apenas o contexto abaixo, em até três frases. "
    "Se a resposta não estiver no contexto, diga que não encontrou no texto.\n\n"
    "Contexto:\n{contexto}\n\nPergunta: {pergunta}"
)
JUIZ = (
    "Você avalia respostas de um assistente.\n"
    "Pergunta: {pergunta}\nResposta esperada (referência): {referencia}\nResposta dada: {resposta}\n\n"
    "A resposta dada traz o essencial da referência, sem inventar nada? Responda só com JSON, sem texto fora dele: "
    '{{"nota": 2, "motivo": "..."}} — 2 = correta e completa; 1 = parcial; 0 = errada ou não encontrou.'
)


class Custo:
    def __init__(self):
        self.us = 0.0
        self.tokens = {"entrada": 0, "saida": 0, "embedding": 0, "rerank": 0}

    def soma(self, tipo, n):
        self.tokens[tipo] += n
        self.us += n * PRECO[tipo]
        if self.us > TETO_US:
            sys.exit(f"parei: o custo passou de US$ {TETO_US:.2f}")


CUSTO = Custo()


class EmbeddingContado(Embeddings):
    """Embeddings da OpenAI, contando os tokens enviados (para o custo)."""

    def __init__(self):
        self.base = OpenAIEmbeddings(model=EMBEDDING)

    def embed_documents(self, textos):
        CUSTO.soma("embedding", sum(len(ENC.encode(t)) for t in textos))
        return self.base.embed_documents(textos)

    def embed_query(self, texto):
        CUSTO.soma("embedding", len(ENC.encode(texto)))
        return self.base.embed_query(texto)


def secoes(texto, niveis=("##", "###", "####")):
    """Divide o texto pelos títulos: cada pedaço guarda de qual seção veio."""
    titulos = [(n, f"h{len(n)}") for n in niveis]
    return MarkdownHeaderTextSplitter(headers_to_split_on=titulos).split_text(texto)


def secao(doc):
    return " > ".join(doc.metadata[k] for k in ("h2", "h3", "h4") if k in doc.metadata)


def contexto(docs):
    """O que vai para o modelo: texto puro de cada trecho, com a seção de origem."""
    return "\n\n".join(f"[{i}] Seção: {secao(d)}\n{d.page_content}" for i, d in enumerate(docs, 1))


def normaliza(t):
    return re.sub(r"\s+", " ", t.replace("*", "").replace("“", '"').replace("”", '"')).lower()


def posicao(docs, evidencia):
    """Em que posição (1, 2, ...) aparece o primeiro trecho com a evidência; None se não aparece."""
    for i, d in enumerate(docs, 1):
        if evidencia[0] in normaliza(secao(d) + " " + d.page_content):
            return i
    return None


def montar(texto):
    emb = EmbeddingContado()
    docs = secoes(texto)

    # 1) RAG simples, bem feito: pedaços de 800 caracteres que sabem de qual seção vieram
    pedacos = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120).split_documents(docs)
    indice = FAISS.from_documents(pedacos, emb)

    # 2) Rerank: o mesmo índice traz 10 candidatos e o Cohere reordena por relevância, ficam 4
    reranker = CohereRerank(model="rerank-v3.5", top_n=4)

    # 3) Parent document: busca em pedaços pequenos (400) e entrega o pedaço grande de onde vieram (até 2000).
    #    O pai sai das seções grandes (##), com as subseções dentro, para trazer o entorno da resposta.
    grandes = secoes(texto, niveis=("##",))
    vazio = FAISS(embedding_function=emb, index=faiss.IndexFlatL2(1536), docstore=InMemoryDocstore(), index_to_docstore_id={})
    parent = ParentDocumentRetriever(
        vectorstore=vazio,
        docstore=InMemoryStore(),
        child_splitter=RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50),
        parent_splitter=RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200),
        search_kwargs={"k": 4},
    )
    parent.add_documents(grandes)
    print(f"{len(docs)} seções · {len(pedacos)} pedaços de 800 · {len(grandes)} seções grandes → "
          f"{len(list(parent.docstore.yield_keys()))} pais de até 2000 · {vazio.index.ntotal} filhos de 400")
    return indice, reranker, parent


def buscar(jeito, pergunta, indice, reranker, parent):
    extra = {}
    if jeito == "simples":
        docs = indice.similarity_search(pergunta, k=4)
    elif jeito == "rerank":
        candidatos = indice.similarity_search(pergunta, k=10)
        docs = reranker.compress_documents(candidatos, pergunta)
        CUSTO.soma("rerank", 1)
        extra["candidatos"] = candidatos
    else:
        docs = parent.invoke(pergunta)
    return docs, extra


def responder(llm, pergunta, docs):
    msg = llm.invoke(PROMPT.format(contexto=contexto(docs), pergunta=pergunta))
    uso = msg.usage_metadata or {}
    CUSTO.soma("entrada", uso.get("input_tokens", 0))
    CUSTO.soma("saida", uso.get("output_tokens", 0))
    return msg.content.strip(), uso


def julgar(llm, p, resposta):
    msg = llm.invoke(JUIZ.format(pergunta=p["pergunta"], referencia=p["referencia"], resposta=resposta))
    uso = msg.usage_metadata or {}
    CUSTO.soma("entrada", uso.get("input_tokens", 0))
    CUSTO.soma("saida", uso.get("output_tokens", 0))
    m = re.search(r"\{.*\}", msg.content, re.S)
    try:
        j = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        j = {}
    return j.get("nota"), j.get("motivo", msg.content[:200])


def main():
    so_uma = "--uma" in sys.argv
    texto = (AQUI / "corpus" / "primeiros-passos-ia.md").read_text(encoding="utf-8")
    perguntas = json.loads((AQUI / "perguntas.json").read_text(encoding="utf-8"))
    if so_uma:
        perguntas = perguntas[:1]

    indice, reranker, parent = montar(texto)
    llm = ChatOpenAI(model=MODELO, reasoning_effort="none")
    resultados = []
    for p in perguntas:
        ev = [normaliza(e) for e in p["evidencia"]]
        for jeito in ("simples", "rerank", "parent"):
            t0 = time.perf_counter()
            docs, extra = buscar(jeito, p["pergunta"], indice, reranker, parent)
            t1 = time.perf_counter()
            resposta, uso = responder(llm, p["pergunta"], docs)
            t2 = time.perf_counter()
            nota, motivo = julgar(llm, p, resposta)
            ctx = normaliza(contexto(docs))
            r = {
                "id": p["id"],
                "jeito": jeito,
                "chegou": all(e in ctx for e in ev),
                "parcial": sum(e in ctx for e in ev) / len(ev),
                "posicao": posicao(docs, ev),
                "tokens_contexto": len(ENC.encode(contexto(docs))),
                "busca_s": round(t1 - t0, 2),
                "resposta_s": round(t2 - t1, 2),
                "tokens_entrada": uso.get("input_tokens", 0),
                "tokens_saida": uso.get("output_tokens", 0),
                "nota": nota,
                "motivo": motivo,
                "resposta": resposta,
                "secoes": [secao(d) for d in docs],
            }
            if "candidatos" in extra:
                r["posicao_antes_do_rerank"] = posicao(extra["candidatos"], ev)
            resultados.append(r)
            print(f"{p['id']} {jeito:8} chegou={'sim' if r['chegou'] else 'não':3} pos={r['posicao']} "
                  f"nota={nota} ctx={r['tokens_contexto']} tok · US$ {CUSTO.us:.4f}")

    saida = AQUI / "resultados" / ("teste-uma.json" if so_uma else "resultados.json")
    saida.write_text(json.dumps({"modelo": MODELO, "custo_us": round(CUSTO.us, 4), "tokens": CUSTO.tokens,
                                 "resultados": resultados}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\ncusto total estimado: US$ {CUSTO.us:.4f} · {CUSTO.tokens} → {saida.name}")


if __name__ == "__main__":
    main()
