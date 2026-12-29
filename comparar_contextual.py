"""Contextual Retrieval: um contexto curto antes de cada trecho, escrito por um modelo que leu o documento inteiro.

É o método que a Anthropic publicou em 19/09/2024 (https://www.anthropic.com/news/contextual-retrieval): antes de
indexar, um modelo recebe o documento e um trecho e escreve uma ou duas frases situando o trecho no documento. Esse
contexto entra junto do trecho no embedding, no BM25 e no rerank; o modelo que responde continua recebendo só o trecho
original, no mesmo formato de antes. Assim só muda quais trechos chegam. Os três jeitos do comparar.py são refeitos
como no comparar_buscas.py, com os mesmos pedaços (de 800 e os filhos de 400), e o 3-small sem contexto entra como
controle (tem de reproduzir a busca original).

Buscas: 3-small (controle), 3-small-ctx, gemini-2-ctx, bm25-ctx e 3-small-ctx+bm25-ctx (a combinação do artigo:
embeddings e BM25 contextuais juntados por RRF).

Uso:  python comparar_contextual.py
      python comparar_contextual.py --congelar <busca> [--forcar]
            grava em corpus/contextos-<busca>.json os 36 contextos de uma busca, para o comparar_ponta_a_ponta.py
Os contextos gerados ficam em corpus/buscas/ (são do texto, ficam fora do repositório), assim como os reranks, para
rodar de novo sem pagar outra vez. Teto de custo: o do comparar_buscas.py. Chaves: as mesmas.
"""

import hashlib
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from langchain_cohere import CohereRerank
from langchain_core.documents import Document
from openai import OpenAI

import comparar as c
import comparar_buscas as cb

AQUI = Path(__file__).parent
BUSCAS = ("3-small", "3-small-ctx", "gemini-2-ctx", "bm25-ctx", "3-small-ctx+bm25-ctx")
CONTEXTUALIZADOR = ("gpt-6-luna", 0.10, 0.50)  # modelo e US$ por 1M tokens de entrada e de saída
CONTEXTUALIZAR = (  # o prompt do artigo da Anthropic, em português; o documento vem primeiro para aproveitar o cache
    "<documento>\n{documento}\n</documento>\n\n"
    "Este é o trecho que queremos situar dentro do documento inteiro:\n<trecho>\n{trecho}\n</trecho>\n\n"
    "Escreva um contexto curto e sucinto para situar este trecho dentro do documento inteiro, com o objetivo de "
    "melhorar a busca pelo trecho. Responda só com o contexto, sem mais nada."
)
TRAVA = threading.Lock()


def contextualizar(texto, docs):
    """O contexto de cada trecho, guardado em disco por trecho (rodar de novo não paga outra vez)."""
    modelo, p_in, p_out = CONTEXTUALIZADOR
    cb.CACHE.mkdir(parents=True, exist_ok=True)
    arq = cb.CACHE / f"contextos-{modelo}.json"
    cache = json.loads(arq.read_text(encoding="utf-8")) if arq.exists() else {}
    h = [hashlib.sha1(d.page_content.encode("utf-8")).hexdigest() for d in docs]
    faltam = sorted({k: d.page_content for k, d in zip(h, docs) if k not in cache}.items())
    if faltam:
        cliente = OpenAI(max_retries=6, timeout=300)

        def um(item):
            k, trecho = item
            r = cliente.chat.completions.create(
                model=modelo, reasoning_effort="none", max_completion_tokens=400,
                messages=[{"role": "user", "content": CONTEXTUALIZAR.format(documento=texto, trecho=trecho)}])
            ctx = (r.choices[0].message.content or "").strip()
            us = r.usage.prompt_tokens * p_in / 1e6 + r.usage.completion_tokens * p_out / 1e6
            with TRAVA:
                cb.soma(us)
                if r.choices[0].finish_reason != "stop" or not ctx:
                    raise RuntimeError(f"contexto vazio ou cortado ({r.choices[0].finish_reason})")
                cache[k] = {"contexto": ctx, "custo_us": us, "entrada": r.usage.prompt_tokens,
                            "cache": getattr(r.usage.prompt_tokens_details, "cached_tokens", 0) or 0}

        try:
            with ThreadPoolExecutor(8) as ex:
                list(ex.map(um, faltam))
        finally:  # o que já foi pago fica guardado mesmo se algo falhar no meio
            arq.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return [cache[k]["contexto"] for k in h]


def reranqueador():
    """O rerank do comparar_buscas.py, com cache em disco: o mesmo pedido (pergunta e candidatos) não chama de novo.
    Devolve as posições, na lista de candidatos, dos 4 que ficaram, em ordem."""
    reranker = CohereRerank(model="rerank-v3.5", top_n=4)
    arq = cb.CACHE / "rerank-v3.5-top4.json"
    cache = json.loads(arq.read_text(encoding="utf-8")) if arq.exists() else {}

    def reordenar(docs, pergunta):
        k = hashlib.sha1("\x1f".join([pergunta, *(d.page_content for d in docs)]).encode("utf-8")).hexdigest()
        if k not in cache:
            usados, ordem = set(), []
            for d in cb.reordenar(reranker, docs, pergunta):
                i = next(j for j, x in enumerate(docs) if j not in usados and x.page_content == d.page_content)
                usados.add(i)
                ordem.append(i)
            cache[k] = ordem
            arq.write_text(json.dumps(cache), encoding="utf-8")
            cb.soma(cb.PRECO_RERANK)
        return cache[k]

    return reordenar


def argumentos(argv):
    """(busca a congelar ou None, --forcar). Qualquer outra combinação sai com o uso, antes de gastar."""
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
    pedacos, pais, filhos = cb.montar_pedacos(texto)
    ctx_de = {id(d): x for d, x in zip(pedacos + filhos, contextualizar(texto, pedacos + filhos))}
    contextual = lambda d: f"{ctx_de[id(d)]}\n\n{d.page_content}"
    gastou_ctx = cb.GASTO["us"]
    print(f"{len(pedacos)} pedaços de 800 · {len(filhos)} filhos de 400 · contextos prontos (US$ {gastou_ctx:.4f} nesta "
          f"rodada)")
    reordenar = reranqueador()
    qs = [p["pergunta"] for p in perguntas]

    def denso(modelo, doc_fmt=None, q_fmt=None):
        fd = doc_fmt or (lambda d: d.page_content)
        mp = cb.embeddings(modelo, [fd(d) for d in pedacos])
        mf = cb.embeddings(modelo, [fd(d) for d in filhos])
        mq = cb.embeddings(modelo, [q_fmt(q) if q_fmt else q for q in qs])
        return [(cb.ordem(mp @ v), cb.ordem(mf @ v)) for v in mq]

    bm_p, bm_f = cb.BM25([contextual(d) for d in pedacos]), cb.BM25([contextual(d) for d in filhos])
    buscas = {
        "3-small": denso("text-embedding-3-small"),
        "3-small-ctx": denso("text-embedding-3-small", contextual),
        "gemini-2-ctx": denso("gemini-embedding-2", lambda d: cb.G2_TRECHO.format(titulo="none", t=contextual(d)),
                              lambda q: cb.G2_PERGUNTA["busca"].format(t=q)),
        "bm25-ctx": [(cb.ordem(bm_p.notas(q)), cb.ordem(bm_f.notas(q))) for q in qs],
    }
    buscas["3-small-ctx+bm25-ctx"] = [(cb.rrf(a[0], b[0]), cb.rrf(a[1], b[1]))
                                      for a, b in zip(buscas["3-small-ctx"], buscas["bm25-ctx"])]
    assert tuple(buscas) == BUSCAS, f"atualize BUSCAS no topo: {list(buscas)}"
    if alvo is not None:
        buscas = {alvo: buscas[alvo]}

    linhas, contextos = [], []
    for nome, ordens in buscas.items():
        com_ctx = nome != "3-small"
        for p, (o_ped, o_fil) in zip(perguntas, ordens):
            ev = [c.normaliza(e) for e in p["evidencia"]]
            rank_ped = next((pos for pos, i in enumerate(o_ped, 1)
                             if ev[0] in c.normaliza(c.secao(pedacos[i]) + " " + pedacos[i].page_content)), None)
            for jeito in ("simples", "rerank", "parent"):
                if jeito == "simples":
                    docs = [pedacos[i] for i in o_ped[:4]]
                elif jeito == "rerank":  # o rerank lê o trecho com o contexto; o modelo recebe o trecho original
                    cands = [Document(page_content=contextual(pedacos[i]) if com_ctx else pedacos[i].page_content,
                                      metadata=pedacos[i].metadata) for i in o_ped[:10]]
                    docs = [pedacos[o_ped[j]] for j in reordenar(cands, p["pergunta"])]
                else:
                    ids = list(dict.fromkeys(filhos[i].metadata["pai"] for i in o_fil[:4]))
                    docs = [pais[i] for i in ids]
                ctx = c.contexto(docs)
                r = {"busca": nome, "id": p["id"], "jeito": jeito, "chegou": all(e in c.normaliza(ctx) for e in ev),
                     "posicao": c.posicao(docs, ev), "rank_no_indice": rank_ped, "secoes": [c.secao(d) for d in docs],
                     "trechos": len(docs), "tokens_contexto": len(c.ENC.encode(ctx))}
                if nome == "3-small":
                    r["igual_ao_original"] = ctx == congelado[(p["id"], jeito)]["contexto"]
                linhas.append(r)
                contextos.append({"id": p["id"], "jeito": jeito, "chegou": r["chegou"], "posicao": r["posicao"],
                                  "secoes": r["secoes"], "tokens_contexto": r["tokens_contexto"], "contexto": ctx})

        def tok(j):
            v = [x["tokens_contexto"] for x in linhas if x["busca"] == nome and x["jeito"] == j]
            return int(sum(v) / len(v) + 0.5)
        print(f"{nome:21} " + " · ".join(f"{j} {sum(x['chegou'] for x in linhas if x['busca'] == nome and x['jeito'] == j):>2}/12"
                                          f" ({tok(j):>4} tok)" for j in ("simples", "rerank", "parent"))
              + f" · US$ {cb.GASTO['us']:.4f}", flush=True)

    if alvo is not None:
        saida = AQUI / "corpus" / f"contextos-{alvo}.json"
        saida.write_text(json.dumps({"busca": alvo, "contextos": contextos}, ensure_ascii=False, indent=1),
                         encoding="utf-8")
        print(f"\n{len(contextos)} contextos → {saida.relative_to(AQUI)} · custo US$ {cb.GASTO['us']:.4f}")
        return

    iguais = [x["igual_ao_original"] for x in linhas if x["busca"] == "3-small"]
    print(f"\ncontrole: o 3-small sem contexto reproduz {sum(iguais)} de {len(iguais)} contextos da busca original")
    print("posição do trecho certo no índice de pedaços de 800 (1 = primeiro):")
    print(f"{'pergunta':8} " + " ".join(f"{n:>21}" for n in buscas))
    for p in perguntas:
        print(f"{p['id']:8} " + " ".join(f"{next(x['rank_no_indice'] for x in linhas if x['busca'] == n and x['id'] == p['id'] and x['jeito'] == 'simples') or '-':>21}"
                                         for n in buscas))
    custo_ctx = sum(v["custo_us"] for v in json.loads((cb.CACHE / f"contextos-{CONTEXTUALIZADOR[0]}.json")
                                                      .read_text(encoding="utf-8")).values())
    (AQUI / "resultados" / "buscas-contextual.json").write_text(json.dumps(
        {"contextualizador": CONTEXTUALIZADOR[0], "custo_dos_contextos_us": round(custo_ctx, 4),
         "custo_desta_rodada_us": round(cb.GASTO["us"], 4), "reproduz_original": f"{sum(iguais)}/{len(iguais)}",
         "linhas": linhas}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\ncontextos: US$ {custo_ctx:.4f} (gerados uma vez) · esta rodada: US$ {cb.GASTO['us']:.4f} → "
          f"resultados/buscas-contextual.json")


if __name__ == "__main__":
    main()
