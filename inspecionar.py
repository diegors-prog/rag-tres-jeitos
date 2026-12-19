"""Mostra, para o vídeo, os 10 candidatos da pergunta 7 (na ordem da busca) e a ordem que o rerank devolve,
e o que o RAG simples entregou na pergunta 12. Mesma montagem do comparar.py. Custo: ~US$ 0,003."""

import json
import sys
from pathlib import Path

import comparar as c

sys.stdout.reconfigure(encoding="utf-8")
AQUI = Path(__file__).parent


def main():
    texto = (AQUI / "corpus" / "primeiros-passos-ia.md").read_text(encoding="utf-8")
    perguntas = {p["id"]: p for p in json.loads((AQUI / "perguntas.json").read_text(encoding="utf-8"))}
    indice, reranker, parent = c.montar(texto)
    saida = {}

    p7 = perguntas["q07"]
    ev = [c.normaliza(e) for e in p7["evidencia"]]
    cand = indice.similarity_search(p7["pergunta"], k=10)
    top = reranker.compress_documents(cand, p7["pergunta"])
    c.CUSTO.soma("rerank", 1)
    ids = [id(d) for d in cand]
    linhas = []
    for i, d in enumerate(cand, 1):
        tem = ev[0] in c.normaliza(c.secao(d) + " " + d.page_content)
        linhas.append({"pos": i, "secao": c.secao(d), "inicio": d.page_content[:70], "tem_evidencia": tem})
        print(f"cand {i:2} {'*' if tem else ' '} {c.secao(d)[:70]}")
    nova = []
    for j, d in enumerate(top, 1):
        orig = next((k + 1 for k, x in enumerate(cand) if x.page_content == d.page_content), None)
        nova.append({"nova_pos": j, "pos_original": orig, "secao": c.secao(d), "score": d.metadata.get("relevance_score")})
        print(f"rerank {j}: era {orig} · {c.secao(d)[:60]} · score {d.metadata.get('relevance_score')}")
    saida["q07"] = {"candidatos": linhas, "rerank": nova}

    p12 = perguntas["q12"]
    docs = indice.similarity_search(p12["pergunta"], k=4)
    saida["q12_simples"] = [{"secao": c.secao(d), "texto": d.page_content} for d in docs]
    print("q12 simples, 1º pedaço:", c.secao(docs[0]), "|", docs[0].page_content[:160].replace("\n", " "))

    (AQUI / "resultados" / "inspecao-video.json").write_text(json.dumps(saida, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"custo: US$ {c.CUSTO.us:.4f}")


if __name__ == "__main__":
    main()
