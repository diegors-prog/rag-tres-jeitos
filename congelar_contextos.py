"""Congela os trechos que a busca entrega, para comparar modelos de resposta lendo exatamente o mesmo contexto.

Refaz a busca do comparar.py (mesmo texto, mesmos parâmetros, mesmos embeddings e reranker) e grava, para cada uma das
12 perguntas nos três jeitos, o contexto que vai para o modelo, se o trecho certo chegou e em que posição. Confere com
resultados/resultados.json se a busca saiu igual à da rodada original.

O arquivo sai em corpus/ (fora do repositório), porque leva trechos do texto.

Uso:  python congelar_contextos.py            (recusa sobrescrever um congelamento que já existe)
      python congelar_contextos.py --forcar   (refaz; as respostas antigas deixam de valer: o comparar_modelos.py
                                               confere o hash do contexto de cada resposta)
"""

import json
import sys
from pathlib import Path

import comparar as c

AQUI = Path(__file__).parent
SAIDA = AQUI / "corpus" / "contextos-congelados.json"


def main():
    if SAIDA.exists() and "--forcar" not in sys.argv:
        sys.exit(f"{SAIDA.relative_to(AQUI)} já existe; use --forcar para refazer (as respostas já dadas ficam inválidas)")
    texto = (AQUI / "corpus" / "primeiros-passos-ia.md").read_text(encoding="utf-8")
    perguntas = json.loads((AQUI / "perguntas.json").read_text(encoding="utf-8"))
    original = {(r["id"], r["jeito"]): r for r in
                json.loads((AQUI / "resultados" / "resultados.json").read_text(encoding="utf-8"))["resultados"]}

    indice, reranker, parent = c.montar(texto)
    linhas = []
    for p in perguntas:
        ev = [c.normaliza(e) for e in p["evidencia"]]
        for jeito in ("simples", "rerank", "parent"):
            docs, _ = c.buscar(jeito, p["pergunta"], indice, reranker, parent)
            ctx = c.contexto(docs)
            r = {
                "id": p["id"],
                "jeito": jeito,
                "chegou": all(e in c.normaliza(ctx) for e in ev),
                "posicao": c.posicao(docs, ev),
                "secoes": [c.secao(d) for d in docs],
                "tokens_contexto": len(c.ENC.encode(ctx)),
                "contexto": ctx,
            }
            o = original[(p["id"], jeito)]
            r["igual_ao_original"] = (r["secoes"] == o["secoes"] and r["tokens_contexto"] == o["tokens_contexto"]
                                      and r["chegou"] == o["chegou"])
            linhas.append(r)
            print(f"{p['id']} {jeito:8} chegou={'sim' if r['chegou'] else 'não':3} pos={r['posicao']} "
                  f"ctx={r['tokens_contexto']} igual ao original={'sim' if r['igual_ao_original'] else 'NÃO'}")

    SAIDA.write_text(json.dumps({"embedding": c.EMBEDDING, "custo_us": round(c.CUSTO.us, 4), "contextos": linhas},
                                ensure_ascii=False, indent=2), encoding="utf-8")
    por_jeito = {j: sum(r["chegou"] for r in linhas if r["jeito"] == j) for j in ("simples", "rerank", "parent")}
    iguais = sum(r["igual_ao_original"] for r in linhas)
    print(f"\nchegou: {por_jeito} · iguais ao original: {iguais} de {len(linhas)} · "
          f"custo US$ {c.CUSTO.us:.4f} → {SAIDA.relative_to(AQUI)}")


if __name__ == "__main__":
    main()
