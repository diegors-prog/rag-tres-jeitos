"""Teste extra (19/12/2026): o mesmo comparar.py, com o título da seção DENTRO do pedaço (strip_headers=False).

Hipótese: na q10 nenhum jeito trouxe o trecho certo porque o MarkdownHeaderTextSplitter tira o título do texto do
pedaço, e o embedding não vê o título (que tem a palavra "gargalo"). Só a busca, sem resposta nem juiz. Custo: ~US$ 0,03.
Resultado em resultados/titulo-no-pedaco.json; a conclusão está em resultados/resumo.md.
"""

import json
from pathlib import Path

from langchain_text_splitters import MarkdownHeaderTextSplitter

import comparar as C

AQUI = Path(__file__).parent


def secoes_com_titulo(texto, niveis=("##", "###", "####")):
    titulos = [(n, f"h{len(n)}") for n in niveis]
    return MarkdownHeaderTextSplitter(headers_to_split_on=titulos, strip_headers=False).split_text(texto)


def main():
    C.secoes = secoes_com_titulo  # o montar() do comparar.py passa a usar esta versão
    texto = (AQUI / "corpus" / "primeiros-passos-ia.md").read_text(encoding="utf-8")
    perguntas = json.loads((AQUI / "perguntas.json").read_text(encoding="utf-8"))
    indice, reranker, parent = C.montar(texto)
    saida = []
    for p in perguntas:
        ev = [C.normaliza(e) for e in p["evidencia"]]
        for jeito in ("simples", "rerank", "parent"):
            docs, extra = C.buscar(jeito, p["pergunta"], indice, reranker, parent)
            ctx = C.normaliza(C.contexto(docs))
            r = {"id": p["id"], "jeito": jeito, "chegou": all(e in ctx for e in ev),
                 "posicao": C.posicao(docs, ev), "tokens_contexto": len(C.ENC.encode(C.contexto(docs)))}
            if "candidatos" in extra:
                r["posicao_antes_do_rerank"] = C.posicao(extra["candidatos"], ev)
            saida.append(r)
            print(f"{p['id']} {jeito:8} chegou={'sim' if r['chegou'] else 'não'} pos={r['posicao']}")
    destino = AQUI / "resultados" / "titulo-no-pedaco.json"
    destino.write_text(json.dumps({"custo_us": round(C.CUSTO.us, 4), "resultados": saida},
                                  ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"custo estimado: US$ {C.CUSTO.us:.4f} → {destino.name}")


if __name__ == "__main__":
    main()
