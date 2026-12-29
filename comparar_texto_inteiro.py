"""Sem RAG: o texto inteiro no prompt, no lugar dos trechos que a busca entrega.

O texto do teste tem uns 8 mil tokens. Para bases com menos de 200 mil tokens, a Anthropic recomenda mandar tudo no
prompt em vez de montar um RAG (https://www.anthropic.com/news/contextual-retrieval). Aqui os mesmos modelos do ponta
a ponta respondem as 12 perguntas com o texto inteiro como contexto, com o mesmo prompt do comparar.py e em 3 rodadas,
e os mesmos juízes classificam. A comparação é pergunta a pergunta com as respostas que esses modelos deram aos
contextos de cada jeito (simples, rerank e parent), com a busca original (text-embedding-3-small) e com a do
gemini-embedding-2, julgadas pelo mesmo juiz.

Uso:  python comparar_texto_inteiro.py <etapa>
  responder   as 12 perguntas, com os modelos de CONFIGS, nas 3 rodadas
  julgar      o juiz principal (gemini-3.8-flash), nas 3 rodadas
  julgar-sol  o segundo juiz (gpt-6.2-sol), só na rodada 1
  resumir     grava resultados/texto-inteiro.json
Grava em corpus/ponta-a-ponta/texto-inteiro/ (assim o gasto entra no teto do comparar_modelos.py) e continua de onde
parou. Se o texto mudou depois das respostas gravadas, nenhuma etapa roda. Chaves: as mesmas do comparar_modelos.py.
"""

import json
import random
import statistics
import sys
from pathlib import Path

import tiktoken

import comparar as c
import comparar_modelos as cm
import comparar_ponta_a_ponta as pp

AQUI = Path(__file__).parent
JEITO = "texto-inteiro"
CONFIGS = pp.CONFIGS
PASTA = AQUI / "corpus" / "ponta-a-ponta" / JEITO
JEITOS_RAG = ("simples", "rerank", "parent")


def carregar():
    texto = (AQUI / "corpus" / "primeiros-passos-ia.md").read_text(encoding="utf-8")
    perguntas = {p["id"]: p for p in json.loads((AQUI / "perguntas.json").read_text(encoding="utf-8"))}
    norm = c.normaliza(texto)
    contextos = {}
    for i, p in perguntas.items():
        ev = [c.normaliza(e) for e in p["evidencia"]]
        contextos[(i, JEITO)] = {"id": i, "jeito": JEITO, "chegou": all(e in norm for e in ev), "contexto": texto}
    faltam = [i for (i, _), x in contextos.items() if not x["chegou"]]
    if faltam:
        sys.exit(f"a evidência destas perguntas não aparece no texto: {faltam}")
    return texto, perguntas, contextos


def medidas(respostas):
    """Tokens de entrada, parte deles servida do cache, segundos e custo por resposta."""
    if not respostas:
        return None
    entrada = [r["entrada"] for r in respostas]
    return {"respostas": len(respostas), "tokens_entrada_media": int(statistics.mean(entrada) + 0.5),
            "tokens_do_cache": round(sum(r.get("cache", 0) for r in respostas) / sum(entrada), 3),
            "segundos_mediana": round(statistics.median(r["segundos"] for r in respostas), 2),
            "custo_por_mil_respostas_us": round(1000 * statistics.mean(r["custo_us"] for r in respostas), 4)}


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("responder", "julgar", "julgar-sol", "resumir"):
        sys.exit(__doc__)
    etapa = sys.argv[1]
    texto, perguntas, contextos = carregar()
    PASTA.mkdir(parents=True, exist_ok=True)
    arq = {"respostas": PASTA / "respostas.jsonl", "gemini": PASTA / "juiz-gemini.jsonl", "sol": PASTA / "juiz-sol.jsonl"}
    cm.GASTO = cm.Gasto()
    cm.ARQ = {**cm.ARQ, "erros": PASTA / "erros.jsonl"}
    sha = cm.sha_contexto(texto)
    outras = sum(r.get("contexto_sha1") != sha for r in cm.ler(arq["respostas"]))
    if outras:
        sys.exit(f"{outras} respostas em {PASTA.relative_to(AQUI)} foram feitas com outro texto; mova essa pasta antes")

    if etapa == "responder":
        feitas = {(r["cfg"], r["rodada"], r["id"]) for r in cm.ler(arq["respostas"])}
        tarefas = [(cfg, rd, ctx) for rd in range(1, cm.RODADAS + 1) for cfg in CONFIGS for ctx in contextos.values()
                   if (cfg, rd, ctx["id"]) not in feitas]
        random.Random(7).shuffle(tarefas)
        cm.executar(tarefas, lambda t: cm.responder_um(t[0], t[1], t[2], perguntas[t[2]["id"]]["pergunta"],
                                                       arq["respostas"]), "openai", "responder")
        return

    if etapa in ("julgar", "julgar-sol"):
        juiz = "gemini" if etapa == "julgar" else "sol"
        todas = cm.ler(arq["respostas"])
        validas = [r for r in todas if r["fim"] == "stop" and r["resposta"].strip()]
        if len(validas) < len(todas):
            print(f"{len(todas) - len(validas)} respostas cortadas ou vazias ficam sem julgamento")
        if juiz == "sol":
            validas = [r for r in validas if r["rodada"] == 1]
        unicas = {}
        for r in validas:
            unicas.setdefault(cm.chave_resposta(r["id"], r["jeito"], r["resposta"]), r)
        feitas = {j["chave"] for j in cm.ler(arq[juiz])}
        faltam = [r for k, r in unicas.items() if k not in feitas]
        print(f"{len(validas)} respostas · {len(unicas)} diferentes · {len(faltam)} ainda sem julgamento")
        cm.executar(faltam, lambda r: cm.julgar_um(juiz, r, perguntas, contextos, arq[juiz]),
                    "gemini" if juiz == "gemini" else "openai", f"juiz {juiz}")
        return

    # resumir: o texto inteiro contra cada jeito, com a busca original e com a do gemini-embedding-2, pelo mesmo juiz
    julgada = lambda x: x["categoria"] is not None
    correta = lambda x: x["categoria"] == "correta"
    g2 = AQUI / "corpus" / "ponta-a-ponta" / "gemini-2"
    fontes = {"3-small": (cm.PASTA / "respostas.jsonl", cm.PASTA), "gemini-2": (g2 / "respostas.jsonl", g2)}
    brutas_novo = cm.ler(arq["respostas"])
    jg, js = ({j["chave"]: j for j in cm.ler(arq[k])} for k in ("gemini", "sol"))
    por_juiz = {}
    for juiz, rodadas in (("gemini", range(1, cm.RODADAS + 1)), ("sol", [1])):
        jn = jg if juiz == "gemini" else js
        if not jn:
            print(f"juiz {juiz}: sem julgamentos do texto inteiro ainda")
            continue
        novo = [x for x in pp.linhas(brutas_novo, jn) if x["rodada"] in rodadas]
        lados = {}
        for busca, (arq_resp, pasta) in fontes.items():
            jo = {j["chave"]: j for j in cm.ler(pasta / f"juiz-{juiz}.jsonl")}
            ls = [x for x in pp.linhas(cm.ler(arq_resp), jo) if x["rodada"] in rodadas]
            for jeito in JEITOS_RAG:
                lados[f"{busca} {jeito}"] = [x for x in ls if x["jeito"] == jeito]
        completo = True
        esperado = len(rodadas) * len(perguntas)
        for cfg in CONFIGS:
            for nome, ls in (("texto inteiro", novo), *lados.items()):
                xs = [x for x in ls if x["cfg"] == cfg]
                if len(xs) != esperado or any(x["categoria"] is None for x in xs):
                    completo = False
                    print(f"ATENÇÃO, juiz {juiz}: {cfg} · {nome}: {len(xs)} de {esperado} respostas, "
                          f"{sum(x['categoria'] is None for x in xs)} sem julgamento")
        por_cfg = {}
        for cfg in CONFIGS:
            n = [x for x in novo if x["cfg"] == cfg]
            comp = {}
            for nome, ls in lados.items():
                o = [x for x in ls if x["cfg"] == cfg]
                comp[nome] = {"resumo": pp.resumo(o), "diferenca": cm.intervalo(n, julgada, correta, o),
                              "permutacao": cm.permutacao(n, julgada, correta, o)}
            por_cfg[cfg] = {
                "texto_inteiro": pp.resumo(n),
                "correta": cm.intervalo(n, julgada, correta),
                "contra_cada_jeito": comp,
                "correta_por_pergunta": {p: {"texto_inteiro": sum(correta(x) for x in n if x["id"] == p),
                                             **{nome: sum(correta(x) for x in ls if x["cfg"] == cfg and x["id"] == p)
                                                for nome, ls in lados.items()}}
                                         for p in sorted(perguntas)},
            }
        por_juiz[juiz] = {"modelo": (cm.JUIZ_GEMINI if juiz == "gemini" else cm.JUIZ_SOL)[0],
                          "rodadas": list(rodadas), "completo": completo, "por_configuracao": por_cfg}

    brutas = {busca: cm.ler(a) for busca, (a, _) in fontes.items()}
    custo_tempo = {cfg: {"texto inteiro": medidas([r for r in brutas_novo if r["cfg"] == cfg]),
                         **{f"{busca} {jeito}": medidas([r for r in rs if r["cfg"] == cfg and r["jeito"] == jeito])
                            for busca, rs in brutas.items() for jeito in JEITOS_RAG}}
                   for cfg in CONFIGS}
    pares = [(jg[k]["categoria"], js[k]["categoria"]) for k in js if k in jg]
    saida = {"jeito": "texto inteiro no prompt, sem busca", "configuracoes": CONFIGS,
             "texto": {"tokens_o200k": len(tiktoken.get_encoding("o200k_base").encode(texto)),  # o dos modelos que respondem
                       "tokens_cl100k": len(c.ENC.encode(texto))},  # o do text-embedding-3-small
             "custo_deste_teste_us": {k: round(v, 4) for k, v in cm.custo(PASTA.glob("*.jsonl")).items()},
             "custo_e_tempo_por_resposta": custo_tempo,
             "concordancia_gemini_x_sol_rodada_1": cm.concordancia(pares) if pares else None,
             "por_juiz": por_juiz,
             "campos_das_respostas": "categoria e avisou_lacuna: juiz principal (gemini-3.8-flash), nas 3 rodadas; "
                                     "categoria_sol e avisou_lacuna_sol: segundo juiz (gpt-6.2-sol), só na rodada 1",
             "respostas": pp.linhas(brutas_novo, jg, js)}
    destino = AQUI / "resultados" / "texto-inteiro.json"
    destino.write_text(json.dumps(saida, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"texto inteiro: {saida['texto']['tokens_o200k']} tokens")
    for juiz, dj in por_juiz.items():
        print(f"juiz {dj['modelo']}, rodadas {dj['rodadas']}{'' if dj['completo'] else ' (INCOMPLETO)'}:")
        for cfg, d in dj["por_configuracao"].items():
            t = d["texto_inteiro"]
            print(f"  {cfg:9} texto inteiro   correta {t['correta']:>3}/{t['julgadas']} · parcial {t['parcial']:>2} · "
                  f"errada {t['errada']:>2} · não encontrou {t['nao_encontrou']:>2}")
            for nome, v in d["contra_cada_jeito"].items():
                r, i, pm = v["resumo"], v["diferenca"], v["permutacao"]
                dif = f"{100 * i['valor']:+.1f} pp [{100 * i['ic95'][0]:+.1f}, {100 * i['ic95'][1]:+.1f}]" if i else "—"
                p = f"p {pm['p']} ({pm['perguntas_que_mudaram']} perguntas mudaram)" if pm["p"] is not None else "p —"
                print(f"  {cfg:9} {nome:16} correta {r['correta']:>3}/{r['julgadas']} · texto inteiro − este: {dif} · {p}")
            print(f"  {cfg:9} corretas por pergunta (texto inteiro / 3-small simples, rerank, parent / gemini-2 ...): "
                  + " · ".join(f"{q} {v['texto_inteiro']}/{v['3-small simples']},{v['3-small rerank']},"
                               f"{v['3-small parent']}/{v['gemini-2 simples']},{v['gemini-2 rerank']},{v['gemini-2 parent']}"
                               for q, v in d["correta_por_pergunta"].items()))
    for cfg, m in custo_tempo.items():
        print(f"  {cfg:9} por resposta: " + " · ".join(
            f"{k} {v['tokens_entrada_media']} tok ({100 * v['tokens_do_cache']:.0f}% cache), {v['segundos_mediana']} s, "
            f"US$ {v['custo_por_mil_respostas_us']}/mil" for k, v in m.items() if v and k in ("texto inteiro", "3-small parent")))
    if saida["concordancia_gemini_x_sol_rodada_1"]:
        k = saida["concordancia_gemini_x_sol_rodada_1"]
        print(f"Gemini x Sol na rodada 1: {k['iguais']}/{k['n']} (kappa {k['kappa']})")
    print(f"custo deste teste: {saida['custo_deste_teste_us']} · com tudo o que conta para o teto: "
          f"{ {k: round(v, 4) for k, v in cm.GASTO.us.items()} } → {destino.relative_to(AQUI)}")


if __name__ == "__main__":
    main()
