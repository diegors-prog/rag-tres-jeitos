"""Ponta a ponta: com o trecho que outra busca entrega, o mesmo modelo acerta mais?

O comparar_buscas.py mede só a busca (se o trecho certo chegou). Aqui, os 36 contextos de uma busca, gravados por
`python comparar_buscas.py --congelar <busca>`, vão para os mesmos modelos, com o mesmo prompt e em 3 rodadas, e o
mesmo juiz do comparar_modelos.py classifica as respostas. A comparação é com as respostas que esses modelos deram
aos contextos da busca original (text-embedding-3-small), já julgadas pelo comparar_modelos.py. Só muda o contexto.

Uso:  python comparar_ponta_a_ponta.py <busca> <etapa>
  responder   as respostas dos modelos de CONFIGS, nas 3 rodadas
  julgar      o juiz principal (gemini-3.8-flash), nas 3 rodadas
  julgar-sol  o segundo juiz (gpt-6.2-sol), só na rodada 1, como no comparar_modelos.py
  resumir     compara com a busca original pelo mesmo juiz e grava resultados/ponta-a-ponta-<busca>.json
Cada etapa grava linha a linha em corpus/ponta-a-ponta/<busca>/ e continua de onde parou. Se alguma resposta gravada
foi feita com outros contextos (o --congelar refeito com --forcar), nenhuma etapa roda. O teto de custo do
comparar_modelos.py vale para o total: as etapas dele e todos os testes de ponta a ponta. Chaves: as mesmas do
comparar_modelos.py.
"""

import json
import random
import sys
from pathlib import Path

import comparar_modelos as cm

AQUI = Path(__file__).parent
CONFIGS = ["5.4-mini", "6-luna"]  # o modelo da rodada original e o mais barato do teste de modelos
GRUPOS = ("tinha_nos_dois", "ganhou_o_trecho", "perdeu_o_trecho", "sem_nos_dois")


def qual_grupo(chegou_na_original, chegou_na_nova):
    """O que aconteceu com o trecho certo num contexto, da busca original para a nova."""
    if chegou_na_original and chegou_na_nova:
        return "tinha_nos_dois"
    if chegou_na_nova:
        return "ganhou_o_trecho"
    if chegou_na_original:
        return "perdeu_o_trecho"
    return "sem_nos_dois"


def linhas(respostas, juiz, sol=None):
    """Uma linha por resposta das CONFIGS, com a categoria do juiz; com sol, também a do segundo juiz (só rodada 1)."""
    out = []
    for r in respostas:
        if r["cfg"] in CONFIGS:
            k = cm.chave_resposta(r["id"], r["jeito"], r["resposta"])
            j = juiz.get(k, {})
            x = {"cfg": r["cfg"], "modelo": r["modelo"], "rodada": r["rodada"], "id": r["id"],
                 "jeito": r["jeito"], "chegou": r["chegou"], "resposta": r["resposta"], "fim": r["fim"],
                 "categoria": j.get("categoria"), "avisou_lacuna": j.get("avisou_lacuna"),
                 "caracteres": len(r["resposta"]), "custo_us": round(r["custo_us"], 7)}
            if sol is not None:
                s = sol.get(k, {}) if r["rodada"] == 1 else {}
                x["categoria_sol"], x["avisou_lacuna_sol"] = s.get("categoria"), s.get("avisou_lacuna")
            out.append(x)
    return out


def resumo(ls):
    julg = [x for x in ls if x["categoria"] is not None]
    com = [x for x in julg if x["chegou"]]
    sem = [x for x in julg if not x["chegou"]]
    return {"n": len(ls), "julgadas": len(julg), "com_trecho": len(com), "sem_trecho": len(sem),
            **{c: sum(x["categoria"] == c for x in julg) for c in cm.CATEGORIAS},
            "correta_com_trecho": sum(x["categoria"] == "correta" for x in com),
            "admitiu_sem_trecho": sum(x["categoria"] == "nao_encontrou" for x in sem),
            "custo_por_mil_respostas_us": cm.media((1000 * x["custo_us"] for x in ls), 4)}


def main():
    if len(sys.argv) != 3 or sys.argv[2] not in ("responder", "julgar", "julgar-sol", "resumir"):
        sys.exit(__doc__)
    busca, etapa = sys.argv[1], sys.argv[2]
    arq_ctx = AQUI / "corpus" / f"contextos-{busca}.json"
    if not arq_ctx.exists():
        sys.exit(f"faltam os contextos: rode antes  python comparar_buscas.py --congelar {busca}")
    pasta = AQUI / "corpus" / "ponta-a-ponta" / busca
    pasta.mkdir(parents=True, exist_ok=True)
    arq = {"respostas": pasta / "respostas.jsonl", "gemini": pasta / "juiz-gemini.jsonl", "sol": pasta / "juiz-sol.jsonl"}
    cm.GASTO = cm.Gasto()  # tudo o que já foi gasto: o comparar_modelos.py e os testes de ponta a ponta
    cm.ARQ = {**cm.ARQ, "erros": pasta / "erros.jsonl"}
    perguntas = {p["id"]: p for p in json.loads((AQUI / "perguntas.json").read_text(encoding="utf-8"))}
    contextos = {(c["id"], c["jeito"]): c for c in json.loads(arq_ctx.read_text(encoding="utf-8"))["contextos"]}
    if len(contextos) != 36:
        sys.exit(f"{arq_ctx.name} tem {len(contextos)} contextos, esperava 36")

    def outro_contexto(r):
        c = contextos.get((r["id"], r["jeito"]))
        return c is None or r.get("contexto_sha1") != cm.sha_contexto(c["contexto"])

    outras = sum(outro_contexto(r) for r in cm.ler(arq["respostas"]))
    if outras:
        sys.exit(f"{outras} respostas em {pasta.relative_to(AQUI)} foram feitas com outros contextos que os de "
                 f"{arq_ctx.name}; mova essa pasta para outro lugar antes de continuar")

    if etapa == "responder":
        feitas = {(r["cfg"], r["rodada"], r["id"], r["jeito"]) for r in cm.ler(arq["respostas"])}
        tarefas = [(cfg, rd, ctx) for rd in range(1, cm.RODADAS + 1) for cfg in CONFIGS for ctx in contextos.values()
                   if (cfg, rd, ctx["id"], ctx["jeito"]) not in feitas]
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

    # resumir: as mesmas configurações com os contextos da busca original ("original") e com os desta busca ("nova"),
    # pelo mesmo juiz; os contextos se dividem pelo que aconteceu com o trecho certo de uma busca para a outra
    julgada = lambda x: x["categoria"] is not None
    correta = lambda x: x["categoria"] == "correta"
    congelados = {(c["id"], c["jeito"]): c for c in json.loads(cm.CONTEXTOS.read_text(encoding="utf-8"))["contextos"]}
    grupo_de = {k: qual_grupo(congelados[k]["chegou"], c["chegou"]) for k, c in contextos.items()}
    grupo = lambda x: grupo_de[(x["id"], x["jeito"])]
    respostas_orig, respostas_novo = cm.ler(cm.PASTA / "respostas.jsonl"), cm.ler(arq["respostas"])
    jg = {j["chave"]: j for j in cm.ler(arq["gemini"])}
    js = {j["chave"]: j for j in cm.ler(arq["sol"])}
    por_juiz = {}
    for juiz, rodadas in (("gemini", range(1, cm.RODADAS + 1)), ("sol", [1])):
        jo = {j["chave"]: j for j in cm.ler(cm.PASTA / f"juiz-{juiz}.jsonl")}
        jn = jg if juiz == "gemini" else js
        if not jn:
            print(f"juiz {juiz}: sem julgamentos desta busca ainda")
            continue
        original = [x for x in linhas(respostas_orig, jo) if x["rodada"] in rodadas]
        novo = [x for x in linhas(respostas_novo, jn) if x["rodada"] in rodadas]
        completo = True
        for cfg in CONFIGS:
            for nome, ls in (("3-small", original), (busca, novo)):
                xs = [x for x in ls if x["cfg"] == cfg]
                ks = {(x["rodada"], x["id"], x["jeito"]) for x in xs}
                sem_julg = sum(x["categoria"] is None for x in xs)
                if len(ks) != len(xs) or len(xs) != len(rodadas) * len(contextos) or sem_julg:
                    completo = False
                    print(f"ATENÇÃO, juiz {juiz}: {cfg} com {nome} tem {len(ks)} de {len(rodadas) * len(contextos)} "
                          f"respostas, {sem_julg} sem julgamento")
        por_cfg = {}
        for cfg in CONFIGS:
            o = [x for x in original if x["cfg"] == cfg]
            n = [x for x in novo if x["cfg"] == cfg]
            por_cfg[cfg] = {
                "original": resumo(o), "nova": resumo(n),
                "correta": {"original": cm.intervalo(o, julgada, correta), "nova": cm.intervalo(n, julgada, correta),
                            "diferenca": cm.intervalo(n, julgada, correta, o),
                            "permutacao": cm.permutacao(n, julgada, correta, o)},
                "correta_por_grupo_de_contexto": {
                    g: {"contextos": sum(v == g for v in grupo_de.values()),
                        "respostas_original": sum(grupo(x) == g for x in o),
                        "respostas_nova": sum(grupo(x) == g for x in n),
                        "original": sum(correta(x) for x in o if grupo(x) == g),
                        "nova": sum(correta(x) for x in n if grupo(x) == g)} for g in GRUPOS},
                "correta_por_pergunta": {p: {"original": sum(correta(x) for x in o if x["id"] == p),
                                             "nova": sum(correta(x) for x in n if x["id"] == p)}
                                         for p in sorted(perguntas)},
            }
        por_juiz[juiz] = {"modelo": (cm.JUIZ_GEMINI if juiz == "gemini" else cm.JUIZ_SOL)[0],
                          "rodadas": list(rodadas), "completo": completo, "por_configuracao": por_cfg}
    pares = [(jg[k]["categoria"], js[k]["categoria"]) for k in js if k in jg]
    saida = {"busca": busca, "busca_original": "text-embedding-3-small (corpus/contextos-congelados.json)",
             "configuracoes": CONFIGS,
             "contextos_com_o_trecho": {"original": sum(c["chegou"] for c in congelados.values()),
                                        "nova": sum(c["chegou"] for c in contextos.values())},
             "contextos_por_grupo": {g: sorted(f"{i}|{jt}" for (i, jt), v in grupo_de.items() if v == g)
                                     for g in GRUPOS},
             "tokens_contexto_media": {j: int(sum(c["tokens_contexto"] for c in contextos.values() if c["jeito"] == j)
                                              / sum(c["jeito"] == j for c in contextos.values()) + 0.5)
                                       for j in ("simples", "rerank", "parent")},
             "custo_deste_teste_us": {k: round(v, 4) for k, v in cm.custo(pasta.glob("*.jsonl")).items()},
             "concordancia_gemini_x_sol_rodada_1": cm.concordancia(pares) if pares else None,
             "por_juiz": por_juiz,
             "campos_das_respostas": "categoria e avisou_lacuna: juiz principal (gemini-3.8-flash), nas 3 rodadas; "
                                     "categoria_sol e avisou_lacuna_sol: segundo juiz (gpt-6.2-sol), só na rodada 1",
             "respostas": linhas(respostas_novo, jg, js)}
    destino = AQUI / "resultados" / f"ponta-a-ponta-{busca}.json"
    destino.write_text(json.dumps(saida, ensure_ascii=False, indent=2), encoding="utf-8")

    ch = saida["contextos_com_o_trecho"]
    print(f"contextos com o trecho certo: 3-small {ch['original']}/36 · {busca} {ch['nova']}/36 · "
          + " · ".join(f"{g} {len(v)}" for g, v in saida["contextos_por_grupo"].items()))
    for juiz, dj in por_juiz.items():
        print(f"juiz {dj['modelo']}, rodadas {dj['rodadas']}{'' if dj['completo'] else ' (INCOMPLETO)'}:")
        for cfg, d in dj["por_configuracao"].items():
            for lado, rotulo in (("original", "3-small"), ("nova", busca)):
                r = d[lado]
                print(f"  {cfg:9} {rotulo:10} correta {r['correta']:>3}/{r['julgadas']} · parcial {r['parcial']:>2} · errada "
                      f"{r['errada']:>2} · não encontrou {r['nao_encontrou']:>2} · admitiu sem o trecho "
                      f"{r['admitiu_sem_trecho']}/{r['sem_trecho']}")
            i, pm = d["correta"]["diferenca"], d["correta"]["permutacao"]
            if i:
                perm = (f"p = {pm['p']} ({pm['perguntas_que_mudaram']} perguntas mudaram)" if pm["p"] is not None
                        else "— (número diferente de respostas julgadas numa pergunta)")
                print(f"  {cfg:9} diferença de corretas: {100 * i['valor']:+.1f} pp [{100 * i['ic95'][0]:+.1f}, "
                      f"{100 * i['ic95'][1]:+.1f}] (bootstrap por pergunta) · permutação por pergunta {perm}")
            print(f"  {cfg:9} corretas por grupo de contexto (original → nova): "
                  + " · ".join(f"{g} {v['original']}→{v['nova']} de {v['respostas_nova']}"
                               for g, v in d["correta_por_grupo_de_contexto"].items() if v["contextos"]))
            mud = {p: v for p, v in d["correta_por_pergunta"].items() if v["original"] != v["nova"]}
            print(f"  {cfg:9} perguntas que mudaram (corretas): {mud}")
    if saida["concordancia_gemini_x_sol_rodada_1"]:
        c = saida["concordancia_gemini_x_sol_rodada_1"]
        print(f"Gemini x Sol nas respostas novas da rodada 1: {c['iguais']}/{c['n']} (kappa {c['kappa']})")
    print(f"custo deste teste: {saida['custo_deste_teste_us']} · com tudo o que conta para o teto: "
          f"{ {k: round(v, 4) for k, v in cm.GASTO.us.items()} } → {destino.relative_to(AQUI)}")


if __name__ == "__main__":
    main()
