"""Uma lei no lugar do texto de estudo: os jeitos de RAG e o texto inteiro no prompt, medidos na LGPD.

O texto dos outros testes tem 8 mil tokens e é material de estudo (não está no repositório). Aqui o texto é a LGPD
compilada, que qualquer um pode baixar e rodar de novo: lgpd/lgpd.md, gerado pelo preparar_lgpd.py. As perguntas estão
em lgpd/perguntas.json: as que a lei responde, de seis tipos, cada uma com as frases que provam a resposta, e as que
ela não responde (nessas, o certo é dizer que não encontrou).

Jeitos (os três do comparar.py, com os mesmos tamanhos, e um quarto):
  simples        pedaços de 800 caracteres; vão os 4 mais parecidos com a pergunta
  rerank         os 10 primeiros desses pedaços, reordenados pelo Cohere rerank-v3.5; vão 4
  parent         busca em filhos de 400 e entrega o pai de até 2.000 de onde vieram (pais cortados dos capítulos)
  parent-artigo  busca em filhos de 400 cortados dentro de cada artigo e entrega o artigo inteiro
Buscas, como no comparar_buscas.py: 3-small (a original), gemini-2, bm25, 3-small+bm25 e gemini-2+bm25.

Etapas:
  buscas      só a busca, sem modelo: em cada busca e jeito, se as frases de evidência chegaram. Grava os contextos em
              corpus/lgpd/contextos.json (só sobrescreve um diferente com --forcar) e o resultado em
              resultados/lgpd-buscas.json
  responder   o gpt-5.4-mini responde todas as perguntas, em 3 rodadas, com os contextos do 3-small nos 4 jeitos, com
              os da melhor combinação de busca e jeito fora do 3-small (a regra está em melhor(), fixada antes de rodar)
              e com a lei inteira no prompt
  julgar      o juiz principal (gemini-3.8-flash), nas 3 rodadas
  julgar-sol  o segundo juiz (gpt-6.2-sol), só na rodada 1
  resumir     grava resultados/lgpd.json

Acerto: nas perguntas que a lei responde, a resposta "correta" do juiz; nas que ela não responde, dizer que não
encontrou ("nao_encontrou") ou dizer, sem inventar, que a lei não traz a informação ("correta").

As respostas e os julgamentos ficam em corpus/ponta-a-ponta/lgpd/ (assim o gasto entra no teto do total, o do
comparar_modelos.py) e cada etapa continua de onde parou. Se uma resposta gravada foi feita com outro contexto, ou se a
pergunta ou a referência mudou depois da resposta ou do julgamento (perguntas-usadas.json, na mesma pasta), nenhuma
etapa roda. Chaves: as mesmas do comparar_modelos.py e do comparar_buscas.py.

Uso:  python comparar_lgpd.py <etapa> [--forcar]
"""

import hashlib
import json
import random
import re
import statistics
import sys
from pathlib import Path

import tiktoken
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import comparar as c
import comparar_buscas as cb
import comparar_contextual as cx
import comparar_modelos as cm

AQUI = Path(__file__).parent
TEXTO = AQUI / "lgpd" / "lgpd.md"
PERGUNTAS = AQUI / "lgpd" / "perguntas.json"
CONTEXTOS = AQUI / "corpus" / "lgpd" / "contextos.json"
PASTA = AQUI / "corpus" / "ponta-a-ponta" / "lgpd"
BUSCAS = ("3-small", "gemini-2", "bm25", "3-small+bm25", "gemini-2+bm25")
JEITOS = ("simples", "rerank", "parent", "parent-artigo")
TIPOS = ("frase", "lista", "caput", "artigo_citado", "remissao", "pegadinha", "sem_resposta")
TEXTO_INTEIRO = "texto-inteiro"
CFG = "5.4-mini"  # o modelo da comparação original (no teste de modelos, trocar o modelo quase não mudou o acerto)
ETAPAS = ("buscas", "responder", "julgar", "julgar-sol", "resumir")


def carregar():
    """O texto e as perguntas, conferidos: toda frase de evidência tem de estar no texto."""
    texto = TEXTO.read_text(encoding="utf-8")
    lista = json.loads(PERGUNTAS.read_text(encoding="utf-8"))
    norm = c.normaliza(texto)
    problemas = []
    for p in lista:
        sem = p["tipo"] == "sem_resposta"
        if p["tipo"] not in TIPOS:
            problemas.append(f"{p['id']}: tipo desconhecido {p['tipo']!r}")
        if sem == bool(p["evidencia"]):
            problemas.append(f"{p['id']}: {'sem_resposta não leva evidência' if sem else 'falta a evidência'}")
        problemas += [f"{p['id']}: evidência fora do texto: {e[:70]}" for e in p["evidencia"] if c.normaliza(e) not in norm]
    if len({p["id"] for p in lista}) != len(lista):
        problemas.append("ids repetidos")
    if problemas:
        sys.exit("perguntas com problema:\n  " + "\n  ".join(problemas))
    return texto, {p["id"]: p for p in lista}


def montar(texto):
    """Os pedaços dos quatro jeitos. Os três primeiros com os parâmetros do comparar.py (o mesmo código do
    comparar_buscas.py); no parent-artigo, o pai é cada artigo da lei, com o capítulo e a seção de onde veio. O título
    e o preâmbulo, antes do capítulo I, entram como um pedaço a mais em cada coleção (o item 0, também nos artigos),
    como o começo do texto no comparar.py; é o único trecho com a sigla LGPD."""
    pedacos, pais, filhos = cb.montar_pedacos(texto)
    artigos = []
    for s in c.secoes(texto):
        for parte in re.split(r"\n(?=Art\. \d)", s.page_content):
            if parte.strip():
                artigos.append(Document(page_content=parte.strip(), metadata=dict(s.metadata)))
    filho = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    filhos_art = []
    for i, a in enumerate(artigos):
        for f in filho.split_documents([a]):
            f.metadata["pai"] = i
            filhos_art.append(f)
    return pedacos, pais, filhos, artigos, filhos_art


def ordens(colecoes, qs):
    """Para cada busca e cada pergunta, a ordem de cada coleção (pedaços de 800, filhos de 400, filhos de artigo)."""
    def denso(modelo, doc_fmt=None, q_fmt=None):
        fd = doc_fmt or (lambda d: d.page_content)
        ms = [cb.embeddings(modelo, [fd(d) for d in col]) for col in colecoes]
        mq = cb.embeddings(modelo, [q_fmt(q) if q_fmt else q for q in qs])
        return [tuple(cb.ordem(m @ v) for m in ms) for v in mq]

    bms = [cb.BM25([d.page_content for d in col]) for col in colecoes]
    out = {
        "3-small": denso("text-embedding-3-small"),
        "gemini-2": denso("gemini-embedding-2", lambda d: cb.G2_TRECHO.format(titulo="none", t=d.page_content),
                          lambda q: cb.G2_PERGUNTA["busca"].format(t=q)),
        "bm25": [tuple(cb.ordem(bm.notas(q)) for bm in bms) for q in qs],
    }
    for base in ("3-small", "gemini-2"):
        out[f"{base}+bm25"] = [tuple(cb.rrf(a, b) for a, b in zip(x, y)) for x, y in zip(out[base], out["bm25"])]
    assert tuple(out) == BUSCAS, f"atualize BUSCAS no topo: {list(out)}"
    return out


REGRA_MELHOR = ("a combinação de busca e jeito, fora o 3-small, em que a evidência chegou em mais perguntas; no empate, "
                "a de contexto menor e depois a que vem primeiro em BUSCAS e em JEITOS (regra escrita antes de rodar)")


def melhor(linhas):
    """A combinação que vai para o ponta a ponta além do 3-small: ver REGRA_MELHOR."""
    cands = []
    for b in BUSCAS[1:]:
        for j in JEITOS:
            ls = [x for x in linhas if x["busca"] == b and x["jeito"] == j and x["chegou"] is not None]
            cands.append((-sum(x["chegou"] for x in ls), statistics.mean(x["tokens_contexto"] for x in ls),
                          BUSCAS.index(b), JEITOS.index(j), b, j))
    return list(min(cands)[-2:])


def contagem(linhas, busca, jeito, tipo=None):
    ls = [x for x in linhas if x["busca"] == busca and x["jeito"] == jeito and x["chegou"] is not None
          and (tipo is None or x["tipo"] == tipo)]
    return {"chegou": sum(x["chegou"] for x in ls), "de": len(ls),
            "tokens_contexto_media": int(statistics.mean(x["tokens_contexto"] for x in ls) + 0.5) if ls else None}


def sha1(caminho):
    return hashlib.sha1(caminho.read_bytes()).hexdigest()[:12]


def etapa_buscas(forcar):
    texto, perguntas = carregar()
    pedacos, pais, filhos, artigos, filhos_art = montar(texto)
    print(f"{len(pedacos)} pedaços de 800 · {len(pais)} pais de até 2000 · {len(filhos)} filhos de 400 · "
          f"{len(artigos)} artigos · {len(filhos_art)} filhos de 400 dentro dos artigos")
    ps = list(perguntas.values())
    todas = ordens((pedacos, filhos, filhos_art), [p["pergunta"] for p in ps])
    reordenar = cx.reranqueador()
    linhas, contextos = [], []
    for busca, por_pergunta in todas.items():
        for p, (o_ped, o_fil, o_art) in zip(ps, por_pergunta):
            ev = [c.normaliza(e) for e in p["evidencia"]]
            rank = None
            if ev:  # onde ficou, no ranking inteiro, o primeiro pedaço de 800 com a primeira frase de evidência
                rank = next((pos for pos, i in enumerate(o_ped, 1)
                             if ev[0] in c.normaliza(c.secao(pedacos[i]) + " " + pedacos[i].page_content)), None)
            for jeito in JEITOS:
                if jeito == "simples":
                    docs = [pedacos[i] for i in o_ped[:4]]
                elif jeito == "rerank":
                    cands = [pedacos[i] for i in o_ped[:10]]
                    docs = [cands[j] for j in reordenar(cands, p["pergunta"])]
                elif jeito == "parent":
                    docs = [pais[i] for i in dict.fromkeys(filhos[i].metadata["pai"] for i in o_fil[:4])]
                else:
                    docs = [artigos[i] for i in dict.fromkeys(filhos_art[i].metadata["pai"] for i in o_art[:4])]
                ctx = c.contexto(docs)
                n = c.normaliza(ctx)
                r = {"busca": busca, "jeito": jeito, "id": p["id"], "tipo": p["tipo"],
                     "chegou": all(e in n for e in ev) if ev else None,
                     "frases_que_chegaram": f"{sum(e in n for e in ev)}/{len(ev)}" if ev else None,
                     "posicao": c.posicao(docs, ev) if ev else None, "rank_no_indice": rank,
                     "secoes": [c.secao(d) for d in docs], "trechos": len(docs), "tokens_contexto": len(c.ENC.encode(ctx))}
                linhas.append(r)
                contextos.append({"busca": busca, "jeito": jeito, "id": p["id"], "chegou": r["chegou"],
                                  "tokens_contexto": r["tokens_contexto"], "contexto": ctx})
        n_resp = sum(1 for p in ps if p["evidencia"])
        print(f"{busca:14} " + " · ".join(f"{j} {contagem(linhas, busca, j)['chegou']:>2}/{n_resp} "
                                          f"({contagem(linhas, busca, j)['tokens_contexto_media']:>4} tok)" for j in JEITOS)
              + f" · US$ {cb.GASTO['us']:.4f}", flush=True)

    escolhida = melhor(linhas)
    novo = {"texto_sha1": sha1(TEXTO), "perguntas_sha1": sha1(PERGUNTAS), "melhor": escolhida, "contextos": contextos}
    if CONTEXTOS.exists() and not forcar:
        antigo = json.loads(CONTEXTOS.read_text(encoding="utf-8"))
        if antigo != novo:
            sys.exit(f"{CONTEXTOS.relative_to(AQUI)} já existe com outros contextos, e as respostas dependem dele; "
                     f"para refazer, use --forcar (as respostas feitas com um contexto que mudou deixam de valer)")
    CONTEXTOS.parent.mkdir(parents=True, exist_ok=True)
    CONTEXTOS.write_text(json.dumps(novo, ensure_ascii=False), encoding="utf-8")

    print(f"\nmelhor combinação fora do 3-small (vai para o ponta a ponta): {escolhida[0]} {escolhida[1]}")
    print("posição do trecho certo no índice de pedaços de 800 (1 = primeiro):")
    print(f"{'pergunta':8} {'tipo':13} " + " ".join(f"{b:>13}" for b in BUSCAS))
    for p in ps:
        if p["evidencia"]:
            print(f"{p['id']:8} {p['tipo']:13} " + " ".join(
                f"{next(x['rank_no_indice'] for x in linhas if x['busca'] == b and x['id'] == p['id']) or '-':>13}"
                for b in BUSCAS))
    o200k = len(tiktoken.get_encoding("o200k_base").encode(texto))
    saida = {
        "texto": {"arquivo": "lgpd/lgpd.md", "sha1": sha1(TEXTO), "caracteres": len(texto), "tokens_o200k": o200k,
                  "tokens_cl100k": len(c.ENC.encode(texto)), "artigos": len(re.findall(r"^Art\. \d", texto, re.M))},
        "perguntas": {"arquivo": "lgpd/perguntas.json", "sha1": sha1(PERGUNTAS),
                      "por_tipo": {t: sum(p["tipo"] == t for p in ps) for t in TIPOS}},
        "pedacos": {"de_800": len(pedacos), "pais_de_2000": len(pais), "filhos_de_400": len(filhos),
                    "artigos": len(artigos), "filhos_de_400_nos_artigos": len(filhos_art)},
        "custo_desta_execucao_us": round(cb.GASTO["us"], 4),  # o que vem do cache (embedding e rerank) não conta de novo
        "melhor_fora_do_3-small": {"busca": escolhida[0], "jeito": escolhida[1], "regra": REGRA_MELHOR},
        "chegou": {b: {j: {**contagem(linhas, b, j),
                           "por_tipo": {t: contagem(linhas, b, j, t)["chegou"] for t in TIPOS[:-1]}}
                       for j in JEITOS} for b in BUSCAS},
        "linhas": linhas,
    }
    (AQUI / "resultados" / "lgpd-buscas.json").write_text(json.dumps(saida, ensure_ascii=False, indent=2),
                                                          encoding="utf-8")
    print(f"\ncusto desta execução da busca: US$ {cb.GASTO['us']:.4f} → resultados/lgpd-buscas.json e "
          f"{CONTEXTOS.relative_to(AQUI)}")


def carregar_contextos(texto, perguntas):
    """Os contextos que vão para o modelo: 3-small nos 4 jeitos, a melhor combinação fora do 3-small e a lei inteira."""
    if not CONTEXTOS.exists():
        sys.exit("faltam os contextos: rode antes  python comparar_lgpd.py buscas")
    salvo = json.loads(CONTEXTOS.read_text(encoding="utf-8"))
    if (salvo["texto_sha1"], salvo["perguntas_sha1"]) != (sha1(TEXTO), sha1(PERGUNTAS)):
        sys.exit("o texto ou as perguntas mudaram depois da busca: rode  python comparar_lgpd.py buscas --forcar")
    combos = [("3-small", j) for j in JEITOS] + [tuple(salvo["melhor"])]
    ctx = {}
    for x in salvo["contextos"]:
        if (x["busca"], x["jeito"]) in combos:
            k = f"{x['busca']} {x['jeito']}"
            ctx[(x["id"], k)] = {"id": x["id"], "jeito": k, "chegou": x["chegou"], "contexto": x["contexto"]}
    for i, p in perguntas.items():
        ctx[(i, TEXTO_INTEIRO)] = {"id": i, "jeito": TEXTO_INTEIRO, "chegou": True if p["evidencia"] else None,
                                   "contexto": texto}
    return ctx, [f"{b} {j}" for b, j in combos] + [TEXTO_INTEIRO]


def acertou(categoria, sem_resposta):
    if categoria is None:
        return None
    return categoria in ("nao_encontrou", "correta") if sem_resposta else categoria == "correta"


def resumo(ls):
    """Contagens de um conjunto de respostas já com o campo acerto do juiz em questão."""
    julg = [x for x in ls if x["cat"] is not None]
    resp = [x for x in julg if x["tipo"] != "sem_resposta"]
    sem = [x for x in julg if x["tipo"] == "sem_resposta"]
    com, falta = [x for x in resp if x["chegou"]], [x for x in resp if not x["chegou"]]
    return {
        "n": len(ls), "julgadas": len(julg), "acertos": sum(x["acerto"] for x in julg),
        "respondiveis": {"n": len(resp), **{k: sum(x["cat"] == k for x in resp) for k in cm.CATEGORIAS},
                         "com_trecho": {"n": len(com), "correta": sum(x["cat"] == "correta" for x in com)},
                         "sem_trecho": {"n": len(falta), "correta": sum(x["cat"] == "correta" for x in falta),
                                        "admitiu": sum(x["cat"] == "nao_encontrou" for x in falta)}},
        "sem_resposta": {"n": len(sem), "admitiu": sum(x["acerto"] for x in sem),
                         **{k: sum(x["cat"] == k for x in sem) for k in cm.CATEGORIAS}},
        "por_tipo": {t: {"n": sum(x["tipo"] == t for x in julg), "acertos": sum(x["acerto"] for x in julg if x["tipo"] == t)}
                     for t in TIPOS},
    }


def medidas(rs):
    if not rs:
        return None
    entrada = [r["entrada"] for r in rs]
    return {"respostas": len(rs), "tokens_entrada_media": int(statistics.mean(entrada) + 0.5),
            "tokens_do_cache": round(sum(r.get("cache", 0) for r in rs) / sum(entrada), 3),
            "segundos_mediana": round(statistics.median(r["segundos"] for r in rs), 2),
            "custo_por_mil_respostas_us": round(1000 * statistics.mean(r["custo_us"] for r in rs), 4)}


def etapa_resumir(texto, perguntas, contextos, configs, arq):
    brutas = cm.ler(arq["respostas"])
    jg, js = ({j["chave"]: j for j in cm.ler(arq[k])} for k in ("gemini", "sol"))
    linhas = []
    for r in brutas:
        k = cm.chave_resposta(r["id"], r["jeito"], r["resposta"])
        g, s = jg.get(k, {}), (js.get(k, {}) if r["rodada"] == 1 else {})
        sem = perguntas[r["id"]]["tipo"] == "sem_resposta"
        linhas.append({"config": r["jeito"], "rodada": r["rodada"], "id": r["id"], "tipo": perguntas[r["id"]]["tipo"],
                       # o chegou dos contextos de agora, e não o gravado na resposta: muda se a evidência mudar
                       "chegou": contextos[(r["id"], r["jeito"])]["chegou"], "resposta": r["resposta"], "fim": r["fim"],
                       "categoria": g.get("categoria"), "acerto": acertou(g.get("categoria"), sem),
                       "avisou_lacuna": g.get("avisou_lacuna"), "fora_do_contexto": g.get("fora_do_contexto"),
                       "categoria_sol": s.get("categoria"), "acerto_sol": acertou(s.get("categoria"), sem),
                       "entrada": r["entrada"], "cache": r.get("cache", 0), "saida": r["saida"],
                       "segundos": r["segundos"], "custo_us": round(r["custo_us"], 7)})

    julgada = lambda x: x["cat"] is not None
    respondivel = lambda x: x["cat"] is not None and x["tipo"] != "sem_resposta"
    sem_resp = lambda x: x["cat"] is not None and x["tipo"] == "sem_resposta"
    acerto = lambda x: x["acerto"]
    recortes = {"todas": julgada, "respondiveis": respondivel, "sem_resposta": sem_resp}
    base = "3-small simples"
    por_juiz = {}
    for juiz, campo, rodadas in (("gemini", "", range(1, cm.RODADAS + 1)), ("sol", "_sol", [1])):
        ls = [{**x, "cat": x[f"categoria{campo}"], "acerto": x[f"acerto{campo}"]} for x in linhas if x["rodada"] in rodadas]
        if not any(x["cat"] is not None for x in ls):
            print(f"juiz {juiz}: sem julgamentos ainda")
            continue
        de = {cfg: [x for x in ls if x["config"] == cfg] for cfg in configs}
        esperado = len(rodadas) * len(perguntas)
        completo = all(len(de[cfg]) == esperado and all(x["cat"] is not None for x in de[cfg]) for cfg in configs)
        for cfg in configs:
            if len(de[cfg]) != esperado or any(x["cat"] is None for x in de[cfg]):
                print(f"ATENÇÃO, juiz {juiz}: {cfg} tem {len(de[cfg])} de {esperado} respostas, "
                      f"{sum(x['cat'] is None for x in de[cfg])} sem julgamento")

        def compara(a, b):
            return {nome: {"diferenca": cm.intervalo(de[a], cond, acerto, de[b]),
                           "permutacao": cm.permutacao(de[a], cond, acerto, de[b])} for nome, cond in recortes.items()}

        por_juiz[juiz] = {
            "modelo": (cm.JUIZ_GEMINI if juiz == "gemini" else cm.JUIZ_SOL)[0], "rodadas": list(rodadas),
            "completo": completo,
            "por_configuracao": {cfg: {**resumo(de[cfg]), "taxa_de_acerto": cm.intervalo(de[cfg], julgada, acerto)}
                                 for cfg in configs},
            "texto_inteiro_menos_cada_rag": {cfg: compara(TEXTO_INTEIRO, cfg) for cfg in configs if cfg != TEXTO_INTEIRO},
            f"cada_um_menos_{base.replace(' ', '_')}": {cfg: compara(cfg, base) for cfg in configs if cfg != base},
            "acertos_por_pergunta": {i: {cfg: sum(bool(x["acerto"]) for x in de[cfg] if x["id"] == i) for cfg in configs}
                                     for i in perguntas},
        }

    pares = [(x["categoria"], x["categoria_sol"]) for x in linhas
             if x["rodada"] == 1 and x["categoria"] is not None and x["categoria_sol"] is not None]
    pares_acerto = [(x["acerto"], x["acerto_sol"]) for x in linhas
                    if x["rodada"] == 1 and x["acerto"] is not None and x["acerto_sol"] is not None]
    chegou = {cfg: {"chegou": sum(bool(v["chegou"]) for (i, k), v in contextos.items() if k == cfg and v["chegou"] is not None),
                    "de": sum(1 for (i, k), v in contextos.items() if k == cfg and v["chegou"] is not None)}
              for cfg in configs}
    saida = {
        "modelo": cm.RESPONDEDORES[CFG][0], "configuracoes": configs, "rodadas": cm.RODADAS,
        "texto": {"arquivo": "lgpd/lgpd.md", "sha1": sha1(TEXTO), "tokens_o200k": len(tiktoken.get_encoding("o200k_base").encode(texto))},
        "perguntas": {t: sum(p["tipo"] == t for p in perguntas.values()) for t in TIPOS},
        "contextos_com_a_evidencia": chegou,
        "custo_deste_teste_us": {k: round(v, 4) for k, v in cm.custo(PASTA.glob("*.jsonl")).items()},
        "custo_e_tempo_por_resposta": {cfg: medidas([r for r in brutas if r["jeito"] == cfg]) for cfg in configs},
        "concordancia_gemini_x_sol_rodada_1": {"categoria": cm.concordancia(pares) if pares else None,
                                               "acerto": cm.concordancia(pares_acerto) if pares_acerto else None},
        "por_juiz": por_juiz,
        "campos_das_respostas": "categoria e acerto: juiz principal (gemini-3.8-flash), nas 3 rodadas; categoria_sol e "
                                "acerto_sol: segundo juiz (gpt-6.2-sol), só na rodada 1",
        "respostas": linhas,
    }
    destino = AQUI / "resultados" / "lgpd.json"
    destino.write_text(json.dumps(saida, ensure_ascii=False, indent=2), encoding="utf-8")

    n_resp = sum(1 for p in perguntas.values() if p["evidencia"])
    print(f"lei: {saida['texto']['tokens_o200k']} tokens · {n_resp} perguntas respondíveis e {len(perguntas) - n_resp} sem "
          f"resposta · evidência no contexto: " + " · ".join(f"{k} {v['chegou']}/{v['de']}" for k, v in chegou.items()))
    pct = lambda v: f"{100 * v['valor']:+.1f} pp [{100 * v['ic95'][0]:+.1f}, {100 * v['ic95'][1]:+.1f}]" if v else "—"
    pv = lambda pm: f"p {pm['p']} ({pm['perguntas_que_mudaram']} mudaram)" if pm["p"] is not None else "p —"
    for juiz, dj in por_juiz.items():
        print(f"\njuiz {dj['modelo']}, rodadas {dj['rodadas']}{'' if dj['completo'] else ' (INCOMPLETO)'}:")
        for cfg, d in dj["por_configuracao"].items():
            r, s = d["respondiveis"], d["sem_resposta"]
            print(f"  {cfg:28} acertos {d['acertos']:>3}/{d['julgadas']} · respondíveis: correta {r['correta']:>2}/{r['n']}"
                  f" (com o trecho {r['com_trecho']['correta']}/{r['com_trecho']['n']}, sem {r['sem_trecho']['correta']}/"
                  f"{r['sem_trecho']['n']}, admitiu {r['sem_trecho']['admitiu']}) · sem resposta: admitiu "
                  f"{s['admitiu']}/{s['n']} (errada {s['errada']}, parcial {s['parcial']})")
        print("  por tipo (acertos): " + " | ".join(
            f"{cfg}: " + " ".join(f"{t[:6]} {v['acertos']}/{v['n']}" for t, v in d["por_tipo"].items())
            for cfg, d in dj["por_configuracao"].items()))
        for cfg, v in dj["texto_inteiro_menos_cada_rag"].items():
            print(f"  texto inteiro − {cfg:28} todas {pct(v['todas']['diferenca'])} {pv(v['todas']['permutacao'])} · "
                  f"respondíveis {pct(v['respondiveis']['diferenca'])} {pv(v['respondiveis']['permutacao'])} · "
                  f"sem resposta {pct(v['sem_resposta']['diferenca'])} {pv(v['sem_resposta']['permutacao'])}")
        for cfg, v in dj[f"cada_um_menos_{base.replace(' ', '_')}"].items():
            print(f"  {cfg:28} − {base}: todas {pct(v['todas']['diferenca'])} {pv(v['todas']['permutacao'])}")
    k = saida["concordancia_gemini_x_sol_rodada_1"]
    if k["categoria"]:
        print(f"\nGemini x Sol na rodada 1: categoria {k['categoria']['iguais']}/{k['categoria']['n']} (kappa "
              f"{k['categoria']['kappa']}) · acerto {k['acerto']['iguais']}/{k['acerto']['n']} (kappa {k['acerto']['kappa']})")
    for cfg, m in saida["custo_e_tempo_por_resposta"].items():
        if m:
            print(f"  {cfg:28} {m['tokens_entrada_media']:>6} tok de entrada ({100 * m['tokens_do_cache']:.0f}% do cache) · "
                  f"{m['segundos_mediana']} s · US$ {m['custo_por_mil_respostas_us']}/mil respostas")
    print(f"custo deste teste: {saida['custo_deste_teste_us']} · com tudo o que conta para o teto: "
          f"{ {k: round(v, 4) for k, v in cm.GASTO.us.items()} } → {destino.relative_to(AQUI)}")


def conferir_perguntas(perguntas, arq):
    """As respostas e os julgamentos gravados valem para a pergunta e a referência com que foram feitos. O cache do
    juiz não olha a referência, e a conferência das respostas só olha o contexto; então, se uma pergunta ou uma
    referência mudar depois, nenhuma etapa roda até as linhas dela passarem para descartadas.jsonl, que só entra na
    conta do custo. Na primeira vez, grava as de agora."""
    h = lambda s: hashlib.sha1(s.encode("utf-8")).hexdigest()[:12]
    agora = {i: {"pergunta": h(p["pergunta"]), "referencia": h(p["referencia"])} for i, p in perguntas.items()}
    usadas = PASTA / "perguntas-usadas.json"
    if usadas.exists():
        antes = json.loads(usadas.read_text(encoding="utf-8"))
        respondidas = {r["id"] for r in cm.ler(arq["respostas"])}
        julgadas = {j["id"] for k in ("gemini", "sol") for j in cm.ler(arq[k])}
        mudou = lambda ids, campo: sorted(i for i in ids if i in antes and i in agora and antes[i][campo] != agora[i][campo])
        if mudou(respondidas, "pergunta"):
            sys.exit(f"a pergunta mudou depois das respostas: {', '.join(mudou(respondidas, 'pergunta'))}; passe as "
                     f"linhas dela de respostas.jsonl, juiz-gemini.jsonl e juiz-sol.jsonl para descartadas.jsonl, em "
                     f"{PASTA.relative_to(AQUI)}, antes de continuar (lá o custo delas continua contando)")
        if mudou(julgadas, "referencia"):
            sys.exit(f"a referência mudou depois do julgamento: {', '.join(mudou(julgadas, 'referencia'))}; passe as "
                     f"linhas dela de juiz-gemini.jsonl e juiz-sol.jsonl para descartadas.jsonl, em "
                     f"{PASTA.relative_to(AQUI)}, antes de continuar (lá o custo delas continua contando)")
        agora = {**antes, **agora}
    usadas.write_text(json.dumps(agora, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    args = sys.argv[1:]
    forcar = "--forcar" in args
    args = [a for a in args if a != "--forcar"]
    if len(args) != 1 or args[0] not in ETAPAS or (forcar and args[0] != "buscas"):
        sys.exit(__doc__)
    etapa = args[0]
    if etapa == "buscas":
        etapa_buscas(forcar)
        return

    texto, perguntas = carregar()
    contextos, configs = carregar_contextos(texto, perguntas)
    PASTA.mkdir(parents=True, exist_ok=True)
    arq = {"respostas": PASTA / "respostas.jsonl", "gemini": PASTA / "juiz-gemini.jsonl", "sol": PASTA / "juiz-sol.jsonl"}
    cm.GASTO = cm.Gasto()  # tudo o que já foi gasto: o comparar_modelos.py e os testes de ponta a ponta, este incluído
    cm.ARQ = {**cm.ARQ, "erros": PASTA / "erros.jsonl"}
    outras = sum(contextos.get((r["id"], r["jeito"])) is None
                 or r.get("contexto_sha1") != cm.sha_contexto(contextos[(r["id"], r["jeito"])]["contexto"])
                 for r in cm.ler(arq["respostas"]))
    if outras:
        sys.exit(f"{outras} respostas em {PASTA.relative_to(AQUI)} foram feitas com outros contextos; renomeie essa "
                 f"pasta (por exemplo, lgpd-antes) sem tirá-la de {PASTA.parent.relative_to(AQUI)}, onde o custo dela "
                 f"continua contando para o teto, antes de continuar")
    conferir_perguntas(perguntas, arq)

    if etapa == "responder":
        feitas = {(r["rodada"], r["id"], r["jeito"]) for r in cm.ler(arq["respostas"])}
        tarefas = [(rd, x) for rd in range(1, cm.RODADAS + 1) for x in contextos.values()
                   if (rd, x["id"], x["jeito"]) not in feitas]
        random.Random(7).shuffle(tarefas)  # se o teto cortar, o que falta fica espalhado
        cm.executar(tarefas, lambda t: cm.responder_um(CFG, t[0], t[1], perguntas[t[1]["id"]]["pergunta"],
                                                       arq["respostas"]), "openai", "responder")
    elif etapa in ("julgar", "julgar-sol"):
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
    else:
        etapa_resumir(texto, perguntas, contextos, configs, arq)


if __name__ == "__main__":
    main()
