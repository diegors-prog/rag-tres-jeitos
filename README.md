# O mesmo RAG, três jeitos

Três jeitos de buscar contexto para um modelo de linguagem, medidos sobre o mesmo texto, com as mesmas 12 perguntas, o
mesmo modelo (gpt-5.4-mini) e o mesmo prompt:

1. **RAG simples, bem feito:** pedaços de até 800 caracteres que sabem de qual seção vieram; vão para o modelo os 4
   mais parecidos com a pergunta (`comparar.py`, linhas 115 e 141).
2. **Com rerank:** a mesma busca traz 10 candidatos, o Cohere rerank-v3.5 reordena e ficam 4 (linhas 119 e 143-144).
3. **Parent document:** busca em pedaços de 400 caracteres e entrega o pedaço "pai", de até 2.000, de onde cada um veio
   (linhas 123-132).

Cada pergunta vem com a frase do texto que prova a resposta. A medida principal não é a resposta, é se o trecho certo
chegou ao modelo (linha 196): lida sozinha, uma resposta errada pode parecer certa.

Nasce dos repositórios [rerank-rag](https://github.com/diegors-prog/rerank-rag) e
[parent-rag](https://github.com/diegors-prog/parent-rag), com as correções que eles pediam (modelo atual, contexto
enviado como texto e não como objeto, índice vazio de verdade no parent).

## Resultado (12/12/2026)

| | Simples | + rerank | Parent document |
| --- | --- | --- | --- |
| Trecho certo chegou ao modelo | 7 de 12 | 9 de 12 | 9 de 12 |
| Contexto enviado (média) | 579 tokens | 583 tokens | 1.121 tokens |
| Tempo de busca (média) | 0,44 s | 0,97 s | 0,36 s |
| Custo por mil perguntas | US$ 0,60 | US$ 2,61 | US$ 0,96 |

- Rerank e parent chegam a 9, mas não nas mesmas 9.
- Na q07 o trecho certo estava em 6º entre os 10 candidatos; o simples, que só leva 4, respondeu "não encontrei no
  texto", e o rerank o pôs em 1º.
- Na q10 ("qual é o principal gargalo para adotar IA?") o texto diz que não é técnico, é cultural. O simples respondeu
  que não encontrou; o rerank e o parent responderam, com segurança, um problema técnico. O juiz automático deu mais
  nota às duas respostas erradas do que ao "não encontrei".

Os outros casos, o teste extra com o título dentro do pedaço e os cuidados estão em
[`resultados/resumo.md`](resultados/resumo.md). Doze perguntas é pouco para cravar um vencedor; serve para ver como
cada jeito erra.

## Outros modelos e outras buscas (28/12/2026)

- Com os mesmos 36 contextos, 9 configurações de 7 modelos da OpenAI (do gpt-4o-mini ao gpt-5.6-terra) acertam entre
  91% e 99% quando o trecho certo chega, pelo juiz principal (pelo segundo juiz, na rodada 1, entre 84% e 96%). Quando
  não chega, nenhuma resposta sai certa, e quem decide se o modelo admite que não encontrou é o contexto, muito mais
  que o modelo.
- Trocar o embedding por um do Gemini fez o trecho certo chegar em 31 dos 36 contextos, contra 25. Com os contextos do
  gemini-embedding-2, o mesmo gpt-5.4-mini foi de 70 para 86 corretas em 108 respostas (3 rodadas), pelo juiz
  principal (pelo segundo juiz, na rodada 1, de 21 para 26 em 36), e na q10 todas as respostas passaram a dizer que o
  gargalo é cultural. O ganho vem de 3 das 12 perguntas: mostra o mecanismo, não
  quanto a troca rende em outro texto.

Os números, os cuidados e os custos estão em
[`resultados/resumo-modelos-e-buscas.md`](resultados/resumo-modelos-e-buscas.md).

## Sem RAG, Contextual Retrieval e uma lei (29/12/2026)

- **Sem RAG:** com o texto inteiro no prompt (8 mil tokens), o gpt-5.4-mini acertou as 36 respostas (12 perguntas, 3
  rodadas), contra 20 do RAG simples original: +44 pontos, p = 0,031 na permutação por pergunta. Empata com o melhor
  RAG, o parent com o gemini-embedding-2 e o Contextual Retrieval, mas manda 8.430 tokens por pergunta, contra 812
  desse parent.
- **Contextual Retrieval**, o método da Anthropic em que um modelo escreve uma frase situando cada pedaço antes de
  indexar: com o gemini-embedding-2, o trecho certo chega em 33 dos 36 contextos, e o parent empata com o texto
  inteiro. Contra o gemini-embedding-2 sem o contexto, a diferença não se separa.
- **A LGPD**, com 30 perguntas (20 que a lei responde, de seis tipos, e 10 que ela não responde): a lei inteira no
  prompt (16 mil tokens) ganha do RAG simples (+18 pontos, p = 0,0195) e empata com o melhor RAG, o
  gemini-embedding-2 entregando o artigo inteiro (84 contra 83 acertos de 90, com 13 vezes menos texto no RAG). Esse
  RAG foi escolhido pela busca nas mesmas perguntas, então a comparação dele é otimista. O rerank não ajudou. Nas 10
  sem resposta, nenhuma configuração inventou.

Os números e os cuidados estão em
[`resultados/resumo-sem-rag-contextual-lei.md`](resultados/resumo-sem-rag-contextual-lei.md).

## Arquivos

- `comparar.py`: monta os três jeitos, roda as perguntas e grava `resultados/resultados.json`. `--uma` roda só a
  primeira. Para sozinho se o custo estimado passar de US$ 0,40.
- `perguntas.json`: as 12 perguntas, cada uma com a resposta de referência e a frase que prova o trecho certo.
- `inspecionar.py`: a ordem dos 10 candidatos antes e depois do rerank na q07.
- `titulo_no_pedaco.py`: teste extra, com o título da seção dentro do pedaço.
- `congelar_contextos.py`, `comparar_modelos.py`, `comparar_buscas.py` e `comparar_ponta_a_ponta.py`: os testes de
  28/12 (outros modelos com os mesmos contextos, outras buscas e o ponta a ponta), descritos no resumo deles.
- `comparar_texto_inteiro.py` e `comparar_contextual.py`: o texto inteiro no prompt e o Contextual Retrieval (29/12).
- `preparar_lgpd.py`, `comparar_lgpd.py` e `lgpd/`: a LGPD em markdown, gerada da página compilada do Planalto, as 30
  perguntas e o teste com elas (29/12).
- Os testes de 28 e 29/12 param sozinhos. Os que chamam modelo para responder ou julgar param quando o gasto somado
  passa de US$ 12 na OpenAI ou de US$ 10 no Gemini (`TETO_US` em `comparar_modelos.py`). As buscas
  (`comparar_buscas.py`, `comparar_contextual.py` e a etapa `buscas` do `comparar_lgpd.py`) ficam fora dessa soma e
  param quando uma execução passa de US$ 1 (`TETO_US` em `comparar_buscas.py`). Cada etapa continua de onde parou.
- `resultados/`: os números de cada pergunta e os resumos.

## O texto

O texto usado (5.837 palavras, markdown) é material de estudo meu e não está aqui. Para rodar, ponha um markdown com
títulos (`##`, `###`) em `corpus/primeiros-passos-ia.md` e troque `perguntas.json` por perguntas sobre ele, cada uma com
a frase que comprova a resposta. É o mesmo teste para os documentos da sua empresa: manual, contrato, base de suporte.

O teste da LGPD roda sem nada seu: a lei e as perguntas estão em `lgpd/`. Para gerar a lei de novo, baixe a página
compilada do Planalto (`l13709.htm`) e rode `python preparar_lgpd.py <arquivo baixado>`; o sha1 do `lgpd/lgpd.md` usado
está em `resultados/lgpd-buscas.json`, e muda quando a lei muda.

## Rodar

```
python -m venv .venv
.venv\Scripts\activate            (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env            (Linux/Mac: cp) e preencha OPENAI_API_KEY e COHERE_API_KEY
                                  (e GEMINI_API_KEY, para os testes de 28 e 29/12)
python comparar.py --uma
python comparar.py
python comparar_lgpd.py buscas    (e depois responder, julgar, julgar-sol e resumir)
```

Testado com Python 3.14. A rodada das 12 perguntas nos três jeitos custou US$ 0,066 em dezembro de 2026.

## Licença

[CC BY-NC 4.0](LICENSE): pode usar, adaptar e compartilhar citando a fonte; uso comercial, não.
