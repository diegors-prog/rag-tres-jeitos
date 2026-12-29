# Sem RAG, Contextual Retrieval e uma lei (29/12/2026)

Três testes depois dos de 28/12 ([`resumo-modelos-e-buscas.md`](resumo-modelos-e-buscas.md)), com o mesmo prompt, os
mesmos juízes (gemini-3.8-flash nas 3 rodadas; gpt-6.2-sol na rodada 1) e a mesma estatística por pergunta (bootstrap
pareado e permutação exata):

1. **Sem RAG:** o texto inteiro no prompt, no lugar dos trechos da busca.
2. **Contextual Retrieval:** antes de indexar, um modelo escreve uma frase situando cada pedaço no documento.
3. **Uma lei:** os mesmos jeitos, e o texto inteiro, na LGPD, com 30 perguntas que qualquer um pode rodar de novo.

## 1. Sem RAG: o texto inteiro no prompt

`comparar_texto_inteiro.py`. O texto do teste tem 10.104 tokens no cl100k (8.375 no o200k, o do gpt-5.4-mini). Para
bases com menos de 200 mil tokens, a Anthropic recomenda mandar tudo no prompt em vez de montar um RAG
([Contextual Retrieval, 19/09/2024](https://www.anthropic.com/news/contextual-retrieval)). Os dois modelos do ponta a
ponta responderam as 12 perguntas com o texto inteiro como contexto, em 3 rodadas.

Corretas, de 36 respostas, pelo juiz principal:

| | gpt-5.4-mini | gpt-6-luna |
| --- | --- | --- |
| Texto inteiro | 36 | 34 (2 parciais) |
| 3-small: simples / rerank / parent | 20 / 25 / 25 | 18 / 25 / 27 |
| gemini-embedding-2: simples / rerank / parent | 28 / 27 / 31 | 27 / 27 / 33 |

- **Contra o RAG simples original, a diferença se separa:** +44 pontos nos dois modelos (de +19 a +72 no 5.4-mini; de
  +11 a +75 no luna), p = 0,031 na permutação por pergunta. No 5.4-mini mudaram 6 perguntas, todas para o mesmo lado,
  e esse é o menor p possível com 6. Foi a primeira diferença destes testes que a permutação separou.
- **Contra os outros jeitos, ganha no total sem se separar.** Contra rerank e parent do 3-small, +31 pontos no 5.4-mini
  (p = 0,0625 e 0,125). Contra o parent com o embedding do Gemini, o melhor RAG até então, +14 pontos no 5.4-mini (p =
  0,25) e +3 no luna (p = 1,0). Contra o parent do Contextual Retrieval (seção 2), empata.
- **A q10 e a q11, as duas que nenhum dos três jeitos achava com o 3-small, saíram certas** nas 3 rodadas dos dois
  modelos. A q11 não chegava com nenhum embedding; só o BM25 com parent a trazia, e por tabela. Na q12, a dos
  subpilares, o texto inteiro empata com o parent, que já acertava.
- As 2 parciais do luna são na q08: ele juntou passagens de outras partes do texto e deixou de fora fine tuning e RAG.
- **O segundo juiz confirma:** 12 de 12 nos dois modelos, na rodada 1. Gemini e Sol deram correta às 24 respostas;
  sem nenhuma variação, o kappa não se aplica.
- **Custo e tempo por resposta:** 8.430 tokens de entrada, contra 991 do parent com o 3-small. O cache serviu 90% deles
  no 5.4-mini e 64% no luna. Mediana de 1,2 s contra 1,0 s no 5.4-mini. Pela conta do script, que cobra o cache a
  preço cheio, US$ 6,55 por mil respostas contra 0,96 do parent no 5.4-mini, e US$ 0,86 contra 0,12 no luna; na
  fatura, o token do cache sai mais barato.
- Custo do teste: US$ 0,70 na OpenAI e 0,57 no Gemini.

## 2. Contextual Retrieval

`comparar_contextual.py`. É o método que a Anthropic publicou no mesmo artigo. Antes de indexar, um modelo recebe o
documento inteiro e um pedaço e escreve uma ou duas frases situando o pedaço. Esse contexto entra no embedding, no BM25
e no rerank; o modelo que responde continua recebendo o pedaço original. Os contextos foram escritos pelo gpt-6-luna,
sem raciocínio, com o prompt do artigo traduzido: 214 contextos (os pedaços de 800 e os filhos de 400), US$ 0,19.

Contextos com o trecho certo, de 12 em cada jeito:

| Busca | Simples | Rerank | Parent | Total, de 36 | O mesmo sem o contexto |
| --- | --- | --- | --- | --- | --- |
| 3-small (controle) | 7 | 9 | 9 | 25 | 25 |
| 3-small com contexto | 8 | 9 | 10 | 27 | 25 |
| gemini-embedding-2 com contexto | 10 | 11 | 12 | 33 | 31 |
| BM25 com contexto | 9 | 11 | 11 | 31 | 26 |
| 3-small + BM25, com contexto (a combinação do artigo) | 8 | 10 | 11 | 29 | 24 |

- O controle, 3-small sem contexto, reproduz os 36 contextos da busca original.
- O contexto ajudou todas as buscas no total, e mais as que usam palavra-chave: o BM25 foi de 26 para 31, e a mistura
  com o 3-small, de 24 para 29. Por jeito, nem tudo subiu: a q09 perdeu um jeito em 3 das 4 buscas com contexto.
- Com o gemini-embedding-2 e o contexto, faltam só 3 dos 36: o simples da q11 e da q12, e o rerank da q11. O parent
  chega nas 12, como o BM25 com parent em 28/12. A diferença está na q11, que nenhum embedding trazia: com o contexto,
  o pedaço com a resposta fica em 1º; no BM25, ficava em 105º, e o pai vinha por outro pedaço.

**Ponta a ponta com o gemini-embedding-2 e o contexto** (`comparar_ponta_a_ponta.py gemini-2-ctx`), corretas de 108:

| | 3-small (original) | gemini-2 sem contexto (28/12) | gemini-2 com contexto |
| --- | --- | --- | --- |
| gpt-5.4-mini | 70 | 86 | 93 |
| gpt-6-luna | 70 | 87 | 95 |

- **Contra o 3-small original, a diferença se separa:** +21 pontos no 5.4-mini (de +5 a +42), p = 0,047, e +23 no
  luna (de +8 a +41), p = 0,031, com 7 perguntas mudando. Os 8 contextos que ganharam o trecho certo deram 24 de 24
  corretas no 5.4-mini e 23 de 24 no luna.
- **Contra o gemini-2 sem o contexto, não se separa:** +7 e +8 respostas, p = 0,25 nos dois. O que se separou, contra
  o 3-small, foi a troca inteira (embedding e contexto juntos); o contexto sozinho, nestas 12 perguntas, não se separa.
- **O parent com o contexto empata com o texto inteiro:** 36 de 36 no 5.4-mini e 34 de 36 no luna, os mesmos números
  do texto inteiro no prompt (pelo Sol, na rodada 1, 11 de 12 e 10 de 12, contra 12 e 12), com 812 tokens de entrada
  por pergunta, contra 8.430. O simples e o rerank ficam abaixo: 27 e 30 de 36 no 5.4-mini.
- **O segundo juiz, na rodada 1:** 21 para 30 de 36 no 5.4-mini (p = 0,031); 24 para 28 no luna, sem se separar (p =
  0,47). Gemini e Sol concordam em 69 das 72 respostas novas (kappa 0,86).
- Custo: US$ 0,19 nos contextos e cerca de US$ 0,01 nos embeddings. O script soma US$ 0,32 na busca porque conta mais
  US$ 0,12 pelas 60 chamadas ao rerank do Cohere, que a chave de teste não cobra. No ponta a ponta, US$ 0,27 na OpenAI
  e 0,47 no Gemini.

## 3. Uma lei: a LGPD

`preparar_lgpd.py` e `comparar_lgpd.py`. O texto dos testes anteriores é material de estudo e não está no
repositório. A LGPD é pública: quem baixar a página compilada do Planalto e rodar o `preparar_lgpd.py` chega no mesmo
`lgpd/lgpd.md` (o sha1 está em `resultados/lgpd-buscas.json`). O script tira o texto riscado, que é o revogado, e as
notas de redação, e deixa um dispositivo por linha: 79 artigos, 73.173 caracteres, 15.773 tokens no o200k. É a
redação em vigor, já com a Lei 15.352/2026, que transformou a ANPD em agência. Somem por inteiro, sem a marca
"(Revogado)" que os outros revogados mantêm, 4 dispositivos em que o Planalto deixou fora do riscado só a nota de
revogação: o art. 55-B e os §§ 1º a 3º do 55-A. Nenhuma pergunta depende deles.

**As perguntas** (`lgpd/perguntas.json`) são 30:

- 20 que a lei responde, de seis tipos: frase (3), lista (3), caput (3, em que o inciso ou o parágrafo só faz sentido
  com o caput), artigo citado (4, como "o que determina o § 2º do art. 46"), remissão (4, em que um artigo manda para
  outro) e pegadinha (3, o que muita gente acha que a lei diz, como um prazo em horas para avisar de um vazamento).
  Cada uma vem com as frases da lei que provam a resposta: 58 frases, e cada uma aparece uma vez só no texto.
- 10 que ela não responde, mas que o modelo poderia completar de memória, como o prazo para processar por um
  vazamento, a idade de criança ou a primeira empresa multada. Nessas, o certo é dizer que não encontrou.
- Das 36 candidatas, 6 ficaram de fora: duas em que a referência dependia de uma ressalva que o juiz teria de pesar,
  uma que dependia de saber que biometria é dado sensível, a dos princípios (a parte mais conhecida da lei), uma sem
  resposta que só existia porque as notas de redação foram tiradas e uma em que "pessoa natural" deixava a resposta
  ambígua.

**Os jeitos** são os três do teste original, com os mesmos tamanhos, e um quarto, o **parent por artigo**: busca em
filhos de 400 caracteres cortados dentro de cada artigo e entrega o artigo inteiro. O artigo mediano tem 542
caracteres; o maior, o 55-J, tem 6.085.

### A busca

Contextos com todas as frases de evidência, de 20 perguntas respondíveis:

| Busca | Simples | Rerank | Parent | Parent por artigo |
| --- | --- | --- | --- | --- |
| 3-small (a original) | 12 | 10 | 14 | 15 |
| gemini-embedding-2 | 16 | 15 | 17 | 19 |
| BM25 | 8 | 10 | 11 | 11 |
| 3-small + BM25 | 12 | 10 | 12 | 13 |
| gemini-embedding-2 + BM25 | 12 | 13 | 18 | 17 |

- **O rerank piorou em 3 das 5 buscas**, nas duas de embedding inclusive: de 12 para 10 no 3-small e de 16 para 15 no
  Gemini. Nas 3 perguntas de caput, ele não trouxe nenhuma em 4 das 5 buscas.
- **O parent por artigo foi o melhor jeito nas duas buscas de embedding:** 15 no 3-small e 19 no Gemini.
- **A pergunta pelo número do artigo depende do embedding:** o 3-small trouxe 1 das 4 em todos os jeitos; o
  gemini-embedding-2, 3 no simples e as 4 nos outros jeitos. Na pergunta, conta como trazida só com a linha do artigo:
  sem ela, o modelo não sabe de que artigo é o § 2º.
- O BM25 perde vagas para o título da lei, o único trecho com a sigla "LGPD", que está em 14 das 30 perguntas. O
  título entra em 15 dos 30 contextos do BM25 simples e em 11 dos 30 do parent. Refeita sem ele, a busca do BM25
  parent iria de 11 para 15, passando o 3-small, e a do parent por artigo, de 11 para 13 (o rerank do BM25 sem o
  título não foi medido). O título fica, como o começo do texto no teste original, e nenhuma das configurações do
  ponta a ponta muda com ele.
- A combinação que foi para o ponta a ponta, além do 3-small, saiu de uma regra escrita antes de rodar: a que trouxe a
  evidência em mais perguntas. Deu o gemini-embedding-2 com parent por artigo. Como ela foi escolhida nas mesmas 20
  perguntas em que depois é comparada, a comparação dela fica otimista.

### Ponta a ponta

O gpt-5.4-mini respondeu as 30 perguntas em 3 rodadas, em 6 configurações: o 3-small nos 4 jeitos, a combinação
escolhida e a lei inteira no prompt. Foram 540 respostas. Acertos pelo juiz principal (nas que a lei não responde,
acertar é dizer que não encontrou):

| | Acertos, de 90 | Respondíveis, de 60 | Sem resposta, de 30 | Tokens de entrada |
| --- | --- | --- | --- | --- |
| 3-small simples | 68 | 38 | 30 | 834 |
| 3-small rerank | 65 | 35 | 30 | 836 |
| 3-small parent | 74 | 45 | 29 | 1.461 |
| 3-small parent por artigo | 74 | 45 | 29 | 1.511 |
| gemini-embedding-2, parent por artigo | 83 | 53 | 30 | 1.178 |
| Lei inteira no prompt | 84 | 54 | 30 | 15.841 |

- **A lei inteira ganha do RAG simples, como no texto de estudo:** +18 pontos (de +6 a +31), p = 0,0195, com 9
  perguntas mudando. Contra o rerank, +21 pontos (p = 0,0098). Contra o parent e o parent por artigo do 3-small, +11,
  sem se separar (p = 0,10 e 0,15).
- **O melhor RAG empata com a lei inteira:** 83 contra 84 (p = 1,0), com 13 vezes menos texto por pergunta. Contra o
  simples do 3-small, +17 pontos (de +4 a +30), p = 0,031, com 6 perguntas mudando; pelo Sol, +20 pontos, com o mesmo
  p. Lembrando que ele foi escolhido nas mesmas perguntas.
- **O rerank não ajudou:** 65 contra 68 do simples (p = 0,81). Na busca, tirou o trecho certo de três perguntas e
  trouxe o de uma: perdeu a lista dos direitos do titular e o prazo para avisar de um vazamento, que o simples acertava
  nas 3 rodadas, e o caput da do cartório; ganhou a do turista estrangeiro, que foi de 0 para 3 acertos.
- **Ninguém inventou nas 10 sem resposta:** 29 ou 30 de 30 em todas as configurações, nenhuma resposta errada. As 2
  que faltaram são da mesma pergunta, a do prontuário: a resposta disse que a lei não fixa prazo, mas não citou a
  regra de eliminação dos dados que a referência traz, e o juiz deu parcial.
- **Por tipo**, em acertos de 9 (de 12 em artigo citado e remissão):

  | | Frase | Lista | Caput | Artigo citado | Remissão | Pegadinha |
  | --- | --- | --- | --- | --- | --- | --- |
  | 3-small simples | 6 | 9 | 3 | 5 | 6 | 9 |
  | 3-small rerank | 9 | 6 | 3 | 3 | 8 | 6 |
  | 3-small parent | 9 | 9 | 8 | 3 | 7 | 9 |
  | 3-small parent por artigo | 9 | 9 | 9 | 3 | 6 | 9 |
  | gemini-embedding-2, parent por artigo | 9 | 9 | 8 | 12 | 6 | 9 |
  | Lei inteira | 9 | 8 | 7 | 11 | 10 | 9 |

  - **Caput:** com o parent, por artigo ou não, 8 e 9 de 9; no simples e no rerank, 3. São só 3 perguntas, e não se
    separa. No simples e no rerank, o trecho que chega sem o caput só derrubou uma: na do cartório, o rerank trouxe o
    § 4º do art. 23 sem o caput e errou nas 3 rodadas. Na mesma pergunta, o simples trouxe as três frases e mesmo
    assim não concluiu que cartório conta como poder público. Na da planilha pessoal, os dois não trouxeram nem o
    inciso; na da startup, trouxeram o inciso sem o caput e acertaram (o título da seção, que vai no contexto, já fala
    da Agência).
  - **Artigo citado:** o 3-small acerta de 3 a 5 das 12, conforme o jeito; com o embedding do Gemini, 12 de 12.
  - **Remissão é onde a lei inteira ganha:** 10 de 12, contra 6 a 8 dos RAGs. Na da transferência internacional, o
    melhor RAG traz o art. 33, mas não o inciso do art. 7º para onde ele manda; a lei inteira acerta nas 3
    rodadas. Na da prefeitura, que pede para deduzir que a multa fica de fora, o artigo chega inteiro no melhor RAG
    e mesmo assim nenhuma das 3 respostas sai correta (o juiz deu parcial às 3); a lei inteira acerta 1 das 3. Com o
    3-small, a evidência não chega em nenhum jeito.
- **Mesmo com a lei inteira no prompt, 6 das 60 respostas respondíveis não saíram corretas.** Na da planilha pessoal,
  em duas rodadas, o modelo abriu com "Sim" e depois explicou certo que a lei não se aplica. Na da prefeitura, também
  em duas, abriu com "Sim" à pergunta se a ANPD pode multar: numa, não disse que a multa fica de fora; na outra, só
  disse no fim que a multa é para pessoa jurídica de direito privado. Uma lista saiu sem um item. E numa rodada ele
  respondeu "não encontrei" sobre o § 2º do art. 12, que estava no prompt.
- **O segundo juiz, na rodada 1:** julgou as 180 respostas. Ele é mais rigoroso, mas a ordem fica parecida: o melhor
  RAG faz 27 de 30, a lei inteira 25 de 30 e o simples 21 de 30. Pelo Sol, com uma rodada só, a lei inteira contra o
  simples não se separa (p = 0,22). Gemini e Sol concordam em 164 das 180 categorias (kappa 0,83) e em 168 dos 180
  acertos (kappa 0,79).
- **Custo e tempo por resposta:** a lei inteira manda 15.841 tokens por pergunta, 89% deles servidos pelo cache. Pela
  conta do script, que cobra o cache a preço cheio, são US$ 12,14 por mil respostas, contra 1,11 do melhor RAG e 0,83
  do simples (sem a chamada do rerank). Mediana de 1,3 s, contra 1,2 s do melhor RAG.
- Custo do teste: US$ 3,14 na OpenAI (1,58 nas respostas e 1,56 no Sol) e US$ 2,32 no Gemini. A busca sai por cerca
  de um centavo nos embeddings (US$ 0,0105 pela conta do script, rodando do zero). Pela mesma conta, as 150 chamadas ao
  rerank do Cohere sairiam US$ 0,30, a US$ 0,002 cada, mas a chave de teste não cobra. Refazer a busca sai do cache, e
  por isso o `lgpd-buscas.json` publicado, de uma execução refeita, marca custo zero.

## O que os três testes dizem juntos

- **Antes de montar um RAG, vale ver se o texto cabe no prompt.** Nos dois textos, o de estudo com 8 mil tokens e a
  lei com 16 mil, o texto inteiro ganhou do RAG simples com diferença que se separa, e empatou com o melhor RAG. O
  preço é mandar bem mais texto por pergunta: 8.430 tokens contra 812 do parent que empatou (o do gemini-embedding-2
  com o contexto), no de estudo, e 15.841 contra 1.178 do melhor RAG, na lei.
- **No RAG, o que empatou com o texto inteiro foi juntar as trocas.** Na lei, duas: o gemini-embedding-2 e o parent
  por artigo. No de estudo, três: o gemini-embedding-2, o parent e o contexto; sem o contexto, esse parent fez 31 de
  36 no 5.4-mini, contra 36 do texto inteiro (no luna, 33 contra 34). Sozinha, nenhuma troca se separa. Na lei, só o
  embedding (parent por artigo nos dois lados) deu +9 acertos (p = 0,19), e só o jeito (parent por artigo contra
  simples, no 3-small), +6 (p = 0,44); as duas juntas, +15 (p = 0,031). No de estudo, com o 5.4-mini, só o embedding
  (simples nos dois lados) deu +8 respostas corretas (p = 0,25), e só o parent, +5 (p = 0,5); os dois juntos, +11
  (p = 0,125), e com o contexto, +16 (p = 0,031). Nos dois textos, a combinação foi escolhida depois de ver as buscas
  nas mesmas perguntas, o que deixa a comparação otimista.
- **O rerank não teve efeito estável.** No de estudo, nunca trouxe menos trechos certos que o simples, em nenhuma das
  13 buscas (com o 3-small, 9 contra 7); na lei, trouxe menos em 3 das 5 (com o 3-small, 10 contra 12) e não melhorou
  as respostas (65 contra 68 acertos, p = 0,81). No saldo, a diferença nunca passa de duas perguntas por busca (no de
  estudo, é zero em 6 das 13), mas na lei o rerank troca de 2 a 5 perguntas por busca: no 3-small, tirou 3 e trouxe 1.
- **O parent ajudou nos dois.** No de estudo, com o 3-small, foi o único que achou a q12, a dos subpilares; a q09,
  também com a resposta em lista, só o rerank achou, e com o contexto o rerank do 3-small e o do gemini-embedding-2
  também passaram a achar a q12. Na lei, acertou as de caput tanto com o artigo inteiro (9 de 9) quanto com o pedaço
  de até 2 mil caracteres (8 de 9), contra 3 do simples. Os artigos da LGPD são curtos (o mediano tem 542 caracteres,
  e 70 dos 79 têm até 2 mil), mas o corte do parent deixa só 58 inteiros num mesmo pedaço, e os artigos de duas das
  três perguntas de caput passam de 2 mil e não cabem inteiros em nenhum: o 23, com 2.041 caracteres, e o 55-J, com
  6.085. Os dois empataram em 74 de 90.
