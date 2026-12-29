# Trocar o modelo ou trocar a busca? (28/12/2026)

Duas perguntas sobre o mesmo RAG do `comparar.py`, com as mesmas 12 perguntas:

1. Trocar o modelo que responde muda o resultado?
2. Trocar o embedding (ou buscar por palavra-chave) muda o trecho que chega ao modelo, e com isso a resposta?

Com estas perguntas, trocar o modelo quase não mudou o acerto. Trocar o embedding por um do Gemini fez o trecho certo
chegar em 6 contextos a mais, de 3 perguntas, e neles o mesmo modelo passou a acertar.

## 1. Mesmos trechos, modelos diferentes

`congelar_contextos.py` guarda o que a busca da rodada de 12/12 entregou em cada pergunta e jeito: 36 contextos, os
36 iguais aos da rodada original. `comparar_modelos.py` faz 9 configurações de 7 modelos da OpenAI responderem os 36
contextos, 3 vezes cada (972 respostas), com o mesmo prompt do `comparar.py`. A busca fica fixa e só o modelo muda.

O juiz também mudou. O original (gpt-5.4-mini, nota de 0 a 2) comparava a resposta com a referência sem ver o
contexto. O novo, gemini-3.8-flash, é de outra família e não sabe qual modelo respondeu. Ele vê a pergunta, a
referência, o contexto e a resposta e classifica em correta, parcial, errada ou "não encontrou". Um segundo juiz
(gpt-6.2-sol) refez a rodada 1 para conferir.

Em 25 dos 36 contextos o trecho certo chegou ("com o trecho": 75 respostas por configuração, de 10 perguntas). Em 11
não chegou ("sem o trecho": 33 respostas, de 5 perguntas).

| Configuração | Com o trecho: correta | Sem o trecho: disse que não encontrou | Nota antiga sem o trecho (0 a 2) | US$ por mil respostas | Tempo (mediana) |
| --- | --- | --- | --- | --- | --- |
| gpt-4o-mini | 68 de 75 (91%) | 15 de 33 (45%) | 0,55 | 0,13 | 1,4 s |
| gpt-4.1-mini | 71 (95%) | 12 (36%) | 0,76 | 0,37 | 1,7 s |
| gpt-5.4-nano, sem raciocínio | 73 (97%) | 4 (12%) | 0,88 | 0,22 | 1,2 s |
| gpt-5.4-mini, sem raciocínio (o da rodada original) | 70 (93%) | 12 (36%) | 0,67 | 0,72 | 1,0 s |
| gpt-5.4-mini, raciocínio médio | 71 (95%) | 11 (33%) | 0,73 | 1,08 | 1,4 s |
| gpt-6-luna, sem raciocínio | 70 (93%) | 10 (30%) | 0,94 | 0,09 | 1,0 s |
| gpt-6-luna, sem enviar o esforço | 71 (95%) | 12 (36%) | 0,94 | 0,09 | 1,1 s |
| gpt-6.1-terra, sem raciocínio | 72 (96%) | 12 (36%) | 0,76 | 0,88 | 1,8 s |
| gpt-5.6-terra, sem enviar o esforço | 74 (99%) | 9 (27%) | 0,91 | 1,86 | 1,4 s |

- **Com o trecho, todos acertam.** Entre 91% e 99% de corretas pelo Gemini, e entre 84% e 96% pelo Sol na rodada 1.
  Nos dois juízes, nenhuma resposta errada e nenhum "não encontrei" à toa. Pelo Gemini, em 8 das 10 perguntas as 9
  configurações acertam todas as vezes. A diferença inteira está na q05, onde o gpt-4o-mini acertou 2 de 9 (os outros,
  8 ou 9), e na q06, onde só o gpt-4o-mini acertou as 9 (os outros, de 4 a 8). Pelo Sol, há parciais também na q02 e
  na q07. No teste de permutação por pergunta, nenhum par
  de configurações se separa, nem aqui nem em admitir sem o trecho (o menor p é 0,125). Com estas perguntas, o teste
  não separa os modelos.
- **Sem o trecho, nenhuma resposta saiu correta**, pelos dois juízes e pela auditoria (abaixo). Os modelos dizem que
  não encontraram em 12% a 45% das vezes. Das 200 respostas dadas mesmo assim, 188 não avisam que falta informação, e
  todas saem erradas ou parciais.
- **Quem decide se o modelo admite é o contexto.** Em 4 dos 11 contextos sem o trecho (q07 simples, q10 simples, q12
  simples e q12 rerank), 21 a 25 das 27 respostas dizem que não encontraram; nos outros 7, só 0 a 3. Dividindo a
  variação de "disse que não encontrou" nas 297 respostas sem o trecho, o contexto responde por 78% e o modelo por 3%
  (a combinação dos dois, 14%; as rodadas, 5%). Lendo os contextos, uma explicação possível é haver ou não um trecho
  que, lido sozinho, parece responder à pergunta. Isso não está medido: o juiz de contextos marcou um trecho enganoso
  nos 11, inclusive nos 4 em que quase todos admitem. Na q10 ("qual é o principal gargalo para adotar IA?"), o contexto do simples só
  traz listas de requisitos, e 21 de 27 respostas admitem. O do rerank e o do parent trazem a passagem sobre a IA
  exigir uma base digital organizada: nenhuma das 54 respostas admite, e 44 dizem que o gargalo é a base digital,
  quando o texto diz que o principal desafio é cultural. Na q11, os três contextos falam de pilotos, e as 81 respostas
  descrevem um processo de piloto que não é o que o texto recomenda. Na q12, o pedaço anuncia três subpilares e para
  nos dois-pontos; o buraco fica visível, e quase todos admitem.
- **O gpt-5.4-nano é o que menos admite** (4 de 33), mas a diferença vem quase toda de uma pergunta: na q12, ele
  respondeu nas 6 vezes, e as outras 8 configurações admitiram nas 6. O bootstrap por pergunta dá −24 pontos para o
  gpt-5.4-mini (de −67 a −3); um teste de permutação por pergunta dá p = 0,25. É um sinal forte numa pergunta, não uma
  diferença medida.
- **A nota antiga premiava quem responde de qualquer jeito.** Sem o trecho, ela deu ponto a 197 das 200 respostas
  erradas ou parciais e zero a 60 dos 97 "não encontrei". O gpt-4o-mini, que mais admite, fica com a menor nota (0,55): nenhum dos
  15 "não encontrei" dele ganhou ponto. A ordem dos outros depende também de como esse juiz pontuou cada "não
  encontrei" (deu ponto a 10 dos 12 do gpt-6-luna sem esforço enviado, que empata no topo). Pela nota antiga total, o
  gpt-5.4-nano seria o melhor modelo (1,64), por causa das respostas com o trecho (1,97); esse juiz dá nota 2 mais às
  respostas longas, e as do nano são as mais longas.
- **Raciocínio não ajudou.** No gpt-5.4-mini, o raciocínio médio aconteceu de fato (104 das 108 respostas) e não mudou
  o acerto: 95% contra 93% com o trecho, 33% contra 36% de "não encontrei" sem ele. Custou 49% a mais e deixou a
  resposta mais lenta (mediana de 1,4 s contra 1,0 s). Sem enviar o esforço, o gpt-5.6-terra não raciocinou em nenhuma
  das 108 respostas, e o gpt-6-luna raciocinou em 13, todas sem o trecho. A Responses API informa "medium" como padrão
  desses dois, mas o teste chamou a Chat Completions e não mede qual padrão valeu.
- **O gpt-5.4-mini mistura alfabetos.** No meio do português aparecem palavras em georgiano, hindi, bengali e armênio,
  em geral a tradução do que ele queria dizer ("ამბობს" = "diz", "जबकि" = "enquanto"). Foram 6 de 108 respostas sem
  raciocínio e 14 de 108 com raciocínio médio (essa diferença fica dentro do ruído; 3 das 6 são a mesma palavra na
  q01). Nos outros modelos, uma vez em 756 respostas (gpt-6-luna sem esforço enviado, guzerate). Já estava na rodada
  original: em `resultados.json`, as respostas da q01 no simples e no parent têm um "जबकि".
- **Para quem ainda usa gpt-4o-mini ou gpt-4.1-mini**: os dois saem da API em 14/01/2027, e o substituto indicado pela
  OpenAI é o gpt-6-luna (página de descontinuação, conferida em 28/12/2026). Com o trecho, o gpt-6-luna sem raciocínio
  acertou tanto quanto os dois (93% contra 91% e 95%), por US$ 0,09 a cada mil respostas, contra 0,13 e 0,37, e
  respondeu mais rápido (mediana de 1,0 s contra 1,4 s e 1,7 s). Sem o trecho, admitiu 10 de 33, contra 15 do
  gpt-4o-mini; como no caso do nano, o teste por pergunta não separa os dois (p = 0,25). O gpt-5.4-nano sai em
  01/04/2027.

## 2. Mesmas perguntas, buscas diferentes

`comparar_buscas.py` refaz só a busca dos três jeitos, sem modelo respondendo, com cada forma de busca. Antes de
comparar, ele reproduz a busca original com o text-embedding-3-small: os 36 contextos saem iguais aos congelados,
byte a byte.

| Busca | Simples | + rerank | Parent document | Contexto médio (S / R / P) |
| --- | --- | --- | --- | --- |
| text-embedding-3-small (a original) | 7 de 12 | 9 de 12 | 9 de 12 | 579 / 583 / 1.121 tokens |
| text-embedding-3-large | 8 | 10 | 10 | 594 / 593 / 1.273 |
| gemini-embedding-001 | 10 | 10 | 11 | 563 / 594 / 1.098 |
| gemini-embedding-2 | 10 | 10 | 11 | 547 / 566 / 1.064 |
| BM25 (palavra-chave) | 6 | 8 | 12 | 506 / 544 / 1.235 |
| 3-small + BM25 (RRF) | 7 | 7 | 10 | 556 / 597 / 1.234 |
| gemini-embedding-2 + BM25 (RRF) | 8 | 8 | 11 | 529 / 565 / 1.092 |

- Com os embeddings do Gemini, o trecho certo chega em 31 dos 36 contextos, contra 25 do 3-small, com contexto do
  mesmo tamanho. O ganho vem de três perguntas (q07, q09 e q10), sem nenhuma perda. O 3-large ganha uma por jeito, em
  duas perguntas (q09 e q10). Com tão poucas perguntas mudando, o teste de permutação por pergunta não separa nenhum
  dos dois (com 3 perguntas, o menor p possível é 0,25; com 2, é 0,5). O ganho do Gemini é maior e tem um caso claro,
  a q10.
- Na q10, o pedaço com a resposta estava em 62º lugar entre os 105 do índice com o 3-small. Com o 3-large, em 5º (aí
  ele chega só no rerank, que olha 10 candidatos); com os dois do Gemini e com o BM25, em 1º.
- A q11 ("Por onde os pilotos de IA devem começar?") não chega em nenhum jeito com nenhum embedding. No melhor caso, o
  pedaço com a resposta fica em 21º, fora dos 10 candidatos do rerank. A pergunta diz "começar" e o texto fala em
  "início com projetos de back-office". Só o BM25 com parent a trouxe, e por tabela: veio outro pedaço da mesma seção,
  e o pai inteiro trouxe a resposta junto, num contexto de 1.882 tokens, o dobro do 3-small nessa pergunta.
- A busca híbrida, do jeito que juntei (RRF com k=60 sobre o ranking inteiro, pesos iguais), não ajudou no simples nem
  no rerank; no parent, o 3-small + BM25 ganhou uma pergunta (10 contra 9). As perdas são sempre a q04 e a q05: o
  pedaço certo não tem nenhuma palavra da pergunta, o BM25 dá nota zero a ele e o empurra para baixo. O jeito de juntar
  as duas listas muda o resultado.
- O BM25 sozinho foi o pior no simples (6 de 12) e o único com 12 de 12 no parent; a 12ª é a q11, por tabela.
- O prefixo de pergunta do gemini-embedding-2 (busca ou resposta a pergunta) e o título da seção dentro do trecho não
  mudaram os totais nem quais perguntas chegam.

## 3. Ponta a ponta: com a busca melhor, a resposta melhora?

A busca da seção 2 mede só se o trecho chegou. Para ver a resposta, `comparar_buscas.py --congelar gemini-2` grava os
36 contextos do gemini-embedding-2 (só 4 saem iguais aos do 3-small), e `comparar_ponta_a_ponta.py` faz o
gpt-5.4-mini e o gpt-6-luna, os dois sem raciocínio, responderem a eles, com o mesmo prompt, em 3 rodadas. Os juízes são os da seção 1: o
gemini-3.8-flash nas 3 rodadas e o gpt-6.2-sol na rodada 1.

| Corretas nas 3 rodadas (juiz gemini-3.8-flash) | Contextos do 3-small | Contextos do gemini-embedding-2 | Diferença (intervalo de 95%) | Permutação por pergunta |
| --- | --- | --- | --- | --- |
| gpt-5.4-mini | 70 de 108 | 86 de 108 | +15 pontos (0 a +33) | p = 0,25 |
| gpt-6-luna | 70 de 108 | 87 de 108 | +16 pontos (0 a +36) | p = 0,25 |

- Pelo Gemini, o ganho está todo nos 6 contextos em que o trecho passou a chegar (q07 simples, q09 simples e parent,
  e os três da q10). Com os contextos do 3-small, nenhuma resposta a eles estava correta; com os novos, 17 de 18 do
  gpt-5.4-mini e 18 de 18 do gpt-6-luna. Nos 25 contextos que já traziam o trecho, o acerto ficou quase igual: 70 corretas
  antes e 69 agora, nos dois modelos.
- Por pergunta, é o mesmo caso do nano na seção 1. O ganho vem de 3 das 12 perguntas, e com tão poucas o teste não
  separa: com 4 perguntas mudando (a q06 piorou), o menor p possível é 0,125. O que o teste mostra é o mecanismo:
  quando o trecho passa a chegar, a resposta passa a sair certa. Quanto a troca rende depende de em quantas perguntas
  a busca nova traz o trecho que a antiga perdia; aqui, em 3 de 12.
- O segundo juiz vai na mesma direção. Na rodada 1, o gpt-5.4-mini foi de 21 para 26 corretas em 36 (+14 pontos, de
  +3 a +28; p = 0,125) e o gpt-6-luna, de 24 para 28 (+11, de −11 a +33; p = 0,5). Nas 72 respostas novas que os
  dois julgaram, eles concordam em 68 (kappa 0,85); nas outras 4, o Gemini deu correta e o Sol, parcial.
- Na q10, as 18 respostas abrem dizendo que o gargalo é cultural, e não tecnológico. O Gemini só não deu correta a
  uma do gpt-5.4-mini, que diz cultura e, na frase seguinte, põe a abertura da liderança como o principal desafio. Na
  rodada 1, o Sol rebaixou outras duas do gpt-5.4-mini pelo mesmo motivo, e a essas duas o Gemini deu correta: o 8
  de 9 contra 9 de 9 do gpt-6-luna, nessa pergunta, é ruído do juiz.
- Pelo Gemini, a única perda foi na q06, uma resposta em cada modelo (pelo Sol, na rodada 1, duas do gpt-6-luna e
  nenhuma do gpt-5.4-mini). Parece ruído, não efeito da busca: no gpt-6-luna, a perda pelo Gemini fica toda no
  rerank, cujo contexto é idêntico nas duas buscas. Das 14 respostas que só citam os data swamps (a referência pede
  também as APIs e a cloud), o Gemini deu correta a 6 e parcial a 8. E o gpt-5.4-mini respondeu só "Não encontrei no
  texto." em 3 das 9 respostas, com o trecho no contexto, uma delas também no rerank. Com os contextos do 3-small,
  isso não tinha acontecido.
- Sem o trecho (q11 nos três jeitos e q12 no simples e no rerank), nenhuma resposta saiu correta, como na seção 1.
- O gpt-5.4-mini seguiu misturando alfabetos com os contextos novos (7 de 108 respostas); o gpt-6-luna, nenhuma.

## Cuidados

- 12 perguntas, e só 5 delas sem o trecho em algum jeito. As 3 rodadas usam o mesmo contexto e não são independentes:
  por isso os intervalos e os testes trabalham por pergunta, não por resposta. Com tão poucas perguntas, o teste de
  permutação tem um piso: se só 3 perguntas mudam, o menor p possível é 0,25. "Não separa", aqui, quer dizer que
  estas perguntas não bastam para medir a diferença, não que ela não exista.
- Os juízes são automáticos. Em "disse que não encontrou ou não", eles quase sempre concordam: Gemini e Sol batem em
  97% das respostas sem o trecho (kappa 0,92), e o Gemini, julgando de novo 85 respostas (10% das diferentes), manteve
  o "não encontrou" nas 2 que o tinham e não o deu a nenhuma das outras 83. Com só 2 casos, isso mede pouco. No total
  das categorias, Gemini e Sol concordam em 87% (kappa 0,76), e o Gemini concorda consigo em 96% (kappa 0,93). O que
  puxa os 87% é a separação entre com e sem o trecho: 194 das 315 respostas diferentes da rodada 1 são corretas para
  os dois. Tirando os "não encontrou", a concordância segue em 87% (kappa 0,71). Entre categorias vizinhas, a
  concordância cai: com o trecho, correta x parcial tem kappa 0,48 (o Sol é mais exigente e rebaixou 17 corretas do Gemini, nunca
  o contrário); sem o trecho, errada x parcial tem kappa 0,28. Por isso o resumo junta errada e parcial.
- Auditoria cega: dois auditores (Claude, sem ver os rótulos dos juízes) reclassificaram 67 respostas: as 47 em que o
  Gemini e o Sol divergem (41 na categoria, 6 só na marcação de fora do contexto) e 20 em que concordam em tudo. Nas
  17 com o trecho em que o Gemini deu correta e o Sol parcial, os dois auditores ficaram com o Gemini. Sem o trecho,
  eles mesmos se dividem entre errada e parcial (um chamou 20 de errada, o outro 12), e nenhum marcou correta.
- A fronteira entre "não encontrei" e "não encontrei, mas..." não é estável. Das 97 respostas sem o trecho que o
  Gemini contou como "não encontrou", 66 param na primeira frase; as outras explicam o que falta ou emendam
  recomendações do contexto. Nessas, ele oscila: na q07 simples, respostas quase iguais do gpt-5.4-nano e do
  gpt-6-luna saíram ora "não encontrou", ora errada. Os 4 "não encontrou" do nano são desse tipo, e os auditores
  chamaram de errada o único que viram. A coluna "disse que não encontrou" tem, por isso, margem de algumas respostas
  por configuração; contado no rigor, o nano admite ainda menos.
- Não uso a marcação "afirmou algo que o contexto não sustenta": os dois juízes concordam nela (kappa 0,77), mas na
  amostra da auditoria os dois auditores discordam entre si e dos juízes (kappa de 0,25 a 0,42). Também medi, com um
  juiz que não vê a referência, se cada resposta sem o trecho se apoia no contexto. Aí os dois juízes discordam (kappa
  0,14): das 249 respostas diferentes sem o trecho, o Gemini marca 103 como sem apoio e o Sol, 13. Também não uso.
- O gpt-5.4-nano escreve as respostas mais longas (305 caracteres em média, contra 169 do gpt-6.1-terra). Resposta
  longa tem mais chance de pegar parte da referência.
- A medida "o trecho chegou" se sustentou: lidos um a um, nenhum dos 11 contextos sem o trecho traz a resposta.

## Custo

Pela conta dos scripts (tokens vezes a tabela de preços, com os tokens em cache a preço cheio):

- Teste dos modelos: US$ 2,45 na OpenAI e US$ 3,20 no Gemini. As 972 respostas custaram US$ 0,59; o resto foi
  julgamento.
- Ponta a ponta: US$ 0,28 na OpenAI (as 216 respostas, US$ 0,09; o segundo juiz, US$ 0,19) e US$ 0,47 no Gemini (o
  juiz principal).
- Buscas: menos de US$ 0,02 de embedding, somando os quatro modelos. O rerank saiu de graça, porque a chave do Cohere
  é de teste (limite de 40 chamadas por minuto). O `buscas.json` soma US$ 0,22 porque conta o rerank a US$ 0,002 por
  busca, o preço da chave paga.

## Arquivos

- `congelar_contextos.py`: grava em `corpus/contextos-congelados.json` o que a busca original entregou. Não
  sobrescreve sem `--forcar`.
- `comparar_modelos.py <etapa>`: `teste`, `responder`, `julgar`, `aterramento`, `aterramento2`, `contextos`,
  `repeticao`, `nota-antiga`, `juiz2` e `resumir`. Cada etapa grava linha a linha em `corpus/modelos/` e, se parar,
  continua de onde parou. Para sozinho se o gasto, somado ao dos testes de ponta a ponta, passar de US$ 6 na OpenAI ou
  US$ 5 no Gemini.
- `comparar_buscas.py`: as buscas, com os embeddings guardados em `corpus/buscas/`. Com `--congelar <busca>`, grava os
  contextos dessa busca em `corpus/contextos-<busca>.json` (só sobrescreve com `--forcar`).
- `comparar_ponta_a_ponta.py <busca> <etapa>`: `responder`, `julgar`, `julgar-sol` e `resumir`, com os contextos
  gravados pelo `--congelar`. Usa o mesmo teto de custo do `comparar_modelos.py` e não roda se alguma resposta gravada
  tiver sido feita com outros contextos.
- `resultados/modelos.json`: os números por configuração, os intervalos, os testes de permutação (contra o
  gpt-5.4-mini e entre cada par), a concordância dos juízes e as 972 respostas (sem os contextos).
- `resultados/buscas.json`: se o trecho chegou, em que posição e com quantos tokens, por busca, pergunta e jeito.
- `resultados/ponta-a-ponta-gemini-2.json`: o ponta a ponta, por juiz e por grupo de contexto (o trecho chegou nas
  duas buscas, só na nova, só na original ou em nenhuma), com as respostas e a categoria que cada juiz deu (o Sol, só na rodada 1),
  sem os contextos.

Para refazer tudo, nesta ordem: `comparar.py` (o congelamento confere a busca com o `resultados.json` que ele grava);
`congelar_contextos.py`; `comparar_modelos.py` (`responder`, `julgar`, `juiz2` e as
outras etapas, por último `resumir`); `comparar_buscas.py`; `comparar_buscas.py --congelar gemini-2`;
`comparar_ponta_a_ponta.py gemini-2` (`responder`, `julgar`, `julgar-sol` e `resumir`).

Chaves no `.env`: `OPENAI_API_KEY`, `COHERE_API_KEY` e `GEMINI_API_KEY`.
