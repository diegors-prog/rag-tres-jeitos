# Resultado — o mesmo RAG, três jeitos (12/12/2026)

Texto: material de estudo meu sobre os primeiros passos com IA numa empresa, 5.837 palavras em markdown (não está neste
repositório).
12 perguntas (`perguntas.json`), cada uma com a frase do texto que comprova o trecho certo. Mesmo modelo
(gpt-5.4-mini, sem raciocínio extra), mesmo prompt, mesmos embeddings (text-embedding-3-small). Custo da rodada:
US$ 0,066 (mais US$ 0,012 de dois testes com uma pergunta).

| | RAG simples, bem feito | + rerank (Cohere rerank-v3.5) | Parent document |
| --- | --- | --- | --- |
| Como busca | 4 pedaços (até 800 caracteres, por seção) mais parecidos | 10 candidatos, o reranker reordena, ficam 4 | 4 pedaços de 400; entrega o "pai" (até 2.000) de cada um |
| Trecho certo chegou ao modelo | 7 de 12 | 9 de 12 | 9 de 12 |
| Respostas completas (juiz automático, nota 2) | 6 de 12 | 7 de 12 | 8 de 12 |
| Nota média (0 a 2) | 1,25 | 1,50 | 1,67 |
| Contexto enviado ao modelo (média) | 579 tokens | 583 tokens | 1.121 tokens |
| Tempo de busca (média) | 0,44 s | 0,97 s | 0,36 s |
| Custo por mil perguntas | US$ 0,60 | US$ 2,61 | US$ 0,96 |

Casos que contam a diferença:
- q07 "O que fazer se alguém oferecer um roadmap pronto de IA?": o simples respondeu "Não encontrei no texto uma
  orientação específica…"; o trecho certo estava em 6º entre os 10 candidatos e o rerank o pôs em 1º ("Se alguém
  aparecer com um 'roadmap pronto', fuja."). O parent também acertou (trecho em 3º).
- q12 "Quais são os subpilares da base tecnológica?": simples e rerank responderam "Não encontrei no texto"; o parent
  entregou a seção inteira do Pilar 4 e listou os três subpilares.
- q09 "Para que serve a IA generativa, no fim do dia?": o rerank trouxe a seção certa da 10ª para a 2ª posição; o
  parent não achou.
- q10 "Qual é o principal gargalo para adotar IA?" e q11 "Por onde os pilotos de IA devem começar?": nenhum dos três
  trouxe o trecho certo. Na q10 o texto diz "o principal desafio não é técnico. É cultural."; o simples respondeu que
  não encontrou, e o rerank e o parent responderam, com segurança, um problema técnico (a base digital desorganizada).
  O juiz deu 0 ao "não encontrei" e 1 às duas respostas erradas: lida sozinha, a resposta errada parece certa. Na q11
  o vocabulário é outro ("começar" x "início com projetos de back-office"). Na q10 não é isso: o título da seção tem
  "gargalo", mas o splitter tira o título do texto do pedaço. Manter o título não resolveu (teste abaixo).

Cuidados: 12 perguntas é pouco para cravar números; a nota das respostas é de um juiz automático (o mesmo modelo, com
resposta de referência) e é rigorosa (q06 levou 1 nos três por não citar APIs e cloud). A métrica objetiva é "o trecho
certo chegou ao modelo". O custo do rerank é quase todo da chamada ao Cohere (~US$ 0,002 por busca).

## Teste extra (19/12/2026): o título dentro do pedaço

`titulo_no_pedaco.py`: o mesmo `comparar.py` com `strip_headers=False`, para o embedding ver o título da seção. Só a
busca, sem resposta nem juiz (US$ 0,024). Resultado em `titulo-no-pedaco.json`.

| | Simples | + rerank | Parent document |
| --- | --- | --- | --- |
| Trecho certo chegou (antes → depois) | 7 → 8 | 9 → 9 | 9 → 8 |
| Ganhou | q09 | q12 | q09 |
| Perdeu | — | q07 | q07, q08 |

A q10 e a q11 continuam sem o trecho certo nos três. O título muda quais perguntas cada jeito acerta, não quantas: com
12 perguntas, uma de diferença é ruído. Próximo teste: busca híbrida (palavra-chave + vetor) ou reescrita da pergunta.
