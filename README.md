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

## Arquivos

- `comparar.py`: monta os três jeitos, roda as perguntas e grava `resultados/resultados.json`. `--uma` roda só a
  primeira. Para sozinho se o custo estimado passar de US$ 0,40.
- `perguntas.json`: as 12 perguntas, cada uma com a resposta de referência e a frase que prova o trecho certo.
- `inspecionar.py`: a ordem dos 10 candidatos antes e depois do rerank na q07.
- `titulo_no_pedaco.py`: teste extra, com o título da seção dentro do pedaço.
- `congelar_contextos.py`, `comparar_modelos.py`, `comparar_buscas.py` e `comparar_ponta_a_ponta.py`: os testes de
  28/12 (outros modelos com os mesmos contextos, outras buscas e o ponta a ponta), descritos no resumo deles.
- `resultados/`: os números de cada pergunta e os resumos.

## O texto

O texto usado (5.837 palavras, markdown) é material de estudo meu e não está aqui. Para rodar, ponha um markdown com
títulos (`##`, `###`) em `corpus/primeiros-passos-ia.md` e troque `perguntas.json` por perguntas sobre ele, cada uma com
a frase que comprova a resposta. É o mesmo teste para os documentos da sua empresa: manual, contrato, base de suporte.

## Rodar

```
python -m venv .venv
.venv\Scripts\activate            (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env            (Linux/Mac: cp) e preencha OPENAI_API_KEY e COHERE_API_KEY
                                  (e GEMINI_API_KEY, para os testes de 28/12)
python comparar.py --uma
python comparar.py
```

Testado com Python 3.14. A rodada das 12 perguntas nos três jeitos custou US$ 0,066 em dezembro de 2026.

## Licença

[CC BY-NC 4.0](LICENSE): pode usar, adaptar e compartilhar citando a fonte; uso comercial, não.
