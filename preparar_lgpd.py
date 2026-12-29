"""Converte a LGPD compilada do Planalto (HTML) num markdown limpo, para o teste com a lei.

Baixe a página antes, numa pasta só para ela (a pasta corpus/ fica fora do repositório):
    curl -L -o corpus/lgpd/download/l13709.htm https://www.planalto.gov.br/ccivil_03/_ato2015-2018/2018/lei/l13709.htm

O que sai em lgpd/lgpd.md (lei não tem direito autoral: Lei 9.610/1998, art. 8º, IV):
  - só a redação em vigor: o texto riscado (redação antiga, revogada) sai, inclusive o marcado por estilo;
  - sem as notas de edição do Planalto, como "(Redação dada pela Lei nº ...)", "(Incluído pela ...)" e "Vigência";
    ficam "(VETADO)", "(Revogado)" e "(NR)", que fazem parte do texto. Um dispositivo revogado em que o Planalto deixou
    só a nota "(Revogado pela Lei nº ...)" fora do riscado sai inteiro: no texto de 29/12/2026, o art. 55-B e os
    §§ 1º a 3º do art. 55-A (o art. 65, I, ainda cita o 55-B);
  - capítulos como ## e seções como ###; cada dispositivo (artigo, inciso, parágrafo, alínea) numa linha;
  - do título até o último artigo, sem as assinaturas e a nota do Diário Oficial.

Uso:  python preparar_lgpd.py corpus/lgpd/download/l13709.htm
"""

import hashlib
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

AQUI = Path(__file__).parent
SAIDA = AQUI / "lgpd" / "lgpd.md"
QUEBRA = "\ue000"  # marca provisória do <br>
SEM_FECHO = {"br", "img", "meta", "link", "hr", "input", "col", "area", "base", "wbr"}
NOTA = re.compile(r"\s*\((?:Redação dada|Redação|Incluíd[oa]|Revogad[oa] pel[oa]|Vide|Promulgação|Vigência|"
                  r"Convertida|Produção de efeito|Regulamento)\b[^()]*\)")
TITULO = re.compile(r"^(CAPÍTULO|Seção)\s+([IVXLC]+)\b\s*(.*)$")


class Paragrafos(HTMLParser):
    """Os parágrafos (<p>) da página, sem o que está riscado, com a marca de centralizado."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.pilha, self.saida, self.atual, self.ignorar = [], [], None, 0

    def riscado(self):
        return any(r for _, r in self.pilha)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        estilo = (a.get("style") or "").lower().replace(" ", "")
        if tag in ("script", "style", "head", "title"):
            self.ignorar += 1
        if tag == "br":
            if not self.riscado():
                self.texto(QUEBRA)
            return
        if tag in SEM_FECHO:
            return
        if tag == "p":
            self.fecha()
            centro = (a.get("align") or "").lower() == "center" or "text-align:center" in estilo
            self.atual = [centro, []]
        self.pilha.append((tag, tag in ("strike", "s", "del") or "line-through" in estilo))

    def handle_endtag(self, tag):
        if tag in ("script", "style", "head", "title"):
            self.ignorar = max(0, self.ignorar - 1)
        if tag in SEM_FECHO:
            return
        for i in range(len(self.pilha) - 1, -1, -1):
            if self.pilha[i][0] == tag:
                del self.pilha[i:]
                break
        if tag == "p":
            self.fecha()

    def handle_data(self, d):
        if not self.ignorar and not self.riscado():
            self.texto(d)

    def texto(self, d):
        if self.atual is None:
            self.atual = [False, []]
        self.atual[1].append(d)

    def fecha(self):
        if self.atual is not None:
            t = re.sub(r"\s+", " ", "".join(self.atual[1]).replace("\xa0", " "))
            linhas = [x.strip() for x in t.split(QUEBRA)]
            self.saida.append((self.atual[0], [x for x in linhas if x]))
        self.atual = None


def limpa(t):
    t = NOTA.sub("", t)
    t = re.sub(r"^Art\. (\d) (\d)\.", r"Art. \1\2.", t)  # a página traz "Art. 5 7." no art. 57
    t = re.sub(r"(?:\s*\bVigência\b)+\s*$", "", t)
    t = re.sub(r"\s+([.;,:])", r"\1", t)
    return re.sub(r"\s{2,}", " ", t).strip()


def converter(html):
    p = Paragrafos()
    p.feed(html)
    p.fecha()
    pars = [(centro, limpa(" ".join(linhas))) for centro, linhas in p.saida]
    pars = [(centro, t) for centro, t in pars if t and t != "*"]
    inicio = next(i for i, (_, t) in enumerate(pars) if t.startswith("LEI Nº 13.709"))
    fim = next(i for i, (_, t) in enumerate(pars) if t.startswith("Brasília"))
    pars = pars[inicio:fim]
    titulo = pars[0][1]
    ementa = next(t for _, t in pars if "(LGPD)" in t)
    md = [f"# {titulo.lower().replace('lei nº', 'Lei nº', 1)} — {ementa.rstrip('.')}", ""]
    i = next(i for i, (_, t) in enumerate(pars) if t.startswith("O PRESIDENTE DA REPÚBLICA"))
    while i < len(pars):
        centro, t = pars[i]
        m = TITULO.match(t)
        if m:
            tipo, numero, nome = m.groups()
            if not nome:  # o nome veio no parágrafo seguinte (o capítulo IX e a seção I dele, por exemplo)
                i += 1
                nome = pars[i][1]
            nome = nome.strip(" ’'\"")
            md += ["", f"{'##' if tipo == 'CAPÍTULO' else '###'} {tipo} {numero} — {nome}", ""]
        else:
            md.append(t)
        i += 1
    texto = "\n".join(md).strip() + "\n"
    return re.sub(r"\n{3,}", "\n\n", texto)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    bruto = Path(sys.argv[1]).read_bytes()
    texto = converter(bruto.decode("cp1252"))  # a página do Planalto vem em Windows-1252, sem charset declarado
    SAIDA.parent.mkdir(exist_ok=True)
    SAIDA.write_text(texto, encoding="utf-8", newline="\n")
    artigos = re.findall(r"^Art\. (\d+(?:-[A-Z])?)", texto, re.M)
    print(f"html sha1 {hashlib.sha1(bruto).hexdigest()[:12]} · {len(artigos)} artigos ({artigos[0]} a {artigos[-1]}) · "
          f"{texto.count(chr(10) + '## ')} capítulos · {texto.count(chr(10) + '### ')} seções · {len(texto)} caracteres "
          f"→ {SAIDA.relative_to(AQUI)}")


if __name__ == "__main__":
    main()
