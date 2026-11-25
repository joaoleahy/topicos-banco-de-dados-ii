# Teórica 5 — Analyzing Multi-Head Self-Attention (Voita et al., ACL 2019)

Síntese do artigo *Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned*, de Elena Voita, David Talbot, Fedor Moiseev, Rico Sennrich e Ivan Titov, publicado na ACL 2019 (pp. 5797–5808).

Equipe: João Victor, Lucas Rapozo e Antoniel Magalhães.

- [main.pdf](main.pdf): slides compilados, com título original em inglês e conteúdo em português.
- [main.tex](main.tex): fonte LaTeX/Beamer.
- [roteiro.md](roteiro.md): falas para 10 minutos, divisão entre integrantes, âncoras e preparação para perguntas.
- `beamerthemeDCC.sty` e `imgs/dcc.png`: tema e símbolo preservados das apresentações anteriores.

São 10 slides para a fala, incluindo a capa, e um slide de referência para consulta. A numeração do tema exclui a capa.

## Compilação

Nesta pasta, copie os arquivos `beamerthemeDCC.sty` e `imgs/dcc.png` da apresentação anterior e execute `tectonic main.tex` ou `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex`.

## Fonte

- [Artigo (ACL Anthology — P19-1580)](https://aclanthology.org/P19-1580/)
- [Código oficial (GitHub)](https://github.com/lena-voita/the-story-of-heads)