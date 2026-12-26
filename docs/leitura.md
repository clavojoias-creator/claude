# Leitura da revista

O que entra: PDF, CBZ, CBR, pasta de imagens ou uma imagem só (PNG, JPG, JPEG, WEBP, TIFF). O que sai: páginas nos bytes originais (ou em PNG, quando há tarja a tirar), quadros em ordem de leitura, balões, recordatórios e o texto de cada um, tudo num índice pesquisável.

## Passos

1. **Página.** Quando o PDF guarda a página como uma imagem inteira, o programa extrai essa imagem sem recomprimir. Só desenha a página quando ela tem texto ou desenho vetorial por cima.
2. **Tarjas.** Conversor de PDF costuma encaixar a revista numa folha A4 e completar com branco dos lados. Quando a edição inteira mostra a mesma tarja, ela sai; a margem da própria revista fica, e o arquivo original não é tocado. `ler --sem-aparar` desliga isso.
3. **Texto.** Dois leitores trabalham juntos (motivo abaixo).
4. **Quadros.** O detector procura as sarjetas, na cor e na irregularidade de cada página, e divide a página até não achar mais corte. Quadro fechado por moldura é achado mesmo sem sarjeta. O texto participa: um corte que passaria no meio de uma fala é recusado.
5. **Balões.** A região cresce a partir do texto lido até o contorno do balão.
6. **Conferência.** Página em que o recorte parece duvidoso sai marcada para alguém olhar.

As coordenadas vão de 0 a 1, então valem para qualquer resolução. Cada quadro tem um endereço fixo, como `7/p004/q2`: edição 7, página 4 do arquivo, quadro 2.

Numeração do arquivo e numeração impressa são campos separados. A impressa é informada por quem confere, com `paginas --impressa-desconto`.

## Medições

Feitas em revistas de licença aberta, que não estão neste repositório.

### Quadros

*Revista difícil*: 23 páginas e 143 quadros de uma revista americana com quadros sobrepostos, sem moldura e inclinados, comparados com um gabarito feito à mão. O detector foi ajustado olhando para ela, então o número é otimista para revistas parecidas.

| Versão | F1 (sobreposição ≥ 0,5) | F1 (≥ 0,75) | F1 (≥ 0,9) | Precisão / cobertura |
|---|---|---|---|---|
| Primeira | 0,743 | 0,602 | 0,468 | 0,794 / 0,699 |
| Sarjeta medida por página | 0,788 | 0,654 | 0,528 | 0,841 / 0,741 |
| Final, com o texto | 0,794 | 0,652 | 0,554 | 0,855 / 0,741 |

Só 6 das 23 páginas saíram perfeitas. As 17 com erro saíram todas marcadas para conferir, e 4 das 6 certas também.

*Revista comum*: 54 páginas que o detector nunca tinha visto, conferidas pela contagem de quadros. Acertou a contagem em 48 páginas e achou 256 de 264 quadros. As 6 páginas erradas foram marcadas. Outras 26, certas, também foram.

**Na prática:** o recorte automático adianta o trabalho, mas toda página marcada precisa de um olhar. O aviso erra para o lado seguro: nas duas revistas, nenhuma página errada passou sem marca.

O critério de aceitar um corte foi ajustado com 887 cortes rotulados. Linha inclinada comum do desenho é o engano mais frequente, por isso corte inclinado só vale por sarjeta limpa.

### Texto

Revista em português, 39 textos:

| Leitor | Erro por letra | Textos achados |
|---|---|---|
| Tesseract | 4,2% | 36 de 39 |
| RapidOCR (modelos do PaddleOCR em ONNX) | 10,5% | 39 de 39 |
| **Os dois juntos** | **2,5%** | **39 de 39** |

Na revista difícil em inglês, com 64 textos, o Tesseract sozinho errou 89,4% das letras; o RapidOCR, 19,7%; os dois juntos, 19,6%, achando 62 dos 64 textos.

O RapidOCR acha o texto mesmo sobre arte escura, mas não conhece ã, ç e õ. O Tesseract acentua bem, mas confunde textura com letra. Por isso um localiza, os dois leem, e o Tesseract só vale quando as letras concordam.

O PaddleOCR completo não foi testado: o ambiente em que isto foi feito não alcançava o servidor de onde ele baixa os modelos.

### Balões

256 regiões de texto da revista difícil, com sobreposição mínima de 0,5: 98% dos balões de fala, 97% dos recordatórios, 74% das telas de código e 75% dos textos formais. No total, 92,6%.

### Tempo

Num computador de 4 núcleos sem placa de vídeo, uma edição de 9 páginas leva de 32 a 45 segundos na primeira leitura e cerca de 1 segundo nas seguintes.

## O que muda se o detector mudar

`VERSAO_DA_LEITURA`, em `biblioteca.py`, controla isso. Quando sobe, a edição é relida na próxima importação. A descrição de um quadro continua valendo se ele ficou no mesmo lugar.
