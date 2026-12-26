# Decupagem, câmera e montagem

## O projeto

Tudo fica em `projeto.json`, legível e editável. As mudanças feitas pelo painel ou pelos comandos guardam a versão anterior em `versoes/`.

| Campo | O que é |
|---|---|
| `edicoes` | Únicas edições aceitas. Quadro de fora é erro |
| `narracao` | Palavras com início, fim e confiança, e de onde vieram os tempos |
| `video` | Largura, altura, quadros por segundo e limites de aproximação |
| `cenas` | Uma por fala, em ordem, sem buraco e sem sobreposição |
| `situacao` | `rascunho` ou `aprovado` |
| `extra` | Campos de outros sistemas, guardados sem mexer |

### Uma cena

| Grupo | Campos |
|---|---|
| Narração | `id`, `palavras` (de, até), `narracao`, `palavra_gatilho`, `inicio`, `termino`, `duracao`, `ajuste_inicio` |
| Origem | `quadro`, `arco`, `revista`, `edicao`, `pagina_arquivo`, `pagina_impressa`, `numero_quadro`, `ordem_leitura`, `arquivo_imagem`, `origem`, `disponibilidade`, `necessidade` |
| O que se vê | `descricao`, `personagens`, `acontecimento`, `emocao` |
| Câmera | `caixa_quadro`, `regiao_interesse`, `palavra_movimento`, `movimento`, `movimento_pedido`, `justificativa`, `curva`, `enquadramento_inicial`, `enquadramento_final`, `ajuste_manual`, `revelacao`, `transicao`, `efeito_sonoro` |
| Conferência | `confianca`, `revisao_humana`, `motivos`, `situacao`, `comentario`, `extra` |

Caixas são `[x, y, largura, altura]` de 0 a 1 na página. Enquadramentos são `[centro x, centro y, largura visível]`: 1,0 mostra a página inteira na largura, e menos que isso é mais perto.

Os tempos de cada cena são sempre calculados a partir das palavras. Quando o áudio muda e o texto não, as imagens ficam e só os tempos andam.

### Trazer escolhas de fora

Quem leu a revista pode entregar a correspondência pronta. `sugerir --escolhas escolhas.json --por "Quem escolheu"` aplica:

```json
[
  {"cena": "c004", "quadro": "7/p003/q2", "movimento": "aproximar", "regiao_interesse": [0.6, 0.4, 0.1, 0.1],
   "palavra_movimento": "chave", "justificativa": "A fala chega na chave", "confianca": 0.9},
  {"cena": "c005", "necessidade": "A porta do farol aberta", "origem": "O Farol #8, começo", "movimento": "revelar"}
]
```

Item sem `quadro` registra uma pendência: o que a imagem precisa mostrar e onde procurar. Outro motor de vídeo pode ler o mesmo `projeto.json`, que já sai com tempos e enquadramentos resolvidos.

### Mandar os planos para outro motor

Quem já tem um motor de vídeo pode usar só o índice das revistas e o enquadramento. A lista tem uma imagem por linha, na ordem do vídeo:

```
# fala  palavra_que_chama  edição:página:quadros  [opções]
1  um_navio   7:1:1
1  porto      7:1:1    @.05-.2
2  sino       7:1:2    desce
3  ninguém    7:2:4    solto
```

```powershell
python -m hqaberta planos projetos/farol lista.txt --tempos tempos.json --saida planos.json
```

`tempos.json` traz os segundos de cada palavra: `{"falas": [{"palavras": [["um", 0.0, 0.2], ...]}, ...], "total": 60.5}`. A página é o número impresso, `capa` ou `p007` (posição no arquivo). Um `_` na palavra vale por espaço.

| Opção | O que faz |
|---|---|
| `desce`, `sobe`, `fica` | Manda no movimento. Sem ela, o quadro que cabe ganha uma aproximação lenta e o que não cabe é percorrido |
| `@.2-.6` | Só essa faixa da altura da página interessa |
| `solto` | Mostra só o quadro: guarda uma surpresa ou separa duas cenas da mesma página |
| `corta` | Troca de imagem mesmo que o quadro seja vizinho do anterior |
| `apoio` | Marca imagem da mesma história, mas de outro momento |

Cada plano sai com fala, palavra, segundo de entrada, duração, origem, janelas de início e fim e altura da legenda. O quadro citado aparece inteiro quando cabe, a borda da tela desvia dos balões, a legenda cai onde não cobre texto e a câmera desce no máximo 5,5% da página por segundo. Dois quadros vizinhos viram uma câmera só. No fim, o comando avisa o que merece um olhar: imagem com menos de 2 s, balão cortado, imagem repetida pela terceira vez.

## Tempos da narração

Do mais confiável para o menos:

1. JSON do ElevenLabs com tempo por caractere (`with-timestamps`).
2. Alinhamento forçado (ElevenLabs, WhisperX).
3. Transcrição com tempo por palavra (Whisper, faster-whisper).
4. Legenda SRT ou VTT: só o começo e o fim de cada bloco são reais.
5. Só o áudio e o roteiro: a pontuação é encaixada nas pausas da voz. Precisão de frase, não de palavra.
6. Só o roteiro: estimativa. Serve para planejar e é recusada na montagem final.

O texto que vale é sempre o do roteiro. Se a transcrição ouviu diferente, o tempo é aproveitado e a palavra continua a do roteiro. A imagem troca 0,12 s antes da palavra, para o olho chegar junto com o som.

## Câmera

- A página fica aberta na largura da tela sempre que dá. O quadro ativo fica claro e os vizinhos, escurecidos.
- O quadro aparece inteiro por cerca de 1 segundo antes de qualquer aproximação.
- Aproximar pede um ponto e uma palavra. A chegada acontece quando a palavra é dita.
- A aproximação nunca mostra menos de 60% do que cabia no quadro inteiro. Se o ganho for pequeno, a câmera fica parada.
- Imagem ampliada mais de 2,6× é recusada. Acima de 1,8× sai um aviso: começa a perder nitidez.
- O movimento usa uma curva que parte e chega com velocidade e aceleração zero. Se não houver tempo, ele encolhe; nunca acelera.
- Entre quadros da mesma página a câmera desliza e a emenda é contínua. Página nova entra com corte, fusão, deslizamento ou escurecimento.
- Quadro com `revelacao` fica coberto até a cena dele.
- Cena aprovada ou ajustada à mão mantém o enquadramento, mesmo que as vizinhas mudem.

Movimentos: `parado`, `aproximar`, `afastar`, `pan_horizontal`, `pan_vertical`, `diagonal`, `entre_personagens`, `revelar`.

## Montagem

Cada cena vira um segmento guardado pelo conteúdo. Mudar uma cena refaz esse segmento e, quando a emenda depende dele, o vizinho. O resto é reaproveitado.

A narração é levada a −14 LUFS com um único ganho, sem comprimir a voz. A cor sai em BT.709.

## Conferência

**Erro impede a montagem final**, menos a falta de autorização, que impede a aprovação do vídeo no painel. **Aviso pede um olhar.**

| Onde | Erros | Avisos |
|---|---|---|
| Imagem | sem imagem, de outra revista, de página de anúncio ou crédito, arquivo ausente ou alterado, cena reprovada | pouca correspondência com a fala, repetida, quase igual a outra, recorte não conferido |
| Tempo | menos de 3 s na tela, buraco no texto | tempos estimados, sem áudio, cena não conferida |
| Câmera | quadro não aparece inteiro, perto demais, rápida demais, tranco, borrada, rosto cortado, segredo mostrado antes | balão cortado, terceiro movimento igual seguido, movimento sem motivo ou encurtado, ampliação acima de 1,8× |
| Arquivo | duração, velocidade, tela preta, erro de decodificação, sem som, som e imagem com durações diferentes, imagem diferente do plano | imagem parada, silêncio que a narração não tem, volume, pico, formato de cor |

O que alguém pediu ou ajustou à mão vira aviso em vez de erro: a decisão é da pessoa.

A última checagem do arquivo compara um fotograma de cada cena com o plano. É ela que pega imagem trocada, esticada ou fora do lugar. Junto do vídeo sai uma folha com três instantes de cada cena, para olhar de uma vez.
