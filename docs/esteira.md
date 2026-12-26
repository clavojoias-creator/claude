# Esteira: vários agentes no mesmo vídeo

Um vídeo tem frentes que não precisam esperar umas pelas outras: enquanto alguém traduz os balões da edição 7, outro lê a 8 e um terceiro faz a capa. A esteira sabe o que depende do quê e responde, a qualquer momento, **o que dá para começar agora**.

Ela não escreve, não desenha e não chama serviço nenhum. Ela organiza, confere se a entrega existe e guarda o andamento em `esteira.json`, na pasta do vídeo. Se o computador desligar, nada se perde.

## Uso

```powershell
python -m hqaberta esteira novo videos/010-farol --receita receita.json --lista revista=7,8
python -m hqaberta esteira ver videos/010-farol
python -m hqaberta esteira abrir videos/010-farol
python -m hqaberta esteira terminar videos/010-farol leitura:7
```

| Comando | O que faz |
|---|---|
| `novo PASTA --receita X` | Cria o andamento. `--lista revista=7,8` diz os itens, `--raiz` a pasta de onde partem os caminhos, `--sem FRENTE` tira uma frente, `--tempos-de PASTA` aprende os tempos de um vídeo já feito |
| `ver` | Tudo: andando, travado, livre, esperando a pessoa, na fila e pronto |
| `agora` | Só o que dá para começar já |
| `abrir` | Marca todos os agentes livres como começados e entrega o pedido completo de cada um |
| `pedido FRENTE` | O texto do pedido, sem marcar nada |
| `terminar FRENTE` | Confere a entrega e fecha. Recusa se o arquivo não existe, está vazio ou não passa na prova |
| `aprovar FRENTE --disse "..."` | Registra a aprovação da pessoa, com as palavras dela |
| `refazer FRENTE --motivo "..."` | Devolve para a fila, junto com tudo o que foi feito em cima dela, aprovações incluídas |
| `travar`, `dispensar` | Marca que parou, ou que não entra neste vídeo |
| `rodar [--vigiar MINUTOS]` | Roda os programas: os leves juntos, um pesado por vez no computador |
| `retomar` | Depois de uma queda, devolve à fila o que estava pela metade |
| `prever [--agentes N]` | Simula o relógio com o que falta |
| `tempos` | Quanto cada frente levou |

O andamento também sai em `esteira.html`, uma página que se atualiza sozinha.

## Com o Claude Code

Quem coordena é uma sessão só. Ela repete três passos:

1. `rodar --vigiar 240` em segundo plano, para os programas começarem assim que forem liberados.
2. `abrir`, e um agente para cada pedido, **todos na mesma mensagem**, para trabalharem ao mesmo tempo.
3. Cada vez que um agente entrega: olhar o que ele fez, `terminar` e `abrir` de novo.

O ciclo para sozinho nas frentes da pessoa.

## Receita

Um JSON com as frentes. `para_cada` repete a frente para cada item da lista, e `{nome}` é trocado pelo valor.

```json
{
  "agentes": 6,
  "listas": {"lingua": ["pt", "es"]},
  "limites": ["Não publica nada."],
  "relatorio": "Responda em até dez linhas: o que ficou pronto, o que falta.",
  "frentes": [
    {"id": "leitura", "titulo": "Ler a edição {revista}", "quem": "leitor", "para_cada": "revista", "minutos": 8,
     "escreve": ["leitura/{revista}.md"], "confere": ["leitura/{revista}.md"],
     "pedido": "Leia a edição {revista} quadro a quadro e descreva o que acontece."},
    {"id": "texto", "titulo": "Escrever a narração", "quem": "roteirista", "depois_de": ["leitura"], "minutos": 20,
     "escreve": ["roteiro.txt"], "confere": ["roteiro.txt"]},
    {"id": "aprovar-texto", "titulo": "Ler e aprovar o texto", "quem": "pessoa", "depois_de": ["texto"], "minutos": 10},
    {"id": "montagem", "titulo": "Montar em {lingua}", "quem": "programa", "para_cada": "lingua", "pesada": true,
     "depois_de": ["aprovar-texto"], "minutos": 30,
     "comando": ["{python}", "-m", "hqaberta", "montar", "{pasta}/{lingua}"], "confere": ["{lingua}/versoes/*.mp4"]}
  ]
}
```

| Campo | O que é |
|---|---|
| `quem` | Nome do agente, `programa` (roda `comando`), `coordenador` (quem abre os agentes faz) ou `pessoa` (só aprova) |
| `depois_de` | `leitura` espera todas; `leitura:{revista}`, só a do mesmo item; `baloes:{lingua}-*`, as que combinarem, se houver |
| `le`, `escreve` | Vão no pedido. Duas frentes que podem andar juntas não podem escrever no mesmo lugar: a receita é recusada |
| `confere` | O que precisa existir, com conteúdo, para a frente valer como pronta. Aceita `*` |
| `prova` | Comando que confere a entrega; código diferente de zero recusa |
| `pesada` | Vídeo, voz, ampliação: uma por vez no computador, mesmo com dois vídeos em andamento na mesma raiz |
| `minutos` | Duração esperada, para a previsão e para decidir quem vai na frente |
| `limites`, `relatorio` | Entram em todos os pedidos |
| `agentes`, `pesadas` | Quantos ao mesmo tempo. Sem isso: 6 e 1 |

Já vêm prontos `{pasta}`, `{video}` (nome da pasta), `{numero}` (os algarismos do começo do nome), `{raiz}`, `{python}` e `{item}`. Chave de verdade se escreve dobrada: `{{` e `}}`.

## O que ela garante

- **Ninguém pisa no outro.** A receita só é aceita se cada pasta tiver um dono por vez, e o pedido diz a cada agente onde os outros estão mexendo.
- **"Pronto" é arquivo na pasta.** Se o agente diz que fez e nada mudou, sai um aviso.
- **Aprovação é da pessoa.** Não se termina, não se dispensa e cai sozinha se o que foi aprovado mudar.
- **A falha fica no lugar dela.** Trava aquela frente, com o motivo, e as outras seguem.
- **O arquivo anda sozinho.** `hqaberta/esteira.py` usa só a biblioteca padrão: pode ser copiado para outro projeto e rodado com `python esteira.py`.
