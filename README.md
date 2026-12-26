# hqaberta

Transforma uma revista em quadrinhos e uma narração pronta em vídeo narrado, no padrão "página aberta": a página aparece na largura da tela, o quadro inteiro vem antes de qualquer aproximação e a câmera só se mexe quando a fala pede.

Ele lê a revista, acha quadros e balões, liga cada fala a um quadro, planeja a câmera, monta o vídeo e confere o resultado. Não gera voz, não baixa revista, não publica nada e não chama serviço externo.

## Instalação no Windows

Precisa de Python 3.12, 3.13 ou 3.14. Rode na pasta deste repositório:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
winget install -e --id Gyan.FFmpeg
winget install -e --id UB-Mannheim.TesseractOCR
```

O Tesseract vem só com inglês. Para português e espanhol, copie `por.traineddata` e `spa.traineddata` (repositório `tessdata_fast` do projeto Tesseract) para `C:\Program Files\Tesseract-OCR\tessdata`.

Abra um terminal novo e confira:

```powershell
.venv\Scripts\python -m hqaberta verificar
```

O ambiente `.venv` é separado de propósito: nada muda nas bibliotecas dos outros projetos do computador.

Os testes rodaram no Linux, com Python 3.12 e 3.10. O código já trata as diferenças conhecidas do Windows, mas ainda não rodou lá: na primeira vez, rode também os [testes](#testes).

## Do arquivo ao vídeo

Os exemplos usam `python`; no Windows, troque por `.venv\Scripts\python`.

```powershell
python -m hqaberta novo projetos/farol --titulo "O Farol"
python -m hqaberta ler projetos/farol farol-07.pdf --revista "O Farol" --numero 7 --idioma pt
python -m hqaberta paginas projetos/farol 7
python -m hqaberta paginas projetos/farol 7 2-23 --tipo historia
python -m hqaberta fichas projetos/farol 7
```

As **fichas** são imagens das páginas com os quadros numerados e um `fichas.json` com as falas lidas. Quem olha a página (uma pessoa ou o Claude) escreve ali o que acontece em cada quadro. É essa descrição que permite ligar fala e imagem por sentido; sem ela, o programa só tem o texto dos balões.

```powershell
python -m hqaberta fichas projetos/farol --importar projetos/farol/fichas/7/fichas.json --por "Quem leu"
python -m hqaberta narracao projetos/farol --roteiro roteiro.txt --audio voz.mp3 --tempos voz.json
python -m hqaberta sugerir projetos/farol
python -m hqaberta painel projetos/farol
```

No **painel** (`http://127.0.0.1:8770`, só neste computador) ficam a tabela da decupagem, a troca de imagem, o enquadramento, a câmera, a sincronia, a aprovação por cena, a prévia de um trecho e a comparação de versões.

```powershell
python -m hqaberta montar projetos/farol
python -m hqaberta autorizar projetos/farol 7 confirmada --fundamento "Licença, contrato ou obra em domínio público"
python -m hqaberta montar projetos/farol --final
```

`montar` sem `--final` gera uma prévia em meia resolução. `--tecnica` põe embaixo a fala, a origem e o movimento, e aceita cenas ainda sem imagem.

Para vídeo vertical, crie o projeto com `--vertical`.

## Vários agentes no mesmo vídeo

A **esteira** divide o vídeo em frentes, diz o que pode começar agora sem ninguém esperar à toa e entrega o pedido pronto de cada agente. Ela só passa pelas aprovações quando uma pessoa aprova.

```powershell
python -m hqaberta esteira novo videos/010-farol --receita receita.json --lista revista=7,8
python -m hqaberta esteira abrir videos/010-farol
```

Comandos, receita e uso com o Claude Code em [docs/esteira.md](docs/esteira.md).

## O que o programa garante

- **Só a revista certa.** Quadro de edição que não está no projeto é recusado. Com `novo --edicoes 7 8`, a lista fica fechada: outra revista nem é lida por engano.
- **Nada de surpresa estragada.** Quadro que revela algo fica coberto até a fala dele, mesmo aparecendo ao fundo.
- **Câmera com motivo.** Sem palavra ou ponto que justifique, ela fica parada. Aproximação mostra pelo menos 60% do que cabia no quadro inteiro.
- **Balão inteiro.** A câmera desvia para não cortar balão do quadro em foco, no caminho e na chegada. Quando não há como, a conferência avisa.
- **Três segundos no mínimo** por imagem, ou a versão final não sai.
- **Nada pronto é sobrescrito.** Cada montagem é uma versão nova, e cada mudança do projeto guarda a anterior.
- **Trocar uma imagem refaz só aquele trecho.** O resto vem do cache.
- **Uma montagem por vez** no computador, inclusive se outro programa estiver usando o ffmpeg.
- **Final só com tudo no lugar.** Cena sem imagem ou tempo estimado impede a versão final. Edição sem autorização registrada impede a aprovação do vídeo no painel.

A conferência automática não aprova nada. Ela aponta problemas; a aprovação é de quem assiste.

## O que ele não faz

- Não mistura efeitos sonoros nem trilha. O campo `efeito_sonoro` só registra a intenção.
- Não traduz balões nem redesenha a arte.
- Não decide sozinho a correspondência de sentido. A sugestão automática sempre pede conferência.
- Não garante o recorte de páginas muito livres. As duvidosas saem marcadas para conferir (medições em [docs/leitura.md](docs/leitura.md)).

## Pastas

| Caminho | O que tem |
|---|---|
| `hqaberta/leitura/` | Abre PDF, CBZ, CBR e pastas; acha quadros, balões e texto |
| `hqaberta/biblioteca.py` | Índice pesquisável das revistas (SQLite) |
| `hqaberta/tempo.py` | Tempo de cada palavra da narração |
| `hqaberta/decupagem.py` | O plano: uma cena por fala, com origem e motivo |
| `hqaberta/camera.py` | Direção de câmera |
| `hqaberta/exportar.py` | Lista de escolhas vira plano de câmera para outro motor de vídeo |
| `hqaberta/render.py` | Montagem com ffmpeg |
| `hqaberta/conferencia.py` | Conferência do plano e do arquivo pronto |
| `hqaberta/painel/` | Painel local |
| `hqaberta/esteira.py` | As frentes do vídeo divididas entre vários agentes |
| `projetos/` | Projetos, revistas, áudios e vídeos. Fica fora do Git |

O formato do `projeto.json`, as regras da câmera e as origens de tempo estão em [docs/decupagem.md](docs/decupagem.md).

## Testes

```powershell
python -m pip install -r requirements-testes.txt
python -m pytest
```

Toda a arte usada nos testes é desenhada pelo próprio código.
