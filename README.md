# placas-ocr

**Reconhecimento automático de placas (ALPR) de veículos brasileiros** — uma prova de conceito em Python, de ponta a ponta: de um vídeo ou câmera ao vivo até a placa confirmada, com um painel web para você ver tudo acontecendo.

Pipeline: **captura → detecção (YOLO) → OCR → validação → votação entre frames → (opcional) consulta ao DataHub**.

<!-- Coloque um screenshot do painel aqui depois do primeiro `git push`:
![Painel](docs/painel.png) -->

```
┌──────────┐   ┌───────────┐   ┌─────────┐   ┌───────────┐   ┌──────────┐
│ captura  │──▶│ detecção  │──▶│   OCR   │──▶│ validação │──▶│ votação  │──▶ placa
│ file/HLS │   │  (YOLO)   │   │(placas) │   │  (regex)  │   │(N frames)│    confirmada
└──────────┘   └───────────┘   └─────────┘   └───────────┘   └──────────┘
```

> ⚠️ **Projeto de estudo.** É uma PoC para entender e demonstrar o pipeline de ALPR, não um produto de vigilância. Placa é **dado pessoal** — leia a seção [Privacidade e LGPD](#privacidade-e-lgpd-) antes de usar com dados reais.

---

## Destaques

- **Pipeline modular e legível** — cada etapa (captura, detecção, OCR, validação, votação) é um módulo isolado em `app/`, fácil de ler e trocar.
- **Painel web, sem terminal** — escolha a fonte, clique em *Iniciar* e veja o vídeo com as bounding boxes ao vivo + a lista de placas confirmadas. `python -m web.server` e pronto.
- **Câmeras públicas (HLS) prontas pra usar** — o painel sabe extrair o stream real por trás do `blob:` de sites de câmera, injeta `Referer`/`Origin` e **acha sozinho a variante viva do stream** (`/0/`, `/1/`...).
- **Placa dos dois formatos** — regex do padrão antigo (`AAA1234`) e do **Mercosul** (`AAA1A23`).
- **Votação entre frames** — não confia numa leitura só: confirma a placa quando a mesma leitura aparece em N frames, reduzindo o erro do OCR.
- **Validação opcional no [DataHub](https://datahub.falcon-server.com.br)** — para placa **confirmada**, consulta a API do DataHub e diz se o veículo existe, com marca/modelo/ano/cor (e sinaliza indício de roubo). Tudo funciona sem isso.
- **Privacidade por padrão** — processa e descarta; nada é salvo a menos que você ligue explicitamente.

---

## Como funciona (o pipeline)

| Etapa | Módulo | O que faz |
|---|---|---|
| **Captura** | [`app/capture.py`](app/capture.py) | Lê frames de arquivo, RTSP ou HLS. Amostra no fps alvo, reconecta se o stream cair, injeta headers HTTP no FFmpeg e resolve a variante HLS viva. |
| **Detecção** | [`app/detection.py`](app/detection.py) | Ultralytics YOLO localiza a *região da placa* no frame e recorta. |
| **OCR** | [`app/ocr.py`](app/ocr.py) | `fast-plate-ocr` (padrão) ou PaddleOCR lê o texto da placa recortada. |
| **Validação** | [`app/validation.py`](app/validation.py) | Regex do padrão antigo + Mercosul; descarta leitura que não é placa. |
| **Votação** | [`app/tracking.py`](app/tracking.py) + [`web/runner.py`](web/runner.py) | Acumula leituras e confirma a placa quando a mais frequente atinge `min_votes`. |
| **Saída** | [`app/output.py`](app/output.py) | Console por padrão; JSONL opcional. No painel: lista, histórico e frame salvo. |

Sobre a votação: o tracking casa veículos entre frames por **IoU** das bounding boxes, mas quando o carro anda rápido o mesmo veículo vira *tracks* diferentes. Por isso a confirmação é **global por placa** (conta votos da mesma leitura em qualquer track) e dispara em `voting.min_votes` (padrão **2**), usando sempre a leitura mais frequente.

---

## Instalação

Requer **Python 3.11+** e **ffmpeg** no PATH (o OpenCV usa o backend FFmpeg para RTSP/HLS).

```bash
# ffmpeg
#   Windows (winget):  winget install Gyan.FFmpeg
#   Ubuntu/Debian   :  sudo apt install ffmpeg
#   macOS (brew)    :  brew install ffmpeg

python -m venv .venv
# Windows:   .venv\Scripts\activate
# Linux/mac: source .venv/bin/activate

pip install -r requirements.txt
```

> A primeira execução do `fast-plate-ocr` baixa o modelo de OCR (ONNX) sozinho.
> O **modelo YOLO de placa** você precisa fornecer — veja abaixo.

### Modelo YOLO de detecção

A detecção usa um modelo `.pt` treinado para achar a região da placa. Atalho para um modelo pronto (Apache-2.0):

```bash
python tools/download_model.py      # -> models/placa_yolo.pt
```

Para produção, treine com dados brasileiros. **Roboflow Universe** tem vários datasets públicos de placa BR (busque *"brazilian license plate"*, *"placa mercosul"*):

```bash
yolo detect train model=yolo11n.pt data=dataset/data.yaml imgsz=640 epochs=100
# copie runs/detect/train/weights/best.pt -> models/placa_yolo.pt
```

A *detecção* é geométrica e já funciona em placa BR; o *OCR* (`fast-plate-ocr`) é que cobre o alfabeto Mercosul.

---

## Uso rápido

### Painel web (recomendado) 🖥️

```bash
python -m web.server            # http://127.0.0.1:5000
```

No navegador: escolha a fonte, ajuste a config, clique **Iniciar**. Você vê o vídeo com as detecções ao vivo + as placas confirmadas. Há dois modos:

- **Demo** — visão clássica, sem YOLO/OCR (só pra ver a captura girar).
- **Completo** — YOLO + OCR de verdade (precisa de `models/placa_yolo.pt`).

### Linha de comando

```bash
# gera um vídeo sintético de teste
python tools/make_sample.py          # samples/exemplo.mp4

# só a detecção (desenha as bounding boxes)
python main.py --detect-only --show

# pipeline completo sobre um arquivo
python main.py --source-type file --source samples/exemplo.mp4 --show
```

Fonte configurável em `config.yaml` (`file` / `rtsp` / `hls`). Streams reconectam sozinhos.

---

## Câmeras públicas (HLS)

Muitos sites de câmera pública tocam o vídeo com `<video src="blob:...">`. O `blob:` **não** é a URL do stream — é um objeto do navegador. A URL real (um `.m3u8`) fica escondida e o servidor costuma exigir `Referer`/`Origin`. Para extrair:

1. Abra a página da câmera → **F12 → aba Rede/Network** → filtre por `m3u8`.
2. Clique na câmera e copie a URL `.m3u8` (inclui o token, ex.: `?tkn=...`).
3. Copie também os headers **Referer** e **Origin** daquela requisição.
4. No painel: tipo **HLS**, cole a URL e os headers, **Testar conexão**, **Iniciar**.

> O painel **resolve a variante do stream automaticamente**: a URL vem como `.../hls/<câmera>/<n>/index.m3u8`, e esse índice `<n>` (`0`, `1`, ...) muda por câmera e com o tempo. O código testa as variantes e usa a que responder, então você não precisa acertar o número na mão.

**Limitações:** câmeras **WebRTC/MSE** (não HLS) o ffmpeg não abre por esse caminho. E a câmera precisa ser **adequada para ALPR**: câmeras panorâmicas de cruzamento mostram a placa com pouquíssimos pixels — o YOLO acha a região, mas o OCR não tem resolução pra ler. Para ler placa de verdade, a câmera tem que estar apontada pra via num ângulo fechado (regra prática: caractere ≥ ~20 px de altura). O código funciona; o limite é óptico.

> 🌙 **À noite cai muito.** Câmeras públicas comuns não têm infravermelho nem iluminação dedicada à via, então à noite a placa aparece estourada pelo farol ou escura demais — o OCR acerta pouco. ALPR noturno de verdade usa câmera com IR e *shutter* curto apontada pra placa. Para demonstrar o pipeline, prefira testar de dia (ou com um vídeo de trânsito bem iluminado).

---

## Integração com o DataHub (opcional)

Quando uma placa é **confirmada**, o painel pode consultá-la na API do [Falcon DataHub](https://datahub.falcon-server.com.br) para dizer se o veículo existe e enriquecer com marca, modelo, ano, cor e indício de roubo.

```bash
cp .env.example .env
# edite DATAHUB_TOKEN com sua chave de API (fdx_...), permissão data:read
```

Ou cole o token direto no painel (bloco **DataHub**). Pontos importantes:

- A consulta acontece **só na confirmação da placa** — nunca a cada leitura, para não estourar a cota da API.
- Sem token, o painel funciona normalmente; só não valida/enriquece a placa.
- O cliente embutido está em [`app/datahub.py`](app/datahub.py). Para integrar o DataHub no seu próprio projeto Python, use o **[falcon-datahub-sdk](https://pypi.org/project/falcon-datahub-sdk/)** (`pip install falcon-datahub-sdk`), que cobre placa, CNPJ, CEP, FIPE, ações e mais.

---

## Privacidade e LGPD ⚠️

Placa de veículo é **dado pessoal** — identifica o titular via base de registro. Guardar leituras cria, na prática, um **banco de rastreamento de deslocamento**, um dado sensível que exige **base legal, finalidade, retenção definida e acesso controlado**.

Por isso este projeto é **privado por padrão**:

- O pipeline **processa e descarta**: imprime a placa e segue adiante, sem salvar nada.
- A persistência é **opt-in** (`--persist` / `output.persist: true`) e grava um JSONL.
- No painel, o **histórico** e o **frame do veículo** só são gravados para placas **confirmadas no DataHub**, em `output/` — que está no `.gitignore` para nunca ir para o repositório.
- Nenhum token, dado de câmera ou leitura real deve ser commitado. O `.gitignore` cobre `.env`, `output/`, modelos e samples.

Se for usar isto além de estudo, trate as leituras como o que são: dados pessoais sob a LGPD.

---

## Estrutura

```
placas-ocr/
├── main.py                 # entrypoint CLI + flags
├── config.yaml             # toda a configuração
├── app/
│   ├── capture.py          # captura (file/rtsp/hls, variante HLS, reconexão)
│   ├── detection.py        # detecção YOLO
│   ├── ocr.py              # OCR (fast-plate-ocr | paddle)
│   ├── validation.py       # regex placa antiga + Mercosul
│   ├── tracking.py         # tracking por IoU + votação
│   ├── datahub.py          # cliente da API do DataHub (opcional)
│   ├── output.py           # saída (console; JSONL opt-in)
│   └── pipeline.py         # orquestra tudo
├── web/
│   ├── server.py           # painel Flask + API
│   ├── runner.py           # roda o pipeline em thread
│   └── static/index.html   # página única do painel
├── tools/                  # download do modelo, gerador de vídeo de teste
├── tests/                  # pytest (validação, IoU, votação, captura)
├── models/                 # modelo YOLO .pt (não versionado)
├── samples/                # vídeos de teste (não versionado)
└── output/                 # histórico/frames (não versionado — LGPD)
```

---

## Testes

```bash
pip install pytest
pytest
```

Cobrem validação (regex), normalização, IoU, votação e a captura sobre um `.mp4` sintético — sem depender de modelo YOLO nem de stream ao vivo.

---

## Stack

[OpenCV](https://opencv.org/) · [Ultralytics YOLO](https://docs.ultralytics.com/) · [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) · [Flask](https://flask.palletsprojects.com/) · ffmpeg

## Licença

[MIT](LICENSE) — use, modifique e distribua à vontade. Sem garantia; o uso responsável dos dados é de quem roda.
