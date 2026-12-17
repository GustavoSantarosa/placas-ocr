# placas-ocr — PoC de ALPR (placas brasileiras)

Prova de conceito de reconhecimento automático de placas (ALPR) em Python 3.11+.
Pipeline: **captura → detecção (YOLO) → OCR → validação → votação entre frames**.

Por padrão **processa e descarta**: imprime no console a placa confirmada e não salva
imagem nem monta banco de dados. Persistência é opt-in (ver seção LGPD).

---

## Estrutura

```
placas-ocr/
├── main.py                 # entrypoint + flags
├── config.yaml             # toda a configuração
├── requirements.txt
├── app/
│   ├── config.py           # carga/validação do config
│   ├── capture.py          # CAPTURA  (file / rtsp / hls, amostragem, reconexão)
│   ├── detection.py        # DETECÇÃO (Ultralytics YOLO -> recorte da placa)
│   ├── ocr.py              # OCR      (fast-plate-ocr | paddle) + normalização
│   ├── validation.py       # VALIDAÇÃO (regex padrão antigo + Mercosul)
│   ├── tracking.py         # VOTAÇÃO  (tracking por IoU + voto por track)
│   ├── output.py           # SAÍDA    (console; JSONL opcional)
│   ├── draw.py             # bounding boxes / janela de debug
│   ├── pipeline.py         # orquestra tudo
│   └── testdata.py         # gera .mp4 sintético p/ teste
├── web/                    # painel web (Flask)
│   ├── server.py           # servidor + streaming MJPEG + API
│   ├── runner.py           # roda o pipeline em thread, expõe frame/placas
│   └── static/index.html   # página única (controles + vídeo + lista)
├── tools/make_sample.py    # gera samples/exemplo.mp4
├── tests/                  # pytest (validação, IoU, votação, captura)
├── models/                 # modelo YOLO .pt (não versionado)
├── samples/                # vídeos de teste (não versionado)
└── output/                 # JSONL de saída (não versionado)
```

---

## Instalação

Requer **Python 3.11+** e **ffmpeg** no PATH (o OpenCV usa o backend FFmpeg para
RTSP/HLS).

```bash
# ffmpeg
#   Windows (winget):  winget install Gyan.FFmpeg
#   Windows (choco) :  choco install ffmpeg
#   Ubuntu/Debian   :  sudo apt install ffmpeg
#   macOS (brew)    :  brew install ffmpeg

python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/mac: source .venv/bin/activate

pip install -r requirements.txt
```

> A primeira execução do `fast-plate-ocr` baixa o modelo de OCR (ONNX) automaticamente.
> O **modelo YOLO de placa** você precisa fornecer (próxima seção).

---

## Modelo YOLO de detecção da placa

A detecção usa **Ultralytics YOLO** (yolov8/yolo11) com um modelo `.pt` treinado para
localizar a *região da placa* no frame. Aponte o caminho em `detection.model_path`.

**Atalho** — baixa um modelo pronto (Apache-2.0, fine-tune no dataset Keremberke):

```bash
python tools/download_model.py      # -> models/placa_yolo.pt
```
A *detecção* da placa é geométrica e funciona em placa BR; o *OCR* (fast-plate-ocr)
é que cobre o alfabeto Mercosul. Para produção, treine com dados BR (abaixo).

Onde conseguir um:

- **Roboflow Universe** — há vários datasets de placas brasileiras públicos; busque por
  *"brazilian license plate"*, *"placa mercosul"*, *"placa veicular"*. O Roboflow exporta
  no formato YOLO e permite treinar/baixar pesos.
- **Treinar o seu** (recomendado p/ produção), a partir de um dataset do Roboflow:

  ```bash
  yolo detect train model=yolo11n.pt data=dataset/data.yaml imgsz=640 epochs=100
  # pesos finais em runs/detect/train/weights/best.pt -> copie para models/placa_yolo.pt
  ```

- **Protótipo rápido**: dá para começar com um modelo de "license plate detection" já
  pronto do Roboflow/Ultralytics Hub só para ver o pipeline girar.

Ajuste `detection.plate_class_id` se o modelo tiver mais de uma classe (use `-1` para
aceitar qualquer classe).

---

## OCR: por que fast-plate-ocr (e como usar PaddleOCR)

O padrão é o **fast-plate-ocr**:

- modelos leves (ONNX) treinados **especificamente em placas** (inclui global/Mercosul);
- roda em CPU, poucos ms por placa, e devolve o texto já num alfabeto de placa — menos
  pós-processamento que um OCR genérico;
- menos dependências (não puxa o stack do PaddlePaddle).

**PaddleOCR** fica como alternativa (OCR genérico, mais pesado, exige placa bem recortada
e alinhada). Para usá-lo:

```bash
pip install paddleocr paddlepaddle    # (ou descomente no requirements.txt)
```
e em `config.yaml`: `ocr.backend: paddle`.

---

## Como rodar

### Modo de teste (arquivo local — valida sem stream ao vivo)

```bash
# 1) gera um vídeo sintético de teste
python tools/make_sample.py          # cria samples/exemplo.mp4

# 2a) só ver a DETECÇÃO funcionando (desenha as bounding boxes)
python main.py --detect-only --show

# 2b) pipeline completo sobre o arquivo
python main.py --source-type file --source samples/exemplo.mp4 --show
```

> O vídeo sintético serve para exercitar **captura + desenho de bbox + pipeline**. Para o
> YOLO realmente detectar e o OCR ler, use um vídeo real de trânsito com um `models/placa_yolo.pt`
> treinado.

### Arquivo de vídeo real

```yaml
source:
  type: file
  uri: samples/transito.mp4
```
```bash
python main.py --show
```

### RTSP

```yaml
source:
  type: rtsp
  uri: rtsp://usuario:senha@192.168.0.50:554/stream1
  fps: 2
```
```bash
python main.py
```

### Painel web (sem terminal) 🖥️

Em vez de rodar comandos, use o painel:

```bash
python -m web.server            # abre em http://127.0.0.1:5000
```

No navegador você escolhe a fonte (arquivo/RTSP/HLS), ajusta config, clica **Iniciar**
e vê o vídeo com as bounding boxes ao vivo + a lista de placas confirmadas. Botão
**Gerar vídeo de teste** cria o `samples/exemplo.mp4`. Para HLS há um **Testar conexão**
que valida URL+headers antes de iniciar.

Modos no painel:
- **Demo** — visão clássica, sem YOLO/OCR (só pra ver captura/janela).
- **Completo** — YOLO + OCR de verdade (precisa de `models/placa_yolo.pt`).

### Câmeras públicas (HLS de prefeitura etc.)

Muitos sites de câmera pública tocam o vídeo com `<video src="blob:...">`. O `blob:`
**não** é a URL do stream — é um objeto do navegador. A URL real (um `.m3u8`) está
escondida e o servidor costuma exigir `Referer`/`Origin`. Como extrair:

1. Abra a página da câmera, **F12 → aba Rede/Network**, filtre por `m3u8`.
2. Clique na câmera; copie a URL `.m3u8` que aparecer (inclui o token, ex.: `?tkn=...`).
3. Nessa requisição, copie também os headers **Referer** e **Origin**.
4. No painel: tipo **HLS**, cole a URL, preencha Referer/Origin, **Testar conexão**, **Iniciar**.

> Exemplo real que funciona (câmeras de Ourinhos/SP):
> URL `https://ipservice.aovivonanet.com.br:4433/hls/<camera>/0/index.m3u8?tkn=<token>`
> com `Referer: https://servicesecurity.com.br/` e `Origin: https://servicesecurity.com.br`.
> O token expira — se parar de abrir, pegue um novo no DevTools.

Limitações: câmeras que usam **WebRTC/MSE** (não HLS) o ffmpeg não abre por esse caminho.

> ⚠️ **A câmera precisa ser adequada para ALPR.** Câmeras panorâmicas de cruzamento
> (monitoramento urbano) mostram a placa com pouquíssimos pixels — o YOLO acha a região
> mas o OCR não tem resolução pra ler (sai texto truncado). Para ler placa de verdade,
> a câmera tem que estar apontada pra via num ângulo fechado, com a placa ocupando
> altura suficiente (regra prática: caractere ≥ ~20 px). O código funciona; o limite é óptico.

### HLS (.m3u8) com headers

```yaml
source:
  type: hls
  uri: https://cdn.exemplo.com/camera/playlist.m3u8
  headers:
    Referer: https://site.exemplo.com/
    Origin: https://site.exemplo.com
```
Os headers são injetados no backend FFmpeg via `OPENCV_FFMPEG_CAPTURE_OPTIONS`.
```bash
python main.py
```

Streams (RTSP/HLS) **reconectam automaticamente** se caírem (`source.reconnect`).

---

## Ordem de construção (como foi pensado)

1. estrutura + `config.yaml`;
2. **captura** + loop que só desenha as bounding boxes (`--detect-only`) para ver a
   detecção funcionando;
3. só então **OCR + validação + votação** no pipeline completo.

---

## Saída e votação

- Cada veículo é seguido por um **track** (casado por IoU das bboxes entre frames).
- Por track, as leituras **válidas** de OCR são acumuladas.
- A placa é **confirmada** quando a mesma leitura atinge `voting.min_votes` (padrão 3),
  usando a leitura **mais frequente**.
- No console: `placa · tipo · timestamp · confiança · track`.

---

## Persistência e LGPD ⚠️

Placa de veículo é **dado pessoal** (identifica o titular via base de registro). Guardar
leituras cria, na prática, um **banco de rastreamento de deslocamento**.

Por isso a persistência vem **DESLIGADA por padrão**. A flag `--persist` (ou
`output.persist: true`) grava um JSONL (uma linha por placa confirmada) — só ligue com
**base legal**, **retenção definida** e **acesso controlado**. A pasta `output/` está no
`.gitignore` justamente para não vazar esses dados no repositório.

---

## Testes

```bash
pip install pytest
pytest
```
Os testes cobrem validação (regex), normalização, IoU, votação por track e a captura
sobre um `.mp4` local sintético (sem depender de modelo YOLO nem de stream).
