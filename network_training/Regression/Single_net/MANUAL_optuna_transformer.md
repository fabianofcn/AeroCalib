# Manual de Execução — optuna_transformer_train_regressor_dist_focal.py

Treinamento de regressor de parâmetros intrínsecos de câmera  
(distância focal + coeficiente de distorção radial) usando **ViT-B/16** como  
backbone e **Optuna** para busca automática de hiperparâmetros.

---

## Índice

1. [Visão geral](#1-visão-geral)
2. [Pré-requisitos](#2-pré-requisitos)
3. [Estrutura esperada do dataset](#3-estrutura-esperada-do-dataset)
4. [Configuração antes de executar](#4-configuração-antes-de-executar)
5. [Como executar](#5-como-executar)
6. [O que acontece durante a execução](#6-o-que-acontece-durante-a-execução)
7. [Estrutura dos arquivos gerados](#7-estrutura-dos-arquivos-gerados)
8. [Como visualizar os resultados com TensorBoard](#8-como-visualizar-os-resultados-com-tensorboard)
9. [Como usar o melhor modelo para inferência](#9-como-usar-o-melhor-modelo-para-inferência)
10. [Desnormalização das predições](#10-desnormalização-das-predições)
11. [Solução de problemas comuns](#11-solução-de-problemas-comuns)

---

## 1. Visão geral

O script executa **100 trials** (padrão), cada um treinando um modelo com
hiperparâmetros diferentes. O Optuna aprende quais combinações são mais
promissoras a cada trial (sampler TPE) e cancela antecipadamente trials ruins
(pruner MedianPruner). Ao final, imprime os melhores hiperparâmetros encontrados.

```
Entrada: imagem distorcida (224×224 px)
                │
          ViT-B/16 (frozen)
                │ 768 features
        ┌───────┴───────┐
   Cabeça focal    Cabeça distorção
        │                │
   sigmoid [0,1]    sigmoid [0,1]
        │                │
   focal norm.      dist. norm.
```

---

## 2. Pré-requisitos

### Python e CUDA
- Python **3.8 – 3.10** (recomendado 3.9)
- CUDA **11.x** + cuDNN **8.x** (para GPU NVIDIA)
- TensorFlow **2.10 – 2.13**

### Instalação das dependências

```bash
# Dependências principais
pip install tensorflow==2.10.0
pip install tensorflow-hub
pip install optuna

# Dependências do utils
pip install opencv-python Pillow numpy
```

Ou instale tudo de uma vez pelo arquivo do projeto:

```bash
pip install -r requirements.txt
```

> **Verificação rápida:** execute o comando abaixo para confirmar que GPU e TF Hub estão acessíveis:
> ```python
> import tensorflow as tf, tensorflow_hub as hub
> print(tf.config.list_physical_devices('GPU'))
> ```

---

## 3. Estrutura esperada do dataset

```
<pasta_do_dataset>/
    train/
        cena_f_100_d_0.40.jpg
        cena_f_150_d_0.80.jpg
        ...
    valid/
        cena_f_200_d_0.60.jpg
        ...
```

### Convenção obrigatória de nomes de arquivo

```
<qualquer_prefixo>_f_<focal>_d_<distorcao>.jpg
```

| Parte | Significado | Exemplo |
|---|---|---|
| `_f_<focal>` | Distância focal em pixels | `_f_250` |
| `_d_<distorcao>` | Coeficiente de distorção radial (float) | `_d_0.75` |

**Exemplos válidos:**
```
img_001_f_50_d_0.0.jpg
outdoor_beach_f_300_d_1.2.jpg
```

**Faixa válida** (conforme configuração padrão):
- Focal: **50 a 500** px
- Distorção: **0.0 a 1.2**

---

## 4. Configuração antes de executar

Abra o arquivo `optuna_transformer_train_regressor_dist_focal.py` e edite
o bloco de configuração no topo:

```python
# ─── OBRIGATÓRIO ──────────────────────────────────────────────
IMAGE_FILE_PATH_DISTORTED = "C:/caminho/para/seu/dataset/"
# Windows: use barras normais (/) ou barras duplas (\\)
# Linux/Mac: use /home/usuario/dataset/

# ─── OPCIONAL — ajuste se necessário ──────────────────────────
FOCAL_START  = 50     # deve coincidir com o dataset
FOCAL_END    = 500    # deve coincidir com o dataset
DIST_END     = 1.2    # deve coincidir com o dataset
BATCH_SIZE   = 16     # reduza para 8 se ocorrer OOM na GPU
NB_EPOCH     = 50     # aumente para experimentos mais longos
N_TRIALS     = 100    # reduza para testes rápidos (ex.: 5 ou 10)
EARLY_STOP_PATIENCE = 10
```

> **Atenção:** `FOCAL_START`, `FOCAL_END` e `DIST_END` devem ser idênticos
> aos valores usados na geração das imagens sintéticas, caso contrário
> os labels ficarão fora do intervalo [0, 1] e o treinamento será inválido.

---

## 5. Como executar

### Via terminal (recomendado)

```bash
# Navegue até a pasta do script
cd c:\Users\fabiano.nogueira\AeroCalib\network_training\Regression\Single_net

# Execute
python optuna_transformer_train_regressor_dist_focal.py
```

### Via VS Code

1. Abra o arquivo no editor
2. Pressione `F5` ou clique em **Run > Run Without Debugging**
3. Certifique-se de que o interpretador Python correto está selecionado
   (canto inferior direito do VS Code)

### Execução em segundo plano (sessão longa)

No Windows:
```powershell
Start-Process python -ArgumentList "optuna_transformer_train_regressor_dist_focal.py" -RedirectStandardOutput "log_execucao.txt" -NoNewWindow
```

No Linux/Mac:
```bash
nohup python optuna_transformer_train_regressor_dist_focal.py > log_execucao.txt 2>&1 &
```

---

## 6. O que acontece durante a execução

```
Trial 0    → Optuna sugere hiperparâmetros aleatórios
              → modelo construído, treinado por até 50 épocas
              → EarlyStopping pode encerrar antes
              → val_loss mínima é registrada

Trial 1..4 → exploração aleatória (TPE ainda aprende)

Trial 5+   → TPE começa a sugerir combinações mais promissoras
              → MedianPruner cancela trials abaixo da mediana da época N

...

Trial 99   → último trial

Saída final:
    Melhor val_loss : 0.003142
    Melhores params : {'learning_rate': 2.3e-4, 'nLayersFocal': 2, ...}
```

O **primeiro trial é mais lento** porque o ViT-B/16 é baixado do TensorFlow Hub
(~330 MB) e armazenado em cache local (`~/.cache/tfhub_modules/`).
Os trials seguintes usam o cache e iniciam normalmente.

---

## 7. Estrutura dos arquivos gerados

```
new_logs_vit/
    20240715-143022_trial0/
        model_multi_class/
            Log/           ← eventos do TensorBoard
            Best/
                weights_03_0.0412.h5   ← pesos da época 3, val_loss=0.0412
                weights_07_0.0318.h5   ← melhorou na época 7
                ...
    20240715-143512_trial1/
        ...
```

Cada trial salva **apenas os pesos do melhor epoch** (menor val_loss),
não o modelo completo — isso economiza espaço em disco.

---

## 8. Como visualizar os resultados com TensorBoard

```bash
tensorboard --logdir new_logs_vit
```

Abra no navegador: `http://localhost:6006`

Você verá curvas de `val_loss` separadas por trial para comparar a evolução.

---

## 9. Como usar o melhor modelo para inferência

Após o treinamento, reconstrua o modelo com os **melhores parâmetros** impressos
no terminal e carregue os pesos:

```python
import tensorflow as tf
import tensorflow_hub as hub
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Input, Dropout

# 1. Cole os valores impressos ao final do treinamento:
best_params = {
    'learning_rate': 2.3e-4,
    'nLayersFocal':  2,
    'nLayersDist':   3,
    'dropout_rate':  0.15,
    'loss_fn':       'logcosh'
}

INPUT_SHAPE = (224, 224, 3)
VIT_URL = "https://tfhub.dev/sayakpaul/vit_b16_fe/1"

# 2. Reconstrua a mesma arquitetura
main_input = Input(shape=INPUT_SHAPE, dtype='float32', name='main_input')
vit_layer  = hub.KerasLayer(VIT_URL, trainable=False, name='vit_b16')
features   = vit_layer(main_input)

x_focal = features
for i in range(best_params['nLayersFocal']):
    x_focal = Dense(max(32, 512 // (2 ** i)), activation='relu')(x_focal)
output_focal = Dense(1, activation='sigmoid', name='output_focal')(x_focal)

x_dist = features
for i in range(best_params['nLayersDist']):
    x_dist = Dense(max(32, 512 // (2 ** i)), activation='relu')(x_dist)
output_distortion = Dense(1, activation='sigmoid', name='output_distortion')(x_dist)

model = Model(inputs=main_input, outputs=[output_focal, output_distortion])

# 3. Carregue os pesos do melhor trial
model.load_weights("new_logs_vit/<timestamp>_trial<N>/model_multi_class/Best/weights_XX_X.XXXX.h5")

# 4. Faça uma predição
import cv2, numpy as np

img = cv2.imread("minha_imagem.jpg")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (224, 224))
img = img.astype('float32') / 255.0
img = np.expand_dims(img, axis=0)

focal_norm, dist_norm = model.predict(img)
```

---

## 10. Desnormalização das predições

As saídas do modelo são valores normalizados em [0, 1].
Para obter os valores físicos reais:

```python
FOCAL_START = 50
FOCAL_END   = 500
DIST_END    = 1.2

focal_real  = float(focal_norm) * (FOCAL_END - FOCAL_START) + FOCAL_START
dist_real   = float(dist_norm) * DIST_END

print(f"Distância focal estimada : {focal_real:.1f} px")
print(f"Coef. de distorção estim.: {dist_real:.4f}")
```

---

## 11. Solução de problemas comuns

| Problema | Causa provável | Solução |
|---|---|---|
| `ValueError: IMAGE_FILE_PATH_DISTORTED não foi definido` | Caminho vazio | Edite a variável no topo do arquivo |
| `FileNotFoundError: Nenhuma imagem encontrada` | Pasta `train/` ou `valid/` inexistente ou sem `.jpg` | Verifique a estrutura do dataset |
| `OOM / ResourceExhaustedError` | VRAM insuficiente para batch 16 | Reduza `BATCH_SIZE` para `8` ou `4` |
| Download lento no primeiro trial | ViT-B/16 (~330 MB) sendo baixado | Aguarde; trials seguintes usam cache |
| `ModuleNotFoundError: tensorflow_hub` | Pacote não instalado | `pip install tensorflow-hub` |
| `IndexError` ao parsear nome de arquivo | Arquivo sem padrão `_f_..._d_...` | Verifique os nomes das imagens |
| Todos os trials são podados | `n_warmup_steps` muito baixo ou `NB_EPOCH` muito pequeno | Aumente `NB_EPOCH` ou ajuste `n_warmup_steps` no `MedianPruner` |
| `RuntimeError` na GPU no trial 2+ | TF tentando reconfigurar GPU já inicializada | Normal e esperado — suprimido pelo `try/except` em `configure_gpus()` |
