"""
predict_regressor_dist_focal_v4.py
===================================
Inferência unificada para os regressores de foco/distorção treinados via Optuna
(MobileNet ou ViT-B/16). Corrige as inconsistências dos scripts legados
(predict_regressor_dist_focal_to_textfile.py e _v2/_v3):

  - Reconstrói a MESMA arquitetura usada no treino e carrega os pesos com
    `model.load_weights(...)`. Nunca usa `load_model(...)` em checkpoints
    que contêm apenas pesos (caso dos trials recentes do Optuna).
  - Usa o pré-processamento correto por backbone (MobileNet preprocess_input
    x ViT /255), sem aplicar os dois em sequência.
  - Aceita imagens reais sem rótulo no nome (sem '_f_'/'_d_'), além das
    imagens de teste rotuladas, e aceita extensão .jpg ou .JPG.
  - Desnormaliza com os limites do treino atual (FOCAL_START/END, DIST_END),
    sem o fator de escala IMAGE_SIZE/INPUT_SIZE dos scripts legados.
  - Gera, além do log detalhado, um arquivo de exportação com exatamente
    três colunas (caminho, focal, xi) para a correção geométrica em MATLAB.

Configure a seção CONFIGURAÇÃO antes de executar.
"""

import os
import sys
import glob

import cv2
import numpy as np
from tensorflow.keras.applications import MobileNet
from tensorflow.keras.applications.mobilenet import preprocess_input as mobilenet_preprocess_input
from tensorflow.keras.layers import Dense, Dropout, Flatten, Input
from tensorflow.keras.models import Model

# ─── CONFIGURAÇÃO ──────────────────────────────────────────────────────────────
# Backbone do checkpoint que será carregado: 'mobilenet' ou 'vit'.
BACKBONE = "mobilenet"

# Hiperparâmetros do MELHOR trial do Optuna (copie do print final do treino:
# "Melhores params : {...}").
BEST_PARAMS = {
    "nLayersFocal": 2,
    "nLayersDist": 3,
    "dropout_rate": 0.0,
}

# Pesos salvos pelo CustomModelCheckpoint (save_weights_only=True) do trial escolhido.
PATH_TO_WEIGHTS = "weights_XX_X.XXXX.h5"

# Pasta com as imagens a avaliar. Aceita nomes rotulados
# ('..._f_<focal>_d_<dist>.jpg', usados na avaliação) ou imagens reais sem rótulo.
IMAGE_FILE_PATH = ""

# Limites usados para normalizar os labels no treino. Devem coincidir exatamente
# com FOCAL_START/FOCAL_END/DIST_END do script de treino que gerou os pesos.
FOCAL_START = 50
FOCAL_END = 500
DIST_END = 1.2

INPUT_SIZE = 224  # 224 tanto para MobileNet quanto para ViT-B/16

FILENAME_DEBUG = "results_debug.txt"
FILENAME_EXPORT = "results_matlab.txt"  # "caminho focal xi", formato esperado pela correção MATLAB

VIT_URL = "https://tfhub.dev/sayakpaul/vit_b16_fe/1"


def build_model():
    """Reconstrói a arquitetura exata usada no treino, para restaurar pesos com load_weights."""
    input_shape = (INPUT_SIZE, INPUT_SIZE, 3)
    main_input = Input(shape=input_shape, dtype="float32", name="main_input")

    if BACKBONE == "mobilenet":
        # weights=None: os pesos do backbone são restaurados junto com o resto do
        # modelo por load_weights(), não é necessário baixar os pesos do ImageNet.
        backbone = MobileNet(weights=None, include_top=False, input_tensor=main_input, input_shape=input_shape)
        backbone.trainable = False
        features = Flatten(name="phi-flattened")(backbone.output)
        units_for_layer = lambda i: max(16, 256 // (2 ** i))
    elif BACKBONE == "vit":
        import tensorflow_hub as hub

        vit_layer = hub.KerasLayer(VIT_URL, trainable=False, name="vit_b16")
        features = vit_layer(main_input)
        units_for_layer = lambda i: max(32, 512 // (2 ** i))
    else:
        raise ValueError(f"BACKBONE desconhecido: {BACKBONE!r}. Use 'mobilenet' ou 'vit'.")

    dropout_rate = BEST_PARAMS["dropout_rate"]

    x_focal = features
    for i in range(BEST_PARAMS["nLayersFocal"]):
        x_focal = Dense(units_for_layer(i), activation="relu")(x_focal)
        if dropout_rate > 0:
            x_focal = Dropout(dropout_rate)(x_focal)
    output_focal = Dense(1, activation="sigmoid", name="output_focal")(x_focal)

    x_dist = features
    for i in range(BEST_PARAMS["nLayersDist"]):
        x_dist = Dense(units_for_layer(i), activation="relu")(x_dist)
        if dropout_rate > 0:
            x_dist = Dropout(dropout_rate)(x_dist)
    output_distortion = Dense(1, activation="sigmoid", name="output_distortion")(x_dist)

    return Model(inputs=main_input, outputs=[output_focal, output_distortion])


def preprocess(image):
    """Aplica o pré-processamento do backbone configurado, sem dupla normalização."""
    if BACKBONE == "mobilenet":
        return mobilenet_preprocess_input(image.astype("float32"))
    return image.astype("float32") / 255.0


def get_paths(image_dir):
    """Lista imagens .jpg/.JPG; extrai rótulo quando o nome segue '..._f_..._d_...'."""
    paths = sorted(
        glob.glob(os.path.join(image_dir, "*.jpg")) + glob.glob(os.path.join(image_dir, "*.JPG"))
    )
    if not paths:
        raise FileNotFoundError(f"Nenhuma imagem .jpg/.JPG encontrada em: {image_dir}")

    labels = []
    for path in paths:
        if "_f_" in path and "_d_" in path:
            focal = float(path.split("_f_")[1].split("_d_")[0])
            dist = float(path.split("_d_")[1].rsplit(".", 1)[0])
            labels.append((focal, dist))
        else:
            labels.append(None)  # imagem real, sem ground truth
    return paths, labels


def main():
    if not IMAGE_FILE_PATH:
        raise ValueError("IMAGE_FILE_PATH não foi definido. Edite a variável no topo do script.")
    if os.path.exists(FILENAME_DEBUG) or os.path.exists(FILENAME_EXPORT):
        sys.exit("Arquivo de saída já existe. Apague ou renomeie antes de executar novamente.")

    paths, labels = get_paths(IMAGE_FILE_PATH)
    print(f"{len(paths)} imagens encontradas em {IMAGE_FILE_PATH}")

    model = build_model()
    model.load_weights(PATH_TO_WEIGHTS)

    with open(FILENAME_DEBUG, "a") as debug_file, open(FILENAME_EXPORT, "a") as export_file:
        for i, path in enumerate(paths):
            if i % 1000 == 0:
                print(i, "/", len(paths))

            image = cv2.imread(path)
            if image is None:
                raise FileNotFoundError(path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, (INPUT_SIZE, INPUT_SIZE))
            x = np.expand_dims(preprocess(image), axis=0)

            focal_norm, dist_norm = model.predict(x, verbose=0)
            focal_pred = float(np.asarray(focal_norm).reshape(-1)[0]) * (FOCAL_END - FOCAL_START) + FOCAL_START
            dist_pred = float(np.asarray(dist_norm).reshape(-1)[0]) * DIST_END

            label = labels[i]
            if label is not None:
                debug_file.write(
                    f"{path}\tlabel_focal\t{label[0]}\tprediction_focal\t{focal_pred}"
                    f"\tlabel_dist\t{label[1]}\tprediction_dist\t{dist_pred}\n"
                )
            else:
                debug_file.write(f"{path}\tprediction_focal\t{focal_pred}\tprediction_dist\t{dist_pred}\n")

            # Formato exato esperado pela correção geométrica em MATLAB: caminho focal xi.
            export_file.write(f"{path} {focal_pred} {dist_pred}\n")

    print(f"Resultados detalhados em : {FILENAME_DEBUG}")
    print(f"Resultados p/ MATLAB em  : {FILENAME_EXPORT}")


if __name__ == "__main__":
    main()
