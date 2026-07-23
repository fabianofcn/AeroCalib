"""
optuna_transformer_train_regressor_dist_focal.py
================================================
Regressão de parâmetros intrínsecos de câmera (distância focal + distorção radial)
usando Vision Transformer (ViT-B/16) como backbone e Optuna para busca automática
de hiperparâmetros.

Arquitetura
-----------
    Entrada (224×224×3)
        │
    ViT-B/16 — backbone congelado, pré-treinado no ImageNet-21k
        │  saída: vetor CLS de 768 dimensões
        ├──► Cabeça focal    → Dense(n camadas) → sigmoid → focal normalizado [0,1]
        └──► Cabeça distorção→ Dense(n camadas) → sigmoid → distorção normalizada [0,1]

Estratégia de otimização (Optuna)
----------------------------------
    Sampler  : TPE  (Tree-structured Parzen Estimator) — eficiente para espaços mistos
    Pruner   : MedianPruner — cancela trials ruins antes do fim para economizar tempo
    Objetivo : minimizar val_loss mínima entre todas as épocas do trial

Hiperparâmetros buscados
-------------------------
    learning_rate  : float  log-uniform  [1e-5, 1e-3]
    nLayersFocal   : int    [1, 4]
    nLayersDist    : int    [1, 4]
    dropout_rate   : float  uniform      [0.0, 0.5]
    loss_fn        : categórico          {mse, logcosh, mae}

Dependências extras
-------------------
    pip install tensorflow-hub optuna

Convenção de nomes de arquivo
------------------------------
    As imagens devem seguir o padrão:  <qualquer_prefixo>_f_<focal>_d_<distorcao>.jpg
    Exemplo:  img_001_f_150_d_0.6.jpg
    - focal    : inteiro ou float, em pixels, no intervalo [FOCAL_START, FOCAL_END]
    - distorção: float, no intervalo [0.0, DIST_END]

Saídas geradas
--------------
    new_logs_vit/
        <timestamp>_trial<N>/
            model_multi_class/
                Log/      ← logs do TensorBoard
                Best/     ← pesos do melhor modelo (.h5) de cada trial
"""

import os
import glob
import random
import datetime
import multiprocessing

import tensorflow as tf
import tensorflow_hub as hub
from tensorflow.keras.callbacks import TensorBoard, EarlyStopping
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Input, Dropout
from tensorflow.keras import optimizers
import optuna

from utils_regressor_focal_dist_v2 import RotNetDataGenerator, CustomModelCheckpoint


# ─── Configuration ────────────────────────────────────────────────────────────
# OBRIGATÓRIO: defina o caminho raiz do dataset antes de executar.
# A pasta deve conter as subpastas 'train/' e 'valid/' com arquivos .jpg.
IMAGE_FILE_PATH_DISTORTED = ""

# Limites dos parâmetros físicos usados na normalização dos labels para [0, 1].
# Devem coincidir exatamente com os valores usados na geração do dataset.
FOCAL_START  = 50    # distância focal mínima (px)
FOCAL_END    = 500   # distância focal máxima (px)
DIST_END     = 1.2   # coeficiente de distorção máximo (valor absoluto)

INPUT_SHAPE  = (224, 224, 3)  # tamanho esperado pelo ViT-B/16
BATCH_SIZE   = 16    # reduzido em relação a CNNs — ViT consome ~2× mais VRAM por imagem
NB_EPOCH     = 50    # máximo de épocas por trial; EarlyStopping interrompe antes se convergir
N_TRIALS     = 100   # total de combinações de hiperparâmetros testadas pelo Optuna
EARLY_STOP_PATIENCE = 10  # épocas sem melhoria antes de interromper o trial

# URL do ViT-B/16 no TensorFlow Hub.
# Espera imagens float32 em [0, 1] e retorna o token CLS (768 dimensões).
# Documentação: https://tfhub.dev/sayakpaul/vit_b16_fe/1
VIT_URL = "https://tfhub.dev/sayakpaul/vit_b16_fe/1"


# ─── Preprocessing para ViT ───────────────────────────────────────────────────
def vit_preprocess(x):
    """
    Normaliza um batch de imagens de [0, 255] para [0, 1].

    O ViT-B/16 do TF Hub foi treinado com imagens em [0, 1].
    Diferente do MobileNet (que usa [-1, 1]), aqui a normalização é simples.

    Parâmetros
    ----------
    x : np.ndarray | tf.Tensor
        Batch de imagens com shape (N, H, W, 3) e dtype float32, valores em [0, 255].

    Retorno
    -------
    tf.Tensor
        Mesmo batch com valores em [0, 1].
    """
    return tf.cast(x, tf.float32) / 255.0


# ─── GPU setup ────────────────────────────────────────────────────────────────
def configure_gpus():
    """
    Configura as GPUs 0 e 1 com alocação dinâmica de memória.

    Alocação dinâmica (memory_growth=True) evita que o processo reserve toda
    a VRAM disponível logo ao iniciar, permitindo que múltiplos processos
    ou trials coexistam sem erros de OOM.
    Silencia erros de reconfiguração que ocorrem ao chamar esta função
    repetidamente entre trials.
    """
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            tf.config.set_visible_devices(gpus[0:2], 'GPU')
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            # RuntimeError esperado se a sessão TF já foi inicializada.
            # Ocorre nos trials 2..N; pode ser ignorado com segurança.
            print(e)


# ─── Data loading ─────────────────────────────────────────────────────────────
def get_paths(base_path):
    """
    Carrega caminhos de imagens e extrai labels de focal e distorção a partir
    dos nomes de arquivo, normalizando ambos para o intervalo [0, 1].

    Convenção esperada no nome do arquivo:
        <prefixo>_f_<focal>_d_<distorcao>.jpg
        Exemplo: scene_f_200_d_0.80.jpg

    Parâmetros
    ----------
    base_path : str
        Caminho raiz do dataset. Deve conter subpastas 'train/' e 'valid/'.

    Retorno
    -------
    tuple[list, list, list, list]
        (paths_train, labels_train, paths_valid, labels_valid)
        Cada lista de labels contém pares [focal_norm, dist_norm].

    Exceções
    --------
    ValueError
        Se base_path estiver vazio.
    FileNotFoundError
        Se nenhuma imagem .jpg for encontrada em train/ ou valid/.
    """
    if not base_path:
        raise ValueError("IMAGE_FILE_PATH_DISTORTED não foi definido. Edite a variável no topo do script.")

    def load_split(split):
        paths = glob.glob(os.path.join(base_path, split, "*.jpg"))
        if not paths:
            raise FileNotFoundError(f"Nenhuma imagem encontrada em: {os.path.join(base_path, split)}")
        paths.sort()

        # Extrai focal do nome do arquivo e normaliza para [0, 1]
        labels_focal = [
            (float(p.split('_f_')[1].split('_d_')[0]) - FOCAL_START) / (FOCAL_END - FOCAL_START)
            for p in paths
        ]
        # Extrai distorção do nome do arquivo e normaliza para [0, 1]
        labels_dist = [
            float(p.split('_d_')[1].split('.jpg')[0]) / DIST_END
            for p in paths
        ]

        # Embaralha mantendo correspondência path ↔ label
        combined = list(zip(paths, labels_focal, labels_dist))
        random.shuffle(combined)
        paths_out, lf, ld = zip(*combined)
        labels = [list(a) for a in zip(lf, ld)]
        return list(paths_out), labels

    paths_train, labels_train = load_split('train')
    paths_valid, labels_valid = load_split('valid')
    print(f"{len(paths_train)} train samples | {len(paths_valid)} valid samples")
    return paths_train, labels_train, paths_valid, labels_valid


# ─── Optuna pruning callback ──────────────────────────────────────────────────
class OptunaPruningCallback(tf.keras.callbacks.Callback):
    """
    Callback Keras que integra o sistema de poda (pruning) do Optuna.

    Ao final de cada época, reporta o val_loss ao estudo do Optuna.
    Se o MedianPruner decidir que este trial é promissor abaixo da
    mediana dos trials anteriores na mesma época, o trial é interrompido
    lançando TrialPruned — economizando tempo de GPU.

    Parâmetros
    ----------
    trial : optuna.Trial
        Trial atual fornecido automaticamente pela função objective.
    """
    def __init__(self, trial):
        super().__init__()
        self.trial = trial

    def on_epoch_end(self, epoch, logs=None):
        val_loss = (logs or {}).get('val_loss')
        if val_loss is not None:
            self.trial.report(val_loss, epoch)
            if self.trial.should_prune():
                raise optuna.exceptions.TrialPruned()


# ─── Optuna objective ─────────────────────────────────────────────────────────
def objective(trial):
    """
    Função objetivo chamada pelo Optuna para cada trial.

    Constrói, compila e treina um modelo com os hiperparâmetros sugeridos
    pelo trial. Retorna o menor val_loss atingido durante o treinamento
    (não o val_loss da última época, que pode ter degradado por overfitting).

    Parâmetros
    ----------
    trial : optuna.Trial
        Objeto do Optuna que sugere os hiperparâmetros e registra resultados.

    Retorno
    -------
    float
        Menor val_loss observado durante o treino deste trial.
    """
    # Limpa o grafo e libera memória da GPU antes de construir o novo modelo.
    # Sem isso, após ~10 trials a VRAM seria esgotada.
    tf.keras.backend.clear_session()
    configure_gpus()

    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    output_folder = os.path.join("new_logs_vit", f"{timestamp}_trial{trial.number}", "model_multi_class")
    output_log    = os.path.join(output_folder, "Log")
    output_weight = os.path.join(output_folder, "Best")
    os.makedirs(output_log,    exist_ok=True)
    os.makedirs(output_weight, exist_ok=True)

    # ── Hiperparâmetros otimizados pelo Optuna ──
    # LR máximo menor que no MobileNet — ViT é mais sensível a learning rates altos
    learning_rate  = trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True)
    # Número de camadas densas em cada cabeça — limitado a 4 para evitar overfitting com 17k amostras
    n_layers_focal = trial.suggest_int("nLayersFocal", 1, 4)
    n_layers_dist  = trial.suggest_int("nLayersDist",  1, 4)
    # Dropout regulariza as cabeças; backbone está congelado, portanto dropout não se aplica a ele
    dropout_rate   = trial.suggest_float("dropout_rate", 0.0, 0.5)
    # Função de perda: mse é padrão para regressão; logcosh é menos sensível a outliers; mae mais robusto
    loss_fn        = trial.suggest_categorical("loss_fn", ["mse", "logcosh", "mae"])

    # ── Backbone ViT-B/16 (frozen) ──
    # trainable=False mantém os pesos do ImageNet-21k intocados.
    # Com 17k amostras, fine-tuning do backbone levaria a overfitting sem data augmentation intenso.
    # A saída já é um vetor 1D (token CLS, 768 dims) — não é necessário Flatten.
    main_input = Input(shape=INPUT_SHAPE, dtype='float32', name='main_input')
    vit_layer  = hub.KerasLayer(VIT_URL, trainable=False, name='vit_b16')
    features   = vit_layer(main_input)  # shape resultante: (batch, 768)

    # ── Cabeça focal ──
    # Arquitetura piramidal: unidades diminuem pela metade a cada camada
    # para comprimir progressivamente as features até a estimativa escalar.
    x_focal = features
    for i in range(n_layers_focal):
        units = max(32, 512 // (2 ** i))  # ex.: 512 → 256 → 128 → 64
        x_focal = Dense(units, activation='relu')(x_focal)
        if dropout_rate > 0:
            x_focal = Dropout(dropout_rate)(x_focal)
    # sigmoid garante saída em [0,1], compatível com o label normalizado
    output_focal = Dense(1, activation='sigmoid', name='output_focal')(x_focal)

    # ── Cabeça de distorção ──
    # Estrutura idêntica à focal, mas parâmetros independentes — permite que
    # cada cabeça aprenda uma projeção diferente do espaço de features do ViT.
    x_dist = features
    for i in range(n_layers_dist):
        units = max(32, 512 // (2 ** i))
        x_dist = Dense(units, activation='relu')(x_dist)
        if dropout_rate > 0:
            x_dist = Dropout(dropout_rate)(x_dist)
    output_distortion = Dense(1, activation='sigmoid', name='output_distortion')(x_dist)

    model = Model(inputs=main_input, outputs=[output_focal, output_distortion])
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss={'output_focal': loss_fn, 'output_distortion': loss_fn},
    )

    # ── Dados ──
    paths_train, labels_train, paths_valid, labels_valid = get_paths(IMAGE_FILE_PATH_DISTORTED)

    gen_train = RotNetDataGenerator(
        input_shape=INPUT_SHAPE, batch_size=BATCH_SIZE, one_hot=True,
        preprocess_func=vit_preprocess, shuffle=True
    ).generate(paths_train, labels_train)

    gen_valid = RotNetDataGenerator(
        input_shape=INPUT_SHAPE, batch_size=BATCH_SIZE, one_hot=True,
        preprocess_func=vit_preprocess, shuffle=True
    ).generate(paths_valid, labels_valid)

    # ── Callbacks ──
    tensorboard    = TensorBoard(log_dir=output_log)
    checkpointer   = CustomModelCheckpoint(
        model_for_saving=model,
        filepath=os.path.join(output_weight, "weights_{epoch:02d}_{val_loss:.4f}.h5"),
        save_best_only=True, monitor='val_loss', save_weights_only=True,
    )
    early_stopping = EarlyStopping(
        monitor='val_loss', patience=EARLY_STOP_PATIENCE, restore_best_weights=True
    )
    pruning_cb = OptunaPruningCallback(trial)

    # ── Treino ──
    history = model.fit(
        x=gen_train,
        steps_per_epoch=len(paths_train) // BATCH_SIZE,
        epochs=NB_EPOCH,
        validation_data=gen_valid,
        validation_steps=len(paths_valid) // BATCH_SIZE,
        callbacks=[tensorboard, checkpointer, early_stopping, pruning_cb],
        use_multiprocessing=False,
        workers=1,
    )

    return min(history.history['val_loss'])


# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    multiprocessing.freeze_support()

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=5),
    )
    study.optimize(objective, n_trials=N_TRIALS)

    best = study.best_trial
    print(f"\nMelhor val_loss : {best.value:.6f}")
    print(f"Melhores params : {best.params}")
