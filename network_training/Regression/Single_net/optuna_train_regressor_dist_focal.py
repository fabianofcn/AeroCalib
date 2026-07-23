import os
import glob
import random
import datetime
import multiprocessing

import tensorflow as tf
from tensorflow.keras.callbacks import TensorBoard, EarlyStopping
from tensorflow.keras.applications import MobileNet
from tensorflow.keras.applications.mobilenet import preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Flatten, Input, Dropout
from tensorflow.keras import optimizers
import optuna

from utils_regressor_focal_dist_v2 import RotNetDataGenerator, CustomModelCheckpoint


# ─── Configuration ────────────────────────────────────────────────────────────
IMAGE_FILE_PATH_DISTORTED = ""   # <-- defina o caminho antes de executar

FOCAL_START  = 50
FOCAL_END    = 500
DIST_END     = 1.2
INPUT_SHAPE  = (224, 224, 3)
BATCH_SIZE   = 32
NB_EPOCH     = 50
N_TRIALS     = 100
EARLY_STOP_PATIENCE = 10


# ─── GPU setup ────────────────────────────────────────────────────────────────
def configure_gpus():
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            tf.config.set_visible_devices(gpus[0:2], 'GPU')
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(e)


# ─── Data loading ─────────────────────────────────────────────────────────────
def get_paths(base_path):
    if not base_path:
        raise ValueError("IMAGE_FILE_PATH_DISTORTED não foi definido. Edite a variável no topo do script.")

    def load_split(split):
        paths = glob.glob(os.path.join(base_path, split, "*.jpg"))
        if not paths:
            raise FileNotFoundError(f"Nenhuma imagem encontrada em: {os.path.join(base_path, split)}")
        paths.sort()
        labels_focal = [
            (float(p.split('_f_')[1].split('_d_')[0]) - FOCAL_START) / (FOCAL_END - FOCAL_START)
            for p in paths
        ]
        labels_dist = [
            float(p.split('_d_')[1].split('.jpg')[0]) / DIST_END
            for p in paths
        ]
        combined = list(zip(paths, labels_focal, labels_dist))
        random.shuffle(combined)
        paths_out, lf, ld = zip(*combined)
        labels = [list(a) for a in zip(lf, ld)]
        return list(paths_out), labels

    paths_train, labels_train = load_split('train')
    paths_valid, labels_valid = load_split('valid')
    print(f"{len(paths_train)} train samples | {len(paths_valid)} valid samples")
    return paths_train, labels_train, paths_valid, labels_valid


# ─── Optuna pruning callback ─────────────────────────────────────────────────
class OptunaPruningCallback(tf.keras.callbacks.Callback):
    """Reporta val_loss ao Optuna após cada época e interrompe se o trial for podado."""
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
    tf.keras.backend.clear_session()  # libera memória GPU/CPU entre trials
    configure_gpus()

    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    output_folder = os.path.join("new_logs", f"{timestamp}_trial{trial.number}", "model_multi_class")
    output_log    = os.path.join(output_folder, "Log")
    output_weight = os.path.join(output_folder, "Best")
    os.makedirs(output_log,    exist_ok=True)
    os.makedirs(output_weight, exist_ok=True)

    # ── Hiperparâmetros otimizados pelo Optuna ──
    learning_rate  = trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True)
    n_layers_focal = trial.suggest_int("nLayersFocal", 1, 6)
    n_layers_dist  = trial.suggest_int("nLayersDist",  1, 6)
    dropout_rate   = trial.suggest_float("dropout_rate", 0.0, 0.5)
    loss_fn        = trial.suggest_categorical("loss_fn", ["mse", "logcosh", "mae"])

    # ── Backbone ──
    main_input = Input(shape=INPUT_SHAPE, dtype='float32', name='main_input')
    backbone = MobileNet(weights='imagenet', include_top=False,
                         input_tensor=main_input, input_shape=INPUT_SHAPE)
    backbone.trainable = False
    features = Flatten(name='phi-flattened')(backbone.output)

    # ── Cabeça focal ──
    x_focal = features
    for i in range(n_layers_focal):
        units = max(16, 256 // (2 ** i))
        x_focal = Dense(units, activation='relu')(x_focal)
        if dropout_rate > 0:
            x_focal = Dropout(dropout_rate)(x_focal)
    output_focal = Dense(1, activation='sigmoid', name='output_focal')(x_focal)

    # ── Cabeça de distorção ──
    x_dist = features
    for i in range(n_layers_dist):
        units = max(16, 256 // (2 ** i))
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
        preprocess_func=preprocess_input, shuffle=True
    ).generate(paths_train, labels_train)

    gen_valid = RotNetDataGenerator(
        input_shape=INPUT_SHAPE, batch_size=BATCH_SIZE, one_hot=True,
        preprocess_func=preprocess_input, shuffle=True
    ).generate(paths_valid, labels_valid)

    # ── Callbacks ──
    tensorboard   = TensorBoard(log_dir=output_log)
    checkpointer  = CustomModelCheckpoint(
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
