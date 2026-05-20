import os
import numpy as np
import glob
import random
import datetime
import tensorflow as tf
from tensorflow.keras.callbacks import TensorBoard, EarlyStopping
#from tensorflow.keras.callbacks import TensorBoard, EarlyStopping  # Adicionando a importação do EarlyStopping
#from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input
#from tensorflow.keras.applications import Xception
#from tensorflow.keras.applications.xception import preprocess_input  # Para Xception
#from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
#from tensorflow.keras.applications.vgg19 import VGG19, preprocess_input
#from tensorflow.keras.applications import ResNet50
#from tensorflow.keras.applications.resnet50 import preprocess_input
# from keras.applications import ResNet50
# from tensorflow.keras.applications import MobileNetV2
#from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.applications import MobileNet
from tensorflow.keras.applications.mobilenet import preprocess_input  # Para MobileNet
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Flatten, Input
from utils_regressor_focal_dist_v2 import RotNetDataGenerator, CustomModelCheckpoint
from tensorflow.keras import optimizers
from shutil import copyfile
import multiprocessing
import optuna


def main(trial):
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            tf.config.set_visible_devices(gpus[0:2], 'GPU')
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(e)

    model_name = 'model_multi_class\\'
    SAVE = "new_logs\\" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + '\\'
    output_folder = SAVE + model_name
    os.makedirs(output_folder, exist_ok=True)

    output_log = output_folder + "Log\\"
    os.makedirs(output_log, exist_ok=True)

    output_weight = output_folder + "Best\\"
    os.makedirs(output_weight, exist_ok=True)

    batch_size = 32
    nb_epoch = 2

    IMAGE_FILE_PATH_DISTORTED = ""

    focal_start = 50
    focal_end = 500
    dist_end = 1.2

    def get_paths(IMAGE_FILE_PATH_DISTORTED):
        paths_train = glob.glob(IMAGE_FILE_PATH_DISTORTED + 'train\\' + "*.jpg")
        paths_train.sort()
        labels_focal_train = [(float(path.split('_f_')[1].split('_d_')[0]) - focal_start) / (focal_end - focal_start) for path in paths_train]
        labels_distortion_train = [float(path.split('_d_')[1].split('.jpg')[0]) / dist_end for path in paths_train]
        paths_valid = glob.glob(IMAGE_FILE_PATH_DISTORTED + 'valid\\' + "*.jpg")
        paths_valid.sort()
        labels_focal_valid = [(float(path.split('_f_')[1].split('_d_')[0]) - focal_start) / (focal_end - focal_start) for path in paths_valid]
        labels_distortion_valid = [float(path.split('_d_')[1].split('.jpg')[0]) / dist_end for path in paths_valid]
        return paths_train, list(zip(labels_focal_train, labels_distortion_train)), paths_valid, list(zip(labels_focal_valid, labels_distortion_valid))

    paths_train, labels_train, paths_valid, labels_valid = get_paths(IMAGE_FILE_PATH_DISTORTED)

    print(len(paths_train), 'train samples')
    print(len(paths_valid), 'valid samples')

    input_shape = (224, 224, 3)
    main_input = Input(shape=input_shape, dtype='float32', name='main_input')
    #phi_model = InceptionV3(weights='imagenet', include_top=False, input_tensor=main_input, input_shape=input_shape)   #PROCESSADO
    #phi_model = Xception(weights='imagenet', include_top=False, input_tensor=main_input, input_shape=input_shape)     #PROCESSADO / PROBLEMA
    #phi_model = VGG19(weights='imagenet', include_top=False, input_tensor=main_input, input_shape=input_shape)
    #phi_model = VGG16(weights='imagenet', include_top=False, input_tensor=main_input, input_shape=input_shape)         #PROCESSADO
    #phi_model = ResNet50(weights='imagenet', include_top=False, input_tensor=main_input, input_shape=input_shape)
    phi_model = MobileNet(weights='imagenet', include_top=False, input_tensor=main_input, input_shape=input_shape)
    phi_model.trainable = False
    phi_features = phi_model.output
    phi_flattened = Flatten(name='phi-flattened')(phi_features)

    nLayersFocal = trial.suggest_int("nLayersFocal", 2, 12)
    for i in range(1, nLayersFocal+1):
        if i == 1:
            hidden_dense_focal = Dense(256 // i, activation='relu')(phi_flattened)
        else:
            hidden_dense_focal = Dense(256 // i, activation='relu')(hidden_dense_focal)

    nLayersDist = trial.suggest_int("nLayersDist", 2, 12)
    for i in range(1, nLayersDist):
        if i == 1:
            hidden_dense_dist = Dense(256 // i, activation='relu')(phi_flattened)
        else:
            hidden_dense_dist = Dense(256 // i, activation='relu')(hidden_dense_dist)

    final_output_focal = Dense(1, activation='relu', name='output_focal')(hidden_dense_focal)
    final_output_distortion = Dense(1, activation='relu', name='output_distortion')(hidden_dense_dist)
    model = Model(inputs=main_input, outputs=[final_output_focal, final_output_distortion])

    adam = optimizers.Adam()  # learning_rate=1e-3
    model.compile(optimizer=adam, loss={'output_focal': 'mse', 'output_distortion': 'mse'})
    #model.compile(optimizer=adam, loss={'output_focal': 'logcosh', 'output_distortion': 'logcosh'}, metrics={'output_focal': 'logcosh', 'output_distortion': 'logcosh'})

    # model_json = model.to_json()
    # with open(output_folder + "model.json", "w") as json_file:
    #     json_file.write(model_json)

    # copyfile(__file__, output_folder + os.path.basename(__file__))

    tensorboard = TensorBoard(log_dir=output_log)
    checkpointer = CustomModelCheckpoint(model_for_saving=model, filepath=output_weight + "weights_{epoch:02d}_{val_loss:.2f}.h5", save_best_only=True, monitor='val_loss', save_weights_only=True)
    early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

    generator_training = RotNetDataGenerator(input_shape=input_shape, batch_size=batch_size, one_hot=True, preprocess_func=preprocess_input, shuffle=True).generate(paths_train, labels_train)
    generator_valid = RotNetDataGenerator(input_shape=input_shape, batch_size=batch_size, one_hot=True, preprocess_func=preprocess_input, shuffle=True).generate(paths_valid, labels_valid)

    #model.fit(x=generator_training, steps_per_epoch=len(paths_train) // batch_size, epochs=nb_epoch, validation_data=generator_valid, validation_steps=len(paths_valid) // batch_size, callbacks=[tensorboard, checkpointer, early_stopping], use_multiprocessing=False, workers=1)
    history = model.fit(x=generator_training, steps_per_epoch=100, epochs=nb_epoch,
              validation_data=generator_valid, validation_steps=50,
              callbacks=[tensorboard, checkpointer], use_multiprocessing=False, workers=1)

    return history.history['val_loss'][-1]


if __name__ == '__main__':
    multiprocessing.freeze_support()
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.CmaEsSampler())
    study.optimize(main, n_trials=100)

    trial = study.best_trial

    print("Accuracy: {}".format(trial.value))
    print("Best hyperparameters: {}".format(trial.params))
