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
from tensorflow.keras.applications.resnet50 import preprocess_input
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