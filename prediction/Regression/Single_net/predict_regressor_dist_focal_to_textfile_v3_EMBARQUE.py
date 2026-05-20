import os
import cv2
import sys
import numpy as np
import glob
import tensorflow as tf
from tensorflow.keras.applications import InceptionV3
from tensorflow.keras.layers import Dense, Flatten, Input
from tensorflow.keras.models import Model
#from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
#from tensorflow.keras.applications.vgg19 import VGG19, preprocess_input
#from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input
#from tensorflow.keras.applications import MobileNetV2
#from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input # MobileNetV2 importado
from tensorflow.keras.applications import MobileNet
from tensorflow.keras.applications.mobilenet import preprocess_input  # Para MobileNet
#from tensorflow.keras.applications.resnet50 import preprocess_input
#from keras.applications import ResNet50

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

config = tf.compat.v1.ConfigProto()
config.gpu_options.allow_growth = True
config.allow_soft_placement = True
tf.compat.v1.keras.backend.set_session(tf.compat.v1.Session(config=config))

# IMAGE_FILE_PATH_DISTORTED = "test\\299x299\\"
#IMAGE_FILE_PATH_DISTORTED = "test\\224X224\\"
IMAGE_FILE_PATH_DISTORTED = "test\\"
IMAGE_SIZE = 299
INPUT_SIZE = 299

filename_results = 'results_INCEPITION-V3_TRIAL.txt'

if os.path.exists(filename_results):
    sys.exit("file exists")

focal_start = 40
focal_end = 500
classes_focal = list(np.arange(focal_start, focal_end + 1, 10))
classes_distortion = list(np.arange(0, 61, 1) / 50.)


def get_paths(IMAGE_FILE_PATH_DISTORTED):
    """
    Get all the image files inside the given directory and return them in a list

    """
    paths_test = glob.glob(IMAGE_FILE_PATH_DISTORTED + "*.JPG")
    paths_test.sort()
    parameters = []
    labels_focal_test = []
    for path in paths_test:
        curr_parameter = float((path.split('_f_'))[1].split('_d_')[0])
        labels_focal_test.append(curr_parameter)
    labels_distortion_test = []
    for path in paths_test:
        curr_parameter = float((path.split('_d_'))[1].split('.jpg')[0])
        labels_distortion_test.append(curr_parameter)

    c = list(zip(paths_test, labels_focal_test, labels_distortion_test))
    paths_test, labels_focal_test, labels_distortion_test = zip(*c)
    paths_test, labels_focal_test, labels_distortion_test = list(paths_test), list(labels_focal_test), list(
        labels_distortion_test)
    labels_test = [list(a) for a in zip(labels_focal_test, labels_distortion_test)]

    return paths_test, labels_test

paths_test, labels_test = get_paths(IMAGE_FILE_PATH_DISTORTED)

print(len(paths_test), 'test samples')

with tf.device('/gpu:0'):
    ################################################################################################################
    ################################# CARREGANDO O MODELO TREINO E SALVO EM .h5 ####################################
    # Caminho para o modelo salvo
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    path_to_model = "best_model.h5"

    # Definindo o dispositivo para GPU
    # Carregar o modelo salvo
    model = load_model(path_to_model)

    # Exibir a estrutura do modelo para verificação
    ################################################################################################################
    ################################################################################################################
    

    print(model.summary())

    n_acc_focal = 0
    n_acc_dist = 0
    print(len(paths_test))
    file = open(filename_results, 'a')
    for i, path in enumerate(paths_test):
        if i % 1000 == 0:
            print(i,' ',len(paths_test))
        image = cv2.imread(path)
        image = cv2.resize(image,(INPUT_SIZE,INPUT_SIZE))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image / 255.
        image = image - 0.5
        image = image * 2.
        image = np.expand_dims(image,0)

        image = preprocess_input(image)

        # loop
        prediction_focal = model.predict(image)[0]
        prediction_dist = model.predict(image)[1]

        if np.argmax(prediction_focal[0]) == labels_test[i][0]:
            n_acc_focal = n_acc_focal + 1
        if np.argmax(prediction_dist[0]) == labels_test[i][1]:
            n_acc_dist = n_acc_dist + 1

        curr_focal_label = labels_test[i][0]
        curr_focal_pred = (prediction_focal[0][0] * (focal_end+1. - focal_start*1.) + focal_start*1. ) * (IMAGE_SIZE*1.0) / (INPUT_SIZE*1.0)
        curr_dist_label = labels_test[i][1]
        curr_dist_pred = prediction_dist[0][0]*1.2
        file.write(path + '\tlabel_focal\t' + str(curr_focal_label) + '\tprediction_focal\t' + str(curr_focal_pred) + '\tlabel_dist\t' + str(curr_dist_label) + '\tprediction_dist\t' + str(curr_dist_pred)+'\n')

    print('focal:')
    print(n_acc_focal)
    print(len(paths_test))
    print(n_acc_focal*1.0/(len(paths_test)*1.0))

    print('dist:')
    print(n_acc_dist)
    print(len(paths_test))
    print(n_acc_dist * 1.0 / (len(paths_test) * 1.0))
    file.close()
