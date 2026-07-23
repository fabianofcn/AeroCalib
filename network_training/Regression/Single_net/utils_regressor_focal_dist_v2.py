import math
from copy import deepcopy

import cv2
import numpy as np
import random
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow.keras.preprocessing.image import Iterator
from tensorflow.keras.utils import to_categorical
from tensorflow.keras import backend as K
from tensorflow.keras.callbacks import Callback
import multiprocessing

from functools import wraps

def threadsafe_generator(func):
    """Decorador que garante thread-safety para geradores (substitui API privada do TF)."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)
    return wrapper

IMAGE_WIDTH = 299
IMAGE_HEIGHT = 299
PI = math.pi

# Create Dictionaries
ROTATE = {}
ANGLE = {}
SLICE = {}

class CustomModelCheckpoint(Callback):
    def __init__(self, model_for_saving, filepath, monitor='val_loss', verbose=0,
                 save_best_only=False, save_weights_only=False,
                 mode='auto', period=1):
        super(CustomModelCheckpoint, self).__init__()
        self.monitor = monitor
        self.verbose = verbose
        self.filepath = filepath
        self.save_best_only = save_best_only
        self.save_weights_only = save_weights_only
        self.period = period
        self.epochs_since_last_save = 0
        self.model_for_saving = model_for_saving
        self.mode = mode

        if mode == 'min':
            self.monitor_op = np.less
            self.best = np.Inf
        elif mode == 'max':
            self.monitor_op = np.greater
            self.best = -np.Inf
        else:  # auto mode
            if 'acc' in self.monitor or self.monitor.startswith('fmeasure'):
                self.monitor_op = np.greater
                self.best = -np.Inf
            else:
                self.monitor_op = np.less
                self.best = np.Inf

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        self.epochs_since_last_save += 1
        if self.epochs_since_last_save >= self.period:
            self.epochs_since_last_save = 0
            filepath = self.filepath.format(epoch=epoch + 1, **logs)
            if self.save_best_only:
                current = logs.get(self.monitor)
                if current is not None and self.monitor_op(current, self.best):
                    if self.verbose > 0:
                        print('\nEpoch %05d: %s improved from %0.5f to %0.5f,'
                              ' saving model to %s' % (epoch + 1, self.monitor, self.best, current, filepath))
                    self.best = current
                    if self.save_weights_only:
                        self.model_for_saving.save_weights(filepath, overwrite=True)
                    else:
                        self.model_for_saving.save(filepath, overwrite=True)
                else:
                    if self.verbose > 0:
                        print('\nEpoch %05d: %s did not improve' % (epoch + 1, self.monitor))
            else:
                if self.verbose > 0:
                    print('\nEpoch %05d: saving model to %s' % (epoch + 1, filepath))
                if self.save_weights_only:
                    self.model_for_saving.save_weights(filepath, overwrite=True)
                else:
                    self.model_for_saving.save(filepath, overwrite=True)


def angle_difference(x, y):
    return 180 - abs(abs(x - y) - 180)


def angle_error(y_true, y_pred):
    diff = angle_difference(K.argmax(y_true), K.argmax(y_pred))
    return K.mean(K.abs(diff), axis=-1)


def slice_image(image, slice_dict):
    if slice_dict == 0:
        return image
    else:
        map_coordinate = SLICE[slice_dict]
        map_x, map_y = map_coordinate
        return cv2.remap(image, map_x, map_y, cv2.INTER_NEAREST)


def add_noise(image):
    row, col, ch = image.shape
    mean = 0
    var = 0.1
    sigma = var ** 0.5
    gauss = np.random.normal(mean, sigma, (row, col, ch))
    gauss = gauss.reshape(row, col, ch)
    noisy = image + gauss
    return np.clip(noisy.astype('uint8'), 0, 255)


def add_contrast_brightness(image):
    contrast = np.random.uniform(0.9, 1.1)
    brightness = np.random.randint(-5, 5)
    adjusted = np.clip(image * contrast + brightness, 0, 255)
    return adjusted.astype('uint8')


def blur_randomly(image):
    std = np.random.uniform(0, 1.5)
    return cv2.GaussianBlur(image, (5, 5), std)


def erase_randomly(image):
    if random.getrandbits(1):
        w, h = IMAGE_WIDTH, IMAGE_HEIGHT
        area = random.uniform(0.1, 0.6)
        w_occlusion = random.randint(int(w * 0.1), int(w * area))
        h_occlusion = random.randint(int(h * 0.1), int(h * area))
        rectangle = np.random.rand(h_occlusion, w_occlusion, 3) * 255
        x1 = random.randint(0, w - w_occlusion)
        y1 = random.randint(0, h - h_occlusion)
        image[y1:y1+h_occlusion, x1:x1+w_occlusion, :] = rectangle
    return image


def rotate_image(image, rotation_number):
    map_coordinate = ROTATE[rotation_number]
    map_x, map_y = map_coordinate
    rotate_coin = np.random.randint(3)
    if rotate_coin == 0:
        return cv2.remap(image, map_x, map_y, cv2.INTER_NEAREST)
    elif rotate_coin == 1:
        return cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR)
    else:
        return cv2.remap(image, map_x, map_y, cv2.INTER_CUBIC)


def generate_rotated_sliced_image(image, rotation_number, sliced_dict):
    sliced_image = slice_image(image, sliced_dict)
    rotated_image = rotate_image(sliced_image, rotation_number)
    return rotated_image


class RotNetDataGenerator:
    def __init__(self, input_shape=None, color_mode='rgb', batch_size=64, one_hot=True,
                 preprocess_func=None, rotate=True, sliced=True, flip=True, contrast_and_brightness=True,
                 shuffle=False, seed=None):
        self.input_shape = input_shape
        self.color_mode = color_mode
        self.batch_size = batch_size
        self.one_hot = one_hot
        self.preprocess_func = preprocess_func
        self.rotate = rotate
        self.sliced = sliced
        self.flip = flip
        self.contrast_and_brightness = contrast_and_brightness
        self.shuffle = shuffle
        self.seed = seed

    @threadsafe_generator
    def generate(self, image_paths, labels):
        while True:
            if self.shuffle:
                c = list(zip(image_paths, labels))
                random.shuffle(c)
                image_paths, labels = zip(*c)

            imax = int(len(image_paths) / self.batch_size)
            for i in range(imax):
                start_index = i * self.batch_size
                end_index = (i + 1) * self.batch_size
                image_paths_temp = image_paths[start_index:end_index]
                labels_temp = labels[start_index:end_index]

                X, y = self.__data_generation(image_paths_temp, labels_temp)
                yield X, y
                del X, y
            del image_paths_temp, labels_temp

    def __data_generation(self, image_paths_temp, labels_temp):
        batch_x = np.zeros((self.batch_size,) + self.input_shape, dtype='float32')
        batch_label_focal = []
        batch_label_distortion = []

        for index, current_path in enumerate(image_paths_temp):
            image = cv2.imread(current_path)
            if image is None:
                raise FileNotFoundError(f"Imagem não pôde ser lida: {current_path}")
            if self.color_mode == 'rgb':
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            if random.getrandbits(1):
                image = add_noise(image)
            if random.getrandbits(1):
                image = add_contrast_brightness(image)
            if self.flip:
                if random.getrandbits(1):
                    image = cv2.flip(image, 1)

            # Mantém em uint8 [0,255]; preprocess_input do backbone fará a normalização correta
            batch_x[index] = deepcopy(image.astype('float32'))

            batch_label_focal.append(labels_temp[index][0])
            batch_label_distortion.append(labels_temp[index][1])

            del image

        del labels_temp
        del image_paths_temp

        batch_label_focal = np.array(batch_label_focal)
        batch_label_distortion = np.array(batch_label_distortion)

        if self.preprocess_func:
            batch_x = self.preprocess_func(batch_x)

        return batch_x, {'output_focal': batch_label_focal, 'output_distortion': batch_label_distortion}
