import os
import glob

IMAGE_FILE_PATH_DISTORTED = "all_images_new\\"

# Cria subdiretórios se não existirem
subdirs = ['train\\', 'test\\', 'valid\\']
for subdir in subdirs:
    if not os.path.exists(IMAGE_FILE_PATH_DISTORTED + subdir):
        os.makedirs(IMAGE_FILE_PATH_DISTORTED + subdir)

# Lista e ordena os caminhos das imagens
paths = glob.glob(IMAGE_FILE_PATH_DISTORTED + "*.jpg")
paths.sort()

# Move as imagens para os subdiretórios de treinamento, teste e validação
for i, path in enumerate(paths[:int(len(paths)*0.8)]):
    os.rename(path, IMAGE_FILE_PATH_DISTORTED + 'train\\' + os.path.basename(path))
    if i % 10000 == 0:
        print(i, '|', int(len(paths) * 0.8))
print('train done')

for path in paths[int(len(paths)*0.8):int(len(paths)*0.9)]:
    os.rename(path, IMAGE_FILE_PATH_DISTORTED + 'test\\' + os.path.basename(path))

for path in paths[int(len(paths)*0.9):]:
    os.rename(path, IMAGE_FILE_PATH_DISTORTED + 'valid\\' + os.path.basename(path))
