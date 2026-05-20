import os
from PIL import Image

# Caminhos das pastas
#input_folder = 'E:\\DATASET_IMAGENS-360_AEROCALIB\\Matterport3D'
#input_folder = 'E:\\DATASET_IMAGENS-360_AEROCALIB\\SunCG'
input_folder = 'E:\\DATASET_IMAGENS-360_AEROCALIB\Stanford2D3D\\area6'
output_folder = 'C:\\Users\\Master\\Documents\\Pycharm Projects\\DeepCalib\\dataset\\SUN360\\train\\RGB\\360_PNG-JPG'

# Criar a pasta de saída se não existir
os.makedirs(output_folder, exist_ok=True)

# Iterar sobre todos os arquivos na pasta de entrada
for filename in os.listdir(input_folder):
    if filename.endswith('.png'):
        # Abrir a imagem PNG
        img = Image.open(os.path.join(input_folder, filename))

        # Converter o nome do arquivo para .jpg
        jpg_filename = os.path.splitext(filename)[0] + '.jpg'

        # Salvar a imagem como JPEG
        img.convert('RGB').save(os.path.join(output_folder, jpg_filename), 'JPEG')

print('Conversão concluída!')
