import cv2
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from tqdm import tqdm

image_path = 'IMAGENS_BRUTAS/G0018478.JPG'
excel_path = 'Tabela Conversão_GoPRO_W_modeloC6K.xlsx'

img = cv2.imread(image_path)
if img is None:
    raise FileNotFoundError(f'Imagem não encontrada: {image_path}')
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

col_map = pd.read_excel(excel_path, sheet_name='coluna', header=None).values
row_map = pd.read_excel(excel_path, sheet_name='linha', header=None).values

# Tamanho da imagem corrigida igual ao tamanho das tabelas
corr_h, corr_w = row_map.max() + 1, col_map.max() + 1
corrected_img = np.zeros((corr_h, corr_w, 3), dtype=np.uint8)

h, w = img.shape[:2]
for i in tqdm(range(h), desc="Processando linhas"):
    for j in range(w):
        new_i = int(row_map[i, j])
        new_j = int(col_map[i, j])
        corrected_img[new_i, new_j] = img[i, j]

plt.figure(figsize=(16,8))
plt.subplot(1, 2, 1)
plt.title('Original')
plt.imshow(img)
plt.axis('off')
plt.subplot(1, 2, 2)
plt.title('Corrigida')
plt.imshow(corrected_img)
plt.axis('off')
plt.show()

output_path = 'IMAGENS_CORRIGIDAS/G0018478_corrigida.jpg'
cv2.imwrite(output_path, cv2.cvtColor(corrected_img, cv2.COLOR_RGB2BGR))
print(f'Imagem corrigida salva em: {output_path}')
