import os
import cv2
import numpy as np
from tqdm import tqdm

# Caminhos das pastas
input_dir = 'IMAGENS_CORRIGIDAS'
output_dir = 'IMAGENS_INPAINTED'

# Cria a pasta de saída se não existir
os.makedirs(output_dir, exist_ok=True)

# Lista as imagens JPEG da pasta de entrada
image_files = [f for f in os.listdir(input_dir) if f.lower().endswith('.jpg')]

for filename in tqdm(image_files, desc="Aplicando inpainting"):
    input_path = os.path.join(input_dir, filename)
    output_path = os.path.join(output_dir, filename)

    # Carrega imagem
    img = cv2.imread(input_path)
    if img is None:
        print(f"[AVISO] Imagem inválida: {filename}")
        continue

    # Cria máscara de pixels pretos (sem informação)
    mask = cv2.inRange(img, (0, 0, 0), (0, 0, 0))

    # Aplica inpainting com o método TELEA (ou use INPAINT_NS se quiser testar)
    inpainted = cv2.inpaint(img, mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)

    # Salva imagem corrigida
    cv2.imwrite(output_path, inpainted)

print("Processamento concluído com inpainting.")
