from tensorflow.keras.models import load_model
from tensorflow.keras.utils import plot_model

# Caminho do modelo .h5
model = load_model("best_model.h5")

# Exibe resumo da arquitetura
model.summary()

# Gera imagem da arquitetura (útil para artigo IEEE)
plot_model(model,
           to_file="arquitetura_rede.png",
           show_shapes=True,
           show_layer_names=True,
           expand_nested=True)

print("Imagem da arquitetura salva como: arquitetura_rede.png")
