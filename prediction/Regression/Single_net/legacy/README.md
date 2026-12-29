# Scripts legados (InceptionV3)

Estes scripts reconstroem a arquitetura **InceptionV3** usada nas primeiras versões do projeto e têm inconsistências conhecidas (preprocessamento trocado, `load_model` em checkpoints que só têm pesos, divergência `.jpg`/`.JPG`, limites de desnormalização antigos). Documentado em detalhe na página [Inferência](https://github.com/fabianofcn/AeroCalib/wiki/Inferencia) da Wiki.

Mantidos apenas como referência histórica. **Para inferência com os backbones atuais (MobileNet/ViT), use** [`../predict_regressor_dist_focal_v4.py`](../predict_regressor_dist_focal_v4.py).
