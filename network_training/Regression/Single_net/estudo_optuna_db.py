import optuna
import plotly.io as pio
import os  # Para manipulação de caminhos multiplataforma
from optuna.visualization import plot_optimization_history, plot_param_importances, plot_parallel_coordinate

# Configurar o backend para exibição no Colab
# pio.renderers.default = 'colab'

# Defina o caminho para o arquivo .db
study_path = r'C:\Users\Master\OneDrive\Documents\Pycharm Projects\DeepCalib\network_training\Regression\Single_net\new_logs\20250114-120549\mobilenet'
storage_url = f'sqlite:///{study_path}'

# Verificar e carregar o estudo
try:
    studies = optuna.study.get_all_study_summaries(storage=storage_url)
    if not studies:
        raise ValueError("Nenhum estudo foi encontrado no arquivo de banco de dados fornecido.")
    print("Estudos disponíveis no banco de dados:")
    for study_summary in studies:
        print(f"- {study_summary.study_name}")

    # Definir o nome do estudo e carregar
    study_name = 'mobilenet_study'  # Ajuste conforme necessário
    study = optuna.load_study(study_name=study_name, storage=storage_url)
    print(f"Estudo '{study_name}' carregado com sucesso.")

    # Verificar se há trials no estudo
    print(f"Número de trials no estudo: {len(study.trials)}")
    if len(study.trials) == 0:
        raise ValueError("O estudo está vazio e não contém dados para gerar gráficos.")
except Exception as e:
    print(f"Erro ao carregar o estudo: {e}")
    raise

# Gerar gráficos do dashboard
try:
    # 1. Histórico de otimização
    fig1 = optuna.visualization.plot_optimization_history(study)
    pio.show(fig1)

    # 2. Importância de parâmetros
    fig2 = optuna.visualization.plot_param_importances(study)
    pio.show(fig2)

    # 3. Gráfico de contornos
    fig3 = optuna.visualization.plot_contour(study)
    pio.show(fig3)

    # 4. Gráfico de coordenadas paralelas
    fig4 = optuna.visualization.plot_parallel_coordinate(study)
    pio.show(fig4)

    # 5. Gráfico de valores intermediários
    fig5 = optuna.visualization.plot_intermediate_values(study)
    pio.show(fig5)

    # Diretório para salvar os gráficos
    save_dir = r'C:\Users\Master\OneDrive\Documents\Pycharm Projects\DeepCalib\network_training\Regression\Single_net\new_logs\20250114-120549'
    os.makedirs(save_dir, exist_ok=True)  # Garante que o diretório existe

    # Salvar gráficos localmente
    fig1.write_html(os.path.join(save_dir, 'optimization_history.html'))
    fig2.write_html(os.path.join(save_dir, 'param_importances.html'))
    fig3.write_html(os.path.join(save_dir, 'contour_plot.html'))
    fig4.write_html(os.path.join(save_dir, 'parallel_coordinate.html'))
    fig5.write_html(os.path.join(save_dir, 'intermediate_values.html'))

    print("Os gráficos foram gerados e salvos como arquivos HTML no diretório atual.")
except Exception as e:
    print(f"Erro ao gerar os gráficos: {e}")
    raise