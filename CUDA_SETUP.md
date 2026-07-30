# Guia de Configuração do Ambiente GPU — AeroCalib

**Projeto:** AeroCalib — Treinamento de Rede Neural com GPU  
**Sistema Operativo:** Windows 10/11 (64-bit)  
**Data:** 2026-07-30

---

## Pré-requisitos de Hardware e Driver

- **GPU**: NVIDIA RTX 4000 Ada Generation (ou qualquer GPU NVIDIA)
- **Driver NVIDIA**: 580.97 ou superior (suporte a CUDA 13.0)

Verificar GPU e driver instalados:

```powershell
nvidia-smi
```

Saída esperada (exemplo):
```
NVIDIA-SMI 580.97   Driver Version: 580.97   CUDA Version: 13.0
GPU 0: NVIDIA RTX 4000 Ada Generation
```

---

## Passo 1 — Instalar o CUDA Toolkit 11.2

> TensorFlow 2.10 requer **CUDA 11.2** — última versão com suporte nativo a GPU no Windows sem WSL2.

1. Acesse: https://developer.nvidia.com/cuda-11.2.0-download-archive
2. Selecione:
   - Operating System: **Windows**
   - Architecture: **x86_64**
   - Version: **10** (funciona para Windows 10 e 11)
   - Installer Type: **exe (local)**
3. Baixe e execute o instalador
4. Escolha a instalação **Express (recomendado)**

Após instalar, confirmar DLLs presentes:

```powershell
Get-ChildItem "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.2\bin" -Filter "cudart64*"
```

Confirmar que o PATH do sistema foi atualizado:

```powershell
[System.Environment]::GetEnvironmentVariable("PATH","Machine") -split ";" | Where-Object { $_ -like "*CUDA*" }
```

Saída esperada:
```
C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.2\bin
C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.2\libnvvp
```

---

## Passo 2 — Instalar o cuDNN 8.1

> O cuDNN fornece a DLL `cudnn64_8.dll` exigida pelo TensorFlow.

1. Crie uma conta gratuita em: https://developer.nvidia.com
2. Acesse: https://developer.nvidia.com/rdp/cudnn-archive
3. Baixe: **cuDNN v8.1.x for CUDA 11.0, 11.1, 11.2** (arquivo `.zip`)
4. Extraia o `.zip` e copie os arquivos manualmente:

   | Arquivo de origem (pasta extraída) | Pasta de destino                                                        |
   |------------------------------------|-------------------------------------------------------------------------|
   | `bin\cudnn64_8.dll`                | `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.2\bin\`        |
   | `include\cudnn*.h`                 | `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.2\include\`    |
   | `lib\x64\cudnn*.lib`               | `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.2\lib\x64\`    |

Confirmar que o cuDNN foi copiado corretamente:

```powershell
Get-ChildItem "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.2\bin" -Filter "cudnn*"
```

Saída esperada:
```
cudnn64_8.dll
```

---

## Passo 3 — Instalar o Gerenciador de Pacotes `uv`

> O `uv` é usado para gerenciar versões do Python e ambientes virtuais de forma isolada.

Verificar se o `uv` já está instalado:

```powershell
uv --version
```

Se não estiver instalado, execute:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

---

## Passo 4 — Instalar Python 3.10 via uv

> TensorFlow 2.10 suporta Python **3.7 a 3.10**. Python 3.11+ é incompatível com esta versão do TF.

```powershell
uv python install 3.10
```

Confirmar instalação:

```powershell
uv python list | Select-String "3.10"
```

---

## Passo 5 — Criar o Ambiente Virtual do Projeto

```powershell
cd C:\Users\fabiano.nogueira\AeroCalib
uv venv .venv --python 3.10
```

Saída esperada:
```
Using CPython 3.10.20
Creating virtual environment at: .venv
Activate with: .venv\Scripts\activate
```

---

## Passo 6 — Instalar TensorFlow 2.10.1 e Dependências

```powershell
uv pip install --python .venv\Scripts\python.exe tensorflow==2.10.1 tensorflow-hub==0.12.0 optuna==3.0.3 numpy==1.24.2
```

Confirmar instalação:

```powershell
.venv\Scripts\python.exe -c "import tensorflow; import tensorflow_hub; import optuna; import numpy; print('OK')"
```

---

## Passo 6b — Verificar TensorFlow (antes do CUDA)

> Esta etapa confirma que o TensorFlow foi instalado corretamente e identifica exatamente quais DLLs do CUDA estão faltando.

```powershell
.venv\Scripts\python.exe -c "import tensorflow as tf; print('TF:', tf.__version__); print('GPU:', tf.config.list_physical_devices('GPU'))"
```

**Saída esperada neste momento (sem CUDA instalado):**
```
W tensorflow/stream_executor/platform/default/dso_loader.cc:64] Could not load dynamic library 'cudart64_110.dll'
W tensorflow/stream_executor/platform/default/dso_loader.cc:64] Could not load dynamic library 'cublas64_11.dll'
W tensorflow/stream_executor/platform/default/dso_loader.cc:64] Could not load dynamic library 'cudnn64_8.dll'
Skipping registering GPU devices...
TF: 2.10.1
GPU: []
```

Esta saída é **normal e esperada** — confirma que:
- O TensorFlow 2.10.1 foi instalado com sucesso
- As DLLs do CUDA ainda não estão presentes (serão fornecidas pelos Passos 1 e 2)
- O driver NVIDIA (580.97) suporta CUDA 13.0, sendo **totalmente compatível** com CUDA 11.2

> Após concluir os **Passos 1 e 2** (CUDA Toolkit + cuDNN), repita este comando. A GPU deverá aparecer na lista.

---

## Passo 7 — Configurar o Interpretador no VS Code

1. Abra o VS Code no workspace `AeroCalib`
2. Pressione `Ctrl+Shift+P`
3. Digite e selecione: **Python: Select Interpreter**
4. Escolha o interpretador:
   ```
   C:\Users\fabiano.nogueira\AeroCalib\.venv\Scripts\python.exe
   ```

---

## Passo 8 — Verificar a Detecção da GPU

> **Importante:** Abra um **novo terminal** no VS Code. Terminais abertos antes da instalação do CUDA não têm o PATH atualizado.

```powershell
cd C:\Users\fabiano.nogueira\AeroCalib
.venv\Scripts\python.exe -c "import tensorflow as tf; print('TF:', tf.__version__); print('GPU:', tf.config.list_physical_devices('GPU'))"
```

**Saída esperada:**
```
TF: 2.10.1
GPU: [PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]
```

### Solução de Problemas — PATH desatualizado

Se o terminal foi aberto antes da instalação do CUDA e as DLLs não são encontradas, recarregue o PATH manualmente na sessão atual:

```powershell
$env:PATH = [System.Environment]::GetEnvironmentVariable("PATH","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("PATH","User")
```

---

## Resumo das Versões Utilizadas

| Componente        | Versão   |
|-------------------|----------|
| NVIDIA Driver     | 580.97   |
| CUDA Toolkit      | 11.2     |
| cuDNN             | 8.1      |
| Python            | 3.10.20  |
| TensorFlow        | 2.10.1   |
| tensorflow-hub    | 0.12.0   |
| optuna            | 3.0.3    |
| numpy             | 1.24.2   |

---

## Por que TensorFlow 2.10?

O TensorFlow **2.10 é a última versão com suporte nativo a GPU no Windows** sem WSL2.
Versões 2.11+ no Windows rodam apenas em CPU (a menos que se use WSL2 ou Linux).

O driver NVIDIA 580.97 suporta CUDA até a versão 13.0, sendo **totalmente compatível** com o CUDA 11.2 exigido pelo TensorFlow 2.10 (compatibilidade retroativa).
