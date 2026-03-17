# Guia de GPU con RunPod -- Lab 02

Esta guia te lleva paso a paso para ejecutar las fases de embeddings y entrenamiento del RQ-VAE en una GPU remota usando [RunPod](https://runpod.io).

---

## 1. GPU Recomendada

| GPU | VRAM | Costo aprox. | Notas |
|-----|------|-------------|-------|
| **A40** | 48 GB | ~$0.39/hr | Recomendada. VRAM de sobra para KaLM-12B y RQ-VAE. |
| **RTX 4090** | 24 GB | ~$0.29/hr | Mas barata, funciona bien pero puede requerir batch mas pequeno para embeddings. |
| **A100 80GB** | 80 GB | ~$1.10/hr | Excesiva para este lab, pero si la encuentras barata, funciona perfectamente. |

> **Recomendacion:** La A40 ofrece el mejor balance entre costo y comodidad. Si tu presupuesto es ajustado, la RTX 4090 funciona bien con batches de 4 en lugar de 8 para la fase de embeddings.

---

## 2. Crear el Pod

1. Inicia sesion en [runpod.io](https://runpod.io).
2. Ve a **Pods** > **+ Deploy**.
3. Selecciona la GPU deseada (A40 o RTX 4090).
4. En **Template**, selecciona: **RunPod PyTorch 2.5+** (con CUDA 12.x).
5. Configura el disco:
   - **Container Disk:** 20 GB (suficiente para el codigo).
   - **Volume Disk:** 50 GB (para modelos y datos).
   - **Volume Mount Path:** `/workspace`
6. Haz clic en **Deploy**.

Espera a que el pod este en estado **Running** (usualmente 1-3 minutos).

---

## 3. Conectarse al Pod

Tienes dos opciones:

### Opcion A: SSH (recomendado)

RunPod te proporciona un comando SSH en la interfaz del pod. Se ve algo como:

```bash
ssh root@<pod-ip> -p <puerto> -i ~/.ssh/id_rsa
```

### Opcion B: Terminal Web

Haz clic en **Connect** > **Start Web Terminal** en la interfaz de RunPod. Se abrira una terminal en tu navegador.

---

## 4. Configurar el Entorno

Una vez dentro del pod, ejecuta los siguientes comandos:

### 4.1 Clonar tu repositorio

```bash
cd /workspace
git clone <tu-repo-url> animind
cd animind
```

> Si tu repositorio es privado, configura un token de acceso o usa SSH keys.

### 4.2 Instalar uv y dependencias

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc

cd /workspace/animind/tokenizer
uv sync
```

### 4.3 Copiar la base de datos desde tu maquina local

Desde tu **maquina local** (no desde el pod), ejecuta:

```bash
scp -P <puerto> output/anilist.sqlite root@<pod-ip>:/workspace/animind/output/
```

Reemplaza `<puerto>` y `<pod-ip>` con los valores de tu pod.

### 4.4 Crear archivo .env

```bash
cat <<'EOF' > /workspace/animind/.env
HF_TOKEN=hf_tu_token_aqui
WANDB_API_KEY=tu_api_key_aqui
EOF
```

### 4.5 Verificar GPU

```bash
python -c "import torch; print(f'CUDA disponible: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0)}'); print(f'VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB')"
```

---

## 5. Ejecutar las Fases

> **Importante:** Usa `screen` o `tmux` para que los procesos no se interrumpan si pierdes la conexion SSH.

```bash
# Iniciar una sesion de screen
screen -S animind
```

### 5.1 Fase embed (~30 minutos en A40)

```bash
cd /workspace/animind/tokenizer
uv run animind-tokenizer run --phase embed --config ./config/tokenizer.toml
```

Tiempo estimado:
- **A40 (48 GB):** ~25-35 minutos para ~17,562 animes con batch_size=8.
- **RTX 4090 (24 GB):** ~35-50 minutos con batch_size=4.

### 5.2 Fase rqvae (~1-2 horas)

```bash
uv run animind-tokenizer run --phase rqvae --config ./config/tokenizer.toml
```

Tiempo estimado:
- **Config conservador (60 epochs):** ~1.5-2 horas.
- **Config agresivo (30 epochs):** ~45-90 minutos.

> **Tip:** Monitorea el codebook usage en los logs. Si cae por debajo del 50%, considera detener el entrenamiento y ajustar hiperparametros.

### 5.3 Fase tokenize (~5 minutos)

```bash
uv run animind-tokenizer run --phase tokenize --config ./config/tokenizer.toml
```

Esta fase es rapida -- solo es inferencia sobre ~17K animes.

---

## 6. Descargar Artefactos

Desde tu **maquina local**, descarga los resultados:

```bash
# Descargar todos los artefactos de salida
scp -P <puerto> -r root@<pod-ip>:/workspace/animind/tokenizer/output/ ./output/

# O descargar archivos especificos
scp -P <puerto> root@<pod-ip>:/workspace/animind/output/semantic_ids.jsonl ./output/
scp -P <puerto> root@<pod-ip>:/workspace/animind/output/semantic_vocab.json ./output/
scp -P <puerto> root@<pod-ip>:/workspace/animind/output/semantic_id_to_anime.jsonl ./output/
scp -P <puerto> root@<pod-ip>:/workspace/animind/output/special_tokens.json ./output/
scp -P <puerto> root@<pod-ip>:/workspace/animind/output/rqvae/ ./output/rqvae/
```

No olvides descargar tambien la base de datos actualizada si es necesario:

```bash
scp -P <puerto> root@<pod-ip>:/workspace/animind/output/anilist.sqlite ./output/
```

---

## 7. Detener el Pod

Una vez que hayas descargado todos los artefactos:

1. Ve a la interfaz de RunPod.
2. Haz clic en **Stop** en tu pod.
3. Verifica que el pod este en estado **Stopped**.

> **Importante:** Un pod detenido no cobra por computo, pero si cobra por almacenamiento del volume disk (~$0.10/GB/mes). Si ya descargaste todo, puedes **Terminate** el pod para dejar de pagar por completo.

---

## 8. Estimacion de Costos

| Fase | Tiempo aprox. (A40) | Costo aprox. (A40 @ $0.39/hr) |
|------|---------------------|-------------------------------|
| Setup + transferencia | 10 min | ~$0.07 |
| Embed | 30 min | ~$0.20 |
| RQ-VAE (conservador) | 2 hrs | ~$0.78 |
| Tokenize | 5 min | ~$0.03 |
| **Total** | **~2.75 hrs** | **~$1.08** |

Con la RTX 4090 el costo es menor (~$0.80 total) pero tarda un poco mas.

Si usas la configuracion agresiva para el RQ-VAE, puedes reducir el tiempo total a ~1.5 horas (~$0.60 con A40).

---

## 9. Resolucion de Problemas

### CUDA out of memory durante embeddings

Reduce el batch_size en la configuracion del tokenizer:

```toml
[embed]
batch_size = 4  # Reducir de 8 a 4
```

### El pod se desconecta durante el entrenamiento

Si usaste `screen`, reconectate con:

```bash
screen -r animind
```

El proceso deberia seguir corriendo. Si no usaste screen y el proceso murio, puedes retomarlo desde el ultimo checkpoint:

```bash
# El trainer deberia detectar automaticamente el ultimo checkpoint
uv run animind-tokenizer run --phase rqvae --config ./config/tokenizer.toml
```

### El modelo de HuggingFace no se descarga

Verifica que tu token de HuggingFace sea valido y tenga permisos de lectura:

```bash
python -c "from huggingface_hub import HfApi; print(HfApi().whoami()['name'])"
```

Si falla, re-configura el token:

```bash
huggingface-cli login
```

### Codebook usage colapsa durante el entrenamiento

Detiene el entrenamiento y prueba:

1. Aumentar `ema_decay` (de 0.98 a 0.995).
2. Reducir `learning_rate` (de 6e-5 a 2.5e-5).
3. Aumentar `beta` (de 0.20 a 0.35).
4. Verificar que el reinicio de codigos muertos esta activo.
