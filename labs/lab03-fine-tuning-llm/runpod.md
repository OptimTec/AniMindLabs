# Lab 03 -- Configuracion en RunPod

Esta guia detalla como ejecutar el entrenamiento del Lab 03 en una GPU remota usando
[RunPod](https://www.runpod.io/).

---

## Requisitos de hardware

| Componente | Minimo | Recomendado |
|---|---|---|
| GPU | A40 48GB | A100 80GB |
| RAM del sistema | 32GB | 64GB |
| Almacenamiento | 100GB | 200GB |
| CUDA | 12.x | 12.x |

El modelo DeepSeek-R1-Distill-Qwen-7B en bf16 ocupa ~14GB de VRAM. Con LoRA, optimizer
states y activaciones, el consumo total durante entrenamiento es de ~35-45GB. Una A40
(48GB) es suficiente; una A100 (80GB) da margen comodo.

---

## Estimacion de costos

| Fase | Tiempo estimado (A40) | Tiempo estimado (A100) |
|---|---|---|
| Preparacion (prep) | ~10 minutos | ~10 minutos |
| Entrenamiento Fase 1 | ~1.5-3 horas | ~1-2 horas |
| Entrenamiento Fase 2 | ~2-3.5 horas | ~1.5-2.5 horas |
| Evaluacion (eval) | ~30 minutos | ~20 minutos |
| **Total** | **~4-7 horas** | **~3-5 horas** |

A precios tipicos de RunPod (~$0.80/hr para A40, ~$1.50/hr para A100), el costo total
es de **~$3-8 USD**.

---

## Paso 1: Crear el pod

1. Inicia sesion en [runpod.io](https://www.runpod.io/).
2. Ve a **Pods** > **Deploy**.
3. Selecciona una GPU A40 o A100.
4. Usa el template **RunPod PyTorch 2.5+ CUDA 12.x**.
5. Configura el almacenamiento de disco en al menos 100GB.
6. Despliega el pod.

---

## Paso 2: Conectarse por SSH

Una vez que el pod este activo, copia el comando SSH que proporciona RunPod:

```bash
ssh root@<pod-ip> -p <port> -i ~/.ssh/id_rsa
```

Verifica que la GPU este disponible:

```bash
nvidia-smi
```

Debe mostrar tu A40 o A100 con los drivers de CUDA 12.x.

---

## Paso 3: Clonar el repositorio e instalar dependencias

```bash
# Clonar el repositorio
git clone https://github.com/<tu-usuario>/animind.git
cd animind/recommender

# Instalar uv si no esta disponible
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc

# Instalar dependencias del proyecto
uv sync
```

---

## Paso 4: Copiar artefactos del Lab 02

Necesitas dos artefactos del Lab 02 en el pod:

1. **semantic_ids/** -- Directorio con los archivos de Semantic IDs.
2. **anilist.sqlite** -- Base de datos con interacciones usuario-anime.

Opciones para transferirlos:

**Opcion A: scp desde tu maquina local**

```bash
# Desde tu maquina local
scp -P <port> -i ~/.ssh/id_rsa \
    ./output/semantic_ids.jsonl \
    root@<pod-ip>:/root/animind/recommender/data/

scp -P <port> -i ~/.ssh/id_rsa \
    ./output/anilist.sqlite \
    root@<pod-ip>:/root/animind/recommender/data/
```

**Opcion B: descargar desde HuggingFace / Google Drive**

Si subiste los artefactos a un repositorio HuggingFace o Google Drive, descargalos
directamente en el pod:

```bash
# Ejemplo con huggingface-cli
huggingface-cli download <tu-usuario>/animind-data \
    --local-dir ./data/ \
    --include "semantic_ids.jsonl" "anilist.sqlite"
```

---

## Paso 5: Ejecutar la fase de preparacion

Si no generaste los JSONL de entrenamiento localmente, hazlo en el pod:

```bash
uv run animind-recommender run --phase prep --config ./config/recommender.toml
```

Este comando genera los pools de tareas A/B/C/D, los mezcla segun las proporciones de
cada fase y exporta los JSONL de entrenamiento. Toma aproximadamente 10 minutos.

Verifica que se generaron los archivos:

```bash
ls -lh ./data/train/
# Debe mostrar phase1_train.jsonl y phase2_train.jsonl
```

---

## Paso 6: Ejecutar el entrenamiento (modo desacoplado)

Usa el flag `-d` para ejecutar en modo desacoplado (detached). Esto permite que el
entrenamiento continue aunque cierres la sesion SSH:

```bash
uv run animind-recommender run --phase train --config ./config/recommender.toml -d
```

El proceso se ejecuta en segundo plano. Puedes cerrar la terminal de forma segura.

---

## Paso 7: Monitorear el progreso

Reconectate al pod y usa el comando attach para ver los logs en tiempo real:

```bash
uv run animind-recommender attach --config ./config/recommender.toml --follow
```

Esto muestra:

- Loss de entrenamiento por step.
- Metricas de evaluacion cada 1,000 steps.
- Perplexity de WikiText-2 cada 2,000 steps.
- Tiempo estimado restante.

Para verificar el estado sin seguir los logs:

```bash
uv run animind-recommender attach --config ./config/recommender.toml
```

---

## Paso 8: Ejecutar la evaluacion

Una vez terminado el entrenamiento de ambas fases:

```bash
uv run animind-recommender run --phase eval --config ./config/recommender.toml
```

Esto carga el modelo base con los adaptadores LoRA, ejecuta las metricas sobre el
conjunto de prueba y genera el casebook de predicciones.

---

## Paso 9: Descargar resultados

Descarga los artefactos importantes a tu maquina local:

```bash
# Desde tu maquina local
scp -r -P <port> -i ~/.ssh/id_rsa \
    root@<pod-ip>:/root/animind/recommender/output/adapters/ \
    ./output/adapters/

scp -r -P <port> -i ~/.ssh/id_rsa \
    root@<pod-ip>:/root/animind/recommender/output/eval/ \
    ./output/eval/

scp -P <port> -i ~/.ssh/id_rsa \
    root@<pod-ip>:/root/animind/recommender/output/eval/casebook.jsonl \
    ./output/eval/
```

Archivos que debes conservar:

| Archivo/Directorio | Descripcion |
|---|---|
| `output/adapters/` | Adaptadores LoRA (los pesos entrenados) |
| `output/eval/metrics.json` | Metricas de evaluacion agregadas |
| `output/eval/casebook.jsonl` | Predicciones individuales para inspeccion |
| `output/eval/perplexity.json` | Resultados de WikiText-2 perplexity |

---

## Consejos importantes

### No detengas el pod durante el entrenamiento

Si detienes (stop) el pod mientras el entrenamiento esta en curso, perderas el progreso
desde el ultimo checkpoint. Si necesitas pausar, espera a que se guarde un checkpoint.

### Usa auto_resume para recuperacion

La configuracion `auto_resume=true` en `recommender.toml` permite que el entrenamiento
se reanude automaticamente desde el ultimo checkpoint si el proceso se interrumpe
(por ejemplo, por un reinicio del pod o un error transitorio de GPU).

```bash
# Si el entrenamiento se interrumpio, simplemente ejecuta de nuevo:
uv run animind-recommender run --phase train --config ./config/recommender.toml -d
```

### Detener el entrenamiento manualmente

Si necesitas detener el entrenamiento de forma limpia (guardando un checkpoint):

```bash
uv run animind-recommender run --kill --config ./config/recommender.toml
```

Esto envia una senal de terminacion graciosa que guarda el estado actual antes de salir.

### Verificar el uso de GPU

```bash
# Ver uso de VRAM en tiempo real
watch -n 1 nvidia-smi
```

El uso de VRAM deberia estabilizarse despues de los primeros steps. Si ves que crece
continuamente, algo esta mal (posible memory leak).
