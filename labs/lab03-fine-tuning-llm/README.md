# Lab 03 -- Fine-Tuning de LLM

| Campo | Detalle |
|---|---|
| Duracion estimada | ~5 horas de trabajo activo + tiempo de GPU |
| Resultado | Modelo DeepSeek-R1 + adaptadores LoRA capaces de recomendar anime con Semantic IDs |
| Herramientas | Python 3.11+, transformers, peft, trl, bitsandbytes, torch, uv |
| Prerequisitos | Lab 02 completado (semantic_ids.jsonl y anilist.sqlite disponibles) |

---

## 1. Contexto

En los labs anteriores construimos dos piezas fundamentales:

1. Una base de datos con millones de interacciones usuario-anime (Lab 01).
2. Un sistema de Semantic IDs que convierte cada anime en una secuencia de 8 tokens discretos mediante RQ-VAE (Lab 02).

Ahora toca la pieza central: **ensenarle a un LLM el "idioma del anime"**. Los Semantic IDs
son, en esencia, palabras nuevas que el modelo nunca ha visto. Nuestro trabajo es hacer que
el modelo aprenda a:

- **Asociar** cada secuencia de tokens con un anime concreto (titulo, generos, sinopsis).
- **Predecir** que anime falta en una secuencia de visualizacion.
- **Recomendar** anime nuevo dado un historial de preferencias.
- **Razonar** sobre por que cierta recomendacion tiene sentido.

La analogia es directa: cuando un humano aprende un idioma nuevo, primero memoriza vocabulario
(asociar palabras con conceptos), luego aprende a completar oraciones, y finalmente puede
generar texto original. Nuestro fine-tuning sigue exactamente esas etapas.

### Modelo base

Usamos **deepseek-ai/DeepSeek-R1-Distill-Qwen-7B**. Es un modelo de 7 mil millones de
parametros destilado de DeepSeek-R1, con buenas capacidades de razonamiento y un tamano
manejable para fine-tuning en una sola GPU de 48GB.

### Escala del entrenamiento

| Concepto | Valor |
|---|---|
| Ejemplos totales | ~400,000 |
| Tokens nuevos | ~16,400 semanticos + 6 especiales |
| Parametros entrenables (LoRA) | ~0.5% del total |
| Fases de entrenamiento | 2 (linking + reasoning) |
| GPU minima | A40 48GB (A100 80GB ideal) |

---

## 2. LoRA (teoria)

### El problema del fine-tuning completo

Un modelo de 7B parametros ocupa ~14GB en bf16. Hacer fine-tuning completo (actualizar
todos los parametros) requiere almacenar:

- Los parametros del modelo (~14GB).
- Los gradientes (~14GB).
- Los estados del optimizador Adam (~28GB para momentos de primer y segundo orden).

Total: ~56GB solo para el entrenamiento, sin contar activaciones ni datos. Es impracticable
en la mayoria de GPUs.

### Parameter-Efficient Fine-Tuning (PEFT)

La familia de tecnicas PEFT busca entrenar solo una fraccion de los parametros. LoRA
(Low-Rank Adaptation) es la mas popular y la que usaremos.

### La idea detras de LoRA

La intuicion clave es que **las actualizaciones de pesos durante el fine-tuning tienen
rango intrinseco bajo**. Es decir, aunque la matriz de pesos W es de dimension
d_in x d_out (potencialmente millones de parametros), el cambio delta_W que necesitamos
aplicar puede representarse con muchos menos parametros.

LoRA descompone la actualizacion en dos matrices de rango bajo:

```
W' = W + (alpha / r) * B @ A
```

Donde:

- `W` es la matriz de pesos original (congelada, no se modifica).
- `A` tiene dimension d_in x r (proyeccion hacia abajo).
- `B` tiene dimension r x d_out (proyeccion hacia arriba).
- `r` es el rango (hiperparametro). Valores tipicos: 8, 16, 32, 64.
- `alpha` es un factor de escala que controla la magnitud de la adaptacion.
- `A` se inicializa con distribucion gaussiana y `B` con ceros, de modo que al inicio
  delta_W = 0 y el modelo arranca identico al original.

### Ahorro de parametros

Para una capa lineal de 4096 x 4096:

- Fine-tuning completo: 4096 x 4096 = 16,777,216 parametros.
- LoRA con r=16: (4096 x 16) + (16 x 4096) = 131,072 parametros.
- Reduccion: **~0.78%** de los parametros originales.

### Configuracion de AniMind

| Parametro | Valor | Justificacion |
|---|---|---|
| r | 16 | Buen equilibrio entre capacidad y eficiencia |
| alpha | 32 | alpha/r = 2, escala moderada de la adaptacion |
| dropout | 0.05 | Regularizacion ligera para prevenir sobreajuste |
| target_modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj | Atencion completa + FFN para maxima expresividad |

Los modulos objetivo cubren:

- **Atencion (q/k/v/o_proj):** Permiten al modelo aprender nuevos patrones de atencion
  sobre los tokens semanticos.
- **FFN (gate/up/down_proj):** Permiten al modelo transformar las representaciones
  internas para acomodar el nuevo vocabulario.

Con esta configuracion, solo ~0.5% de los parametros totales del modelo son entrenables.

---

## 3. Diseno de Tareas (teoria)

El fine-tuning no se hace con un solo tipo de ejemplo. Usamos cuatro tareas complementarias
que ensenen al modelo habilidades progresivamente mas complejas.

### Task A -- Enlace Semantico (Semantic ID <-> Metadata)

**Objetivo:** Que el modelo aprenda la identidad de cada anime.

**Formato bidireccional:**

```
# Direccion 1: SID -> metadata
Usuario: Que anime tiene el Semantic ID <L1_5><L2_21><L3_88>...<L8_103>?
Asistente: El anime es "Steins;Gate" (generos: Sci-Fi, Thriller).

# Direccion 2: metadata -> SID
Usuario: Cual es el Semantic ID de "Attack on Titan"?
Asistente: <L1_12><L2_7><L3_45>...<L8_201>
```

**Proporcion objetivo:** 35% del dataset total.

**Por que es importante:** Sin esta tarea, los tokens semanticos serian simbolos sin
significado. El modelo necesita un "diccionario" que mapee entre el espacio de tokens
y el mundo de los animes.

### Task B -- Prediccion de Secuencia Enmascarada

**Objetivo:** Que el modelo aprenda patrones de co-visualizacion.

**Formato:** Dada una secuencia de anime que un usuario vio (con calificaciones), se
enmascara uno y el modelo debe predecir su Semantic ID.

```
Usuario: Un usuario vio los siguientes anime:
<anime_start><watch><liked> <L1_5><L2_21>...<L8_103> <anime_end>
<anime_start><watch><liked> <L1_12><L2_7>...<L8_201> <anime_end>
<anime_start><watch>[MASK] <anime_end>
<anime_start><watch><liked> <L1_33><L2_99>...<L8_50> <anime_end>
Que anime esta enmascarado?

Asistente: <L1_8><L2_44>...<L8_167>
```

**Proporcion objetivo:** 40% del dataset total.

**Parametros de generacion:**

| Parametro | Valor |
|---|---|
| min_history | 4 anime en el historial |
| max_history | 30 anime en el historial |
| mask_modes | last (ultimo anime) o random (posicion aleatoria) |
| positive_score_min | 7 (solo anime con score >= 7) |

**Analogia:** Es como el Masked Language Modeling (MLM) de BERT, pero en vez de predecir
una palabra en una oracion, predecimos un anime en una secuencia de visualizacion.

### Task C -- Recomendacion Directa

**Objetivo:** Que el modelo genere recomendaciones a partir de gustos conocidos.

**Formato:**

```
Usuario: A un usuario le gustaron estos anime:
<anime_start><liked> <L1_5><L2_21>...<L8_103> <anime_end>
<anime_start><liked> <L1_12><L2_7>...<L8_201> <anime_end>
Recomienda 3 anime similares usando sus Semantic IDs.

Asistente:
1. <L1_8><L2_44>...<L8_167>
2. <L1_22><L2_11>...<L8_89>
3. <L1_8><L2_50>...<L8_33>
```

**Proporcion objetivo:** 20% del dataset total.

**Parametros:** top_k=3, usa co-ocurrencia en historiales de usuarios para determinar
las respuestas correctas.

### Task D -- Razonamiento y Justificacion

**Objetivo:** Que el modelo genere texto explicativo sobre sus recomendaciones.

**Formato:**

```
Usuario: Por que le recomendarias "Steins;Gate" a alguien que le gusto "Erased"?
Asistente: Ambos anime comparten elementos de viaje en el tiempo como mecanismo
narrativo central, con protagonistas que intentan cambiar eventos del pasado...
```

**Proporcion objetivo:** 5% del dataset total.

**Por que tan poco:** El modelo base ya sabe generar prosa. Un porcentaje alto de Task D
diluiria el aprendizaje de las tareas mas especificas (A, B, C). Pero un porcentaje
pequeno mantiene la capacidad linguistica y agrega una capa de interpretabilidad.

### Distribucion por Fases

El entrenamiento ocurre en dos fases con distribuciones diferentes:

| Tarea | Fase 1 (linking) | Fase 2 (reasoning) | Target final |
|---|---|---|---|
| A -- Enlace | 35% | 10% | 35% |
| B -- Mascara | 50% | 55% | 40% |
| C -- Recomendacion | 15% | 25% | 20% |
| D -- Razonamiento | 0% | 10% | 5% |
| Filas | 140,000 | 160,000 | 400,000 |

**Logica de las fases:**

- **Fase 1** se concentra en linking (A alto) y prediccion basica (B alto). Sin
  razonamiento aun (D=0%) porque el modelo primero necesita saber que son los tokens.
- **Fase 2** reduce linking (A baja a 10% -- ya aprendio la mayoria) y sube
  recomendacion (C) y razonamiento (D). El modelo ya sabe "leer" SIDs y ahora aprende
  a usarlos creativamente.

---

## 4. Fase prep (practica)

En esta fase generamos los pools de ejemplos para cada tarea y los mezclamos segun las
proporciones de cada fase.

### Entrada requerida

- `anilist.sqlite` -- Base de datos del Lab 01 con tablas user_anime y anime.
- `semantic_ids.jsonl` -- Archivo del Lab 02 que mapea anime_id a su semantic_id.

### Pipeline de preparacion

1. Generar pool de Task A (bidireccional: SID -> metadata y metadata -> SID).
2. Generar pool de Task B (secuencias enmascaradas).
3. Generar pool de Task C (recomendaciones por co-ocurrencia).
4. Generar pool de Task D (justificaciones de razonamiento).
5. Mezclar pools con las proporciones de Fase 1 y Fase 2.
6. Exportar a JSONL (un archivo por fase).

### Ejecutar la preparacion

```bash
uv run animind-recommender run --phase prep --config ./config/recommender.toml
```

> **Caja de IA** -- Generador de Task B (masked watch-sequence prediction):
>
> ```text
> Implementa un generador de Task B (masked watch-sequence prediction) para
> fine-tuning de LLM. Input: base de datos SQLite con tabla user_anime
> (user_id, anime_id, score, watching_status) y archivo semantic_ids.jsonl que
> mapea anime_id a semantic_id (cadena de tokens como
> '<L1_5><L2_21>...<L8_103>'). Para cada usuario con >= 4 y <= 30 anime en su
> historial (status in [1,2,3,4,6], score >= 7): (1) selecciona un modo de
> mascara (last o random), (2) enmascara un anime, (3) genera el prompt con el
> historial usando special tokens (<anime_start>, <anime_end>, <watch>,
> <liked>), (4) el target es el SID del anime enmascarado. Output: JSONL con
> campos task, input, output, anime_ids, user_id, meta.
> ```
>
> Verifica que el resultado filtre correctamente por score minimo (>= 7),
> que implemente ambos modos de mascara (last y random), y que no incluya
> el anime enmascarado en el historial visible.

> **Caja de IA** -- Generador de Task A (enlace semantico bidireccional):
>
> ```text
> Implementa un generador de Task A (Semantic ID <-> Metadata linking) para
> fine-tuning de LLM. Input: archivo semantic_ids.jsonl (anime_id -> SID) y
> tabla anime de SQLite con campos name, english_name, genres, synopsis. Para
> cada anime genera dos ejemplos: (1) dado el SID, el modelo debe responder
> con titulo y generos, (2) dado el titulo, el modelo debe responder con el
> SID. Usa formato de chat (system/user/assistant). Output: JSONL con campos
> task, input, output, anime_id, direction.
> ```
>
> Verifica que genere exactamente dos filas por anime (una por direccion) y
> que el formato de chat sea consistente con el template del modelo.

---

## 5. Assistant-Only Loss Masking (teoria)

### El formato de chat

Los datos de entrenamiento se formatean como conversaciones con tres roles:

```
<|system|>
Eres un experto en anime que usa Semantic IDs para recomendar.
<|user|>
Que anime tiene el Semantic ID <L1_5><L2_21>...<L8_103>?
<|assistant|>
El anime es "Steins;Gate" (generos: Sci-Fi, Thriller).
```

### Por que enmascarar la perdida

Durante el entrenamiento, el modelo ve toda la conversacion y predice el siguiente token.
Pero no queremos que aprenda a memorizar los prompts del sistema ni las preguntas del
usuario -- eso es informacion que siempre le damos como entrada. Queremos que aprenda a
**generar las respuestas del asistente**.

La tecnica es simple: ponemos `labels = -100` para todos los tokens que no pertenezcan
al turno del asistente. El valor -100 es la convencion de PyTorch para indicar "ignora
este token al calcular la perdida" (CrossEntropyLoss lo descarta automaticamente).

### Resultado

- Los tokens del sistema y del usuario no contribuyen al gradiente.
- Solo los tokens del asistente generan gradiente y actualizan los pesos.
- El modelo aprende a generar, no a repetir.

Esto es especialmente importante para Tasks A y B donde los prompts son largos y repetitivos.
Sin esta mascara, el modelo desperdiciaria capacidad memorizando templates de entrada.

---

## 6. Token Extension y Warm Start (practica)

### Extension del tokenizer

El tokenizer original de DeepSeek no conoce nuestros tokens semanticos. Necesitamos:

1. **Agregar tokens semanticos** (~16,400): los codigos de cada nivel del RQ-VAE,
   con formato `<L1_0>`, `<L1_1>`, ..., `<L8_2047>`.
2. **Agregar tokens especiales** (6): `<anime_start>`, `<anime_end>`, `<watch>`,
   `<liked>`, `<disliked>`, `<dropped>`.
3. **Redimensionar los embeddings del modelo**: `model.resize_token_embeddings(len(tokenizer))`.

```python
# Ejemplo conceptual
new_tokens = []

# Tokens semanticos: 8 niveles x 2048 codigos = 16,384
for level in range(1, 9):
    for code in range(2048):
        new_tokens.append(f"<L{level}_{code}>")

# Tokens especiales
special_tokens = ["<anime_start>", "<anime_end>", "<watch>",
                  "<liked>", "<disliked>", "<dropped>"]
new_tokens.extend(special_tokens)

tokenizer.add_tokens(new_tokens)
model.resize_token_embeddings(len(tokenizer))
```

Despues de `resize_token_embeddings`, los nuevos tokens tienen embeddings inicializados
aleatoriamente (tipicamente con la media de los embeddings existentes). Esto funciona,
pero podemos hacerlo mejor.

### Warm Start con Ridge Regression

En lugar de embeddings aleatorios, podemos **inicializar los tokens semanticos con
informacion del RQ-VAE**. La idea:

1. Los vectores del codebook del RQ-VAE (768-dim) codifican semantica de anime.
2. Los embeddings del LLM (4096-dim) codifican semantica de lenguaje.
3. Entrenamos una regresion Ridge que mapee del espacio RQ-VAE al espacio LLM.

```
embedding_llm = Ridge(lambda=0.001).fit(X_codebook, Y_existing_embeddings)
```

Para entrenar la regresion, usamos anime cuyos nombres ya existen como tokens en el
vocabulario del LLM (por ejemplo, "Naruto" ya es un token conocido). Mapeamos su vector
de codebook al embedding existente del LLM.

**Resultado:** Los nuevos tokens arrancan en una posicion semanticamente informada del
espacio de embeddings, lo que acelera la convergencia en las primeras etapas del entrenamiento.

| Parametro | Valor |
|---|---|
| ridge_lambda | 0.001 |
| Dimension codebook | 768 |
| Dimension embeddings LLM | 4096 |

---

## 7. Entrenamiento (practica)

### BIFURCACION DE COMPUTO

El entrenamiento requiere GPU. Tienes dos opciones:

- **RunPod** (recomendado): GPU dedicada, mayor control. Ver [runpod.md](./runpod.md).
- **Google Colab**: Gratis (con limitaciones) o Pro. Ver [colab/lab03_colab.ipynb](./colab/lab03_colab.ipynb).

Elige una y sigue las instrucciones correspondientes. El resto de esta seccion describe
la configuracion comun.

### Configuracion del SFTTrainer

Usamos el `SFTTrainer` de la libreria TRL (Transformer Reinforcement Learning) de
HuggingFace, que abstrae la logica de fine-tuning supervisado con soporte nativo para
LoRA y formato de chat.

| Parametro | Valor |
|---|---|
| learning_rate | 1e-4 |
| per_device_train_batch_size | 8 |
| gradient_accumulation_steps | 2 |
| bf16 | True |
| max_seq_length | 512 |
| optim | adamw_torch_fused |
| pack_sequences | True |
| num_train_epochs | 1 (por fase) |

**Batch size efectivo:** 8 x 2 = 16 ejemplos por paso de gradiente.

**pack_sequences:** TRL empaca multiples ejemplos cortos en una sola secuencia de 512
tokens para maximizar la utilizacion de GPU. Esto es importante porque muchos de nuestros
ejemplos (especialmente Task A) son cortos.

### Fase 1: Linking

```bash
uv run animind-recommender run --phase train --config ./config/recommender.toml -d
```

- 1 epoca sobre 140,000 ejemplos.
- Distribucion: A=35%, B=50%, C=15%, D=0%.
- Enfoque: el modelo aprende que significan los tokens semanticos.
- Tiempo estimado: ~1.5-3 horas en A40.

### Fase 2: Reasoning

Se ejecuta con el mismo comando pero apuntando a la configuracion de fase 2:

- 1 epoca sobre 160,000 ejemplos.
- Distribucion: A=10%, B=55%, C=25%, D=10%.
- Enfoque: el modelo aprende a usar los tokens para recomendar y razonar.
- Tiempo estimado: ~2-3.5 horas en A40.

### Monitoreo durante el entrenamiento

```bash
uv run animind-recommender attach --config ./config/recommender.toml --follow
```

Metricas a vigilar:

| Metrica | Intervalo | Que buscar |
|---|---|---|
| Training loss | Cada step | Debe descender de manera constante |
| Eval loss | Cada 1,000 steps | Debe descender; si sube, hay sobreajuste |
| SID format accuracy | Cada 1,000 steps | % de salidas con formato valido de SID |
| Exact match | Cada 1,000 steps | % de SIDs predichos que coinciden exactamente |
| Hit@3 | Cada 1,000 steps | % de veces que el SID correcto esta en el top 3 |
| MRR@3 | Cada 1,000 steps | Mean Reciprocal Rank en el top 3 |
| WikiText-2 perplexity | Cada 2,000 steps | Debe mantenerse razonable (no dispararse) |

> **Caja de IA** -- Configuracion del SFTTrainer:
>
> ```text
> Configura un SFTTrainer de TRL para fine-tuning con LoRA. Base model:
> DeepSeek-R1-Distill-Qwen-7B. LoRA config: r=16, alpha=32, dropout=0.05,
> target_modules=[q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj,
> down_proj]. Training args: lr=1e-4, batch_size=8,
> gradient_accumulation=2, bf16=True, max_seq_len=512,
> optim=adamw_torch_fused. Usa assistant-only loss masking. Implementa
> callbacks para evaluacion de recomendacion cada 1000 steps (SID format
> accuracy, exact match, hit@3, MRR@3) y evaluacion de WikiText-2
> perplexity cada 2000 steps.
> ```
>
> Verifica que el resultado congele los pesos del modelo base, que la mascara
> de perdida solo aplique loss en tokens del asistente, y que los callbacks
> de evaluacion no interfieran con el progreso del entrenamiento.

---

## 8. Evaluacion Offline (practica)

Una vez completado el entrenamiento, evaluamos el modelo en un conjunto de prueba retenido.

### Cargar el modelo con adaptadores

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_model = AutoModelForCausalLM.from_pretrained(
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
tokenizer = AutoTokenizer.from_pretrained("path/to/extended_tokenizer")
model = PeftModel.from_pretrained(base_model, "path/to/lora_adapters")
```

### Ejecutar la evaluacion

```bash
uv run animind-recommender run --phase eval --config ./config/recommender.toml
```

### Metricas de evaluacion

| Metrica | Descripcion | Objetivo |
|---|---|---|
| SID format accuracy | Porcentaje de salidas con formato valido `<L1_x>...<L8_x>` | > 95% |
| Exact match | El SID predicho coincide exactamente con el ground truth | Variable por tarea |
| Hit@3 | El SID correcto aparece en las 3 predicciones del modelo | > 50% para Task C |
| MRR@3 | Rango reciproco promedio del SID correcto en el top 3 | > 0.4 |
| WikiText-2 perplexity | Perplexity del modelo en texto ingles estandar | No debe dispararse vs. base |

### Casebook

Ademas de las metricas agregadas, generamos un **casebook**: una coleccion de predicciones
individuales para inspeccion cualitativa. Esto permite detectar patrones que las metricas
no capturan:

- El modelo siempre predice el mismo SID? (colapso)
- Los SIDs predichos son de anime del mismo genero? (buena senal)
- Las justificaciones de Task D son coherentes? (calidad linguistica)

```bash
# El casebook se guarda automaticamente durante eval
# Ubicacion tipica: output/eval/casebook.jsonl
```

---

## 9. Reflexion

### Interpretar el reporte de evaluacion

Despues de ejecutar la evaluacion, revisa el reporte con ojo critico. No basta con ver
que las metricas sean "altas" o "bajas" -- hay que entender que significan.

### Modos de fallo comunes

**1. Colapso del modelo (todas las salidas son el mismo SID)**

- Sintoma: exact match es bajo, pero SID format accuracy es alta.
- Causa probable: learning rate demasiado alto o pocas epocas de linking.
- Diagnostico: revisa el casebook -- si el modelo siempre genera el mismo SID,
  no aprendio la diversidad del vocabulario.
- Solucion: reducir lr, aumentar ejemplos de Task A en Fase 1.

**2. Olvido catastrofico (perplexity se dispara)**

- Sintoma: WikiText-2 perplexity sube drasticamente respecto al modelo base.
- Causa probable: learning rate alto o demasiadas epocas.
- Diagnostico: evaluar perplexity en cada checkpoint y buscar el punto de inflexion.
- Solucion: reducir lr, usar menos epocas, aumentar regularizacion (LoRA dropout).

**3. Errores de formato SID (tokens malformados)**

- Sintoma: SID format accuracy por debajo de 90%.
- Causa probable: el modelo no aprendio la estructura `<L1_x><L2_x>...<L8_x>`.
- Diagnostico: examinar las salidas mal formadas -- faltan niveles? los indices
  estan fuera de rango?
- Solucion: aumentar ejemplos de Task A, verificar que el tokenizer extension
  sea correcta.

**4. Buenas metricas pero malas recomendaciones**

- Sintoma: Hit@3 es alto pero las recomendaciones no tienen sentido.
- Causa probable: el modelo memorizo los datos de entrenamiento en vez de generalizar.
- Diagnostico: evaluar en usuarios/anime que no estaban en el train set.
- Solucion: mejor split train/test, mas diversidad en ejemplos de Task C.

### Preguntas para reflexionar

1. Como cambian las metricas entre Fase 1 y Fase 2? Tiene sentido el patron?
2. Hay diferencia significativa entre los modos de mascara (last vs random) en Task B?
3. Que tan robusto es el modelo ante historiales cortos (4 anime) vs. largos (30 anime)?
4. Las justificaciones de Task D mencionan aspectos reales de los anime o son genericas?

---

## Siguiente Paso

Con el modelo entrenado y evaluado, en el [Lab 04 -- Interfaz Web](../lab04-interfaz-web/README.md) construiremos una aplicacion interactiva donde los usuarios podran ingresar sus anime favoritos y recibir recomendaciones generadas por nuestro LLM fine-tuneado.
