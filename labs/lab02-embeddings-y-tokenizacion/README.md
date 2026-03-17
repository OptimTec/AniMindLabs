# Lab 02 -- Embeddings y Tokenizacion

| Campo       | Detalle                                              |
|-------------|------------------------------------------------------|
| Duracion    | ~4 horas + tiempo de GPU                             |
| Dificultad  | Intermedio                                           |
| Requisitos  | Lab 01 completado, acceso a GPU (RunPod o Colab)     |
| Resultado   | Semantic IDs generados para ~17,562 animes           |

---

## 1. Contexto

En el Lab 01 recolectamos datos crudos de anime desde la API de Jikan. Ahora toca transformar esos datos en algo que un LLM pueda entender y generar: **tokens discretos**.

El viaje que vamos a recorrer en este lab tiene tres etapas fundamentales:

```
Texto crudo del anime
    |
    v
Embedding de 3840 dimensiones   (modelo KaLM-Embedding-Gemma3-12B)
    |
    v
Vector latente de 256 dimensiones   (EncoderMLP del RQ-VAE)
    |
    v
Semantic ID: secuencia de 8 tokens discretos   (ResidualQuantizer, codebook de 2048)
```

### Por que Semantic IDs?

Podriamos simplemente asignar un ID numerico a cada anime (Naruto = 1, Bleach = 2, etc.), pero eso no le dice nada al LLM sobre la *relacion* entre animes. Un Semantic ID, en cambio, codifica la similitud de contenido directamente en su estructura.

La clave esta en la jerarquia. Un Semantic ID de 8 niveles funciona como un sistema de clasificacion progresivo:

- **Nivel 1:** Captura la categoria mas amplia (accion vs. romance vs. slice-of-life).
- **Niveles 2-3:** Refinan el subgenero y el tono.
- **Niveles 4-8:** Capturan detalles cada vez mas finos (estudio, epoca, tematica especifica).

Si dos animes comparten los primeros 3-4 tokens de su Semantic ID, es muy probable que sean similares. Esto le permite al LLM aprender patrones como: "si al usuario le gustan animes que empiezan con `<ANI_42> <ANI_1337>`, probablemente le gusten otros animes en ese cluster".

---

## 2. Embeddings (Teoria)

### 2.1 Que es un Embedding?

Un embedding es una representacion numerica de un objeto (texto, imagen, audio) como un vector en un espacio de alta dimension. La propiedad fundamental es que **objetos semanticamente similares tienen vectores cercanos** en ese espacio.

Piensalo geometricamente: imagina un espacio tridimensional donde cada punto representa un anime. Animes de accion estarian agrupados en una region, animes de romance en otra, y un anime como *Sword Art Online* (accion + romance) estaria en alguna zona intermedia. Ahora extrapola eso a 3840 dimensiones -- la idea es la misma, pero con mucha mas granularidad.

### 2.2 Como se Generan los Embeddings Modernos

Los modelos de embeddings actuales estan basados en transformers. El proceso general es:

1. **Tokenizacion del texto:** El texto de entrada se divide en sub-tokens usando el tokenizador del modelo.
2. **Paso por el transformer:** Cada token pasa por las capas de atencion del modelo, generando un vector contextualizado por token.
3. **Mean pooling:** Se promedian los vectores de todos los tokens para obtener un unico vector que represente todo el texto.
4. **Normalizacion L2:** Se normaliza el vector resultante para que tenga norma unitaria, lo que facilita el calculo de similitud coseno.

### 2.3 Similitud Coseno

La metrica estandar para comparar embeddings es la similitud coseno:

```
                    a . b
cos(a, b) = -------------------
             ||a|| * ||b||
```

Cuando los vectores ya estan normalizados (norma L2 = 1), la similitud coseno se reduce a un simple producto punto:

```
cos(a, b) = a . b     (si ||a|| = ||b|| = 1)
```

El rango es [-1, 1], donde:
- **1** = vectores identicos en direccion (items muy similares)
- **0** = vectores ortogonales (sin relacion)
- **-1** = vectores opuestos

### 2.4 Por que KaLM-Embedding-Gemma3-12B?

Usamos el modelo `tencent/KaLM-Embedding-Gemma3-12B-2511` por varias razones:

- **Estado del arte:** Ofrece representaciones de alta calidad con 3840 dimensiones de salida.
- **Multilingue:** Entiende titulos y sinopsis tanto en ingles como en japones y otros idiomas.
- **Basado en Gemma3:** Aprovecha la arquitectura moderna de Google con mejoras en eficiencia y calidad.

> **Nota sobre hardware:** Este modelo requiere una GPU con suficiente VRAM. Si usas Google Colab con T4 (15 GB), el modelo funciona pero sera mas lento. Como alternativa ligera, puedes usar `BAAI/bge-large-en-v1.5` (768 dimensiones). Consulta la seccion de bifurcacion de computo mas adelante.

---

## 3. RQ-VAE (Teoria)

El RQ-VAE (Residual Quantized Variational Autoencoder) es el corazon del tokenizador. Su trabajo es convertir embeddings continuos de 3840 dimensiones en secuencias de 8 tokens discretos.

### 3.1 Vector Quantization (VQ) -- Lo Basico

La cuantizacion vectorial es un concepto simple: tienes un *codebook* (diccionario) con un numero fijo de vectores prototipo, y mapeas cada vector de entrada al prototipo mas cercano.

```
Entrada: z = [0.23, -0.41, 0.87, ...]   (vector continuo de 256 dims)

Codebook: {
    e_0: [0.20, -0.38, 0.90, ...],
    e_1: [0.95, 0.12, -0.03, ...],
    e_2: [-0.50, 0.71, 0.22, ...],
    ...
    e_2047: [0.11, 0.55, -0.67, ...]
}

Resultado: z_q = e_0   (el prototipo mas cercano a z)
Token asignado: 0
```

El problema con un solo nivel de cuantizacion es que se pierde mucha informacion. Aqui es donde entra la cuantizacion residual.

### 3.2 Residual Quantization (RQ) -- La Clave

La idea es elegante: en lugar de cuantizar una sola vez, cuantizamos multiples veces, y cada vez trabajamos con el **error residual** de la cuantizacion anterior.

```
Nivel 1: z_q1 = nearest(z)              residuo_1 = z - z_q1
Nivel 2: z_q2 = nearest(residuo_1)      residuo_2 = residuo_1 - z_q2
Nivel 3: z_q3 = nearest(residuo_2)      residuo_3 = residuo_2 - z_q3
...
Nivel 8: z_q8 = nearest(residuo_7)      residuo_8 = residuo_7 - z_q8
```

La reconstruccion final es la suma de todas las cuantizaciones:

```
z_reconstruido = z_q1 + z_q2 + z_q3 + ... + z_q8
```

Cada nivel captura detalles mas finos. El primer nivel captura la estructura gruesa (el "genero" del anime), y los niveles posteriores capturan matices mas sutiles. El Semantic ID del anime es la secuencia de indices de codebook de cada nivel:

```
Semantic ID = [idx_nivel1, idx_nivel2, ..., idx_nivel8]
Ejemplo: Naruto -> [42, 1337, 7, 891, 2001, 156, 743, 88]
```

### 3.3 Codebook Compartido

En nuestra implementacion, los 8 niveles comparten un **unico codebook** de 2048 entradas. Esto tiene ventajas:

- **Eficiencia de memoria:** En lugar de 8 codebooks separados (8 x 2048 vectores), solo almacenamos uno.
- **Mejor utilizacion:** El codebook se entrena con mas datos (las entradas de todos los niveles), lo que reduce el riesgo de entradas muertas.
- **Simplicidad:** Un solo conjunto de parametros para manejar.

### 3.4 Arquitectura Completa

```
                         Arquitectura del RQ-VAE
                         =======================

Entrada: embedding de 3840 dims
    |
    v
+-------------------------+
| EncoderMLP              |
| 3840 -> 1024 -> 256     |
| (ReLU, BatchNorm)       |
+-------------------------+
    |
    v
Latente: z (256 dims)
    |
    v
+-------------------------------+
| ResidualQuantizer             |
| 8 niveles                     |
| Codebook compartido: 2048     |
| entradas de 256 dims          |
|                               |
| Nivel 1: z_q1, idx1           |
| Nivel 2: z_q2, idx2           |
|   ...                         |
| Nivel 8: z_q8, idx8           |
+-------------------------------+
    |
    v
z_q = z_q1 + z_q2 + ... + z_q8
    |
    v
+-------------------------+
| DecoderMLP              |
| 256 -> 1024 -> 3840     |
| (ReLU, BatchNorm)       |
+-------------------------+
    |
    v
Salida: embedding reconstruido de 3840 dims
```

### 3.5 Funcion de Perdida

El entrenamiento del RQ-VAE optimiza dos terminos:

```
L = L_reconstruction + beta * L_commitment
```

- **L_reconstruction (MSE):** Mide que tan bien el decoder reconstruye el embedding original a partir de los vectores cuantizados. `L_recon = ||x - x_hat||^2`
- **L_commitment:** Empuja los vectores latentes `z` hacia los vectores del codebook, estabilizando el entrenamiento. `L_commit = ||z - z_q.detach()||^2`
- **beta:** Controla el balance. Un beta bajo (0.20, conservador) prioriza la reconstruccion. Un beta alto (0.35, agresivo) prioriza la estabilidad del codebook.

### 3.6 Straight-Through Estimator

Hay un problema fundamental: la operacion de cuantizacion (seleccionar el vector mas cercano del codebook) **no es diferenciable**. No puedes calcular gradientes a traves de un `argmin`.

La solucion es el *straight-through estimator*:

```python
z_q = z + (z_discrete - z).detach()
```

Esto es ingeniosi: en el paso forward, `z_q` toma el valor de `z_discrete` (el vector del codebook). Pero en el paso backward, los gradientes fluyen directamente a `z` como si la cuantizacion no existiera, porque `(z_discrete - z).detach()` tiene gradiente cero.

### 3.7 Actualizaciones EMA del Codebook

En lugar de actualizar el codebook con gradientes (lo cual puede ser inestable), usamos **Exponential Moving Average (EMA)**:

```
Para cada entrada e_i del codebook:
    N_i = decay * N_i + (1 - decay) * n_i         (contador de usos)
    sum_i = decay * sum_i + (1 - decay) * sum(z_j) (suma de vectores asignados)
    e_i = sum_i / N_i                               (nuevo vector prototipo)
```

Donde `decay` es tipicamente 0.995 (conservador) o 0.98 (agresivo). Esto mantiene cada entrada del codebook como el centroide de los vectores que se le asignan, actualizado de forma suave.

### 3.8 Reinicio de Codigos Muertos

Un problema comun en VQ es que algunas entradas del codebook dejan de usarse (*dead codes*). Si nadie se asigna a una entrada, esta nunca se actualiza y se vuelve irrelevante.

La solucion: si una entrada no ha sido usada durante un numero determinado de pasos, se reinicializa con un vector aleatorio tomado del batch actual. Esto reactiva la entrada y mejora la utilizacion del codebook.

---

## 4. Fase prep (Practica)

La primera fase del tokenizador prepara los textos que seran convertidos en embeddings. Tomamos los campos de metadata de cada anime y los concatenamos en un unico string descriptivo.

### 4.1 Objetivo

Generar la tabla `anime_prep` en SQLite:

```sql
CREATE TABLE anime_prep (
    anime_id INTEGER PRIMARY KEY,
    anime_text TEXT NOT NULL,
    prepared_at TEXT NOT NULL
);
```

Cada registro contiene un texto como:

```
Title: Naruto. English: Naruto. Type: TV. Episodes: 220. Genres: Action, Adventure.
Studios: Pierrot. Synopsis: Moments prior to Naruto Uzumaki's birth, a huge demon
known as the Kyuubi...
```

### 4.2 Ejecutar la Fase

```bash
uv run animind-tokenizer run --phase prep --config ./config/tokenizer.toml
```

### 4.3 Implementacion

> **Caja de IA -- Construir texto descriptivo del anime**
>
> Copia y pega el siguiente prompt en tu asistente de IA:
>
> ```
> Implementa una funcion `_build_anime_text(row)` que reciba un registro de anime
> con campos: name, english_name, genres, synopsis, type, episodes, studios, source,
> rating, season, year.
>
> Debe construir un texto descriptivo concatenando los campos disponibles, omitiendo
> los que sean NULL o esten vacios.
>
> Formato sugerido:
> 'Title: {name}. English: {english_name}. Type: {type}. Episodes: {episodes}.
> Genres: {genres}. Studios: {studios}. Synopsis: {synopsis}'
>
> La funcion debe:
> 1. Recibir un diccionario o Row de SQLite.
> 2. Construir el texto solo con campos que tengan valor (no None, no string vacio).
> 3. Limpiar la sinopsis de caracteres especiales o HTML residual.
> 4. Retornar un string limpio y coherente.
>
> El output se usara como entrada para un modelo de embeddings, asi que el texto
> debe ser informativo pero conciso.
> ```
>
> Revisa lo que genera. Antes de aceptarlo, asegurate de entender:
> - Como maneja los campos nulos (deberia omitirlos, no poner "None").
> - Si la limpieza de HTML es adecuada para las sinopsis de Jikan.
> - Como se veria el texto para un anime con pocos campos disponibles.

### 4.4 Verificacion

Despues de ejecutar la fase prep, verifica que la tabla se lleno correctamente:

```bash
sqlite3 output/anilist.sqlite "SELECT COUNT(*) FROM anime_prep;"
# Deberia mostrar ~17,562

sqlite3 output/anilist.sqlite "SELECT anime_text FROM anime_prep LIMIT 3;"
# Verifica que los textos se vean coherentes
```

---

## 5. Fase embed (Practica)

Esta fase toma los textos preparados y los convierte en embeddings de 3840 dimensiones usando KaLM-Embedding-Gemma3-12B.

### 5.1 Bifurcacion de Computo

Esta fase **requiere GPU**. Tienes dos opciones:

| Opcion | GPU | Modelo | Dimensiones | Costo estimado |
|--------|-----|--------|-------------|----------------|
| **RunPod** | A40 48GB o RTX 4090 24GB | KaLM-Embedding-Gemma3-12B | 3840 | ~$1-2 |
| **Google Colab** | T4 15GB (gratis) | KaLM-Embedding-Gemma3-12B (lento) o bge-large-en-v1.5 (rapido) | 3840 o 768 | Gratis |

- **Si usas RunPod:** Consulta la [guia de RunPod](runpod.md) para configurar tu pod.
- **Si usas Google Colab:** Abre el [notebook de Colab](colab/lab02_colab.ipynb) y sigue las instrucciones.

> **Importante:** Si usas el modelo alternativo `BAAI/bge-large-en-v1.5` (768 dimensiones), deberas ajustar el `input_dim` del RQ-VAE a 768 en la configuracion. Todo lo demas funciona igual.

### 5.2 Objetivo

Generar la tabla `anime_embeddings` en SQLite:

```sql
CREATE TABLE anime_embeddings (
    anime_id INTEGER PRIMARY KEY,
    embedding BLOB NOT NULL,
    embedding_dim INTEGER NOT NULL,
    model_name TEXT NOT NULL,
    embedded_at TEXT NOT NULL,
    source_prepared_at TEXT
);
```

### 5.3 Ejecutar la Fase

```bash
uv run animind-tokenizer run --phase embed --config ./config/tokenizer.toml
```

### 5.4 Implementacion

> **Caja de IA -- Backend de embeddings con HuggingFace**
>
> Copia y pega el siguiente prompt en tu asistente de IA:
>
> ```
> Implementa un backend de embeddings usando HuggingFace transformers.
>
> La clase debe:
> 1. Cargar el modelo `tencent/KaLM-Embedding-Gemma3-12B-2511` con precision auto
>    (torch_dtype=torch.float16 o bfloat16 segun la GPU).
> 2. Procesar textos en batches de 8 para no saturar la VRAM.
> 3. Aplicar mean pooling sobre los token embeddings (promediando solo los tokens
>    que no son padding, usando la attention_mask).
> 4. Aplicar normalizacion L2 al vector resultante.
> 5. Guardar los embeddings como BLOBs en SQLite (tabla anime_embeddings), usando
>    numpy.tobytes() para serializar y registrando embedding_dim y model_name.
> 6. Debe funcionar en GPU con torch.cuda.amp para mixed precision.
> 7. Mostrar progreso con tqdm o Rich.
>
> La tabla de destino es:
> CREATE TABLE anime_embeddings (
>     anime_id INTEGER PRIMARY KEY,
>     embedding BLOB NOT NULL,
>     embedding_dim INTEGER NOT NULL,
>     model_name TEXT NOT NULL,
>     embedded_at TEXT NOT NULL,
>     source_prepared_at TEXT
> );
> ```
>
> Revisa lo que genera. Antes de aceptarlo, asegurate de entender:
> - Como funciona el mean pooling y por que se usa la attention_mask.
> - Que hace la normalizacion L2 y por que es necesaria.
> - Como se serializa un array de numpy a BLOB y como se reconstruye.
> - Que pasa si la GPU se queda sin VRAM (deberia reducir el batch size o hacer offloading).

### 5.5 Verificacion

```bash
sqlite3 output/anilist.sqlite "SELECT COUNT(*) FROM anime_embeddings;"
# Deberia mostrar ~17,562

sqlite3 output/anilist.sqlite "SELECT embedding_dim, model_name FROM anime_embeddings LIMIT 1;"
# Deberia mostrar: 3840|tencent/KaLM-Embedding-Gemma3-12B-2511
```

---

## 6. Fase rqvae (Practica)

Esta es la fase mas compleja del lab. Aqui entrenamos el modelo RQ-VAE que convertira embeddings continuos en Semantic IDs discretos.

### 6.1 Hiperparametros

Ofrecemos dos configuraciones:

| Parametro | Conservador | Agresivo |
|-----------|-------------|----------|
| batch_size | 192 | 320 |
| epochs | 60 | 30 |
| learning_rate | 2.5e-5 | 6e-5 |
| warmup_steps | 3000 | 800 |
| ema_decay | 0.995 | 0.98 |
| beta (commitment) | 0.20 | 0.35 |

- **Conservador:** Entrenamiento mas lento pero mas estable. Menor riesgo de colapso del codebook. Recomendado para la primera ejecucion.
- **Agresivo:** Mas rapido pero requiere monitoreo. El codebook puede colapsar si los hiperparametros no son adecuados. Recomendado si ya tienes experiencia o quieres experimentar.

### 6.2 Ejecutar la Fase

```bash
uv run animind-tokenizer run --phase rqvae --config ./config/tokenizer.toml
```

### 6.3 Implementacion

> **Caja de IA -- Loop de entrenamiento del RQ-VAE**
>
> Copia y pega el siguiente prompt en tu asistente de IA:
>
> ```
> Implementa el loop de entrenamiento para un RQ-VAE con estos componentes:
>
> 1. EncoderMLP: comprime de input_dim (3840) a hidden_dim (1024) a latent_dim (256).
>    Usa ReLU y BatchNorm entre capas.
>
> 2. ResidualQuantizer: 8 niveles de cuantizacion con codebook compartido de 2048
>    entradas (cada una de 256 dimensiones). Implementa:
>    - Busqueda del vecino mas cercano por distancia euclidiana.
>    - Actualizaciones EMA del codebook (sin gradientes).
>    - Reinicio de codigos muertos (si una entrada no se usa en N pasos,
>      reinicializar con un vector del batch actual).
>    - Straight-through estimator: z_q = z + (z_discrete - z).detach()
>
> 3. DecoderMLP: reconstruye de latent_dim (256) a hidden_dim (1024) a output_dim
>    (3840). Usa ReLU y BatchNorm entre capas.
>
> El loop de entrenamiento debe:
> - Calcular loss = L_reconstruction (MSE) + beta * L_commitment.
> - Usar AdamW como optimizador.
> - Implementar warmup lineal del learning rate.
> - Loggear metricas con Rich (loss, recon_loss, commit_loss, codebook_usage,
>   learning_rate) cada N pasos.
> - Guardar checkpoints cada N epocas.
> - Evaluar en validation set al final de cada epoca.
> - Opcionalmente integrar con Weights & Biases para tracking de experimentos.
>
> Hiperparametros conservadores por defecto:
> - batch_size=192, epochs=60, lr=2.5e-5, warmup=3000, ema_decay=0.995, beta=0.20
> ```
>
> Revisa lo que genera. Antes de aceptarlo, asegurate de entender:
> - Como funciona el straight-through estimator y por que es necesario.
> - Que son las actualizaciones EMA y como difieren del descenso por gradiente.
> - Que es el "codebook usage" y por que importa monitorearlo (si cae, el codebook esta colapsando).
> - Como funciona el warmup lineal y por que se usa (evita actualizaciones grandes al inicio).

### 6.4 Que Monitorear Durante el Entrenamiento

- **Reconstruction loss:** Deberia decrecer gradualmente. Si se estanca, el modelo no esta aprendiendo.
- **Commitment loss:** Deberia mantenerse baja y estable. Si crece, los vectores latentes estan divergiendo del codebook.
- **Codebook usage:** Porcentaje de entradas del codebook que se usan en cada batch. Idealmente > 80%. Si cae por debajo de 50%, el codebook esta colapsando -- considera reducir el learning rate o aumentar el beta.
- **Validation loss:** Deberia seguir la tendencia del training loss. Si diverge, hay overfitting.

### 6.5 Verificacion

Al terminar el entrenamiento, deberia haber un checkpoint guardado:

```bash
ls output/rqvae/
# Deberia mostrar archivos como: checkpoint_epoch_60.pt, training_log.json
```

---

## 7. Fase tokenize (Practica)

Con el RQ-VAE entrenado, la fase final genera los Semantic IDs para todos los animes y construye los archivos de vocabulario.

### 7.1 Ejecutar la Fase

```bash
uv run animind-tokenizer run --phase tokenize --config ./config/tokenizer.toml
```

### 7.2 Configuracion

La fase de tokenizacion usa estos parametros:

- `semantic_id_concat=true` -- Los 8 indices se concatenan en un solo string.
- `semantic_id_separator=""` -- Sin separador entre indices (cada indice se convierte en un token especial).
- `recall_k=20` -- Para la validacion, busca los 20 animes mas similares.
- `cluster_sample_size=10` -- Tamano del muestreo para analisis de clusters.

### 7.3 Archivos de Salida

La fase produce cuatro archivos:

1. **`semantic_ids.jsonl`** -- Un JSON por linea con el Semantic ID de cada anime:
   ```json
   {"anime_id": 20, "title": "Naruto", "semantic_id": [42, 1337, 7, 891, 2001, 156, 743, 88]}
   ```

2. **`semantic_vocab.json`** -- Vocabulario completo de tokens semanticos:
   ```json
   {"<ANI_0>": 0, "<ANI_1>": 1, ..., "<ANI_2047>": 2047}
   ```

3. **`semantic_id_to_anime.jsonl`** -- Mapeo inverso de Semantic ID a anime, util para decodificar las salidas del LLM.

4. **`special_tokens.json`** -- Tokens especiales del sistema:
   ```json
   ["<anime_start>", "<anime_end>", "<watch>", "<liked>", "<disliked>", "<dropped>"]
   ```

### 7.4 Implementacion

> **Caja de IA -- Generacion de Semantic IDs**
>
> Copia y pega el siguiente prompt en tu asistente de IA:
>
> ```
> Implementa la fase de tokenizacion que toma un RQ-VAE entrenado y genera
> Semantic IDs para todos los animes. El proceso debe:
>
> 1. Cargar el checkpoint del RQ-VAE entrenado.
> 2. Cargar todos los embeddings de la tabla anime_embeddings.
> 3. Para cada embedding:
>    a. Pasarlo por el encoder para obtener z.
>    b. Pasarlo por el ResidualQuantizer para obtener los 8 indices.
>    c. Guardar la secuencia de indices como el Semantic ID.
> 4. Generar los archivos de salida:
>    - semantic_ids.jsonl: cada linea es {"anime_id": X, "title": "...", "semantic_id": [i1, i2, ..., i8]}
>    - semantic_vocab.json: mapeo de token string a indice {"<ANI_0>": 0, ..., "<ANI_2047>": 2047}
>    - semantic_id_to_anime.jsonl: mapeo inverso para decodificacion
>    - special_tokens.json: lista de tokens especiales ["<anime_start>", "<anime_end>", "<watch>", "<liked>", "<disliked>", "<dropped>"]
> 5. Ejecutar validacion recall@K:
>    - Para una muestra de animes, buscar los K=20 animes mas cercanos en espacio de embeddings.
>    - Verificar cuantos de esos vecinos comparten al menos los primeros N niveles del Semantic ID.
>    - Reportar recall@K para N=1,2,3,4.
>
> Usa torch.no_grad() para la inferencia y procesa en batches.
> ```
>
> Revisa lo que genera. Antes de aceptarlo, asegurate de entender:
> - Por que se usa `torch.no_grad()` en inferencia (no necesitamos gradientes, ahorra memoria).
> - Como funciona la validacion recall@K y que nos dice sobre la calidad de los Semantic IDs.
> - Que son los tokens especiales y para que se usaran en el lab de fine-tuning.

### 7.5 Validacion: Recall@K

La metrica recall@K mide la calidad de los Semantic IDs generados. La pregunta que responde es:

> **De los K animes mas similares en el espacio de embeddings original, cuantos comparten los primeros N niveles del Semantic ID?**

Por ejemplo, si tomamos *Naruto* y buscamos sus 20 animes mas cercanos por similitud coseno de embeddings, y 15 de ellos comparten el mismo token de nivel 1, entonces el recall@20 para nivel 1 es 15/20 = 75%.

Interpretar los resultados:

- **Recall nivel 1 alto (>70%):** El primer nivel del Semantic ID captura bien las categorias amplias.
- **Recall niveles 2-3 moderado (>40%):** Los niveles intermedios mantienen la estructura de similitud.
- **Recall niveles 4+ bajo (<30%):** Es esperado -- los niveles finos capturan detalles muy especificos.

Si el recall del nivel 1 es bajo (<50%), algo anda mal con el entrenamiento del RQ-VAE -- probablemente el codebook colapso o la reconstruccion es mala.

### 7.6 Verificacion Final

```bash
# Contar Semantic IDs generados
wc -l output/semantic_ids.jsonl
# Deberia mostrar ~17,562

# Ver algunos ejemplos
head -5 output/semantic_ids.jsonl

# Verificar vocabulario
python -c "import json; v=json.load(open('output/semantic_vocab.json')); print(f'Vocab size: {len(v)}')"
# Deberia mostrar: Vocab size: 2048

# Verificar tokens especiales
cat output/special_tokens.json
```

---

## 8. Reflexion

### 8.1 Como Interpretar el Reporte de Recall

El reporte de recall@K te da una radiografia de la calidad de tus Semantic IDs. Algunos puntos a considerar:

- **Los primeros niveles importan mas.** Si el nivel 1 tiene buen recall, significa que el RQ-VAE aprendio a separar animes en clusters coherentes. Los animes de accion estan en un cluster, los de romance en otro, etc.

- **No esperes recall perfecto.** El RQ-VAE comprime informacion de 3840 dimensiones a solo 8 tokens discretos. Algo de informacion se pierde inevitablemente. Lo importante es que la estructura general de similitud se preserve.

- **Recall bajo no siempre es malo.** Si dos animes son muy similares en embedding pero tienen Semantic IDs diferentes, puede ser que el RQ-VAE encontro una distincion que el embedding no captura. Esto puede ser positivo para la diversidad de recomendaciones.

### 8.2 Similitud de Contenido vs. Similitud Colaborativa

Es importante entender que los Semantic IDs que generamos en este lab capturan **similitud de contenido** (basada en metadata: generos, sinopsis, estudios, etc.), no similitud colaborativa (basada en lo que los usuarios ven juntos).

- Un anime puede ser muy diferente en contenido pero frecuentemente visto por los mismos usuarios (ej. *Steins;Gate* y *Code Geass*).
- El LLM que entrenaremos en el Lab 03 aprendera patrones colaborativos durante el fine-tuning, complementando la similitud de contenido codificada en los Semantic IDs.

### 8.3 Que Hace un Buen Espacio de Semantic IDs

Un buen espacio de Semantic IDs tiene estas propiedades:

1. **Coherencia jerarquica:** Animes similares comparten prefijos de Semantic ID.
2. **Alta utilizacion del codebook:** La mayoria de las 2048 entradas se usan activamente.
3. **Distribucion balanceada:** No hay clusters gigantes ni entradas huerfanas.
4. **Reconstruccion fiel:** El embedding reconstruido desde el Semantic ID es cercano al original.

---

## Siguiente Paso

Con los Semantic IDs generados, tienes todo lo necesario para el siguiente lab. En el **Lab 03** tomaremos estos tokens y los usaremos para hacer fine-tuning de un LLM (DeepSeek-R1-Distill-Qwen-7B con LoRA), ensenandole a "hablar anime" y generar recomendaciones.

Nos vemos en [Lab 03 -- Fine-Tuning de LLM](../lab03-fine-tuning-llm/README.md).
