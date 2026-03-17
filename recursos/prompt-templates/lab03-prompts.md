# Prompts para Lab 03 -- Fine-Tuning de LLM

Cada prompt esta disenado para ser copiado y pegado directamente en tu asistente de IA.
Despues de generar el codigo, revisa las notas de verificacion para asegurarte de que
el resultado sea correcto.

---

## 1. Generador de Task A (enlace semantico SID <-> metadata)

```text
Implementa un generador de Task A (Semantic ID <-> Metadata linking) para fine-tuning
de LLM. Input: archivo semantic_ids.jsonl donde cada linea tiene {anime_id, semantic_id}
(el semantic_id es una cadena como '<L1_5><L2_21><L3_88><L4_12><L5_200><L6_44><L7_99><L8_103>')
y tabla anime de SQLite con campos anime_id, name, english_name, genres, synopsis.

Para cada anime genera exactamente dos ejemplos en formato de chat
(system/user/assistant):

1. Direccion SID -> metadata: el usuario da el Semantic ID y el asistente responde con
   el titulo y los generos del anime.
2. Direccion metadata -> SID: el usuario da el titulo del anime y el asistente responde
   con su Semantic ID.

El mensaje del sistema debe ser: "Eres un experto en anime que usa Semantic IDs para
identificar y recomendar anime."

Output: archivo JSONL donde cada linea tiene los campos: task ("A"), direction
("sid_to_meta" o "meta_to_sid"), messages (lista de dicts con role y content), anime_id.

Usa Python con sqlite3 y json. Lee el archivo semantic_ids.jsonl linea por linea y
haz JOIN con la tabla anime por anime_id.
```

**Verificacion:**
- Genera exactamente 2 filas por anime (una por direccion).
- El campo messages tiene 3 elementos: system, user, assistant.
- Los generos se extraen correctamente del campo TEXT de SQLite (pueden estar separados por comas).
- Anime sin nombre o sin SID se saltan con un log de advertencia.

---

## 2. Generador de Task B (prediccion de secuencia enmascarada)

```text
Implementa un generador de Task B (masked watch-sequence prediction) para fine-tuning
de LLM. Input: base de datos SQLite con tabla user_anime (user_id, anime_id, score,
watching_status) y archivo semantic_ids.jsonl que mapea anime_id a semantic_id (cadena
de tokens como '<L1_5><L2_21><L3_88><L4_12><L5_200><L6_44><L7_99><L8_103>').

Para cada usuario con >= 4 y <= 30 anime en su historial (status in [1,2,3,4,6],
score >= 7):

1. Selecciona un modo de mascara aleatoriamente: "last" (enmascara el ultimo anime de
   la secuencia) o "random" (enmascara uno en posicion aleatoria).
2. Enmascara el anime seleccionado reemplazando su SID con [MASK].
3. Genera el prompt con el historial completo usando los special tokens:
   - Cada anime se envuelve en <anime_start> ... <anime_end>
   - Dentro va <watch> seguido de <liked> (si score >= 7) y luego el SID
   - El anime enmascarado muestra [MASK] en lugar del SID
4. El target (respuesta del asistente) es el SID del anime enmascarado.

Formato de chat con tres turnos: system, user, assistant.
El mensaje del sistema: "Eres un sistema de recomendacion de anime. Predice el anime
faltante en la secuencia de visualizacion."

Output: JSONL con campos: task ("B"), messages (lista de dicts), anime_ids (lista de
todos los anime_id en la secuencia), user_id, mask_mode ("last" o "random"),
masked_anime_id.

Ordena el historial del usuario por anime_id para consistencia. Usa random.choice para
el modo de mascara y random.randint para la posicion random.
```

**Verificacion:**
- Filtra correctamente: solo usuarios con 4-30 anime con score >= 7 y status valido.
- El anime enmascarado no aparece con su SID en el historial visible.
- Implementa ambos modos de mascara (last y random).
- El output del asistente es unicamente el SID del anime enmascarado, sin texto adicional.

---

## 3. Generador de Task C (recomendacion por co-ocurrencia)

```text
Implementa un generador de Task C (ID-first recommendation) para fine-tuning de LLM.
Input: base de datos SQLite con tabla user_anime y archivo semantic_ids.jsonl.

La tarea: dado un conjunto de anime que le gustaron a un usuario, recomendar K=3 anime
adicionales usando sus Semantic IDs. Las respuestas correctas se calculan por
co-ocurrencia:

1. Para cada usuario con >= 5 anime con score >= 7, selecciona 3-5 anime como "input"
   (los que le gustaron).
2. Los anime "target" son otros 3 anime con score >= 7 del mismo usuario que NO estan
   en el input. Prioriza anime que co-ocurran frecuentemente con los del input en
   otros usuarios (calcula co-ocurrencia como numero de usuarios que tienen ambos anime
   con score >= 7).
3. Genera el prompt en formato de chat:
   - System: "Eres un sistema de recomendacion de anime. Recomienda anime usando
     Semantic IDs basandote en las preferencias del usuario."
   - User: lista los anime de input con <anime_start><liked> SID <anime_end> y pide
     3 recomendaciones.
   - Assistant: lista los 3 SIDs recomendados numerados (1. SID, 2. SID, 3. SID).

Output: JSONL con campos: task ("C"), messages, input_anime_ids, target_anime_ids,
user_id.

Para eficiencia, pre-calcula la matriz de co-ocurrencia como un diccionario de
Counters. Usa solo anime que tengan semantic_id asignado.
```

**Verificacion:**
- La co-ocurrencia se calcula correctamente (numero de usuarios con ambos anime a score >= 7).
- Los anime target no se repiten con los de input.
- Genera exactamente 3 recomendaciones en la respuesta del asistente.
- Pre-calcula la co-ocurrencia una sola vez y la reutiliza (no recalcular por usuario).

---

## 4. Generador de Task D (razonamiento y justificacion)

```text
Implementa un generador de Task D (free-form reasoning/justification) para fine-tuning
de LLM. Input: tabla anime de SQLite con campos name, genres, synopsis, type, studios,
y archivo semantic_ids.jsonl.

La tarea: generar pares pregunta-respuesta donde el modelo explica por que un anime es
una buena recomendacion dado otro anime.

1. Selecciona pares de anime que compartan al menos 2 generos.
2. Para cada par, genera un prompt de chat:
   - System: "Eres un critico de anime experto. Explica tus recomendaciones con
     razonamientos claros y especificos."
   - User: "Por que le recomendarias [anime B] a alguien que le gusto [anime A]?
     Los Semantic IDs son: [anime A] = SID_A, [anime B] = SID_B."
   - Assistant: genera una justificacion de 2-4 oraciones que mencione generos
     compartidos, temas similares, o elementos narrativos comunes. Extrae esta
     informacion de los campos genres y synopsis de ambos anime.

La justificacion del asistente debe ser especifica (mencionar generos y temas reales),
no generica. Usa la sinopsis para extraer temas. Si la sinopsis esta vacia, usa solo
los generos.

Output: JSONL con campos: task ("D"), messages, anime_id_a, anime_id_b,
shared_genres.

Limita la generacion a maximo 50,000 pares para controlar el tamano.
```

**Verificacion:**
- Solo genera pares de anime con al menos 2 generos compartidos.
- La justificacion menciona elementos especificos (no solo "ambos son buenos").
- Incluye los SIDs de ambos anime en el prompt del usuario.
- La sinopsis se trunca si es muy larga (max ~200 caracteres en la justificacion).

---

## 5. Mezclador de tareas con muestreo ponderado por fase

```text
Implementa un mezclador de tareas para fine-tuning multi-fase. Input: cuatro archivos
JSONL (uno por tarea: A, B, C, D) y la configuracion de dos fases de entrenamiento.

Configuracion de fases:
- Fase 1 (linking): total=140,000 filas. Pesos: A=35%, B=50%, C=15%, D=0%.
- Fase 2 (reasoning): total=160,000 filas. Pesos: A=10%, B=55%, C=25%, D=10%.

Para cada fase:
1. Calcula cuantas filas necesitas de cada tarea segun los pesos.
2. Muestrea con reemplazo si el pool de una tarea es mas pequeno que lo necesario.
3. Muestrea sin reemplazo si el pool es suficiente.
4. Mezcla todas las filas muestreadas y baraja aleatoriamente (shuffle).
5. Exporta a un JSONL por fase: phase1_train.jsonl, phase2_train.jsonl.

Usa random.seed(42) para reproducibilidad. Imprime estadisticas de cada fase: cuantas
filas por tarea, si hubo reemplazo, y el tamano total del archivo.

Output: dos archivos JSONL listos para entrenamiento.
```

**Verificacion:**
- Los totales coinciden exactamente: 140K para fase 1 y 160K para fase 2.
- D=0% en fase 1 significa cero filas de Task D (no una cantidad residual).
- El shuffle es aleatorio pero reproducible con la seed.
- Estadisticas impresas: numero de filas por tarea, si se uso reemplazo.

---

## 6. Extension de tokenizer con vocabulario semantico

```text
Implementa la extension del tokenizer de DeepSeek-R1-Distill-Qwen-7B para incluir
tokens semanticos de anime. Usa la libreria transformers de HuggingFace.

Pasos:
1. Carga el tokenizer con AutoTokenizer.from_pretrained(
   "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B").
2. Genera la lista de tokens nuevos:
   - Tokens semanticos: para 8 niveles (L1 a L8) y 2048 codigos por nivel,
     genera tokens con formato "<L{nivel}_{codigo}>" (ejemplo: <L1_0>, <L1_1>, ...,
     <L8_2047>). Total: 8 * 2048 = 16,384 tokens.
   - Tokens especiales (6): <anime_start>, <anime_end>, <watch>, <liked>,
     <disliked>, <dropped>.
3. Agrega todos los tokens con tokenizer.add_tokens(new_tokens).
4. Verifica que cada token nuevo se tokeniza como un solo token ID (no se splitea).
5. Guarda el tokenizer extendido con tokenizer.save_pretrained(output_dir).
6. Carga el modelo y redimensiona embeddings:
   model.resize_token_embeddings(len(tokenizer)).

Imprime: vocabulario original, tokens agregados, vocabulario final, y resultado de
la verificacion de tokenizacion.
```

**Verificacion:**
- Todos los tokens nuevos se tokenizacion como un solo ID cada uno (len(tokenizer.encode("<L1_0>", add_special_tokens=False)) == 1).
- El total de tokens agregados es 16,384 + 6 = 16,390.
- El tokenizer guardado se puede recargar correctamente.
- No se modifican los tokens existentes del vocabulario original.

---

## 7. Warm start con ridge regression

```text
Implementa la inicializacion de embeddings de tokens semanticos usando ridge
regression. Input: vectores del codebook del RQ-VAE (768 dimensiones) y embeddings
existentes del LLM (4096 dimensiones).

Contexto: despues de agregar ~16,400 tokens nuevos al LLM y redimensionar embeddings,
los nuevos tokens tienen embeddings aleatorios. Queremos inicializarlos con valores
semanticamente informados.

Pasos:
1. Carga los vectores del codebook del RQ-VAE desde un archivo .npy o .pt. Cada
   vector tiene 768 dimensiones y corresponde a un codigo del codebook.
2. Identifica anime cuyos nombres ya existen como tokens en el vocabulario original
   del LLM (por ejemplo, "Naruto", "Bleach"). Para cada uno:
   - Obtiene su embedding actual del LLM (4096-dim) como Y.
   - Obtiene su vector de codebook del RQ-VAE (768-dim) como X.
3. Entrena una ridge regression: Y = X @ W + b, con lambda=0.001.
   Usa sklearn.linear_model.Ridge(alpha=0.001).
4. Para cada token semantico nuevo (<L{nivel}_{codigo}>):
   - Obtiene el vector de codebook correspondiente (768-dim).
   - Predice su embedding con la regresion: embedding_pred = ridge.predict(vector).
   - Asigna el embedding predicho al token en model.get_input_embeddings().
5. Tambien actualiza lm_head (output embeddings) si el modelo los tiene separados.

Imprime: numero de anime de anclaje encontrados, error de la regresion (R^2 score),
y estadisticas de los embeddings inicializados (media, std).
```

**Verificacion:**
- El lambda de ridge es 0.001 (no el default de 1.0).
- Se usan suficientes puntos de anclaje (al menos 100 anime con nombre en el vocabulario).
- Los embeddings se asignan con torch.no_grad() para no acumular gradientes.
- Se actualizan tanto input_embeddings como output_embeddings (lm_head).

---

## 8. Configuracion de SFTTrainer con LoRA y callbacks

```text
Configura un SFTTrainer de TRL para fine-tuning con LoRA de un modelo de lenguaje.

Modelo base: deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
Carga en bf16 con device_map="auto".

LoRA config:
- r=16, alpha=32, dropout=0.05
- target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
- bias="none", task_type="CAUSAL_LM"

Training arguments (SFTConfig):
- learning_rate=1e-4
- per_device_train_batch_size=8
- gradient_accumulation_steps=2
- bf16=True
- max_seq_length=512
- optim="adamw_torch_fused"
- packing=True (empacar secuencias cortas)
- num_train_epochs=1
- warmup_ratio=0.03
- lr_scheduler_type="cosine"
- logging_steps=10
- save_steps=500
- eval_steps=1000
- gradient_checkpointing=True

Implementa un TrainerCallback personalizado con dos funciones:
1. Cada 1000 steps: ejecuta evaluacion de recomendacion en un mini-batch de test.
   Calcula SID format accuracy, exact match, hit@3, MRR@3.
2. Cada 2000 steps: evalua WikiText-2 perplexity en un subset de 1000 tokens.

El callback debe loguear las metricas con trainer.log() para que aparezcan en
wandb/tensorboard. No debe interferir con el progreso del entrenamiento (evaluar
en modo model.eval() y restaurar model.train() despues).

Carga el dataset de entrenamiento desde un JSONL con campos "messages" usando
load_dataset("json", data_files=...).
```

**Verificacion:**
- Los pesos del modelo base estan congelados (solo se entrenan los de LoRA).
- El callback restaura model.train() despues de evaluar.
- Las metricas se loguean con el step correcto (no con step 0).
- packing=True esta habilitado para maximizar uso de GPU.
- gradient_checkpointing=True para reducir uso de VRAM.

---

## 9. Mascara de perdida solo para tokens del asistente

```text
Implementa assistant-only loss masking para fine-tuning de un LLM con formato de
chat. El objetivo es que la funcion de perdida (cross-entropy) solo se calcule sobre
los tokens generados por el asistente, ignorando los tokens del sistema y del usuario.

Input: un dataset JSONL donde cada linea tiene un campo "messages" con formato:
[
  {"role": "system", "content": "..."},
  {"role": "user", "content": "..."},
  {"role": "assistant", "content": "..."}
]

Implementacion:
1. Usa el chat template del tokenizer para convertir messages a tokens:
   tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True).
2. Identifica los rangos de tokens que corresponden al turno del asistente.
   Busca los tokens especiales de inicio/fin del turno de asistente segun el
   formato del modelo (para DeepSeek/Qwen, busca los delimitadores de rol).
3. Crea el tensor de labels:
   - Inicializa todo con -100 (ignorar).
   - Copia los input_ids solo en las posiciones del asistente.
   - Esto hace que CrossEntropyLoss ignore automaticamente los tokens con -100.
4. Empaqueta esto como una funcion data_collator compatible con SFTTrainer.

El collator debe manejar batches de tamano variable con padding al maximo del batch.
Usa tokenizer.pad_token_id para padding y -100 en labels para las posiciones de pad.

Output: una clase DataCollatorForAssistantOnly que se pueda pasar como
data_collator al SFTTrainer.
```

**Verificacion:**
- Los labels son -100 para TODOS los tokens que no pertenezcan al asistente.
- Los tokens de padding tambien tienen label=-100.
- El collator funciona con batches de tamano variable.
- Verifica con un ejemplo: tokeniza un mensaje, imprime input_ids y labels alineados
  para confirmar que solo los tokens del asistente tienen label != -100.

---

## 10. Metricas de evaluacion de recomendacion (hit@K, MRR@K)

```text
Implementa funciones de evaluacion para un sistema de recomendacion basado en LLM
que genera Semantic IDs.

Metricas a implementar:
1. SID format accuracy: porcentaje de predicciones que contienen un Semantic ID
   valido (patron: <L1_N><L2_N>...<L8_N> donde N es un entero 0-2047).
2. Exact match: porcentaje de predicciones donde el SID generado coincide
   exactamente con el ground truth.
3. Hit@K (K=3): porcentaje de casos donde el SID correcto aparece en las K
   predicciones del modelo. Para obtener K predicciones, genera con beam search
   (num_beams=K) o muestrea K veces con temperature > 0.
4. MRR@K (K=3): Mean Reciprocal Rank. Si el SID correcto aparece en posicion i
   (1-indexed) de las K predicciones, su RR es 1/i. Si no aparece, RR = 0.
   MRR es el promedio de RR sobre todos los ejemplos.

Input: modelo, tokenizer, lista de ejemplos de test (cada uno con input y
expected_output).

Implementa:
- parse_sid(text) -> str o None: extrae el primer SID valido de un texto.
- generate_top_k(model, tokenizer, input_text, k=3) -> list[str]: genera K
  predicciones distintas.
- evaluate_batch(model, tokenizer, examples) -> dict con las 4 metricas.

Usa regex para parsear SIDs. El patron debe validar que los numeros esten en
rango 0-2047. Maneja el caso donde el modelo genera texto sin SID valido
(cuenta como fallo en todas las metricas).
```

**Verificacion:**
- El regex valida el rango 0-2047 para cada nivel (no acepta <L1_3000>).
- Hit@3 >= exact match (siempre, por definicion).
- MRR@3 esta entre 0 y 1.
- generate_top_k devuelve exactamente K predicciones distintas (no duplicadas).

---

## 11. Evaluacion de perplexity en WikiText-2

```text
Implementa una funcion que evalua la perplexity de un modelo de lenguaje en el
dataset WikiText-2. Esta metrica sirve para detectar olvido catastrofico: si la
perplexity sube mucho respecto al modelo base, el fine-tuning dano la capacidad
general del modelo.

Pasos:
1. Carga WikiText-2 con datasets: load_dataset("wikitext", "wikitext-2-raw-v1",
   split="test").
2. Concatena todo el texto en una sola cadena.
3. Tokeniza con el tokenizer del modelo, truncando a max_length tokens.
4. Divide en segmentos de stride tokens (usa sliding window con overlap).
5. Para cada segmento:
   - Pasa por el modelo en modo eval (torch.no_grad()).
   - Calcula la negative log-likelihood promedio.
6. Perplexity = exp(NLL promedio sobre todos los segmentos).

Parametros:
- max_length: 512 (consistente con el max_seq_len del entrenamiento).
- stride: 256 (overlap de 50% para mejor estimacion).

La funcion debe:
- Aceptar model y tokenizer como argumentos.
- Retornar un dict con: perplexity (float), nll (float), n_tokens (int).
- Funcionar con modelos que tengan adaptadores LoRA cargados.
- Usar torch.float32 para el calculo de loss (evitar overflow en bf16).

Imprime la perplexity y el numero de tokens evaluados.
```

**Verificacion:**
- Usa sliding window con stride (no segmentos independientes).
- Calcula loss en float32 aunque el modelo este en bf16.
- La perplexity del modelo base (sin fine-tuning) deberia ser ~15-25 en WikiText-2.
- Si la perplexity post-fine-tuning es > 2x la del base, hay olvido catastrofico.

---

## 12. Generacion y formato de casebook desde resultados de evaluacion

```text
Implementa un generador de casebook que toma los resultados de evaluacion de un
modelo de recomendacion de anime y los formatea para inspeccion humana.

Input: archivo JSONL con predicciones del modelo. Cada linea tiene: task, input,
expected_output, predicted_output, metrics (dict con sid_valid, exact_match, etc.).

El casebook debe:
1. Seleccionar ejemplos representativos:
   - 5 aciertos exactos por tarea (donde exact_match=True).
   - 5 fallos por tarea (donde exact_match=False).
   - 3 errores de formato (donde sid_valid=False).
   - 3 ejemplos "casi correctos" (donde el SID predicho comparte >= 4 de 8 niveles
     con el ground truth, pero no es match exacto).
2. Para cada ejemplo seleccionado, formatear:
   - Tarea y subtipo.
   - Input truncado a 300 caracteres.
   - Output esperado.
   - Output predicho.
   - Analisis: cuantos niveles del SID coinciden, si el formato es valido.
3. Generar estadisticas resumen:
   - Distribucion de errores por tarea.
   - Niveles del SID con mayor tasa de error (L1 mas facil, L8 mas dificil).
   - Promedio de niveles correctos por tarea.
4. Exportar a dos formatos:
   - JSONL (para procesamiento automatico).
   - Texto plano legible (para revision manual).

Usa una funcion compare_sids(expected, predicted) -> dict que retorne:
n_matching_levels, first_divergence_level, matching_levels_list.
```

**Verificacion:**
- Selecciona ejemplos de las 4 tareas (A, B, C, D) cuando estan disponibles.
- La comparacion de SIDs nivel por nivel es correcta (parsea cada <LN_X> individualmente).
- Los "casi correctos" tienen entre 4 y 7 niveles coincidentes (ni match exacto ni fallo total).
- El resumen muestra claramente que niveles del SID son mas dificiles de predecir.
