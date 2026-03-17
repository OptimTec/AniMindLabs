# Prompts para Lab 02 -- Embeddings y Tokenizacion

Coleccion de prompts disenados para asistentes de IA (Claude Code, Copilot, Cursor, etc.) que cubren todas las fases del Lab 02. Cada prompt incluye el contexto necesario para que el asistente genere codigo funcional.

---

## Prompt 1: Construir texto descriptivo del anime

**Objetivo:** Crear la funcion que prepara el texto de entrada para el modelo de embeddings.

```
Implementa una funcion `_build_anime_text(row: dict) -> str` que reciba un registro de anime
(diccionario o sqlite3.Row) con los siguientes campos posibles: name, english_name, genres,
synopsis, type, episodes, studios, source, rating, season, year.

La funcion debe:
1. Construir un texto descriptivo concatenando los campos disponibles.
2. Omitir cualquier campo que sea None, string vacio o "Unknown".
3. Limpiar la sinopsis de etiquetas HTML residuales (Jikan a veces incluye <br>, <i>, etc.).
4. Retornar un string limpio y coherente.

Formato de salida:
'Title: {name}. English: {english_name}. Type: {type}. Episodes: {episodes}. Genres: {genres}.
Studios: {studios}. Source: {source}. Rating: {rating}. Season: {season} {year}. Synopsis: {synopsis}'

Ejemplo de salida para Naruto:
'Title: Naruto. English: Naruto. Type: TV. Episodes: 220. Genres: Action, Adventure.
Studios: Pierrot. Synopsis: Moments prior to Naruto Uzumaki...'

Solo incluye las librerias de la standard library de Python (html, re).
```

**Verificacion:** Prueba la funcion con un registro que tenga varios campos nulos y verifica que el texto resultante no contenga "None", "Unknown" ni etiquetas HTML.

---

## Prompt 2: Backend de embeddings con HuggingFace

**Objetivo:** Implementar la clase que carga el modelo y genera embeddings.

```
Implementa una clase `EmbeddingBackend` que genere embeddings usando HuggingFace transformers.

Requisitos:
1. El constructor recibe: model_name (str), device (str, default "cuda"), dtype (torch.dtype,
   default torch.float16).
2. Carga el modelo y tokenizer desde HuggingFace usando AutoModel y AutoTokenizer.
3. El metodo `encode(texts: list[str]) -> np.ndarray` debe:
   a. Tokenizar los textos con padding=True, truncation=True, max_length=512.
   b. Pasar por el modelo con torch.no_grad() y torch.cuda.amp.autocast().
   c. Aplicar mean pooling: promediar los hidden states usando la attention_mask
      como peso (para ignorar tokens de padding).
   d. Normalizar L2 cada vector (dividir por su norma).
   e. Retornar un numpy array de shape (n_texts, embedding_dim).
4. El metodo `encode_batched(texts: list[str], batch_size: int = 8) -> np.ndarray`:
   a. Divide los textos en batches.
   b. Llama a encode() por batch.
   c. Concatena y retorna todos los embeddings.

Modelo objetivo: tencent/KaLM-Embedding-Gemma3-12B-2511 (3840 dimensiones de salida).
Alternativa ligera: BAAI/bge-large-en-v1.5 (768 dimensiones).
```

**Verificacion:** Genera el embedding de dos textos conocidos (ej. "Action anime with swords" y "Romance in high school") y verifica que la similitud coseno entre ellos sea baja (<0.5), confirmando que el modelo captura diferencias semanticas.

---

## Prompt 3: Inferencia batched con guardado en SQLite

**Objetivo:** Implementar el pipeline completo de embeddings a base de datos.

```
Implementa una funcion `embed_all_animes(db_path: str, backend: EmbeddingBackend, batch_size: int = 8)` que:

1. Lea todos los registros de la tabla `anime_prep` (columnas: anime_id, anime_text, prepared_at).
2. Procese los textos en batches usando backend.encode_batched().
3. Guarde cada embedding en la tabla `anime_embeddings` con este esquema:
   CREATE TABLE IF NOT EXISTS anime_embeddings (
       anime_id INTEGER PRIMARY KEY,
       embedding BLOB NOT NULL,
       embedding_dim INTEGER NOT NULL,
       model_name TEXT NOT NULL,
       embedded_at TEXT NOT NULL,
       source_prepared_at TEXT
   );
4. Serialice cada embedding como BLOB usando array.astype(np.float32).tobytes().
5. Use INSERT OR REPLACE para poder re-ejecutar sin duplicados.
6. Haga commit cada 100 batches para no perder progreso.
7. Muestre progreso con Rich (barra de progreso con ETA, velocidad, y conteo).

Incluye manejo de errores: si un batch falla, loguea el error y continua con el siguiente.
```

**Verificacion:** Despues de ejecutar, verifica que `SELECT COUNT(*) FROM anime_embeddings` coincida con `SELECT COUNT(*) FROM anime_prep`. Verifica que `embedding_dim` sea consistente en todos los registros.

---

## Prompt 4: Modulos EncoderMLP y DecoderMLP

**Objetivo:** Implementar los componentes de compresion y reconstruccion del RQ-VAE.

```
Implementa dos clases de PyTorch: `EncoderMLP` y `DecoderMLP` para el RQ-VAE.

EncoderMLP:
- Comprime de input_dim a latent_dim pasando por hidden_dim.
- Arquitectura: Linear(input_dim, hidden_dim) -> BatchNorm1d -> ReLU -> Linear(hidden_dim, latent_dim)
- Parametros por defecto: input_dim=3840, hidden_dim=1024, latent_dim=256

DecoderMLP:
- Reconstruye de latent_dim a output_dim pasando por hidden_dim.
- Arquitectura: Linear(latent_dim, hidden_dim) -> BatchNorm1d -> ReLU -> Linear(hidden_dim, output_dim)
- Parametros por defecto: latent_dim=256, hidden_dim=1024, output_dim=3840

Ambas clases deben:
1. Heredar de nn.Module.
2. Inicializar los pesos con Xavier uniform y biases en cero.
3. Tener un metodo forward(x) -> Tensor.

Incluye type hints completos y docstrings explicando la forma de entrada y salida.
```

**Verificacion:** Crea un tensor aleatorio de shape (32, 3840). Pasalo por el encoder (debe dar shape (32, 256)) y luego por el decoder (debe dar shape (32, 3840)). Verifica que las shapes son correctas.

---

## Prompt 5: ResidualQuantizer con codebook compartido y EMA

**Objetivo:** Implementar el nucleo del mecanismo de cuantizacion residual.

```
Implementa una clase `ResidualQuantizer(nn.Module)` con cuantizacion residual y codebook compartido.

Parametros del constructor:
- num_levels: int = 8 (numero de niveles de cuantizacion)
- codebook_size: int = 2048 (numero de entradas en el codebook)
- latent_dim: int = 256 (dimension de cada vector del codebook)
- ema_decay: float = 0.995 (factor de decaimiento para EMA)
- dead_code_threshold: int = 2 (epochs sin uso antes de reiniciar)

Atributos (registrados como buffers, no como parametros):
- codebook: Tensor de shape (codebook_size, latent_dim), inicializado con N(0, 1)
- ema_count: Tensor de shape (codebook_size,), inicializado en cero
- ema_weight: Tensor de shape (codebook_size, latent_dim), inicializado igual que codebook
- usage_count: Tensor de shape (codebook_size,), para rastreo de codigos muertos

Metodo forward(z: Tensor) -> tuple[Tensor, Tensor, list[Tensor]]:
  Retorna (z_q, commitment_loss, indices_per_level)

  Para cada nivel (1 a num_levels):
    1. Calcular distancias euclidianas entre el residuo actual y todas las entradas del codebook.
    2. Seleccionar la entrada mas cercana (argmin).
    3. Aplicar straight-through estimator: z_q_level = residuo + (codebook[idx] - residuo).detach()
    4. Actualizar el residuo: residuo = residuo - codebook[idx].detach()
    5. Acumular z_q sumando z_q_level.
    6. Acumular commitment loss: ||residuo_pre_quant - codebook[idx].detach()||^2

Metodo update_codebook_ema(z: Tensor, indices: Tensor):
  Actualiza el codebook usando EMA (llamar despues del backward, no requiere gradientes).
  Para cada entrada del codebook:
    ema_count = decay * ema_count + (1 - decay) * count_asignados
    ema_weight = decay * ema_weight + (1 - decay) * suma_vectores_asignados
    codebook = ema_weight / (ema_count + 1e-5)

Metodo restart_dead_codes(z: Tensor):
  Si una entrada tiene usage_count == 0 por mas de dead_code_threshold epochs,
  reinicializar con un vector aleatorio del batch z actual.
```

**Verificacion:** Crea un tensor aleatorio de shape (64, 256). Pasalo por el quantizer. Verifica que z_q tiene la misma shape, que commitment_loss es un escalar positivo, y que indices_per_level es una lista de 8 tensores de shape (64,) con valores en [0, 2047].

---

## Prompt 6: Modelo RQVAE completo

**Objetivo:** Combinar encoder, quantizer y decoder en un solo modulo.

```
Implementa una clase `RQVAE(nn.Module)` que combine los tres componentes:

Parametros del constructor:
- input_dim: int = 3840
- hidden_dim: int = 1024
- latent_dim: int = 256
- num_levels: int = 8
- codebook_size: int = 2048
- ema_decay: float = 0.995
- beta: float = 0.20 (peso del commitment loss)

Componentes internos:
- self.encoder = EncoderMLP(input_dim, hidden_dim, latent_dim)
- self.quantizer = ResidualQuantizer(num_levels, codebook_size, latent_dim, ema_decay)
- self.decoder = DecoderMLP(latent_dim, hidden_dim, input_dim)

Metodo forward(x: Tensor) -> dict:
  1. z = self.encoder(x)
  2. z_q, commit_loss, indices = self.quantizer(z)
  3. x_recon = self.decoder(z_q)
  4. recon_loss = F.mse_loss(x_recon, x)
  5. total_loss = recon_loss + self.beta * commit_loss
  Retorna: {
      "loss": total_loss,
      "recon_loss": recon_loss,
      "commit_loss": commit_loss,
      "x_recon": x_recon,
      "indices": indices,
      "z": z,
      "z_q": z_q,
  }

Metodo encode(x: Tensor) -> list[Tensor]:
  Solo encoder + quantizer, retorna la lista de indices por nivel (para inferencia).

Metodo decode_from_indices(indices: list[Tensor]) -> Tensor:
  Reconstruye desde indices del codebook (sin encoder).
```

**Verificacion:** Crea un tensor aleatorio de shape (32, 3840). Pasalo por el modelo completo. Verifica que `loss`, `recon_loss` y `commit_loss` son escalares positivos, que `x_recon` tiene shape (32, 3840), y que `indices` es una lista de 8 tensores.

---

## Prompt 7: Loop de entrenamiento del RQ-VAE

**Objetivo:** Implementar el loop de entrenamiento completo con validacion y logging.

```
Implementa una funcion `train_rqvae(model, train_loader, val_loader, config)` que entrene
el modelo RQ-VAE.

Parametros de config (diccionario o dataclass):
- epochs: int = 60
- lr: float = 2.5e-5
- warmup_steps: int = 3000
- checkpoint_dir: str = "output/rqvae"
- checkpoint_every: int = 10 (guardar cada N epochs)
- log_every: int = 50 (loguear metricas cada N steps)
- use_wandb: bool = False

El loop debe:
1. Crear optimizador AdamW con los parametros del encoder y decoder solamente
   (el codebook se actualiza con EMA, sin gradientes).
2. Implementar warmup lineal del learning rate:
   lr_actual = lr * min(1.0, step / warmup_steps)
3. En cada step:
   a. Forward pass: output = model(batch)
   b. Backward pass: output["loss"].backward()
   c. Gradient clipping: torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
   d. Optimizer step
   e. Actualizar codebook EMA: model.quantizer.update_codebook_ema(output["z"], output["indices"])
   f. Cada N steps, loguear metricas
4. Al final de cada epoch:
   a. Evaluar en validation set (promedio de recon_loss y commit_loss).
   b. Calcular codebook usage (% de entradas usadas en el epoch).
   c. Ejecutar restart de codigos muertos si aplica.
   d. Guardar checkpoint si toca.
5. Guardar checkpoint final al terminar.

Formato del checkpoint:
{
    "epoch": int,
    "model_state_dict": ...,
    "optimizer_state_dict": ...,
    "train_loss": float,
    "val_loss": float,
    "config": dict,
}

Incluye manejo de KeyboardInterrupt para guardar un checkpoint de emergencia.
```

**Verificacion:** Ejecuta el entrenamiento por 3 epochs con un subset pequeno del dataset. Verifica que el loss disminuye, que el codebook usage se mantiene alto (>60%), y que se generan checkpoints en el directorio esperado.

---

## Prompt 8: Logica de reinicio de codigos muertos

**Objetivo:** Implementar la deteccion y reinicio de entradas del codebook que dejan de usarse.

```
Implementa un metodo `restart_dead_codes(self, z_batch: Tensor, epoch: int)` dentro de
la clase ResidualQuantizer que detecte y reinicie codigos muertos.

Logica:
1. Mantener un buffer `last_used_epoch` de shape (codebook_size,) que registre la
   ultima epoca en la que cada entrada fue seleccionada como vecino mas cercano.
2. Un codigo esta "muerto" si: epoch - last_used_epoch[i] > dead_code_threshold
3. Para cada codigo muerto:
   a. Seleccionar un vector aleatorio del batch actual z_batch (con reemplazo si hay
      mas codigos muertos que vectores en el batch).
   b. Anadir un poco de ruido: nuevo_vector = vector_aleatorio + 0.01 * torch.randn_like(...)
   c. Reemplazar la entrada del codebook con el nuevo vector.
   d. Reiniciar ema_count[i] = 0 y ema_weight[i] = nuevo_vector.
   e. Reiniciar last_used_epoch[i] = epoch.
4. Retornar el numero de codigos reiniciados (para logging).

Metodo auxiliar `update_usage(self, indices: list[Tensor], epoch: int)`:
  Actualizar last_used_epoch para todas las entradas que fueron seleccionadas
  en el paso actual.

El reinicio se debe ejecutar al final de cada epoca, no en cada step.
```

**Verificacion:** Crea un quantizer con codebook_size=16 y fuerza que solo se usen 4 entradas durante 5 epochs. Ejecuta restart_dead_codes y verifica que las 12 entradas no usadas se reinicializaron con vectores del batch.

---

## Prompt 9: Generacion de Semantic IDs desde RQ-VAE entrenado

**Objetivo:** Implementar la fase de inferencia que genera los IDs finales.

```
Implementa una funcion `generate_semantic_ids(model, db_path, output_dir, config)` que:

1. Cargue el checkpoint del RQ-VAE entrenado desde config["checkpoint_path"].
2. Ponga el modelo en modo eval: model.eval()
3. Cargue todos los embeddings de la tabla anime_embeddings.
4. Para cada embedding (en batches, con torch.no_grad()):
   a. Deserializar el BLOB: np.frombuffer(blob, dtype=np.float32)
   b. Convertir a tensor y mover a GPU.
   c. Pasar por model.encode(x) para obtener los 8 indices.
5. Generar semantic_ids.jsonl:
   Cada linea: {"anime_id": int, "title": str, "semantic_id": [i1, i2, ..., i8]}
6. Los indices deben ser enteros Python (no tensores).

Parametros de config:
- checkpoint_path: str
- batch_size: int = 256 (inferencia puede usar batches grandes)
- output_dir: str = "output"

Incluye barra de progreso con Rich.
```

**Verificacion:** Carga los Semantic IDs generados y verifica que: (1) hay ~17,562 entradas, (2) cada semantic_id tiene exactamente 8 elementos, (3) todos los indices estan en el rango [0, 2047].

---

## Prompt 10: Vocabulario semantico y tablas de lookup

**Objetivo:** Construir los archivos de vocabulario necesarios para el fine-tuning del LLM.

```
Implementa una funcion `build_vocab_and_lookups(semantic_ids_path, output_dir)` que genere
los archivos de vocabulario a partir de semantic_ids.jsonl.

Archivos a generar:

1. semantic_vocab.json:
   Mapeo de token string a indice. Formato: {"<ANI_0>": 0, "<ANI_1>": 1, ..., "<ANI_2047>": 2047}
   El prefijo "<ANI_" y sufijo ">" son el formato de token semantico.

2. semantic_id_to_anime.jsonl:
   Mapeo inverso para decodificacion. Cada linea:
   {"semantic_id_str": "<ANI_42><ANI_1337><ANI_7>...", "anime_id": 20, "title": "Naruto"}
   El semantic_id_str se forma concatenando los tokens sin separador
   (config: semantic_id_concat=true, semantic_id_separator="").

3. special_tokens.json:
   Lista de tokens especiales del sistema:
   ["<anime_start>", "<anime_end>", "<watch>", "<liked>", "<disliked>", "<dropped>"]

La funcion debe:
1. Leer semantic_ids.jsonl linea por linea.
2. Determinar el rango de indices usado (maximo indice + 1 para el tamano del vocab).
3. Generar los tres archivos.
4. Imprimir estadisticas: tamano del vocabulario, numero de animes mapeados,
   distribucion de indices por nivel.
```

**Verificacion:** Verifica que semantic_vocab.json tiene exactamente 2048 entradas. Verifica que cada anime en semantic_ids.jsonl tiene una entrada correspondiente en semantic_id_to_anime.jsonl. Verifica que special_tokens.json contiene los 6 tokens esperados.

---

## Prompt 11: Validacion recall@K

**Objetivo:** Implementar la metrica que evalua la calidad de los Semantic IDs.

```
Implementa una funcion `evaluate_recall_at_k(db_path, semantic_ids_path, K=20, sample_size=500)`
que mida que tan bien los Semantic IDs preservan la similitud del espacio de embeddings original.

Algoritmo:
1. Cargar todos los embeddings de anime_embeddings (deserializar BLOBs a numpy arrays).
2. Cargar todos los Semantic IDs de semantic_ids.jsonl.
3. Para una muestra aleatoria de `sample_size` animes:
   a. Calcular la similitud coseno contra todos los demas animes en el espacio de embeddings.
   b. Obtener los K animes mas similares (top-K vecinos por embedding).
   c. Para cada nivel N de 1 a 8:
      - Contar cuantos de los K vecinos comparten los primeros N tokens del Semantic ID
        con el anime de consulta.
      - recall@K para nivel N = conteo / K
4. Promediar los recalls sobre toda la muestra.
5. Generar un reporte con formato:
   Recall@{K} Report
   ------------------
   Nivel 1 (prefijo de 1 token):  XX.X%
   Nivel 2 (prefijo de 2 tokens): XX.X%
   ...
   Nivel 8 (Semantic ID completo): XX.X%

Nota: Usa numpy para las operaciones matriciales de similitud coseno (matmul de matrices
normalizadas). No calcules distancia par-a-par, usa la muestra contra la matriz completa.

Retorna un diccionario {nivel: recall_promedio} ademas de imprimir el reporte.
```

**Verificacion:** Ejecuta con sample_size=50 como prueba rapida. Verifica que el recall del nivel 1 sea significativamente mayor que el del nivel 8 (la estructura jerarquica debe reflejarse en los resultados). Un recall de nivel 1 por debajo del 30% sugiere problemas con el entrenamiento del RQ-VAE.

---

## Prompt 12: Dashboard de entrenamiento con Rich

**Objetivo:** Crear una interfaz de terminal elegante para monitorear el entrenamiento en tiempo real.

```
Implementa una clase `TrainingDashboard` que use la libreria Rich para mostrar metricas
de entrenamiento del RQ-VAE en tiempo real.

La clase debe:
1. Crear un Rich Live display con un layout que incluya:
   a. Panel superior: Nombre del experimento, epoca actual/total, step actual.
   b. Panel central: Tabla de metricas del ultimo step:
      - Total loss, Reconstruction loss, Commitment loss
      - Learning rate actual
      - Codebook usage (% de entradas activas)
      - Codigos muertos reiniciados (si aplica)
   c. Panel inferior: Barra de progreso de la epoca actual con ETA.

2. Metodo `update(step, epoch, metrics: dict)`:
   Actualiza el display con las nuevas metricas.

3. Metodo `log_epoch_summary(epoch, train_metrics, val_metrics)`:
   Imprime un resumen de la epoca con comparacion train vs validation.

4. Metodo `log_final_summary(total_time, best_epoch, best_val_loss)`:
   Imprime un resumen final del entrenamiento.

Metricas esperadas en el diccionario:
- "loss": float
- "recon_loss": float
- "commit_loss": float
- "lr": float
- "codebook_usage": float (0.0 a 1.0)
- "dead_codes_restarted": int (opcional)

Usa Rich Console, Table, Panel, Progress, y Live.
No uses emojis en la salida.
```

**Verificacion:** Instancia el dashboard y llama a update() con metricas simuladas en un loop de 10 iteraciones. Verifica que el display se actualiza sin errores y que la informacion es legible en terminal.
