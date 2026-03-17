# Glosario de ML/AI/RecSys para AniMindLab

Glosario de terminos de Machine Learning, Inteligencia Artificial y Sistemas de Recomendacion utilizados a lo largo de la serie de laboratorios de AniMindLab. Las definiciones estan escritas en espanol mexicano; el nombre en ingles se conserva como referencia.

---

### Embedding / Espacio de Embeddings
**Representacion numerica de un objeto (usuario, anime, palabra, etc.) en forma de vector denso de numeros reales. Un espacio de embeddings es el espacio vectorial donde viven todos esos vectores; objetos similares tienden a estar cerca entre si dentro de ese espacio.**

### Fine-tuning / Ajuste fino
**Proceso de tomar un modelo previamente entrenado (pre-trained) y seguir entrenandolo con datos nuevos o especificos de una tarea. En lugar de entrenar desde cero, se aprovechan los pesos ya aprendidos y se ajustan para el dominio objetivo, como recomendacion de anime.**

### LoRA (Low-Rank Adaptation)
**Tecnica de ajuste fino eficiente en parametros que congela los pesos originales del modelo e inyecta matrices de bajo rango entrenables en cada capa. Esto reduce drasticamente la cantidad de parametros que se necesitan actualizar, ahorrando memoria y tiempo de entrenamiento.**

### QLoRA
**Extension de LoRA que combina cuantizacion de 4 bits del modelo base con adaptadores LoRA entrenables. Permite hacer ajuste fino de modelos grandes en hardware con memoria limitada, sin sacrificar demasiada calidad.**

### RQ-VAE (Residual Quantized Variational Autoencoder)
**Autoencoder variacional que utiliza cuantizacion residual para comprimir embeddings continuos en secuencias de tokens discretos. En el contexto de RecSys, se usa para generar IDs semanticos que capturan la similitud entre items.**

### Semantic ID / ID Semantico
**Identificador de un item (por ejemplo, un anime) que no es arbitrario, sino que codifica informacion semantica. Se genera tipicamente con un RQ-VAE, de modo que animes similares comparten prefijos de ID similares.**

### Codebook / Libro de codigos
**Tabla de vectores prototipo utilizada en cuantizacion vectorial. Cada vector del codebook representa un "centroide" y los datos de entrada se mapean al vector mas cercano del codebook, obteniendo asi una representacion discreta.**

### Vector Quantization / Cuantizacion vectorial
**Tecnica que mapea vectores continuos al vector mas cercano dentro de un codebook finito. Se usa para discretizar representaciones continuas, por ejemplo, para convertir embeddings en tokens.**

### Residual Quantization / Cuantizacion residual
**Extension de la cuantizacion vectorial donde se aplican multiples etapas de cuantizacion en cascada. En cada etapa se cuantiza el residuo (error) de la etapa anterior, logrando una aproximacion progresivamente mas precisa del vector original.**

### Espacio latente / Latent Space
**Espacio de representaciones internas aprendidas por un modelo, tipicamente de menor dimension que la entrada original. Captura las caracteristicas esenciales de los datos; en un autoencoder, es el cuello de botella entre el encoder y el decoder.**

### Filtrado colaborativo / Collaborative Filtering
**Metodo de recomendacion que predice los intereses de un usuario basandose en las preferencias de usuarios con gustos similares. No necesita informacion sobre el contenido del item; se apoya unicamente en patrones de interaccion (ratings, clicks, etc.).**

### Filtrado basado en contenido / Content-Based Filtering
**Metodo de recomendacion que sugiere items similares a los que el usuario ya ha consumido, basandose en atributos del item (genero, sinopsis, estudio, etc.). No requiere datos de otros usuarios.**

### Sistema hibrido / Hybrid System
**Sistema de recomendacion que combina multiples enfoques (por ejemplo, filtrado colaborativo y basado en contenido) para aprovechar las fortalezas de cada uno y mitigar sus debilidades individuales.**

### Cold-start problem / Problema de arranque en frio
**Dificultad que enfrentan los sistemas de recomendacion cuando un usuario nuevo o un item nuevo no tiene historial de interacciones suficiente. Sin datos, el sistema no puede generar recomendaciones precisas con metodos colaborativos.**

### Similitud coseno / Cosine Similarity
**Medida de similitud entre dos vectores que calcula el coseno del angulo entre ellos. Produce un valor entre -1 y 1, donde 1 indica vectores identicos en direccion. Es la metrica mas comun para comparar embeddings.**

### Mean Pooling
**Operacion que promedia los vectores de una secuencia (por ejemplo, los tokens de salida de un modelo) para obtener un unico vector representativo. Se usa frecuentemente para generar embeddings de oraciones o documentos a partir de modelos tipo Transformer.**

### Normalizacion L2
**Proceso de escalar un vector para que su norma euclidiana (L2) sea igual a 1, es decir, convertirlo en un vector unitario. Despues de normalizar, la similitud coseno se simplifica a un producto punto.**

### Straight-through Estimator
**Truco de entrenamiento usado en cuantizacion vectorial: durante el paso hacia adelante se usa el valor cuantizado (discreto), pero durante la retropropagacion se copia el gradiente directamente al encoder, como si la cuantizacion no hubiera ocurrido. Permite entrenar a traves de operaciones no diferenciables.**

### EMA (Exponential Moving Average)
**Tecnica para actualizar los vectores del codebook de forma suave usando un promedio movil exponencial de los vectores asignados. Provee actualizaciones mas estables que el descenso de gradiente directo sobre el codebook.**

### Commitment Loss
**Termino de la funcion de perdida en un VQ-VAE que penaliza al encoder cuando su salida se aleja demasiado del vector del codebook seleccionado. Fuerza al encoder a "comprometerse" con los vectores del codebook existentes.**

### Reconstruction Loss
**Componente de la funcion de perdida que mide que tan bien el decoder reconstruye la entrada original a partir de la representacion cuantizada. Tipicamente se calcula como el error cuadratico medio (MSE) entre la entrada y la reconstruccion.**

### Transformer
**Arquitectura de red neuronal basada en mecanismos de atencion, sin recurrencia ni convoluciones. Es la base de modelos como GPT y BERT. Su capacidad de procesar secuencias en paralelo y capturar dependencias a largo plazo la hace ideal para lenguaje y secuencias de recomendacion.**

### Attention / Atencion
**Mecanismo que permite a un modelo ponderar dinamicamente la importancia de diferentes partes de la entrada al generar cada parte de la salida. En self-attention, cada posicion de la secuencia atiende a todas las demas posiciones.**

### Token / Tokenizacion
**Un token es la unidad minima de entrada para un modelo. La tokenizacion es el proceso de dividir texto (u otra entrada) en estas unidades. En el contexto de IDs semanticos, los codigos del RQ-VAE tambien se tratan como tokens.**

### Batch / Mini-batch
**Conjunto de ejemplos de entrenamiento que se procesan juntos en una sola iteracion. Un mini-batch es un subconjunto del dataset completo; usar mini-batches permite actualizar los pesos del modelo de forma mas frecuente y eficiente en memoria.**

### Epoch / Epoca
**Una pasada completa por todo el dataset de entrenamiento. Entrenar durante multiples epocas significa que el modelo ve cada ejemplo varias veces, lo cual permite un aprendizaje mas profundo pero con riesgo de sobreajuste.**

### Learning Rate / Tasa de aprendizaje
**Hiperparametro que controla el tamano del paso en cada actualizacion de los pesos durante el entrenamiento. Un valor muy alto puede causar divergencia; un valor muy bajo hace que el entrenamiento sea lento o se estanque.**

### Gradient Descent / Descenso de gradiente
**Algoritmo de optimizacion que ajusta los pesos del modelo en la direccion opuesta al gradiente de la funcion de perdida. Su variante mas comun es SGD (Stochastic Gradient Descent), que opera sobre mini-batches.**

### Backpropagation / Retropropagacion
**Algoritmo para calcular los gradientes de la funcion de perdida con respecto a cada peso del modelo, propagando el error desde la salida hacia las capas de entrada. Es el mecanismo fundamental que permite entrenar redes neuronales profundas.**

### Loss Function / Funcion de perdida
**Funcion matematica que mide que tan lejos estan las predicciones del modelo respecto a los valores deseados. El objetivo del entrenamiento es minimizar esta funcion. Ejemplos comunes incluyen cross-entropy, MSE y triplet loss.**

### Overfitting / Sobreajuste
**Situacion en la que el modelo aprende demasiado bien los datos de entrenamiento, incluyendo su ruido, y pierde capacidad de generalizar a datos nuevos. Se manifiesta cuando la perdida de entrenamiento baja pero la de validacion sube.**

### Underfitting / Subajuste
**Situacion en la que el modelo es demasiado simple o no ha sido entrenado lo suficiente para capturar los patrones de los datos. Tanto la perdida de entrenamiento como la de validacion son altas.**

### Regularization / Regularizacion
**Conjunto de tecnicas que previenen el sobreajuste al agregar restricciones o penalizaciones al modelo durante el entrenamiento. Incluye metodos como dropout, weight decay, data augmentation y early stopping.**

### Dropout
**Tecnica de regularizacion que, durante el entrenamiento, desactiva aleatoriamente un porcentaje de neuronas en cada capa. Esto obliga al modelo a no depender de neuronas individuales y mejora su capacidad de generalizacion.**

### Weight Decay
**Forma de regularizacion L2 que anade una penalizacion proporcional a la magnitud de los pesos del modelo en la funcion de perdida. Desincentiva pesos grandes, promoviendo modelos mas simples y con mejor generalizacion.**

### Warm-up (learning rate)
**Estrategia de entrenamiento donde la tasa de aprendizaje comienza en un valor muy bajo y aumenta gradualmente durante las primeras iteraciones. Esto ayuda a estabilizar el entrenamiento al inicio, cuando los gradientes pueden ser erraticos.**

### Checkpoint
**Archivo que guarda el estado completo de un modelo en un momento dado del entrenamiento (pesos, optimizador, epoca, etc.). Permite retomar el entrenamiento desde ese punto o seleccionar la mejor version del modelo segun metricas de validacion.**

### Inference / Inferencia
**Fase en la que un modelo ya entrenado se utiliza para generar predicciones o recomendaciones sobre datos nuevos, sin actualizar sus pesos. En produccion, la inferencia debe ser rapida y eficiente.**

### Perplexity / Perplejidad
**Metrica que mide que tan bien un modelo de lenguaje predice una secuencia de tokens. Un valor mas bajo indica mejor capacidad predictiva. Matematicamente, es la exponencial de la entropia cruzada promedio por token.**

### PEFT (Parameter-Efficient Fine-Tuning)
**Familia de tecnicas que permiten ajustar modelos grandes modificando solo un pequeno subconjunto de parametros. LoRA y QLoRA son ejemplos de PEFT. Reducen drasticamente los requisitos de computo y memoria.**

### SFTTrainer
**Clase de la biblioteca TRL (Transformer Reinforcement Learning) de Hugging Face que facilita el ajuste fino supervisado (Supervised Fine-Tuning) de modelos de lenguaje. Simplifica el pipeline de entrenamiento con soporte integrado para PEFT y formatos de chat.**

### Chat Template / Plantilla de chat
**Formato estructurado que define como se organizan los mensajes (sistema, usuario, asistente) antes de pasarlos a un modelo de lenguaje. Cada modelo tiene su plantilla especifica que el tokenizador aplica automaticamente.**

### Assistant-Only Loss Masking
**Tecnica de entrenamiento donde la funcion de perdida solo se calcula sobre los tokens generados por el asistente, ignorando los tokens del prompt del usuario y del sistema. Esto enfoca el aprendizaje en la generacion de respuestas.**

### Recall@K
**Metrica de evaluacion que mide la proporcion de items relevantes que aparecen dentro de las primeras K recomendaciones. Un Recall@10 de 0.5 significa que el 50% de los items relevantes estan en el top-10.**

### Hit Rate
**Metrica de evaluacion que indica la fraccion de usuarios para los cuales al menos un item relevante aparece dentro de las K recomendaciones principales. Es una version binaria (si/no) de Recall@K por usuario.**

### MRR (Mean Reciprocal Rank)
**Metrica que promedia el inverso de la posicion del primer item relevante en la lista de recomendaciones de cada usuario. Si el primer item relevante esta en la posicion 3, su reciprocal rank es 1/3. Un MRR alto indica que los items relevantes tienden a aparecer en posiciones tempranas.**

### Parquet
**Formato de archivo columnar optimizado para el almacenamiento y procesamiento eficiente de datos tabulares. Es ampliamente utilizado en pipelines de datos y ML porque permite lectura selectiva de columnas y compresion eficiente.**

### SQLite
**Motor de base de datos relacional ligero que almacena toda la base de datos en un unico archivo. No requiere un servidor; es ideal para prototipos, caches locales y aplicaciones que necesitan persistencia sencilla.**

### Rate Limiting
**Restriccion impuesta por una API o servicio web sobre el numero de solicitudes que un cliente puede hacer en un periodo de tiempo determinado. Al hacer scraping o consumir APIs, es necesario respetar estos limites para no ser bloqueado.**

### Scraping / Web Scraping
**Tecnica de extraccion automatizada de datos desde paginas web. En AniMindLab se usa para recopilar informacion de anime (titulos, generos, sinopsis, puntuaciones) desde sitios como MyAnimeList o AniList.**

### API (Application Programming Interface)
**Interfaz que permite a programas comunicarse entre si de forma estructurada. En el contexto de datos de anime, APIs como la de Jikan o AniList exponen endpoints para consultar informacion sin necesidad de hacer scraping directo del sitio web.**

### Autoencoder
**Red neuronal que aprende a comprimir datos en una representacion de menor dimension (encoding) y luego reconstruirlos (decoding). La representacion intermedia forma el espacio latente. Variantes como el VAE anaden un componente probabilistico.**

### VAE (Variational Autoencoder)
**Extension probabilistica del autoencoder que modela el espacio latente como una distribucion (tipicamente gaussiana). Esto permite generar nuevas muestras y produce representaciones mas suaves y regulares que un autoencoder clasico.**

### Cross-Entropy Loss
**Funcion de perdida comunmente usada en tareas de clasificacion y modelos de lenguaje. Mide la diferencia entre la distribucion de probabilidad predicha por el modelo y la distribucion real. Es la base del entrenamiento de modelos generativos tipo GPT.**
