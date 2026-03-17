# Prompts para Lab 04 -- Interfaz Web

Prompts curados para asistirte durante el Lab 04. Cada uno esta disenado
para una tarea especifica del laboratorio. Copia y pega el prompt en tu
asistente de IA, revisa el resultado y verificalo antes de integrarlo a
tu proyecto.

---

## 1. Esqueleto de API con FastAPI

```text
Genera un esqueleto de API con FastAPI para un sistema de recomendacion
de anime. Endpoints: (1) POST /api/recommend que recibe
{history: [{anime_id: int, score: int}]} y devuelve
{recommendations: [{anime_id, title, genres, score, semantic_id}]},
(2) GET /api/anime/search?q=string para buscar anime por titulo,
(3) GET /api/anime/{id} para metadata de un anime,
(4) POST /api/identify que recibe {semantic_id: string} y devuelve el
anime correspondiente, (5) GET /api/health para verificar que el
servidor esta activo. Usa Pydantic models para request/response con
validaciones apropiadas (score entre 1 y 10, query no vacia). Incluye
un evento de startup donde se carguen los recursos necesarios (modelo,
catalogo, diccionario de lookup). Agrega manejo de errores con
HTTPException para casos como anime no encontrado (404) o historial
vacio (422).
```

**Verificacion:** Confirma que cada endpoint tenga un `response_model`
definido, que los modelos Pydantic usen `Field` con restricciones donde
corresponda, y que el evento de startup use `@app.on_event("startup")`
o un `lifespan` context manager.

---

## 2. Carga de modelo con PEFT

```text
Implementa una clase ModelService que encapsule la carga y uso de un
modelo de lenguaje con adaptadores LoRA. La clase debe:
(1) En __init__, recibir la ruta del modelo base
(DeepSeek-R1-Distill-Qwen-7B), la ruta de los adaptadores LoRA y el
dispositivo (cuda o cpu).
(2) Tener un metodo load() que cargue el modelo base con
AutoModelForCausalLM.from_pretrained (torch_dtype=float16 para GPU,
float32 para CPU, device_map="auto"), aplique los adaptadores con
PeftModel.from_pretrained, y cargue el tokenizer con
AutoTokenizer.from_pretrained.
(3) Tener un metodo generate(prompt: str, max_new_tokens: int = 128,
temperature: float = 0.7) que tokenice el prompt, ejecute
model.generate con torch.no_grad(), decodifique solo los tokens nuevos
y retorne el texto generado.
(4) Tener un metodo is_loaded() que retorne True si el modelo esta en
memoria.
Usa type hints en todos los metodos y agrega docstrings.
```

**Verificacion:** Confirma que el metodo generate() use `torch.no_grad()`
para evitar calcular gradientes durante la inferencia, que decodifique
solo los tokens generados (no el prompt), y que la carga del modelo use
`device_map="auto"` para distribuir automaticamente entre dispositivos.

---

## 3. Pipeline de inferencia completo

```text
Implementa un pipeline de inferencia para el sistema de recomendacion
AniMind. El pipeline recibe una lista de entradas tipo
{anime_id: int, score: int} y retorna una lista de recomendaciones con
metadata completa. Pasos:

1. Cargar el diccionario de lookup desde semantic_id_to_anime.jsonl
   (cada linea es un JSON con campos: anime_id, title, genres, score,
   semantic_id, image_url).
2. Cargar un diccionario inverso anime_id -> semantic_id desde el mismo
   archivo.
3. Para cada entrada del historial, obtener el semantic ID y asignar un
   token de estado: <liked> si score >= 7, <disliked> si score <= 4,
   <watch> en otro caso.
4. Construir el prompt en formato chat:
   <|im_start|>user
   <anime_start>{sid}<anime_end>{status}
   ...
   <|im_end|>
   <|im_start|>assistant
5. Ejecutar model.generate(max_new_tokens=128, temperature=0.7,
   do_sample=True, top_p=0.9).
6. Extraer todos los Semantic IDs del output con regex. Cada SID es una
   secuencia de 8 tokens con el patron <L{nivel}_{codigo}>, por ejemplo
   <L0_42><L1_1337><L2_7><L3_891><L4_2001><L5_156><L6_743><L7_88>.
7. Hacer lookup de cada SID en el diccionario. Ignorar SIDs que no
   existan. Eliminar duplicados.
8. Retornar la lista de recomendaciones con: anime_id, title, genres,
   score, semantic_id, image_url.

Incluye manejo de errores para: anime_id no encontrado en el catalogo,
SID generado que no existe en el diccionario, y modelo que no genera
ningun SID valido.
```

**Verificacion:** Confirma que el patron regex agrupe correctamente los
tokens en bloques de 8, que se filtren duplicados (un anime no debe
aparecer dos veces en las recomendaciones), y que el pipeline maneje
gracefully el caso donde el modelo genera tokens que no corresponden a
ningun anime real.

---

## 4. Busqueda de anime con coincidencia difusa

```text
Implementa un endpoint GET /api/anime/search que busque anime por
titulo con coincidencia difusa (fuzzy matching). Requisitos:

1. Recibe un parametro de query q (string) y un parametro opcional
   limit (int, default 10, max 50).
2. Busca en el catalogo de anime comparando contra los campos: name,
   english_name y title_synonyms.
3. Usa coincidencia difusa para tolerar errores de escritura (por
   ejemplo, "nartuo" debe encontrar "Naruto"). Puedes usar la libreria
   rapidfuzz o thefuzz, o implementar una busqueda simple con
   str.lower() y substring matching.
4. Retorna los resultados ordenados por relevancia (mejor coincidencia
   primero), cada uno con: anime_id, title, english_title, genres,
   score, image_url.
5. Si no hay resultados, retorna una lista vacia (no un error).

Optimiza para velocidad: el autocompletado se ejecuta en cada keystroke,
asi que la respuesta debe ser menor a 100ms para un catalogo de ~17,500
anime.
```

**Verificacion:** Confirma que la busqueda sea case-insensitive, que
funcione con nombres parciales (e.g., "attack" encuentra "Attack on
Titan"), y que el tiempo de respuesta sea aceptable para autocompletado.
Si usas rapidfuzz, verifica que el threshold de coincidencia sea razonable
(e.g., score >= 60).

---

## 5. Interfaz con Gradio

```text
Crea una interfaz con Gradio para el sistema de recomendacion AniMind.
La interfaz debe tener:

1. Un componente Textbox con placeholder "Buscar anime..." que al
   escribir haga una llamada al endpoint /api/anime/search y muestre
   sugerencias.
2. Un componente Dataframe o HTML que muestre el historial del usuario
   (anime agregados con su calificacion). Cada fila debe tener: titulo,
   calificacion (Slider 1-10) y un boton para eliminar.
3. Un boton "Recomendar" que envie el historial al endpoint
   POST /api/recommend.
4. Un area de resultados que muestre las recomendaciones como tarjetas
   con: imagen, titulo, generos, score.
5. Un Textbox para consultas en texto libre (e.g., "quiero algo como
   Steins;Gate pero menos oscuro").
6. Un Accordion o Tab "Debug" que muestre: el prompt enviado, el output
   crudo del modelo, los Semantic IDs extraidos.

Usa gr.Blocks() para un layout personalizado. La interfaz debe ser
responsiva y usable. Conecta los componentes al backend FastAPI usando
requests o httpx.
```

**Verificacion:** Confirma que la interfaz se conecte correctamente al
API (no haga inferencia directamente en Gradio), que el panel de debug
muestre informacion util para depuracion, y que el boton "Recomendar"
muestre un indicador de carga mientras espera la respuesta.

---

## 6. Componente de tarjeta de anime en React/Next.js

```text
Genera un componente React/Next.js llamado AnimeCard que muestre la
informacion de un anime recomendado. Props:

- title: string (titulo principal)
- englishTitle: string | null (titulo en ingles)
- imageUrl: string | null (URL de la imagen de MyAnimeList)
- genres: string[] (lista de generos)
- score: number (score promedio)
- semanticId: string (el Semantic ID completo)
- onAdd: () => void (callback al hacer click en "Agregar al historial")

Requisitos:
- Mostrar la imagen con fallback a un placeholder SVG si la URL es null
  o falla la carga.
- Mostrar el titulo principal en negrita y el titulo en ingles debajo
  en texto secundario.
- Mostrar generos como badges con colores diferenciados.
- Mostrar el score con un icono de estrella.
- Mostrar el Semantic ID en texto monoespaciado pequeno.
- El boton "Agregar al historial" debe llamar al callback onAdd.
- Usar Tailwind CSS para estilos. El componente debe ser responsivo
  (verse bien en movil y escritorio).
- Incluir TypeScript types para las props.
```

**Verificacion:** Confirma que el componente maneje el error de carga de
imagen (usa el evento onError de img para cambiar a placeholder), que los
generos se rendericen como elementos individuales, y que el componente
sea totalmente tipado con TypeScript.

---

## 7. Panel de debug para Semantic IDs

```text
Implementa un componente de panel de debug para el sistema de
recomendacion AniMind. El panel debe mostrar cuatro secciones:

1. "Prompt Enviado": Muestra el prompt en formato chat que se envio al
   modelo, con syntax highlighting para los tokens especiales
   (<anime_start>, <anime_end>, <liked>, etc.) en colores distintos.
2. "Output del Modelo": Muestra el texto crudo generado por el modelo,
   resaltando los Semantic IDs encontrados.
3. "Semantic IDs Extraidos": Lista cada SID extraido con su anime
   correspondiente (resultado del lookup). Muestra "No encontrado" si
   el SID no existe en el diccionario.
4. "Metricas": Tiempo de inferencia (ms), numero de tokens generados,
   numero de recomendaciones validas.

El panel debe estar colapsado por defecto y expandirse al hacer click
en un boton "Mostrar detalles de inferencia". Usa [tu framework] para
construirlo.
```

**Verificacion:** Confirma que los tokens especiales se resalten con
colores distintos (no solo texto plano), que los SIDs no resueltos se
marquen claramente, y que el tiempo de inferencia se muestre en un
formato legible (e.g., "2.3 s" en lugar de "2347.123 ms").

---

## 8. Docker Compose para el stack completo

```text
Genera un archivo docker-compose.yml y los Dockerfiles necesarios para
contenerizar el sistema AniMind completo. El stack tiene dos servicios:

1. "api": Servidor FastAPI con el modelo de ML.
   - Dockerfile basado en python:3.11-slim.
   - Instalar dependencias: fastapi, uvicorn, transformers, peft,
     torch, accelerate.
   - Montar volumenes para modelos (/app/models) y datos (/app/data).
   - Exponer puerto 8000.
   - Habilitar passthrough de GPU con NVIDIA Container Toolkit.
   - Variables de entorno: MODEL_PATH, ADAPTER_PATH, SID_LOOKUP_PATH,
     DEVICE.

2. "frontend": Aplicacion frontend (Gradio, o nginx sirviendo el build
   de React/Next.js).
   - Exponer puerto 3000 (o 7860 para Gradio).
   - Variable de entorno API_URL=http://api:8000 para conectarse al
     backend.

Incluye un healthcheck en el servicio api que haga GET /api/health.
Agrega un archivo .dockerignore para excluir .venv, __pycache__, .git
y archivos de modelo pesados que se montan como volumen.
```

**Verificacion:** Confirma que el docker-compose use la sintaxis de
deploy.resources.reservations para GPU (no la flag --gpus obsoleta),
que los volumenes esten correctamente mapeados, y que el frontend pueda
comunicarse con el backend usando el nombre del servicio como hostname.

---

## 9. Streaming con Server-Sent Events (SSE)

```text
Implementa un endpoint de streaming POST /api/recommend/stream en
FastAPI que envie los tokens generados por el modelo en tiempo real
usando Server-Sent Events (SSE). Requisitos:

1. Recibe el mismo body que POST /api/recommend.
2. Construye el prompt igual que el endpoint normal.
3. Usa TextIteratorStreamer de transformers para obtener tokens
   incrementalmente.
4. Ejecuta model.generate() en un Thread separado para no bloquear
   el event loop.
5. Cada token se envia como un evento SSE con formato:
   data: {"token": "texto_del_token", "type": "generating"}
6. Al terminar la generacion, envia un evento final:
   data: {"type": "done", "recommendations": [...]}
   con las recomendaciones ya resueltas (post-lookup).
7. Usa StreamingResponse de FastAPI con media_type
   "text/event-stream".

Tambien genera el codigo del lado del cliente (JavaScript) que consuma
este endpoint con EventSource o fetch + ReadableStream.
```

**Verificacion:** Confirma que la generacion se ejecute en un Thread
separado (no bloquee el event loop asincrono), que el streamer use
`skip_prompt=True` para no reenviar el prompt, y que el cliente maneje
correctamente la reconexion y el evento de finalizacion.

---

## 10. Manejo de errores y validacion de entrada

```text
Agrega manejo de errores robusto a la API de recomendacion de anime.
Implementa:

1. Middleware de manejo de excepciones global que capture cualquier
   excepcion no manejada y retorne un JSON consistente:
   {"error": "mensaje", "detail": "informacion adicional"} con el
   status code apropiado.

2. Validacion de entrada:
   - POST /api/recommend: historial no vacio, maximo 100 anime,
     scores entre 1 y 10, anime_ids positivos.
   - GET /api/anime/search: query con al menos 2 caracteres,
     limit entre 1 y 50.
   - POST /api/identify: semantic_id no vacio, formato valido
     (8 tokens con patron <L{n}_{code}>).

3. Manejo especifico de errores de inferencia:
   - Modelo no cargado: 503 Service Unavailable.
   - Timeout de inferencia (>30s): 504 Gateway Timeout.
   - Modelo no genera SIDs validos: 200 con lista vacia y un campo
     warning.
   - OOM (Out of Memory): 507 Insufficient Storage con mensaje
     descriptivo.

4. Logging estructurado: cada request debe logear el endpoint,
   tiempo de respuesta, numero de recomendaciones generadas, y
   cualquier error.

Usa exception_handler de FastAPI para registrar handlers personalizados
y Pydantic validators para la validacion de entrada.
```

**Verificacion:** Confirma que todas las respuestas de error sigan un
formato JSON consistente, que los errores de validacion incluyan el
campo especifico que fallo, y que los errores de inferencia no expongan
detalles internos del modelo (como rutas de archivos o stack traces
completos).
