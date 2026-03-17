# Lab 04 -- Interfaz Web

| Duracion estimada | ~4-5 horas de trabajo activo |
|---|---|
| Resultado | Aplicacion web funcional que permite buscar anime, construir un historial y obtener recomendaciones del modelo AniMind |
| Herramientas | Python 3.11+, FastAPI, Pydantic, PEFT, Transformers, Gradio/Next.js/Streamlit (a eleccion), Docker (opcional) |

---

## 1. Contexto

En los labs anteriores construimos cada pieza del sistema AniMind por separado:
recolectamos datos, generamos Semantic IDs y entrenamos un LLM con LoRA para que
aprenda a recomendar anime. Ahora toca **cerrar el ciclo**: convertir ese modelo
en un producto que alguien pueda usar.

### El ciclo de inferencia completo

El flujo que implementaremos en este lab es el siguiente:

```
Usuario selecciona anime que ha visto
    |
    v
Se construye un prompt en formato chat con los Semantic IDs correspondientes
    |
    v
model.generate() produce tokens de salida
    |
    v
Se extraen los Semantic IDs del output con una expresion regular
    |
    v
Se busca cada SID en el diccionario semantic_id_to_anime
    |
    v
Se muestra la metadata del anime recomendado en la interfaz
```

Cada anime en el catalogo (~17,500 titulos) tiene un Semantic ID de 8 niveles
asignado por el RQ-VAE del Lab 02. Estos SIDs estan almacenados en el archivo
`semantic_id_to_anime.jsonl`, que funciona como tabla de lookup. La busqueda
de un SID en un diccionario de Python es O(1), asi que la latencia esta
dominada por la generacion del modelo, no por el lookup.

### De modelo a producto

Un modelo entrenado por si solo no es un producto. Para que alguien lo use,
necesitamos resolver tres problemas adicionales:

1. **Interfaz**: El usuario necesita una forma visual de interactuar con el
   sistema -- buscar anime, agregar titulos a su historial y ver recomendaciones.
2. **API**: El frontend necesita comunicarse con el modelo a traves de endpoints
   bien definidos, con validacion de datos y manejo de errores.
3. **Inferencia**: El modelo debe cargarse una sola vez en memoria y responder
   a multiples solicitudes sin reinicializarse.

Este lab aborda los tres problemas.

---

## 2. Arquitectura de una Aplicacion de ML (teoria)

### Separacion de responsabilidades

Una aplicacion de ML bien disenada separa tres capas:

| Capa | Responsabilidad | Tecnologias tipicas |
|---|---|---|
| **Backend de ML** | Cargar modelo, ejecutar inferencia, procesar SIDs | Transformers, PEFT, PyTorch |
| **API** | Recibir requests, validar datos, orquestar respuestas | FastAPI, Flask, Express |
| **Frontend** | Interfaz de usuario, visualizacion de resultados | Gradio, React, Streamlit, Vue |

Esta separacion tiene ventajas concretas:

- Puedes cambiar el frontend sin tocar el modelo.
- Puedes actualizar el modelo sin reescribir la API.
- Puedes escalar cada capa de forma independiente.

### Latencia de inferencia en LLMs

La generacion de texto con un LLM es la operacion mas costosa del sistema.
Algunos numeros de referencia para DeepSeek-R1-Distill-Qwen-7B:

| Dispositivo | Tokens por segundo (aprox.) | Latencia para 128 tokens |
|---|---|---|
| A100 80GB | ~40-60 tok/s | ~2-3 s |
| A40 48GB | ~25-40 tok/s | ~3-5 s |
| T4 16GB | ~10-15 tok/s | ~8-13 s |
| CPU (8 cores) | ~1-3 tok/s | ~40-120 s |

Para una aplicacion web, latencias de 2-5 segundos son aceptables si muestras
un indicador de carga. Latencias de 40+ segundos requieren streaming
(ver seccion 7).

### Lookup de Semantic IDs

El archivo `semantic_id_to_anime.jsonl` contiene una linea por anime con su
SID y metadata. Al iniciar la aplicacion, lo cargamos en un diccionario
de Python:

```python
sid_lookup = {}
with open("semantic_id_to_anime.jsonl") as f:
    for line in f:
        entry = json.loads(line)
        sid_lookup[entry["semantic_id"]] = entry
```

La busqueda en un diccionario es O(1) en promedio, asi que aunque tengamos
~17,500 entradas, el lookup es practicamente instantaneo comparado con la
generacion del modelo.

### Estrategias de cache

Para reducir la latencia percibida, considera estas estrategias:

- **Cache de modelo**: Cargar el modelo una vez al iniciar el servidor y
  mantenerlo en memoria entre requests. Nunca recargues el modelo por request.
- **Cache de resultados**: Si dos usuarios envian exactamente el mismo
  historial, devuelve el resultado almacenado en lugar de regenerar.
- **Cache de busqueda**: Los resultados de busqueda de anime por titulo
  se pueden cachear con TTL corto (e.g., 5 minutos).

---

## 3. Diseno del API (practica)

Usaremos **FastAPI** como framework para la API. FastAPI genera documentacion
automatica (Swagger UI en `/docs`), valida datos con Pydantic y soporta
operaciones asincronas de forma nativa.

### Endpoints

| Metodo | Ruta | Descripcion |
|---|---|---|
| `POST` | `/api/recommend` | Recibe el historial del usuario y devuelve recomendaciones |
| `GET` | `/api/anime/search?q=...` | Busca anime por titulo (autocompletado) |
| `GET` | `/api/anime/{id}` | Devuelve la metadata completa de un anime |
| `POST` | `/api/identify` | Dado un Semantic ID, devuelve el anime correspondiente |
| `GET` | `/api/health` | Verifica que el servidor y el modelo esten operativos |

### Modelos Pydantic

Define modelos claros para request y response. Esto garantiza validacion
automatica y documentacion legible.

```python
from pydantic import BaseModel, Field


class AnimeHistoryEntry(BaseModel):
    anime_id: int
    score: int = Field(ge=1, le=10)


class RecommendRequest(BaseModel):
    history: list[AnimeHistoryEntry]


class AnimeRecommendation(BaseModel):
    anime_id: int
    title: str
    genres: list[str]
    score: float
    semantic_id: str


class RecommendResponse(BaseModel):
    recommendations: list[AnimeRecommendation]


class IdentifyRequest(BaseModel):
    semantic_id: str


class AnimeDetail(BaseModel):
    anime_id: int
    title: str
    english_title: str | None
    japanese_title: str | None
    genres: list[str]
    synopsis: str | None
    score: float | None
    episodes: int | None
    semantic_id: str
    image_url: str | None
```

### Estructura del endpoint principal

```python
@app.post("/api/recommend", response_model=RecommendResponse)
async def recommend(request: RecommendRequest):
    # 1. Convertir anime_ids a Semantic IDs usando el catalogo
    # 2. Construir el prompt en formato chat
    # 3. Ejecutar model.generate()
    # 4. Extraer SIDs del output
    # 5. Hacer lookup de cada SID
    # 6. Retornar lista de recomendaciones
    ...
```

> **Caja de IA** -- Esqueleto de API con FastAPI
>
> ```text
> Genera un esqueleto de API con FastAPI para un sistema de recomendacion
> de anime. Endpoints: (1) POST /api/recommend que recibe
> {history: [{anime_id: int, score: int}]} y devuelve
> {recommendations: [{anime_id, title, genres, score, semantic_id}]},
> (2) GET /api/anime/search?q=string para buscar anime por titulo,
> (3) GET /api/anime/{id} para metadata, (4) POST /api/identify que
> recibe {semantic_id: string} y devuelve el anime, (5) GET /api/health.
> Usa Pydantic models para request/response. Incluye manejo de errores
> con HTTPException y un evento de startup para cargar recursos.
> ```
>
> Verifica que el resultado use `response_model` en cada endpoint para
> garantizar el formato de respuesta, y que los modelos Pydantic incluyan
> validaciones (e.g., `Field(ge=1, le=10)` para el score).

---

## 4. Inferencia del Modelo (practica)

Esta es la pieza central del backend: cargar el modelo entrenado en el Lab 03
y usarlo para generar recomendaciones.

### Carga del modelo con PEFT

El modelo base es DeepSeek-R1-Distill-Qwen-7B. Los adaptadores LoRA
entrenados en el Lab 03 se cargan encima con la libreria PEFT:

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# Cargar modelo base
base_model = AutoModelForCausalLM.from_pretrained(
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    torch_dtype=torch.float16,
    device_map="auto",
)

# Cargar adaptadores LoRA
model = PeftModel.from_pretrained(base_model, "ruta/a/lora-adapters")

# Cargar tokenizer (con tokens especiales del entrenamiento)
tokenizer = AutoTokenizer.from_pretrained("ruta/a/tokenizer-extendido")
```

Los tokens especiales que el modelo aprendio durante el fine-tuning son:

| Token | Significado |
|---|---|
| `<anime_start>` | Inicio de un bloque de anime |
| `<anime_end>` | Fin de un bloque de anime |
| `<watch>` | El usuario vio este anime |
| `<liked>` | El usuario califico positivamente (score >= 7) |
| `<disliked>` | El usuario califico negativamente (score <= 4) |
| `<dropped>` | El usuario dejo de ver este anime |

### Construccion del prompt

El prompt sigue el formato de chat que el modelo aprendio durante el
fine-tuning. Para cada anime en el historial del usuario, incluimos su
Semantic ID con el token de estado correspondiente:

```python
def build_prompt(history: list[dict], sid_catalog: dict) -> str:
    """Construye el prompt de inferencia a partir del historial del usuario."""
    entries = []
    for item in history:
        anime_id = item["anime_id"]
        score = item["score"]

        # Obtener Semantic ID del catalogo
        anime_data = sid_catalog.get(anime_id)
        if anime_data is None:
            continue

        sid = anime_data["semantic_id"]

        # Determinar token de estado segun el score
        if score >= 7:
            status = "<liked>"
        elif score <= 4:
            status = "<disliked>"
        else:
            status = "<watch>"

        entries.append(f"<anime_start>{sid}<anime_end>{status}")

    user_content = "\n".join(entries)

    # Formato chat
    prompt = (
        "<|im_start|>user\n"
        f"{user_content}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    return prompt
```

### Generacion e inferencia

```python
def generate_recommendations(prompt: str, model, tokenizer) -> list[str]:
    """Genera Semantic IDs de recomendacion a partir del prompt."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            temperature=0.7,
            do_sample=True,
            top_p=0.9,
            repetition_penalty=1.1,
        )

    # Decodificar solo los tokens nuevos (sin el prompt)
    generated = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=False,
    )

    return generated
```

### Extraccion de Semantic IDs

Los Semantic IDs en el output del modelo tienen el formato
`<L0_42><L1_1337><L2_7>...<L7_88>`. Usamos una expresion regular para
extraerlos:

```python
import re

def extract_sids(generated_text: str) -> list[str]:
    """Extrae Semantic IDs completos del texto generado."""
    # Patron para un token individual de SID
    token_pattern = r'<L\d+_\d+>'

    # Encontrar todos los tokens
    tokens = re.findall(token_pattern, generated_text)

    # Agrupar en bloques de 8 (cada SID tiene 8 niveles)
    sids = []
    for i in range(0, len(tokens), 8):
        block = tokens[i:i+8]
        if len(block) == 8:
            sids.append("".join(block))

    return sids
```

### Lookup en el diccionario

```python
def resolve_recommendations(sids: list[str], sid_lookup: dict) -> list[dict]:
    """Convierte Semantic IDs en metadata de anime."""
    results = []
    seen = set()

    for sid in sids:
        if sid in sid_lookup and sid not in seen:
            seen.add(sid)
            results.append(sid_lookup[sid])

    return results
```

> **Caja de IA** -- Pipeline de inferencia completo
>
> ```text
> Implementa una funcion de inferencia para recomendacion de anime.
> Debe: (1) cargar DeepSeek-R1-Distill-Qwen-7B + adaptadores LoRA con
> PEFT, (2) recibir una lista de anime_ids con scores, (3) construir un
> prompt en formato chat usando los semantic IDs de cada anime,
> (4) generar con model.generate(max_new_tokens=128, temperature=0.7),
> (5) extraer semantic IDs del output con regex (patron:
> '<L\\d+_\\d+>'), (6) hacer lookup en un dict {sid_string:
> anime_metadata}. Retornar lista de recomendaciones con anime_id,
> titulo, generos, score y semantic_id.
> ```
>
> Verifica que el resultado use `torch.no_grad()` durante la inferencia,
> que decodifique solo los tokens nuevos (no el prompt completo), y que
> maneje el caso donde un SID generado no existe en el diccionario de
> lookup.

---

## 5. Interfaz de Usuario (practica)

Para la interfaz tienes libertad de elegir el framework que prefieras.
Cada opcion tiene sus ventajas:

| Opcion | Framework | Ventajas | Ideal para |
|---|---|---|---|
| A | **Gradio** | Solo Python, rapido de construir, integrado con HuggingFace | Demos de ML, prototipado rapido |
| B | **Next.js / React + FastAPI** | Profesional, separacion total frontend/backend | Aplicaciones web completas |
| C | **Streamlit** | El mas simple, solo Python | Dashboards y demos minimos |
| D | **Vue / Svelte + FastAPI** | Ligero, reactivo, moderno | Frontend custom sin la complejidad de React |

No importa cual elijas, tu interfaz debe incluir los siguientes elementos:

### Elementos requeridos

1. **Barra de busqueda de anime** con autocompletado. El usuario escribe parte
   del nombre y aparecen sugerencias del catalogo.

2. **Selector de calificacion** (1-10) para cada anime que el usuario agregue
   a su historial.

3. **Boton "Recomendar"** que envia el historial al API y muestra los
   resultados.

4. **Tarjetas de resultado** que muestren para cada anime recomendado:
   - Imagen (URL de MyAnimeList o un placeholder si no esta disponible)
   - Titulo (en japones y en ingles si ambos existen)
   - Generos como badges o chips
   - Score promedio del anime
   - Relevancia predicha por el modelo

5. **Campo de texto libre** para consultas en lenguaje natural (estilo
   Task D del Lab 03, e.g., "quiero algo como Steins;Gate pero menos oscuro").

6. **Panel de debug** que muestre:
   - El prompt construido con los Semantic IDs
   - El output crudo del modelo (tokens generados)
   - Los Semantic IDs extraidos
   - El resultado del lookup

   Este panel es importante para entender que esta haciendo el modelo y
   depurar problemas. Puede estar oculto por defecto y mostrarse al hacer
   click en un boton "Ver detalles".

### Ejemplo de tarjeta de anime

```
+-----------------------------------------------+
|  [Imagen]  Shingeki no Kyojin                  |
|            Attack on Titan                     |
|                                                |
|  Accion  Drama  Fantasia  Militar              |
|                                                |
|  Score: 8.54     Episodios: 25                 |
|  SID: <L0_42><L1_7>...<L7_88>                 |
|                                                |
|  [ + Agregar al historial ]                    |
+-----------------------------------------------+
```

> **Caja de IA** -- Componente de tarjeta de anime
>
> ```text
> Genera un componente de tarjeta de anime para [tu framework elegido].
> Debe mostrar: imagen del anime (URL de MyAnimeList o placeholder),
> titulo en japones y en ingles, generos como badges/chips, score
> promedio, y el semantic ID en texto pequeno. Incluye un boton para
> agregar al historial del usuario. El componente debe aceptar los datos
> como props/parametros y ser reutilizable.
> ```
>
> Verifica que el resultado maneje correctamente el caso donde la imagen
> no carga (fallback a placeholder), que los generos se muestren como
> elementos separados (no como un string concatenado), y que el boton
> de agregar emita un evento o llame a un callback.

---

## 6. Deployment Local

### Opcion A: Ejecucion directa

La forma mas sencilla de correr todo es con dos terminales:

**Terminal 1 -- API + Modelo:**
```bash
cd tu-proyecto
pip install fastapi uvicorn transformers peft torch
uvicorn app:app --host 0.0.0.0 --port 8000
```

**Terminal 2 -- Frontend (si usas Gradio):**
```bash
pip install gradio
python gradio_app.py
```

Si elegiste React/Next.js, Vue o Svelte, el frontend se ejecuta con su
propio servidor de desarrollo (`npm run dev`).

### Variables de entorno

Configura las siguientes variables para controlar el comportamiento:

| Variable | Descripcion | Valor por defecto |
|---|---|---|
| `MODEL_PATH` | Ruta al modelo base | `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` |
| `ADAPTER_PATH` | Ruta a los adaptadores LoRA | `./lora-adapters` |
| `SID_LOOKUP_PATH` | Ruta al archivo de lookup | `./semantic_id_to_anime.jsonl` |
| `DEVICE` | Dispositivo de inferencia | `cuda` (o `cpu`) |
| `PORT` | Puerto del servidor API | `8000` |

### Opcion B: Docker Compose (opcional)

Si prefieres contenerizarlo, crea un `docker-compose.yml`:

```yaml
version: "3.8"
services:
  api:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./models:/app/models
      - ./data:/app/data
    environment:
      - MODEL_PATH=/app/models/deepseek-r1-distill-qwen-7b
      - ADAPTER_PATH=/app/models/lora-adapters
      - SID_LOOKUP_PATH=/app/data/semantic_id_to_anime.jsonl
      - DEVICE=cuda
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

Para habilitar GPU en Docker, necesitas tener instalado el
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html).

### Inferencia en CPU

Si no tienes GPU disponible, puedes correr el modelo en CPU. Sera
significativamente mas lento (40-120 segundos por request en lugar de
2-5 segundos), pero funciona:

```python
base_model = AutoModelForCausalLM.from_pretrained(
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    torch_dtype=torch.float32,  # float32 en CPU
    device_map="cpu",
)
```

Para CPU, considera reducir `max_new_tokens` a 64 para acelerar la
generacion, y usa streaming (seccion 7) para que el usuario vea resultados
parciales mientras espera.

---

## 7. Extension Opcional: Streaming con Server-Sent Events

Cuando la inferencia tarda varios segundos, es mejor mostrar los tokens
conforme se generan en lugar de esperar al resultado completo. Esto se
logra con **Server-Sent Events (SSE)**.

### Como funciona

1. El frontend abre una conexion SSE al servidor.
2. El servidor genera tokens uno por uno con `model.generate()` usando
   un `TextIteratorStreamer`.
3. Cada token se envia al frontend como un evento SSE.
4. El frontend actualiza la interfaz en tiempo real.

### Endpoint de streaming en FastAPI

```python
from fastapi.responses import StreamingResponse
from transformers import TextIteratorStreamer
from threading import Thread


@app.post("/api/recommend/stream")
async def recommend_stream(request: RecommendRequest):
    prompt = build_prompt(request.history, sid_catalog)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    streamer = TextIteratorStreamer(
        tokenizer, skip_prompt=True, skip_special_tokens=False
    )

    generation_kwargs = dict(
        **inputs,
        max_new_tokens=128,
        temperature=0.7,
        do_sample=True,
        streamer=streamer,
    )

    # Ejecutar generacion en un hilo separado
    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    async def event_generator():
        for text in streamer:
            yield f"data: {json.dumps({'token': text})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
    )
```

### Consumir SSE desde el frontend

```javascript
const eventSource = new EventSource("/api/recommend/stream");

eventSource.onmessage = (event) => {
    if (event.data === "[DONE]") {
        eventSource.close();
        // Procesar resultado final
        return;
    }
    const data = JSON.parse(event.data);
    // Agregar token al panel de debug en tiempo real
    appendToDebugPanel(data.token);
};
```

Esta extension no es obligatoria, pero mejora significativamente la
experiencia de usuario cuando la inferencia tarda mas de 3-4 segundos.

---

## 8. Criterios de Evaluacion

Tu trabajo se evaluara en tres areas:

### Funcionalidad

| Criterio | Cumple | No cumple |
|---|---|---|
| El sistema devuelve recomendaciones que son anime reales del catalogo | Las recomendaciones son anime validos con metadata correcta | Devuelve IDs inexistentes o metadata incorrecta |
| La busqueda de anime funciona correctamente | El autocompletado devuelve resultados relevantes | La busqueda falla o devuelve resultados irrelevantes |
| El endpoint /api/identify resuelve Semantic IDs correctamente | Dado un SID valido, devuelve el anime correcto | Falla o devuelve un anime incorrecto |
| No hay errores criticos en el flujo principal | El flujo completo (buscar -> agregar -> recomendar -> ver resultados) funciona sin errores | El flujo se rompe en algun paso |

### Calidad de la Interfaz

| Criterio | Cumple | No cumple |
|---|---|---|
| La interfaz es usable sin instrucciones | Un usuario nuevo puede entender como usarla | Requiere explicacion o es confusa |
| Los resultados se muestran de forma clara | Las tarjetas muestran toda la informacion requerida | Falta informacion o el layout es ilegible |
| La interfaz responde en un tiempo razonable | Hay feedback visual durante la carga (spinner, skeleton, etc.) | La interfaz se congela sin feedback |
| El panel de debug muestra informacion util | Se ven los SIDs, el prompt y el output crudo | No hay panel de debug o esta incompleto |

### Ingenieria de Software

| Criterio | Cumple | No cumple |
|---|---|---|
| El codigo esta organizado en modulos claros | Backend de ML, API y frontend estan separados | Todo esta en un solo archivo monolitico |
| Hay manejo de errores apropiado | Los endpoints devuelven errores claros (404, 422, 500) | Los errores se tragan o causan crashes |
| El codigo esta documentado | Funciones principales tienen docstrings, hay un README de uso | Sin documentacion ni comentarios |
| Las dependencias estan declaradas | Existe `requirements.txt` o `pyproject.toml` con las dependencias | Las dependencias no estan listadas |

---

## Siguiente Paso

Con la interfaz web funcionando, has completado el pipeline completo de
AniMind: desde la recoleccion de datos hasta un producto que un usuario puede
usar para descubrir anime nuevo.

Revisa tu trabajo, documenta las decisiones que tomaste (por que elegiste ese
framework, que parametros de generacion usaste, como organizaste el codigo) y
preparate para presentar tu proyecto.

Regresa al [README principal](../../README.md) para ver el panorama completo
de los laboratorios.
