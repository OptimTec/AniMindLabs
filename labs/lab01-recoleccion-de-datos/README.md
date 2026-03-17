# Lab 01 -- Recoleccion de Datos

| Duracion estimada | ~3 horas de trabajo activo + tiempo de scraping en segundo plano |
|---|---|
| Resultado | Base de datos SQLite con clubs, usuarios, listas de anime y metadata |
| Herramientas | Python 3.11+, httpx, pydantic, rich, typer, pandas, pyarrow, kagglehub |

---

## 1. Contexto

Queremos construir un sistema de recomendacion de anime. Antes de entrenar cualquier
modelo necesitamos datos -- y muchos. Este es el **problema del arranque en frio**
(cold-start): sin un historial denso de interacciones usuario-anime, ningun algoritmo
puede aprender patrones utiles.

### Que datos necesitamos

| Dato | Para que sirve |
|---|---|
| Historial de anime por usuario | Saber que vio cada persona, con que calificacion y cuantos episodios |
| Metadata de cada anime | Generos, estudio, sinopsis, temporada -- para modelos basados en contenido |
| Clubs de anime | Punto de entrada para descubrir usuarios activos |

### Fuente: Jikan API v4

[Jikan](https://jikan.moe/) es un wrapper REST gratuito sobre MyAnimeList. No requiere
autenticacion para uso publico, aunque impone un limite de ~3 requests por segundo.

- Documentacion oficial: https://docs.api.jikan.moe/
- Base URL: `https://api.jikan.moe/v4`

> Consulta el archivo `hints/jikan-api-referencia.md` para una referencia rapida de
> los endpoints que usaremos.

### Escala del dataset

| Tabla | Registros aproximados |
|---|---|
| clubs | ~9,000 |
| users | ~373,000 |
| user_anime (interacciones) | ~109,000,000 |
| anime | ~17,500 |

La matriz completa de interacciones tendria 373K x 17.5K = ~6.5 mil millones de celdas
posibles. Con ~109M entradas reales, la **densidad es de apenas ~1.7%**. Trabajar con
matrices tan dispersas es uno de los retos centrales de los sistemas de recomendacion.

---

## 2. Modelado de Datos (teoria)

### Retroalimentacion explicita vs. implicita

- **Explicita**: el usuario asigna una calificacion numerica (score 1-10 en MAL).
  Es la senal mas clara de preferencia, pero es escasa -- muchos usuarios ven anime
  sin calificar.
- **Implicita**: el usuario vio N episodios, agrego un anime a su lista, lo marco
  como "completado". No dice directamente si le gusto, pero la accion implica interes.

Nuestro dataset captura ambos tipos: el campo `score` es retroalimentacion explicita
(0 cuando no hay calificacion) y los campos `watching_status` / `watched_episodes` son
retroalimentacion implicita.

### Por que SQLite

- **Un solo archivo**: no hay servidor que configurar ni puerto que abrir.
- **Suficiente para esta escala**: SQLite maneja bien decenas de millones de filas
  con indices apropiados.
- **Portabilidad**: el archivo `.db` se puede copiar, versionar o subir a la nube
  sin dependencias.

### Principios de diseno del esquema

- **Normalizar donde sea util**: clubs, usuarios y anime son entidades separadas con
  sus propias tablas y llaves primarias.
- **Desnormalizar para exportacion**: la tabla `user_anime` incluye directamente el
  `score` y `watched_episodes` en lugar de una tabla intermedia, porque es lo que
  consumiran los modelos.
- **Tablas de progreso**: permiten resumir el scraping tras una interrupcion sin
  repetir trabajo.

### Esquema completo

```sql
-- Entidades principales

CREATE TABLE IF NOT EXISTS clubs (
    club_id       INTEGER PRIMARY KEY,
    members       INTEGER NOT NULL,
    discovered_at TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS users (
    user_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    username        TEXT    UNIQUE NOT NULL,
    source_club_id  INTEGER,
    discovered_at   TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS user_anime (
    user_id          INTEGER NOT NULL,
    anime_id         INTEGER NOT NULL,
    score            INTEGER NOT NULL,
    watching_status  INTEGER NOT NULL,
    watched_episodes INTEGER NOT NULL,
    scraped_at       TEXT    NOT NULL,
    PRIMARY KEY (user_id, anime_id)
);

CREATE TABLE IF NOT EXISTS anime (
    anime_id        INTEGER PRIMARY KEY,
    name            TEXT,
    english_name    TEXT,
    japanese_name   TEXT,
    title_synonyms  TEXT,
    score           REAL,
    genres          TEXT,
    synopsis        TEXT,
    type            TEXT,
    episodes        INTEGER,
    premiered       TEXT,
    season          TEXT,
    year            INTEGER,
    studios         TEXT,
    producers       TEXT,
    licensors       TEXT,
    source          TEXT,
    anime_status    TEXT,
    rating          TEXT,
    duration        TEXT,
    aired_from      TEXT,
    aired_to        TEXT,
    members         INTEGER,
    favorites       INTEGER,
    scored_by       INTEGER,
    rank            INTEGER,
    popularity      INTEGER,
    imported_at     TEXT    NOT NULL
);

-- Tablas de progreso (checkpoint / reanudacion)

CREATE TABLE IF NOT EXISTS club_scan_progress (
    page      INTEGER PRIMARY KEY,
    completed INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS club_member_progress (
    club_id   INTEGER PRIMARY KEY,
    last_page INTEGER NOT NULL DEFAULT 0,
    completed INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS user_animelist_progress (
    user_id   INTEGER PRIMARY KEY,
    last_page INTEGER NOT NULL DEFAULT 0,
    completed INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS anime_catalog_progress (
    anime_id  INTEGER PRIMARY KEY,
    completed INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS state (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
```

> **Caja de IA** -- Prompt sugerido para generar el esquema desde cero:
>
> ```text
> Tengo una API de anime (Jikan v4) que devuelve datos de clubs, usuarios y sus
> listas de anime. Necesito un esquema SQLite para almacenar: clubs con sus
> miembros, usuarios con su club de origen, las listas de anime de cada usuario
> (score, status, episodios vistos), y metadata completa de cada anime. Incluye
> tablas de progreso para poder resumir el scraping. Genera los CREATE TABLE
> statements.
> ```
>
> Verifica que el resultado incluya llaves primarias compuestas en `user_anime`,
> `AUTOINCREMENT` en `users`, y campos `TEXT NOT NULL` para las marcas de tiempo.

---

## 3. Cliente HTTP con Rate Limiting (practica)

### El problema

Jikan permite ~3 requests por segundo en su API publica. Si excedemos ese limite
recibimos un HTTP 429 (Too Many Requests) y, tras abusos repetidos, un bloqueo
temporal. Necesitamos un mecanismo que:

1. **Garantice un minimo de N segundos entre requests** (por defecto ~0.34s para
   respetar los 3 req/s).
2. **Maneje respuestas 429** con backoff exponencial (esperar 1s, 2s, 4s...).
3. **Reintente errores 5xx** hasta 3 veces (el servidor de Jikan a veces falla
   temporalmente).
4. **Salte errores 403/404** sin reintentar (usuario privado, recurso inexistente).

### Clase DelayGate

La clase `DelayGate` encapsula esta logica. Internamente registra el timestamp del
ultimo request y calcula cuanto tiempo debe esperar antes del siguiente.

```python
import asyncio
import time
from typing import Optional

import httpx


class DelayGate:
    """Controla el rate limiting para requests HTTP asincronos."""

    def __init__(
        self,
        min_delay: float = 0.35,
        max_retries: int = 3,
        backoff_base: float = 1.0,
    ):
        self.min_delay = min_delay
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self._last_request: float = 0.0
        self._lock = asyncio.Lock()

    async def _wait(self) -> None:
        """Espera el tiempo necesario para respetar el rate limit."""
        async with self._lock:
            elapsed = time.monotonic() - self._last_request
            if elapsed < self.min_delay:
                await asyncio.sleep(self.min_delay - elapsed)
            self._last_request = time.monotonic()

    async def get(
        self,
        client: httpx.AsyncClient,
        url: str,
        params: Optional[dict] = None,
    ) -> Optional[httpx.Response]:
        """Ejecuta un GET respetando rate limiting y reintentos."""
        for attempt in range(self.max_retries + 1):
            await self._wait()
            response = await client.get(url, params=params)

            if response.status_code == 200:
                return response

            if response.status_code == 429:
                wait = self.backoff_base * (2 ** attempt)
                await asyncio.sleep(wait)
                continue

            if response.status_code in (403, 404):
                return None  # No reintentar

            if response.status_code >= 500:
                if attempt < self.max_retries:
                    await asyncio.sleep(self.backoff_base * (2 ** attempt))
                    continue
                return None

            return None  # Otro codigo inesperado

        return None  # Se agotaron los reintentos
```

> **Caja de IA** -- Prompt sugerido:
>
> ```text
> Implementa una clase `DelayGate` que controle el rate limiting para una API
> REST. Debe: (1) garantizar un minimo de N segundos entre requests, (2) manejar
> respuestas 429 con backoff exponencial, (3) reintentar errores 5xx hasta 3
> veces, (4) usar httpx como cliente HTTP asincrono. La clase debe ser
> reutilizable.
> ```
>
> Verifica que el resultado use `asyncio.Lock` para seguridad en concurrencia y
> `time.monotonic()` en lugar de `time.time()`.

---

## 4. Pipeline de Scraping (practica)

El scraping se divide en 4 fases secuenciales. Cada fase depende de los datos
recolectados por la anterior y usa tablas de progreso para poder reanudarse.

### Fase 1: Clubs

Busca clubs de anime ordenados por cantidad de miembros. Filtra los que tengan un
minimo de miembros (por defecto 1000) para concentrarnos en comunidades activas.

```
GET /clubs?page=1&order_by=members_count&limit=25
```

Para cada club en la respuesta, inserta en la tabla `clubs` y registra la pagina en
`club_scan_progress`. Avanza pagina por pagina hasta que `has_next_page` sea `false`
o los clubs tengan menos miembros que el umbral.

### Fase 2: Usuarios

Para cada club recolectado, obtiene la lista de miembros paginada.

```
GET /clubs/{club_id}/members?page=1
```

Cada miembro se inserta en `users` con `INSERT OR IGNORE` (un usuario puede pertenecer
a multiples clubs). Actualiza `club_member_progress` tras cada pagina.

### Fase 3: Listas de anime (animelist)

Esta es la fase mas larga. Para cada usuario pendiente, recorre su lista de anime
paginada.

```
GET /users/{username}/animelist?page=1
```

Cada entrada contiene: `anime_id`, `score`, `watching_status`, `watched_episodes`.
Se guarda en `user_anime` con `INSERT OR IGNORE`. Actualiza
`user_animelist_progress` tras cada pagina.

Con ~373K usuarios y listas de tamanio variable, esta fase puede tardar dias en
completarse. Las tablas de progreso son esenciales aqui.

### Fase 4: Metadata de anime

Para cada `anime_id` unico encontrado en `user_anime`, obtiene la metadata completa.

```
GET /anime/{anime_id}/full
```

Extrae: nombre, generos, sinopsis, tipo, episodios, temporada, estudios, productores,
score global, etc. Guarda en la tabla `anime` y marca como completado en
`anime_catalog_progress`.

> **Caja de IA** -- Prompt sugerido para la fase de animelists:
>
> ```text
> Implementa la fase de scraping de animelists para mi pipeline. Para cada
> usuario pendiente en la tabla `users`, haz requests paginados a
> `/users/{username}/animelist` de Jikan API v4. Guarda las entradas en
> `user_anime` con INSERT OR IGNORE. Actualiza `user_animelist_progress`
> despues de cada pagina. Usa la clase `DelayGate` para rate limiting. Muestra
> progreso con Rich.
> ```
>
> Verifica que el resultado maneje correctamente la paginacion (revisa
> `has_next_page`) y que no se detenga ante usuarios con listas privadas
> (HTTP 403).

---

## 5. CLI con Typer y Rich (practica)

El pipeline se controla desde la terminal con un CLI construido con
[Typer](https://typer.tiangolo.com/):

```
animind-dataset scrape --out-dir ../output --phase all
animind-dataset scrape --out-dir ../output --phase clubs
animind-dataset scrape --out-dir ../output --status-only
animind-dataset scrape --out-dir ../output --bootstrap-kaggle
```

### Opciones principales

| Opcion | Tipo | Descripcion |
|---|---|---|
| `--out-dir` | `Path` | Directorio donde se crea/lee la base de datos SQLite |
| `--phase` | `Enum` | Fase a ejecutar: `all`, `clubs`, `users`, `animelist`, `anime`, `export` |
| `--status-only` | `bool` | Solo muestra el estado de progreso y termina |
| `--bootstrap-kaggle` | `bool` | Descarga el dataset pre-construido desde Kaggle |

### Ejemplo de estructura

```python
import typer
from enum import Enum
from pathlib import Path

app = typer.Typer()


class Phase(str, Enum):
    all = "all"
    clubs = "clubs"
    users = "users"
    animelist = "animelist"
    anime = "anime"
    export = "export"


@app.command()
def scrape(
    out_dir: Path = typer.Option(..., help="Directorio de salida"),
    phase: Phase = typer.Option(Phase.all, help="Fase del pipeline"),
    status_only: bool = typer.Option(False, help="Solo mostrar estado"),
    bootstrap_kaggle: bool = typer.Option(False, help="Importar desde Kaggle"),
):
    """Ejecuta el pipeline de recoleccion de datos de anime."""
    ...
```

> **Caja de IA** -- Prompt sugerido:
>
> ```text
> Crea un CLI con Typer para mi pipeline de scraping. Comando principal `scrape`
> con opciones: --out-dir (directorio de salida), --phase
> (all/clubs/users/animelist/anime/export), --status-only (mostrar estado de
> progreso y salir). Usa Rich para formatear la salida.
> ```
>
> Verifica que el resultado use `typer.Option` con valores por defecto y que
> el enum `Phase` herede de `str` para compatibilidad con Typer.

---

## 6. Atajo: Bootstrap desde Kaggle

El scraping completo toma dias. Para avanzar rapido, puedes descargar un dataset
pre-construido desde Kaggle e importarlo directamente a SQLite.

```python
import kagglehub
import pandas as pd
import sqlite3

# Descarga el dataset (se cachea localmente)
path = kagglehub.dataset_download("dbdmobile/myanimelist-dataset")

# Conecta a la base de datos
conn = sqlite3.connect("output/animind.db")

# Lee los CSV y carga en SQLite
for csv_file, table_name in [
    ("anime-dataset-2023.csv", "anime"),
    ("users-details-2023.csv", "users"),
    ("users-score-2023.csv", "user_anime"),
]:
    df = pd.read_csv(f"{path}/{csv_file}")
    # ... mapear columnas al esquema esperado ...
    df.to_sql(table_name, conn, if_exists="append", index=False)

conn.close()
```

El paso clave es **mapear las columnas del CSV a nuestro esquema**. Los nombres de
columna en Kaggle no coinciden exactamente con los de nuestras tablas, asi que hay
que renombrar y transformar antes de insertar.

Usa `INSERT OR IGNORE` (o `if_exists="append"` con manejo de duplicados) para que
el bootstrap sea idempotente.

---

## 7. Exportacion a Parquet

Una vez que la base de datos esta poblada, exportamos las tablas principales a
formato Parquet para consumo posterior. Parquet es columnar, comprimido y mucho mas
rapido de leer que CSV para analisis.

```python
import pandas as pd
import sqlite3
from pathlib import Path


def export_to_parquet(db_path: str, output_dir: str) -> None:
    """Exporta las tablas principales de SQLite a archivos Parquet."""
    conn = sqlite3.connect(db_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    tables = ["clubs", "users", "user_anime", "anime"]

    for table in tables:
        df = pd.read_sql_query(f"SELECT * FROM {table}", conn)
        parquet_path = out / f"{table}.parquet"
        df.to_parquet(parquet_path, engine="pyarrow", index=False)
        print(f"  {table}: {len(df):,} filas -> {parquet_path}")

    conn.close()
```

Los archivos Parquet resultantes son los que usaremos en los labs siguientes para
analisis exploratorio y entrenamiento de modelos.

---

## 8. Validacion

Antes de dar por terminada la recoleccion, verifica la calidad de los datos.

### Conteos por tabla

```python
import sqlite3

conn = sqlite3.connect("output/animind.db")
cursor = conn.cursor()

for table in ["clubs", "users", "user_anime", "anime"]:
    count = cursor.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    print(f"{table}: {count:,} filas")

conn.close()
```

Valores esperados aproximados:
- clubs: ~9,000
- users: ~373,000
- user_anime: ~109,000,000
- anime: ~17,500

### Distribucion de calificaciones

```python
import pandas as pd
import sqlite3

conn = sqlite3.connect("output/animind.db")

scores = pd.read_sql_query(
    "SELECT score, COUNT(*) as count FROM user_anime WHERE score > 0 GROUP BY score",
    conn,
)
print(scores)

conn.close()
```

La distribucion deberia estar **sesgada a la derecha**: la mayoria de calificaciones
se concentran entre 7 y 10. Calificaciones de 1-3 son raras. Si ves una distribucion
uniforme, algo anda mal con el scraping o el mapeo de datos.

### Actividad por usuario

```python
activity = pd.read_sql_query(
    """
    SELECT user_id, COUNT(*) as n_anime
    FROM user_anime
    GROUP BY user_id
    ORDER BY n_anime DESC
    """,
    conn,
)
print(f"Mediana de anime por usuario: {activity['n_anime'].median():.0f}")
print(f"Media de anime por usuario:   {activity['n_anime'].mean():.0f}")
print(f"Maximo:                        {activity['n_anime'].max()}")
```

### Campos criticos nulos

```python
# Anime sin nombre
nulls = cursor.execute(
    "SELECT COUNT(*) FROM anime WHERE name IS NULL"
).fetchone()[0]
print(f"Anime sin nombre: {nulls}")

# Interacciones sin score (score=0 es valido, significa "no calificado")
no_score = cursor.execute(
    "SELECT COUNT(*) FROM user_anime WHERE score = 0"
).fetchone()[0]
total = cursor.execute("SELECT COUNT(*) FROM user_anime").fetchone()[0]
print(f"Interacciones sin calificacion: {no_score:,} / {total:,} ({no_score/total*100:.1f}%)")
```

Es normal que un porcentaje alto (~40-60%) de interacciones no tengan calificacion
explicita. Esto refuerza la importancia de usar retroalimentacion implicita ademas
de la explicita.

---

## Siguiente paso

Con los datos recolectados y validados, en el [Lab 02 -- Embeddings y Tokenizacion](../lab02-embeddings-y-tokenizacion/README.md) transformaremos la metadata de cada anime en embeddings vectoriales y luego en Semantic IDs discretos usando un RQ-VAE.
