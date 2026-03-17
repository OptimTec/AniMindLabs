# Prompts para Lab 01 -- Recoleccion de Datos

Prompts listos para copiar y pegar en un asistente de IA. Cada uno genera una pieza
especifica del pipeline de recoleccion de datos de AniMind.

---

## 1. Generar esquema SQLite

Genera las sentencias CREATE TABLE para toda la base de datos.

```text
Tengo una API de anime (Jikan v4) que devuelve datos de clubs, usuarios y sus listas
de anime. Necesito un esquema SQLite para almacenar:

- Clubs con su ID, cantidad de miembros y fecha de descubrimiento.
- Usuarios con ID autoincremental, username unico, club de origen y fecha de
  descubrimiento.
- Listas de anime por usuario: anime_id, score (entero), watching_status (entero),
  watched_episodes y fecha de scraping. La llave primaria es (user_id, anime_id).
- Metadata completa de cada anime: nombre (principal, ingles, japones, sinonimos),
  score (real), generos, sinopsis, tipo, episodios, temporada, anio, estudios,
  productores, licensors, source, status, rating, duracion, fechas de emision,
  miembros, favoritos, scored_by, rank, popularidad y fecha de importacion.
- Tablas de progreso para reanudar el scraping: club_scan_progress (por pagina),
  club_member_progress (por club), user_animelist_progress (por usuario),
  anime_catalog_progress (por anime). Cada una con un campo de completado.
- Una tabla `state` de clave-valor para estado general.

Genera los CREATE TABLE statements con IF NOT EXISTS. Usa tipos apropiados (INTEGER,
TEXT, REAL). Todas las fechas son TEXT en formato ISO 8601.
```

**Que verificar:** Que `user_anime` tenga llave primaria compuesta, que `users` use
AUTOINCREMENT, que las tablas de progreso tengan DEFAULT 0 en sus campos de completado.

---

## 2. Implementar clase DelayGate

Genera la clase que controla el rate limiting para requests HTTP asincronos.

```text
Implementa una clase `DelayGate` en Python para controlar el rate limiting de una API
REST. Requisitos:

1. Garantizar un minimo de N segundos entre requests consecutivos (por defecto 0.35s).
2. Manejar respuestas HTTP 429 (Too Many Requests) con backoff exponencial.
3. Reintentar errores HTTP 5xx hasta 3 veces con backoff exponencial.
4. Saltar errores 403 y 404 sin reintentar (retornar None).
5. Usar httpx.AsyncClient como cliente HTTP.
6. Ser thread-safe usando asyncio.Lock.
7. Usar time.monotonic() para medir intervalos.

La clase debe exponer un metodo `async get(client, url, params)` que retorne
httpx.Response o None. Incluye docstrings en espanol.
```

**Que verificar:** Que use `asyncio.Lock` para proteger el acceso al timestamp del
ultimo request. Que `time.monotonic()` se use en lugar de `time.time()`. Que el backoff
sea exponencial (no lineal).

---

## 3. Implementar wrapper de cliente HTTP asincrono

Genera un cliente HTTP configurado para trabajar con Jikan API.

```text
Crea un wrapper sobre httpx.AsyncClient configurado para Jikan API v4. Debe:

1. Usar base_url = "https://api.jikan.moe/v4".
2. Configurar timeout de 30 segundos.
3. Incluir un User-Agent descriptivo (ej: "AniMind-Dataset/1.0").
4. Integrarse con una instancia de `DelayGate` para rate limiting.
5. Proveer metodos de conveniencia para cada endpoint:
   - search_clubs(page) -> lista de clubs
   - get_club_members(club_id, page) -> lista de usernames
   - get_user_animelist(username, page) -> lista de entradas de anime
   - get_anime_full(anime_id) -> metadata completa
6. Cada metodo debe parsear la respuesta JSON y retornar solo los datos relevantes
   (sin la envoltura de paginacion).
7. Retornar tambien la info de paginacion (has_next_page, last_visible_page).

Usa async context manager (__aenter__ / __aexit__) para manejar el ciclo de vida del
cliente. Incluye type hints completos.
```

**Que verificar:** Que los metodos retornen tuplas (data, pagination_info) y que manejen
correctamente el caso donde `DelayGate.get()` retorna None.

---

## 4. Implementar fase de scraping de clubs

Genera el codigo para la primera fase del pipeline.

```text
Implementa la fase 1 (clubs) del pipeline de scraping de anime. Contexto:

- Base de datos SQLite con tablas `clubs` y `club_scan_progress` ya creadas.
- Tengo una clase `DelayGate` y un cliente HTTP asincrono configurado.
- Endpoint: GET /clubs?page=N&order_by=members_count&limit=25

La funcion debe:
1. Consultar `club_scan_progress` para saber en que pagina se quedo.
2. Iterar pagina por pagina desde la ultima completada.
3. Para cada club en la respuesta, insertar en `clubs` con INSERT OR IGNORE.
4. Detenerse cuando: (a) no hay mas paginas, o (b) los clubs tienen menos de
   un umbral minimo de miembros (parametro, default 1000).
5. Registrar cada pagina completada en `club_scan_progress`.
6. Mostrar progreso con Rich (barra de progreso o Live display).
7. Manejar interrupciones gracefully (Ctrl+C guarda el estado).

Usa asyncio y sqlite3. La funcion debe ser async y recibir la conexion a la BD,
el cliente HTTP y el umbral de miembros como parametros.
```

**Que verificar:** Que la condicion de parada por umbral de miembros funcione
correctamente. Que el progreso se registre DESPUES de insertar los clubs (no antes).

---

## 5. Implementar fase de scraping de miembros

Genera el codigo para la segunda fase del pipeline.

```text
Implementa la fase 2 (usuarios) del pipeline de scraping. Contexto:

- La tabla `clubs` ya tiene datos de la fase 1.
- Tablas destino: `users` y `club_member_progress`.
- Endpoint: GET /clubs/{club_id}/members?page=N

La funcion debe:
1. Obtener la lista de clubs que no estan completados en `club_member_progress`.
2. Para cada club, iterar sus paginas de miembros.
3. Para cada miembro, insertar en `users` con INSERT OR IGNORE (username unico).
   Guardar el club_id como `source_club_id` (el primer club donde fue descubierto).
4. Actualizar `club_member_progress.last_page` tras cada pagina.
5. Marcar el club como completado cuando no hay mas paginas.
6. Mostrar progreso con Rich: barra por club y contador total de usuarios nuevos.
7. La funcion es async, recibe conexion BD y cliente HTTP.

Nota: un usuario puede aparecer en multiples clubs. INSERT OR IGNORE garantiza que
solo se guarde la primera aparicion.
```

**Que verificar:** Que `source_club_id` sea el del primer club donde se descubrio el
usuario (no se sobreescribe si ya existe). Que la reanudacion retome desde `last_page`
del club en progreso.

---

## 6. Implementar fase de scraping de animelists

Genera el codigo para la fase mas larga del pipeline.

```text
Implementa la fase 3 (animelists) del pipeline de scraping. Contexto:

- La tabla `users` tiene ~373K usuarios de la fase 2.
- Tablas destino: `user_anime` y `user_animelist_progress`.
- Endpoint: GET /users/{username}/animelist?page=N

La funcion debe:
1. Obtener usuarios pendientes: aquellos en `users` que no estan completados en
   `user_animelist_progress`.
2. Para cada usuario, iterar las paginas de su animelist.
3. Para cada entrada, insertar en `user_anime`:
   - user_id: de nuestra tabla users
   - anime_id: entry.mal_id
   - score: score (entero, 0 si no califico)
   - watching_status: mapear string a entero (Watching=1, Completed=2, On Hold=3,
     Dropped=4, Plan to Watch=6)
   - watched_episodes: episodes_watched
   - scraped_at: timestamp actual ISO 8601
4. Usar INSERT OR IGNORE para idempotencia.
5. Actualizar `user_animelist_progress.last_page` tras cada pagina.
6. Marcar usuario como completado al terminar todas sus paginas.
7. Si el usuario retorna 403 (lista privada) o 404, marcarlo como completado y
   continuar con el siguiente.
8. Mostrar con Rich: progreso general (usuarios procesados / total) y velocidad
   (usuarios por minuto).

Usa asyncio, sqlite3 y la clase DelayGate. Haz commits a la BD cada 100 usuarios
para no perder progreso.
```

**Que verificar:** Que el mapeo de status strings a enteros sea correcto. Que los
usuarios con lista privada (403) se marquen como completados para no reintentarlos.
Que se haga commit periodico.

---

## 7. Implementar fase de scraping de metadata de anime

Genera el codigo para la cuarta fase del pipeline.

```text
Implementa la fase 4 (anime metadata) del pipeline de scraping. Contexto:

- La tabla `user_anime` tiene millones de entradas con anime_ids.
- Tablas destino: `anime` y `anime_catalog_progress`.
- Endpoint: GET /anime/{anime_id}/full

La funcion debe:
1. Obtener anime_ids unicos de `user_anime` que no estan completados en
   `anime_catalog_progress`.
2. Para cada anime_id, hacer GET /anime/{id}/full.
3. Parsear la respuesta y mapear campos al esquema de la tabla `anime`:
   - Listas (genres, studios, producers, licensors, title_synonyms) se convierten
     a strings separados por comas.
   - Fechas aired.from y aired.to se guardan como strings ISO 8601.
   - Campos que pueden ser null se guardan como NULL en SQLite.
4. INSERT OR REPLACE en la tabla `anime` (por si cambia la metadata).
5. Marcar como completado en `anime_catalog_progress`.
6. Mostrar progreso con Rich: barra de progreso y ETA.

Usa asyncio, sqlite3, la clase DelayGate. Haz commit cada 50 anime.
```

**Que verificar:** Que los campos tipo lista se serialicen correctamente como strings
separados por comas. Que `aired_from` y `aired_to` se extraigan del objeto `aired`
anidado. Que anime no encontrado (404) se marque como completado igualmente.

---

## 8. Crear CLI con Typer

Genera la interfaz de linea de comandos para el pipeline.

```text
Crea un CLI con Typer para controlar el pipeline de scraping de datos de anime.
Estructura:

Comando principal: `scrape`
Opciones:
- --out-dir: Path, directorio donde se crea/lee la BD SQLite (requerido)
- --phase: Enum (all, clubs, users, animelist, anime, export), default "all"
- --status-only: bool, si es True solo muestra el estado de progreso y termina
- --bootstrap-kaggle: bool, si es True descarga datos de Kaggle en vez de scrapear

Comportamiento:
1. Crear el directorio out-dir si no existe.
2. Inicializar la BD SQLite (crear tablas si no existen).
3. Si --status-only: mostrar conteos de cada tabla y progreso de cada fase con
   Rich Table, luego salir.
4. Si --bootstrap-kaggle: ejecutar la importacion desde Kaggle.
5. Si --phase es "all": ejecutar clubs -> users -> animelist -> anime -> export
   en secuencia.
6. Si --phase es especifica: ejecutar solo esa fase.

Usa Rich para formatear la salida (Console, Table, Panel). Maneja Ctrl+C con un
mensaje de "Scraping interrumpido. El progreso se guardo automaticamente."

El enum Phase debe heredar de str para compatibilidad con Typer.
```

**Que verificar:** Que `Phase` herede de `(str, Enum)`. Que `--out-dir` sea requerido
(sin valor por defecto). Que `--status-only` y `--bootstrap-kaggle` tengan default
False.

---

## 9. Implementar importacion bootstrap desde Kaggle

Genera el codigo para saltarse el scraping usando datos pre-existentes.

```text
Implementa una funcion para importar datos de anime desde un dataset de Kaggle a
mi base de datos SQLite. Contexto:

- Usar la libreria `kagglehub` para descargar el dataset "dbdmobile/myanimelist-dataset".
- El dataset contiene CSVs con datos de anime, usuarios y calificaciones.
- Mi esquema SQLite tiene las tablas: clubs, users, user_anime, anime.

La funcion debe:
1. Descargar el dataset con kagglehub.dataset_download() (se cachea localmente).
2. Leer cada CSV relevante con pandas.
3. Mapear las columnas del CSV a las columnas de mi esquema (los nombres no coinciden
   exactamente -- haz el mapeo razonable).
4. Insertar en SQLite con INSERT OR IGNORE para evitar duplicados.
5. Mostrar progreso con Rich: archivo actual, filas procesadas, filas insertadas.
6. Manejar errores de columnas faltantes o tipos incompatibles gracefully.

La funcion recibe la ruta al archivo SQLite como parametro. Usa pandas y sqlite3.
```

**Que verificar:** Que el mapeo de columnas sea razonable (los nombres en Kaggle pueden
variar). Que use INSERT OR IGNORE y no reemplace datos existentes del scraping. Que
maneje CSVs con encoding problematico.

---

## 10. Crear validaciones de calidad de datos

Genera funciones para verificar la integridad de los datos recolectados.

```text
Crea un modulo de validacion de datos para mi base de datos SQLite de anime.
Implementa las siguientes verificaciones:

1. **Conteos por tabla**: Contar filas en clubs, users, user_anime, anime. Comparar
   contra valores esperados (~9K, ~373K, ~109M, ~17.5K) y reportar porcentaje de
   completitud.

2. **Distribucion de calificaciones**: Obtener la distribucion de scores en user_anime
   (excluyendo score=0). Verificar que este sesgada a la derecha (media > mediana,
   concentracion en 7-10). Alertar si parece uniforme.

3. **Actividad por usuario**: Calcular estadisticas de interacciones por usuario
   (media, mediana, min, max, percentiles 25/75/95). Identificar usuarios con 0
   interacciones o con cantidades anomalas (>5000).

4. **Campos nulos criticos**: Verificar que anime.name no sea NULL, que
   user_anime.anime_id exista en anime, que users.username no sea NULL ni vacio.

5. **Integridad referencial**: Verificar que todo anime_id en user_anime tenga una
   entrada correspondiente en anime. Contar huerfanos.

Cada verificacion debe retornar un diccionario con: nombre del check, resultado
(pass/warn/fail), detalles numericos, y mensaje descriptivo. Usa Rich Table para
mostrar un resumen al final.
```

**Que verificar:** Que la verificacion de integridad referencial use LEFT JOIN o
subquery NOT IN correctamente. Que los umbrales de pass/warn/fail sean razonables.

---

## 11. Implementar exportacion a Parquet

Genera el codigo para exportar las tablas SQLite a archivos Parquet.

```text
Implementa una funcion para exportar las tablas principales de una base de datos
SQLite a archivos Parquet. Contexto:

- Tablas a exportar: clubs, users, user_anime, anime.
- La tabla user_anime puede tener mas de 100 millones de filas.

La funcion debe:
1. Recibir la ruta al archivo SQLite y un directorio de salida.
2. Crear el directorio de salida si no existe.
3. Para tablas pequenas (clubs, users, anime): leer completa con pandas y exportar.
4. Para user_anime (tabla grande): leer en chunks de 500,000 filas usando
   pd.read_sql_query con chunksize. Escribir cada chunk como un archivo Parquet
   separado o usar pyarrow.parquet.ParquetWriter para escribir incrementalmente.
5. Reportar para cada tabla: nombre, cantidad de filas, tamanio del archivo resultante.
6. Usar compresion snappy (default de pyarrow) para los archivos Parquet.
7. Mostrar progreso con Rich para la tabla grande.

Usa pandas, pyarrow y sqlite3.
```

**Que verificar:** Que la tabla grande se procese en chunks (no cargar 109M filas en
memoria). Que los tipos de datos se preserven correctamente (INTEGER -> int64,
REAL -> float64, TEXT -> string).

---

## 12. Agregar barras de progreso y display con Rich

Genera el codigo para visualizar el progreso del pipeline.

```text
Implementa un sistema de visualizacion de progreso para mi pipeline de scraping
usando la libreria Rich de Python. Necesito:

1. **Panel de estado general**: Un Rich Live display que muestre:
   - Fase actual (clubs/users/animelist/anime)
   - Progreso de la fase actual (barra de progreso con porcentaje y ETA)
   - Contadores: items procesados, items nuevos, errores, requests totales
   - Velocidad: requests por segundo, items por minuto

2. **Tabla de resumen por fase**: Al completar cada fase, mostrar una Rich Table
   con: nombre de la fase, duracion, items procesados, items nuevos, errores.

3. **Display de status-only**: Una Rich Table que muestre el estado de progreso
   de cada fase: total items, items completados, porcentaje, estado
   (pendiente/en progreso/completado).

4. **Manejo de Ctrl+C**: Al recibir SIGINT, mostrar un Panel con "Scraping
   interrumpido" y el resumen del progreso hasta el momento.

Crea clases reutilizables: ProgressTracker (para el Live display) y
SummaryReporter (para las tablas de resumen). Usa Rich Console, Live, Table,
Panel, Progress y Spinner.
```

**Que verificar:** Que el Live display se actualice sin parpadeo (usar refresh_per_second
apropiado). Que las barras de progreso muestren ETA. Que el manejo de SIGINT sea limpio
(no stacktrace).
