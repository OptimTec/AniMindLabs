# Referencia Rapida -- Jikan API v4

Jikan es un wrapper REST no oficial de MyAnimeList. No requiere autenticacion para
uso publico.

- **Documentacion completa**: https://docs.api.jikan.moe/
- **Base URL**: `https://api.jikan.moe/v4`
- **Rate limit publico**: ~3 requests por segundo
- **Rate limit local** (instancia propia de Jikan): ~30 requests por segundo

---

## Endpoints Principales

### 1. Buscar clubs

```
GET /clubs?page={N}&order_by=members_count&limit=25
```

Devuelve una lista de clubs de anime ordenados por cantidad de miembros.

**Parametros de query:**

| Parametro | Tipo | Descripcion |
|---|---|---|
| `page` | int | Numero de pagina (empieza en 1) |
| `order_by` | string | Campo de ordenamiento. Usar `members_count` |
| `limit` | int | Resultados por pagina (max 25) |

**Ejemplo de respuesta (abreviado):**

```json
{
  "pagination": {
    "last_visible_page": 380,
    "has_next_page": true,
    "current_page": 1
  },
  "data": [
    {
      "mal_id": 72,
      "name": "Anime Series Fan Club",
      "members": 185234,
      "category": "Anime",
      "created": "2007-03-18T00:00:00+00:00",
      "url": "https://myanimelist.net/clubs.php?cid=72"
    },
    {
      "mal_id": 1532,
      "name": "Best Anime Club",
      "members": 142087,
      "category": "Anime",
      "created": "2008-01-15T00:00:00+00:00",
      "url": "https://myanimelist.net/clubs.php?cid=1532"
    }
  ]
}
```

**Campos relevantes por club:**

| Campo | Tipo | Uso |
|---|---|---|
| `mal_id` | int | Identificador unico del club -> `club_id` |
| `members` | int | Cantidad de miembros -> `members` |
| `name` | string | Nombre del club (informativo) |

---

### 2. Miembros de un club

```
GET /clubs/{club_id}/members?page={N}
```

Devuelve la lista paginada de miembros de un club especifico.

**Parametros de ruta:**

| Parametro | Tipo | Descripcion |
|---|---|---|
| `club_id` | int | ID del club (obtenido del endpoint anterior) |

**Parametros de query:**

| Parametro | Tipo | Descripcion |
|---|---|---|
| `page` | int | Numero de pagina (empieza en 1) |

**Ejemplo de respuesta (abreviado):**

```json
{
  "pagination": {
    "last_visible_page": 12,
    "has_next_page": true,
    "current_page": 1
  },
  "data": [
    {
      "username": "sakura_fan_42",
      "url": "https://myanimelist.net/profile/sakura_fan_42",
      "images": {
        "jpg": {
          "image_url": "https://cdn.myanimelist.net/images/userimages/..."
        }
      }
    },
    {
      "username": "anime_watcher99",
      "url": "https://myanimelist.net/profile/anime_watcher99",
      "images": {
        "jpg": {
          "image_url": "https://cdn.myanimelist.net/images/userimages/..."
        }
      }
    }
  ]
}
```

**Campos relevantes por miembro:**

| Campo | Tipo | Uso |
|---|---|---|
| `username` | string | Nombre de usuario -> `users.username` |

Nota: este endpoint no devuelve un ID numerico del usuario. Usamos `username` como
identificador y generamos nuestro propio `user_id` con `AUTOINCREMENT`.

---

### 3. Lista de anime de un usuario

```
GET /users/{username}/animelist?page={N}
```

Devuelve la lista de anime del usuario, paginada en bloques de 25 entradas.

**Parametros de ruta:**

| Parametro | Tipo | Descripcion |
|---|---|---|
| `username` | string | Nombre de usuario |

**Parametros de query:**

| Parametro | Tipo | Descripcion |
|---|---|---|
| `page` | int | Numero de pagina (empieza en 1) |

**Ejemplo de respuesta (abreviado):**

```json
{
  "pagination": {
    "last_visible_page": 8,
    "has_next_page": true,
    "current_page": 1
  },
  "data": [
    {
      "entry": {
        "mal_id": 1,
        "title": "Cowboy Bebop",
        "images": { "..." : "..." }
      },
      "score": 9,
      "status": "Completed",
      "episodes_watched": 26,
      "is_rewatching": false,
      "watch_start_date": "2019-04-10T00:00:00+00:00",
      "watch_end_date": "2019-05-02T00:00:00+00:00"
    },
    {
      "entry": {
        "mal_id": 5114,
        "title": "Fullmetal Alchemist: Brotherhood",
        "images": { "..." : "..." }
      },
      "score": 10,
      "status": "Completed",
      "episodes_watched": 64,
      "is_rewatching": false,
      "watch_start_date": null,
      "watch_end_date": null
    },
    {
      "entry": {
        "mal_id": 21,
        "title": "One Punch Man",
        "images": { "..." : "..." }
      },
      "score": 0,
      "status": "Watching",
      "episodes_watched": 7,
      "is_rewatching": false,
      "watch_start_date": "2024-11-01T00:00:00+00:00",
      "watch_end_date": null
    }
  ]
}
```

**Campos relevantes por entrada:**

| Campo | Tipo | Uso en nuestro esquema |
|---|---|---|
| `entry.mal_id` | int | -> `user_anime.anime_id` |
| `score` | int | -> `user_anime.score` (0 = sin calificacion) |
| `status` | string | Se mapea a entero -> `user_anime.watching_status` |
| `episodes_watched` | int | -> `user_anime.watched_episodes` |

**Mapeo de `status` a entero:**

| Status (string) | Valor numerico |
|---|---|
| Watching | 1 |
| Completed | 2 |
| On Hold | 3 |
| Dropped | 4 |
| Plan to Watch | 6 |

Nota: el valor 5 no se usa en la API de MAL (es historico).

**Errores comunes:**
- **403 Forbidden**: el usuario tiene su lista en modo privado. Saltar al siguiente.
- **404 Not Found**: el usuario fue eliminado o cambio de nombre. Saltar.

---

### 4. Metadata completa de un anime

```
GET /anime/{anime_id}/full
```

Devuelve toda la informacion disponible sobre un anime especifico.

**Parametros de ruta:**

| Parametro | Tipo | Descripcion |
|---|---|---|
| `anime_id` | int | ID del anime en MAL (obtenido de las listas de usuarios) |

**Ejemplo de respuesta (abreviado):**

```json
{
  "data": {
    "mal_id": 1,
    "title": "Cowboy Bebop",
    "title_english": "Cowboy Bebop",
    "title_japanese": "カウボーイビバップ",
    "title_synonyms": [],
    "type": "TV",
    "episodes": 26,
    "status": "Finished Airing",
    "aired": {
      "from": "1998-04-03T00:00:00+00:00",
      "to": "1999-04-24T00:00:00+00:00"
    },
    "duration": "24 min per ep",
    "rating": "R - 17+ (violence & profanity)",
    "score": 8.75,
    "scored_by": 937241,
    "rank": 29,
    "popularity": 43,
    "members": 1820741,
    "favorites": 79133,
    "synopsis": "In the year 2071, humanity has colonized...",
    "season": "spring",
    "year": 1998,
    "genres": [
      { "mal_id": 1, "name": "Action" },
      { "mal_id": 29, "name": "Space" },
      { "mal_id": 4, "name": "Comedy" }
    ],
    "studios": [
      { "mal_id": 14, "name": "Sunrise" }
    ],
    "producers": [
      { "mal_id": 23, "name": "Bandai Visual" }
    ],
    "licensors": [
      { "mal_id": 102, "name": "Funimation" }
    ],
    "source": "Original",
    "premiered": "Spring 1998"
  }
}
```

**Mapeo de campos al esquema:**

| Campo en JSON | Campo en tabla `anime` | Notas |
|---|---|---|
| `mal_id` | `anime_id` | Llave primaria |
| `title` | `name` | Titulo principal |
| `title_english` | `english_name` | Puede ser null |
| `title_japanese` | `japanese_name` | Puede ser null |
| `title_synonyms` | `title_synonyms` | Lista -> string separado por comas |
| `score` | `score` | Calificacion global (float) |
| `genres[].name` | `genres` | Lista -> string separado por comas |
| `synopsis` | `synopsis` | Texto largo, puede ser null |
| `type` | `type` | TV, Movie, OVA, Special, ONA, Music |
| `episodes` | `episodes` | Puede ser null (en emision) |
| `premiered` | `premiered` | Ej: "Spring 1998" |
| `season` | `season` | spring, summer, fall, winter |
| `year` | `year` | Anio de estreno |
| `studios[].name` | `studios` | Lista -> string separado por comas |
| `producers[].name` | `producers` | Lista -> string separado por comas |
| `licensors[].name` | `licensors` | Lista -> string separado por comas |
| `source` | `source` | Original, Manga, Light novel, etc. |
| `status` | `anime_status` | Finished Airing, Currently Airing, etc. |
| `rating` | `rating` | Clasificacion de contenido |
| `duration` | `duration` | Ej: "24 min per ep" |
| `aired.from` | `aired_from` | Fecha ISO 8601 |
| `aired.to` | `aired_to` | Fecha ISO 8601 o null |
| `members` | `members` | Cantidad de usuarios que lo tienen en su lista |
| `favorites` | `favorites` | Cantidad de usuarios que lo marcaron favorito |
| `scored_by` | `scored_by` | Cantidad de usuarios que lo calificaron |
| `rank` | `rank` | Posicion en el ranking global |
| `popularity` | `popularity` | Posicion en el ranking de popularidad |

---

## Codigos de Estado HTTP

| Codigo | Significado | Accion recomendada |
|---|---|---|
| 200 | Exito | Procesar la respuesta normalmente |
| 400 | Bad Request | Revisar parametros del request. No reintentar |
| 403 | Forbidden | Recurso privado (ej: lista de usuario). Saltar |
| 404 | Not Found | Recurso no existe. Saltar |
| 429 | Too Many Requests | Rate limit excedido. Esperar con backoff exponencial |
| 500 | Internal Server Error | Error temporal del servidor. Reintentar con backoff |
| 503 | Service Unavailable | Servidor sobrecargado. Reintentar con backoff mas largo |

---

## Paginacion

Todos los endpoints paginados siguen el mismo patron:

```json
{
  "pagination": {
    "last_visible_page": 12,
    "has_next_page": true,
    "current_page": 1
  },
  "data": [ ... ]
}
```

**Logica de iteracion:**

```python
page = 1
while True:
    response = await gate.get(client, url, params={"page": page})
    if response is None:
        break

    data = response.json()
    items = data.get("data", [])

    # Procesar items...

    if not data["pagination"]["has_next_page"]:
        break

    page += 1
```

**Notas importantes:**
- Las paginas empiezan en 1 (no en 0).
- `last_visible_page` puede cambiar entre requests si se agregan/eliminan datos.
- Si `data` viene vacio pero `has_next_page` es `true`, avanza a la siguiente pagina
  de todos modos (puede ser un hueco temporal).
- El tamanio de pagina por defecto es 25 para la mayoria de endpoints.
