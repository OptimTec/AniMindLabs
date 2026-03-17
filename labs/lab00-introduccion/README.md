# Lab 00 -- Introduccion a AniMind

| Campo       | Detalle                                      |
|-------------|----------------------------------------------|
| Duracion    | ~1.5 horas                                   |
| Dificultad  | Principiante                                 |
| Requisitos  | Laptop con macOS, Linux o WSL2               |
| Resultado   | Entorno listo y proyecto inicializado        |

---

## 1. Bienvenida

**AniMind** es un sistema de recomendacion de anime impulsado por Modelos de Lenguaje Grande (LLMs). En lugar de depender de tablas de ratings y filtros clasicos, AniMind trata cada anime como si fuera una "palabra" en el vocabulario de un LLM y lo entrena para que literalmente *hable anime*.

### Por que construir esto?

Los sistemas de recomendacion tradicionales (Netflix, Spotify, Amazon) funcionan bien, pero tienen limitaciones conocidas:

- Dependen de grandes volumenes de interacciones usuario-item (cold-start problem).
- No entienden contexto ni matices: "quiero algo como Steins;Gate pero menos oscuro".
- Escalan en infraestructura, no en inteligencia.

El enfoque basado en LLMs cambia el paradigma: en vez de aprender patrones estadisticos sobre una matriz de ratings, le ensenamos a un modelo de lenguaje a *comprender* los items y a *generar* recomendaciones como si fueran texto.

### Que vamos a construir

A lo largo de esta serie de labs, construiras el pipeline completo de AniMind. El sistema tiene tres modulos:

1. **dataset_builder** -- Extrae datos de anime de la API de Jikan y los almacena en una base de datos SQLite estructurada.
2. **tokenizer** -- Genera embeddings con KaLM-Embedding-Gemma3-12B y entrena un RQ-VAE (8 niveles, codebook de 2048) para convertir cada anime en un Semantic ID: una secuencia de tokens discretos.
3. **recommender** -- Hace fine-tuning de DeepSeek-R1-Distill-Qwen-7B con LoRA para que el modelo aprenda a recomendar anime usando esos Semantic IDs.

Este Lab 0 se enfoca exclusivamente en entender la teoria general y dejar tu entorno de desarrollo listo. No escribiremos codigo de ML todavia.

---

## 2. Sistemas de Recomendacion

Antes de construir algo nuevo, conviene entender lo que ya existe.

### 2.1 Filtrado Colaborativo

La idea central es simple: **usuarios que les gusto X, tambien les gusto Y**.

No necesitas saber nada sobre el contenido del item. Solo necesitas una matriz de interacciones (usuario x item) y buscar patrones. Si tu y otro usuario coinciden en 50 animes, lo que ese usuario vio y tu no es probablemente una buena recomendacion.

> **Ventaja:** No requiere metadatos del item.
> **Desventaja:** Sufre del *cold-start problem* -- no puede recomendar items nuevos que nadie ha calificado.

### 2.2 Filtrado Basado en Contenido

Aqui el enfoque esta en las **caracteristicas del item**: genero, estudio, director, sinopsis, ano de emision, etc.

Si te gusto *Attack on Titan* (accion, drama, fantasia oscura), el sistema busca otros animes con caracteristicas similares.

> **Ventaja:** Funciona para items nuevos desde el dia uno.
> **Desventaja:** Tiende a recomendar cosas demasiado similares (burbuja de filtro).

### 2.3 Sistemas Hibridos

Combinan ambos enfoques. Netflix, por ejemplo, usa filtrado colaborativo para el grueso de sus recomendaciones, pero complementa con contenido para items nuevos o usuarios nuevos.

### 2.4 Evolucion Historica

```
+---------------------+      +-------------------------------+      +-------------------+
| Matrix              |      | Neural Collaborative          |      | LLM-based         |
| Factorization       | ---> | Filtering (NCF)               | ---> | Recommendations   |
|                     |      |                               |      |                   |
| SVD, ALS            |      | Embeddings aprendidos,        |      | Items como tokens |
| Matrices dispersas  |      | redes neuronales profundas    |      | en el vocabulario |
| ~2006-2012          |      | ~2017-2022                    |      | del LLM. ~2023+  |
+---------------------+      +-------------------------------+      +-------------------+
```

- **Matrix Factorization (MF):** Descompone la matriz usuario-item en factores latentes. Fue la base del famoso Netflix Prize (2006). Algoritmos como SVD y ALS dominaron durante anos.
- **Neural Collaborative Filtering (NCF):** Reemplaza el producto punto de MF con redes neuronales que pueden capturar relaciones no lineales. Los embeddings de usuario e item se aprenden end-to-end.
- **LLM-based:** El salto actual. En lugar de aprender embeddings desde cero, aprovechamos el conocimiento preentrenado de un LLM y le ensenamos a tratar items como parte de su vocabulario.

### 2.5 La Ecuacion Clave: Similitud Coseno

Casi todos los sistemas de recomendacion necesitan medir que tan "parecidos" son dos items (o dos usuarios). La metrica mas comun es la **similitud coseno**:

```
                    a . b
cos(a, b) = -------------------
             ||a|| * ||b||
```

Donde:

- `a . b` es el producto punto de los vectores `a` y `b`.
- `||a||` es la norma (magnitud) del vector `a`.
- El resultado esta en el rango `[-1, 1]`. Un valor de `1` significa que los vectores apuntan en la misma direccion (items identicos), `0` significa que son ortogonales (sin relacion), y `-1` significa que son opuestos.

En la practica, si representamos *Naruto* como un vector y *Bleach* como otro vector, la similitud coseno entre ambos sera alta porque comparten muchas caracteristicas (shounen, accion, arcos largos).

---

## 3. El Paradigma RLP: Recommendation as Language Processing

Esta es la idea central detras de AniMind y la razon por la que funciona.

### 3.1 La Intuicion

Un LLM ya sabe "hablar" -- genera texto coherente token por token. La pregunta es: **y si le ensenamos a "hablar anime"?**

Para eso necesitamos convertir cada anime en algo que el LLM pueda entender y generar: **tokens discretos**. No basta con darle el nombre del anime como texto, porque el LLM no tiene conocimiento especializado de la relacion entre animes. Necesitamos tokens que codifiquen la *semantica* del anime.

### 3.2 Como Funciona el Pipeline

El proceso completo tiene cuatro etapas:

1. **Datos a Embeddings:** Tomamos la metadata de cada anime (titulo, sinopsis, generos, temas, demografica, etc.) y la pasamos por un modelo de embeddings (KaLM-Embedding-Gemma3-12B) para obtener un vector denso de alta dimension que captura el significado semantico del anime.

2. **Embeddings a Semantic IDs:** Los embeddings continuos no sirven directamente como tokens. Usamos un RQ-VAE (Residual Quantized Variational Autoencoder) con 8 niveles de cuantizacion y un codebook de 2048 entradas para convertir cada embedding en una secuencia de 8 tokens discretos. Ejemplo: *Naruto* podria ser `<ANI_42> <ANI_1337> <ANI_7> <ANI_891> <ANI_2001> <ANI_156> <ANI_743> <ANI_88>`.

3. **Extender el Vocabulario del LLM:** Agregamos esos nuevos tokens al vocabulario de DeepSeek-R1-Distill-Qwen-7B. Ahora el modelo puede "leer" y "escribir" anime.

4. **Fine-tuning con LoRA:** Entrenamos el modelo con ejemplos del tipo "dado que al usuario le gustan [lista de Semantic IDs], recomienda los siguientes [Semantic IDs]". Usamos LoRA para hacer este entrenamiento eficiente.

### 3.3 Diagrama del Pipeline

```mermaid
graph LR
    A[Datos de Anime<br/>Jikan API] --> B[Embeddings<br/>KaLM-Gemma3-12B]
    B --> C[Semantic IDs<br/>RQ-VAE 8 niveles]
    C --> D[Fine-tuning LLM<br/>DeepSeek-R1 + LoRA]
    D --> E[Recomendaciones]
```

En texto plano, el flujo es:

```
Datos (Jikan API)
    |
    v
Embeddings (KaLM-Embedding-Gemma3-12B)
    |
    v
Semantic IDs (RQ-VAE: 8 niveles, codebook 2048)
    |
    v
Fine-tuning del LLM (DeepSeek-R1-Distill-Qwen-7B + LoRA)
    |
    v
Recomendaciones de anime
```

### 3.4 Por que Semantic IDs y No Solo el Nombre?

Si le damos al LLM el nombre "Neon Genesis Evangelion" como texto, el modelo solo ve caracteres. No sabe que es similar a *RahXephon* o a *Darling in the FranXX*. En cambio, un Semantic ID codifica la semantica del anime: animes similares tendran Semantic IDs similares (compartiran varios tokens de los 8 niveles). El LLM puede entonces aprender patrones como "si al usuario le gustan animes con tokens iniciales similares, probablemente le gusten otros animes en ese cluster".

---

## 4. Filosofia: Construir con IA

Este proyecto esta disenado para construirse *con* asistencia de IA, no *por* IA. Tu eres el arquitecto; la IA es tu copiloto.

### 4.1 La Regla de Oro

> **Nunca aceptes codigo que no entiendas.**
>
> Si la IA genera algo y no sabes por que funciona, detente y pregunta.
> El objetivo es que TU aprendas ingenieria de ML, no que tengas un repositorio que "funciona".

### 4.2 Cajas de IA

A lo largo de los labs encontraras bloques como el siguiente:

> **Caja de IA -- [Titulo descriptivo]**
>
> Copia y pega el siguiente prompt en tu asistente de IA:
>
> ```
> [Prompt listo para copiar y pegar]
> ```
>
> Revisa lo que genera. Antes de aceptarlo, asegurate de entender:
> - Que hace cada parte del codigo.
> - Por que se eligio esta solucion y no otra.
> - Que pasaria si cambiaras [X aspecto especifico].

Estas cajas son tu herramienta principal. Contienen prompts disenados para que la IA te de exactamente lo que necesitas en cada paso. Pero recuerda: el prompt te da el *que*, tu trabajo es entender el *por que*.

### 4.3 Ejemplo de una Caja de IA

Aqui tienes un ejemplo concreto para que veas el formato:

> **Caja de IA -- Verificar version de Python**
>
> Copia y pega el siguiente prompt en tu asistente de IA:
>
> ```
> Escribe un script en Python que:
> 1. Imprima la version de Python.
> 2. Verifique que sea >= 3.13.
> 3. Si no cumple, imprima un mensaje de error claro indicando que version se necesita.
> ```
>
> Revisa lo que genera. Antes de aceptarlo, asegurate de entender:
> - Como funciona `sys.version_info` y que atributos tiene.
> - Por que se compara con una tupla y no con un string.
> - Que pasa si el usuario tiene Python 3.12.

### 4.4 Herramientas Compatibles

Puedes usar cualquiera de estas herramientas como tu asistente de IA:

- **Claude Code** -- Asistente de Anthropic en la terminal. Ideal si prefieres trabajar desde la linea de comandos.
- **GitHub Copilot** -- Integrado en VS Code / JetBrains. Bueno para autocompletado inline.
- **Cursor** -- Editor con IA integrada. Buena experiencia para edicion asistida.
- **ChatGPT** -- Interfaz web. Util para preguntas teoricas y explicaciones largas.

No importa cual elijas. Lo que importa es que lo uses como herramienta de aprendizaje, no como atajo.

---

## 5. Instalacion del Entorno

Vamos a instalar todo lo necesario. Sigue los pasos en orden.

### 5.1 Python 3.13

AniMind requiere Python 3.13 o superior.

**Opcion A: Con pyenv (recomendado)**

```bash
# Instalar pyenv si no lo tienes
curl https://pyenv.run | bash

# Instalar Python 3.13
pyenv install 3.13
pyenv global 3.13
```

**Opcion B: Instalacion directa**

- **macOS:** `brew install python@3.13`
- **Ubuntu/Debian:** `sudo apt install python3.13`
- **Windows (WSL2):** Usa la opcion A dentro de tu distro WSL.

Verifica la instalacion:

```bash
python --version
# Debe mostrar Python 3.13.x
```

### 5.2 uv (Gestor de Paquetes)

Usaremos **uv** como gestor de paquetes y proyectos. Es extremadamente rapido y reemplaza a pip, pip-tools y virtualenv.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Verifica:

```bash
uv --version
```

### 5.3 Git

Probablemente ya lo tienes instalado, pero verifica:

```bash
git --version
# Debe mostrar git version 2.x.x
```

Si no lo tienes:

- **macOS:** `xcode-select --install`
- **Ubuntu/Debian:** `sudo apt install git`

### 5.4 Cuenta de HuggingFace + Token de Acceso

Necesitaras descargar modelos de HuggingFace en labs posteriores.

1. Crea una cuenta en [huggingface.co](https://huggingface.co) si no tienes una.
2. Ve a [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
3. Crea un token de tipo **Read** (lectura).
4. Guarda el token en un lugar seguro. Lo usaremos en el siguiente paso.

### 5.5 Cuenta de Weights & Biases (Opcional)

W&B es util para monitorear experimentos de entrenamiento. No es obligatorio, pero lo recomendamos.

1. Crea una cuenta en [wandb.ai](https://wandb.ai).
2. Ve a [wandb.ai/authorize](https://wandb.ai/authorize) para obtener tu API key.

### 5.6 Asistente de IA

Elige e instala al menos uno de los asistentes mencionados en la seccion 4.4. Si no sabes cual elegir, Claude Code es una buena opcion para este tipo de proyecto:

```bash
npm install -g @anthropic-ai/claude-code
```

---

## 6. Crear Tu Proyecto

Es hora de crear la estructura del proyecto AniMind.

### 6.1 Inicializar los Modulos

```bash
mkdir animind && cd animind

uv init dataset_builder
uv init tokenizer
uv init recommender
```

Esto creara tres directorios, cada uno con su propio `pyproject.toml` y entorno virtual independiente.

### 6.2 Crear el Archivo .env

Crea un archivo `.env` en la raiz del proyecto con tus credenciales:

```bash
cat <<'EOF' > .env
HF_TOKEN=hf_tu_token_aqui
WANDB_API_KEY=tu_api_key_aqui
EOF
```

> **Importante:** Reemplaza los valores con tus tokens reales. Nunca subas este archivo a un repositorio publico.

### 6.3 Crear el .gitignore

Crea un archivo `.gitignore` en la raiz del proyecto:

```bash
cat <<'GITIGNORE' > .gitignore
# Entornos virtuales
.venv/
__pycache__/
*.pyc

# Variables de entorno
.env

# Datos y modelos (pueden ser muy pesados)
*.db
*.sqlite
*.bin
*.pt
*.safetensors
models/
data/

# IDE
.vscode/
.idea/
.cursor/

# OS
.DS_Store
Thumbs.db

# W&B
wandb/
GITIGNORE
```

### 6.4 Inicializar el Repositorio

```bash
git init
git add -A
git commit -m "initial commit"
```

### 6.5 Estructura Final

Tu proyecto deberia verse asi:

```
animind/
├── .env
├── .gitignore
├── dataset_builder/
│   ├── pyproject.toml
│   └── src/
│       └── dataset_builder/
│           └── __init__.py
├── tokenizer/
│   ├── pyproject.toml
│   └── src/
│       └── tokenizer/
│           └── __init__.py
└── recommender/
    ├── pyproject.toml
    └── src/
        └── recommender/
            └── __init__.py
```

> **Nota:** La estructura exacta puede variar ligeramente dependiendo de la version de `uv`. Lo importante es que tengas los tres directorios con sus respectivos `pyproject.toml`.

---

## 7. Verificacion

Antes de continuar al siguiente lab, asegurate de que todo esta en orden.

### 7.1 Checklist Rapido

Ejecuta cada comando y verifica que no haya errores:

```bash
# Python >= 3.13
python --version

# uv instalado
uv --version

# Git instalado
git --version

# Token de HuggingFace funciona
python -c "from huggingface_hub import HfApi; print(HfApi().whoami()['name'])"
```

> **Nota:** El ultimo comando requiere tener `huggingface_hub` instalado y tu token configurado. Si falla, instala la libreria con `uv pip install huggingface_hub` y configura tu token con `huggingface-cli login`.

### 7.2 Script de Verificacion

Si prefieres automatizarlo, crea un archivo `verify.py` en la raiz del proyecto:

```python
import sys
import shutil
import subprocess
from pathlib import Path


def check(name: str, passed: bool, detail: str = "") -> bool:
    status = "OK" if passed else "FALLO"
    msg = f"[{status}] {name}"
    if detail:
        msg += f" -- {detail}"
    print(msg)
    return passed


def main() -> None:
    results: list[bool] = []

    # Python >= 3.13
    v = sys.version_info
    results.append(
        check(
            "Python >= 3.13",
            (v.major, v.minor) >= (3, 13),
            f"Encontrado: {v.major}.{v.minor}.{v.micro}",
        )
    )

    # uv
    uv_path = shutil.which("uv")
    results.append(check("uv instalado", uv_path is not None))

    # Git
    git_path = shutil.which("git")
    results.append(check("Git instalado", git_path is not None))

    # Estructura del proyecto
    for module in ["dataset_builder", "tokenizer", "recommender"]:
        pyproject = Path(module) / "pyproject.toml"
        results.append(
            check(
                f"Modulo '{module}' existe",
                pyproject.exists(),
                str(pyproject),
            )
        )

    # .env existe
    results.append(check(".env existe", Path(".env").exists()))

    # .gitignore existe
    results.append(check(".gitignore existe", Path(".gitignore").exists()))

    # HuggingFace token
    try:
        from huggingface_hub import HfApi

        user = HfApi().whoami()["name"]
        results.append(check("HuggingFace token", True, f"Usuario: {user}"))
    except Exception as e:
        results.append(check("HuggingFace token", False, str(e)))

    # Resumen
    total = len(results)
    passed = sum(results)
    print(f"\nResultado: {passed}/{total} verificaciones pasaron.")

    if passed < total:
        print("Revisa los items marcados con [FALLO] antes de continuar.")
        sys.exit(1)
    else:
        print("Todo listo. Puedes continuar con el Lab 01.")


if __name__ == "__main__":
    main()
```

Ejecutalo con:

```bash
python verify.py
```

---

## Siguiente Paso

Con tu entorno configurado y el proyecto inicializado, estas listo para comenzar a construir. En el **Lab 01** empezaremos con el modulo `dataset_builder`: conectarnos a la API de Jikan, extraer datos de anime y almacenarlos en SQLite.

Nos vemos en [Lab 01 -- Recoleccion de Datos](../lab01-recoleccion-de-datos/README.md).
