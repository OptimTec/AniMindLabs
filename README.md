# AniMindLab - Laboratorios de Sistemas de Recomendacion con LLMs

AniMindLab es una serie de laboratorios practicos para construir **AniMind**, un sistema de recomendacion de anime basado en el paradigma **RLP (Recommendation as Language Processing)**. A lo largo de los labs, pasaras por todo el pipeline: recoleccion de datos, generacion de embeddings y tokenizacion, fine-tuning de un LLM y despliegue de una interfaz web.

Los laboratorios estan disenados para trabajarse con la asistencia de herramientas de IA como **Claude Code**, **GitHub Copilot** o **Cursor**, que funcionan como copilotos de desarrollo durante todo el proceso.

---

## Tabla de Laboratorios

| Lab | Tema | Duracion estimada |
| --- | --- | --- |
| [Lab 00](labs/lab00-introduccion/) | Introduccion y Entorno | ~1.5 hrs |
| [Lab 01](labs/lab01-recoleccion-de-datos/) | Recoleccion de Datos | ~3 hrs + tiempo de scraping |
| [Lab 02](labs/lab02-embeddings-y-tokenizacion/) | Embeddings y Tokenizacion | ~4 hrs + tiempo de GPU |
| [Lab 03](labs/lab03-fine-tuning-llm/) | Fine-Tuning de LLM | ~5 hrs + tiempo de GPU |
| [Lab 04](labs/lab04-interfaz-web/) | Interfaz Web | ~4-5 hrs |

---

## Prerrequisitos

- **Python 3.13** o superior
- **uv** como gestor de paquetes y entornos virtuales
- **Git** instalado y configurado
- Una cuenta en **HuggingFace** (para descargar/subir modelos)
- Conocimientos basicos de Python (funciones, clases, manejo de archivos, pip/uv)

---

## Como usar las Cajas de IA

A lo largo de los laboratorios encontraras recuadros titulados **"Caja de IA"**. Cada uno contiene un prompt listo para copiar y pegar en tu asistente de IA (Claude Code, Copilot, Cursor u otro).

La idea es que el asistente te ayude a generar codigo, pero **tu eres responsable de entender lo que genera antes de usarlo**. Lee el codigo, verificalo, modificalo si es necesario y asegurate de que hace lo que esperas. El asistente de IA es un copiloto, no el piloto -- tu sigues al mando del proyecto.

---

## Opciones de Computo

Algunos labs (especialmente lab02 y lab03) requieren acceso a GPU. Tienes dos opciones principales:

- **RunPod** (de pago): Ofrece GPUs dedicadas con buen rendimiento. Recomendado si necesitas sesiones largas de entrenamiento o quieres evitar las limitaciones del tier gratuito.
- **Google Colab** (tier gratuito): Opcion sin costo que proporciona acceso limitado a GPU. Funciona bien para experimentar y correr los labs con datasets pequenos, aunque puede haber restricciones de tiempo y disponibilidad.

Elige la opcion que mejor se ajuste a tu presupuesto y necesidades. Los labs incluyen instrucciones para ambos entornos cuando es relevante.

---

## Recursos adicionales

- [Glosario de terminos](recursos/glosario.md)
- [Guia para instructores](labs/guia-instructor/README.md)

---

## Licencia

Consulta el archivo [LICENSE](LICENSE) para mas detalles.
