# Limpieza de texto: *Alice's Adventures in Wonderland*

Normalización y lematización del libro *Alice's Adventures in Wonderland* de Lewis Carroll (1865), usando Python y NLTK.

## Contenido

| Archivo | Descripción |
|---|---|
| `limpieza_texto.py` | Script con todo el proceso de limpieza |
| `requirements.txt` | Dependencias congeladas con `pip freeze` |
| `alice_in_wonderland.txt` | Texto original del libro (Project Gutenberg, dominio público) |
| `alice_in_wonderland_limpio.txt` | Resultado: lemas, uno tras otro, separados por espacios |

## Proceso

1. **Carga** del archivo `.txt`.
2. **Normalización:** quitar el encabezado y los títulos de capítulo, pasar a minúsculas, normalizar Unicode, quitar números, signos de puntuación y espacios extra.
3. **Tokenización** con `word_tokenize`.
4. **Eliminación de stopwords** (lista en inglés de NLTK) y de tokens de una sola letra.
5. **Lematización** con `WordNetLemmatizer`, usando el etiquetado gramatical (POS) para lematizar verbos, adjetivos y adverbios correctamente (`sitting → sit`, `made → make`, `daisies → daisy`).

Resultado: 27,256 tokens → 12,176 tokens sin stopwords. El vocabulario pasa de 2,406 palabras distintas a 1,957 lemas.

## Cómo ejecutarlo

```bash
python -m venv .venv
source .venv/bin/activate        # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
python limpieza_texto.py
```

La primera vez, el script descarga los recursos de NLTK que necesita (stopwords, WordNet, tokenizador y etiquetador).
