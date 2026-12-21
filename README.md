# Limpieza de texto: *Alice's Adventures in Wonderland*

Normalización, lematización y vectorización (TF-IDF + PCA en 3D) del libro *Alice's Adventures in Wonderland* de Lewis Carroll (1865), usando Python y NLTK.

## Contenido

| Archivo | Descripción |
|---|---|
| `limpieza_texto.py` | Script con todo el proceso de limpieza |
| `requirements.txt` | Dependencias congeladas con `pip freeze` |
| `alice_in_wonderland.txt` | Texto original del libro (Project Gutenberg, dominio público) |
| `alice_in_wonderland_limpio.txt` | Resultado: lemas, uno tras otro, separados por espacios |
| `vectorizacion.py` | Vectorización TF-IDF y reducción a 3D con PCA |
| `resultados/tfidf_pca_3d.png` | Gráfica 3D de los párrafos, coloreados por capítulo |
| `resultados/tfidf_pca_3d.html` | La misma gráfica interactiva (descárgala y ábrela en el navegador) |
| `resultados/pca_3d_parrafos.csv` | Coordenadas PC1, PC2 y PC3 de cada párrafo |
| `resultados/palabras_clave_por_capitulo.csv` | Palabras con mayor TF-IDF en cada capítulo |

## Proceso

1. **Carga** del archivo `.txt`.
2. **Normalización:** quitar el encabezado y los títulos de capítulo, pasar a minúsculas, normalizar Unicode, quitar números, signos de puntuación y espacios extra.
3. **Tokenización** con `word_tokenize`.
4. **Eliminación de stopwords** (lista en inglés de NLTK) y de tokens de una sola letra.
5. **Lematización** con `WordNetLemmatizer`, usando el etiquetado gramatical (POS) para lematizar verbos, adjetivos y adverbios correctamente (`sitting → sit`, `made → make`, `daisies → daisy`).

Resultado: 27,256 tokens → 12,176 tokens sin stopwords. El vocabulario pasa de 2,406 palabras distintas a 1,957 lemas.

## Vectorización: TF-IDF + PCA 3D (`vectorizacion.py`)

1. **Documentos:** el libro se divide en sus 12 capítulos y cada capítulo en párrafos. Quedan 676 párrafos con al menos 5 lemas.
2. **Limpieza:** cada párrafo pasa por el mismo proceso de `limpieza_texto.py`.
3. **TF-IDF** (`TfidfVectorizer`, `min_df=2`, `max_df=0.5`, `sublinear_tf=True`): cada párrafo se vuelve un vector de 1,086 términos. Una palabra pesa más si es frecuente en ese párrafo pero rara en el resto del libro. La matriz es muy dispersa: solo el 1.3 % de las celdas tiene un valor distinto de cero.
4. **PCA** a 3 componentes, para poder visualizar los párrafos en 3D.

![TF-IDF + PCA 3D](resultados/tfidf_pca_3d.png)

**Interpretación de los componentes:**

| Componente | Palabras con más peso | Qué separa |
|---|---|---|
| PC1 | turtle, mock, gryphon, lobster, sing | Los capítulos IX y X (la Falsa Tortuga y el Grifo) |
| PC2 | march, hare, hatter, dormouse, tea | El capítulo VII (la merienda de locos) |
| PC3 | king, queen, jury, voice | Los capítulos VIII, XI y XII (la Reina y el juicio) |

Los tres componentes explican solo el 3.5 % de la varianza total. Es normal con TF-IDF: cada párrafo usa pocas palabras de un vocabulario grande, así que la información está repartida en cientos de dimensiones. Aun así, las tres primeras capturan los ejes temáticos más claros del libro.

**Palabras más distintivas por capítulo (TF-IDF a nivel capítulo):** por ejemplo, I: *bat, key, candle, poison, bottle*; VII: *dormouse, hatter, twinkle, hare, clock*; XI: *witness, court, juror*.

## Cómo ejecutarlo

```bash
python -m venv .venv
source .venv/bin/activate        # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
python limpieza_texto.py      # limpieza
python vectorizacion.py       # TF-IDF + PCA 3D
```

La primera vez, el script descarga los recursos de NLTK que necesita (stopwords, WordNet, tokenizador y etiquetador).
