# Procesamiento de texto: *Alice's Adventures in Wonderland*

Proyecto completo de NLP sobre el libro *Alice's Adventures in Wonderland* de Lewis Carroll (1865):

**Carga de los datos → Limpieza (normalización y lematización) → Vectorizaciones (TF-IDF + PCA 3D y semántica distribucional con Word2Vec)**

## Contenido

| Archivo | Descripción |
|---|---|
| `main.py` | Ejecuta todo el flujo en orden |
| `limpieza_texto.py` | 1. Carga y limpieza: normalización, stopwords y lematización |
| `vectorizacion.py` | 2. Vectorización TF-IDF y reducción a 3D con PCA |
| `semantica_distribucional.py` | 3. Vectorización con semántica distribucional (Word2Vec) |
| `requirements.txt` | Dependencias congeladas con `pip freeze` |
| `alice_in_wonderland.txt` | Texto original del libro (Project Gutenberg, dominio público) |
| `alice_in_wonderland_limpio.txt` | Texto procesado: lemas separados por espacios |
| `resultados/*.png` | Gráficas de los espacios vectoriales (4 imágenes) |
| `resultados/tfidf_pca_3d.html` | Gráfica TF-IDF 3D interactiva (descárgala y ábrela en el navegador) |
| `resultados/*.csv` | Coordenadas PCA, palabras clave por capítulo y palabras similares |
| `resultados/word2vec_alicia.model` | Modelo Word2Vec entrenado (se carga con `Word2Vec.load`) |

## Cómo ejecutarlo

```bash
python -m venv .venv
source .venv/bin/activate        # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py                   # o cada script por separado
```

La primera vez se descargan los recursos de NLTK necesarios (stopwords, WordNet, tokenizador y etiquetador).

---

## 1. Carga y limpieza (`limpieza_texto.py`)

1. **Carga** del archivo `.txt`.
2. **Normalización:** quitar el encabezado y los títulos de capítulo, pasar a minúsculas, normalizar Unicode y quitar números, signos de puntuación y espacios extra.
3. **Tokenización** con `word_tokenize`.
4. **Eliminación de stopwords** (lista en inglés de NLTK) y de tokens de una sola letra.
5. **Lematización** con `WordNetLemmatizer`. Usa el etiquetado gramatical (POS) para lematizar bien verbos, adjetivos y adverbios: `sitting → sit`, `made → make`, `daisies → daisy`.

Resultado: de 27,251 tokens quedan 12,172 sin stopwords. El vocabulario baja de 2,404 palabras distintas a 1,955 lemas.

## 2. Vectorización TF-IDF + PCA 3D (`vectorizacion.py`)

1. **Documentos:** el libro se divide en sus 12 capítulos y cada capítulo en párrafos. Quedan 676 párrafos con al menos 5 lemas.
2. **TF-IDF** (`min_df=2`, `max_df=0.5`, `sublinear_tf=True`): cada párrafo se vuelve un vector de 1,086 términos. Una palabra pesa más si es frecuente en ese párrafo y rara en el resto del libro. Solo el 1.3 % de las celdas de la matriz es distinto de cero.
3. **PCA** a 3 componentes para visualizar los párrafos en 3D.

![TF-IDF + PCA 3D](resultados/tfidf_pca_3d.png)

| Componente | Palabras con más peso | Qué separa |
|---|---|---|
| PC1 | turtle, mock, gryphon, lobster, sing | Capítulos IX y X (la Falsa Tortuga y el Grifo) |
| PC2 | march, hare, hatter, dormouse, tea | Capítulo VII (la merienda de locos) |
| PC3 | king, queen, jury, voice | Capítulos VIII, XI y XII (la Reina y el juicio) |

Los tres componentes explican solo el 3.5 % de la varianza. Es normal con TF-IDF: la información está repartida en cientos de dimensiones dispersas. Aun así, las tres primeras capturan los ejes temáticos más claros del libro.

## 3. Semántica distribucional: Word2Vec (`semantica_distribucional.py`)

**Hipótesis distribucional:** el significado de una palabra se puede aprender de los contextos en los que aparece. TF-IDF da un vector por *documento* contando palabras. Word2Vec, en cambio, aprende un vector denso por *palabra*: las palabras que aparecen rodeadas de las mismas palabras quedan cerca en el espacio.

1. El libro se divide en 1,452 oraciones, y cada una pasa por la misma limpieza.
2. Se entrena **Word2Vec Skip-gram** (gensim) con estos parámetros: vectores de 100 dimensiones, ventana de 5 palabras, `min_count=3` y 150 épocas, porque el libro es corto. El vocabulario final es de 816 palabras.
3. Se exploran similitudes y se proyecta el espacio con PCA.

**Palabras más cercanas (similitud coseno)** según el modelo:

| Palabra | Más cercanas |
|---|---|
| cat | cheshire (0.65), grin (0.56), dog (0.50) |
| rabbit | white (0.61), trumpet (0.46), hole (0.46) |
| hatter | dormouse (0.48), civil (0.45), bread (0.44), hare (0.42) |
| turtle | mock (0.87), drawl (0.47), tortoise (0.46) |
| tea | butter (0.50), bread (0.43), march (0.41) |

El modelo aprendió solo, a partir del texto, que el Gato es de Cheshire y sonríe, que el Conejo es blanco y lleva trompeta, y que el Sombrerero, la Liebre de Marzo y el Lirón comparten la escena del té. También detecta que *tea* no encaja en `[king, queen, knave, tea]`.

### Espacio semántico en 2D

Las 70 palabras más frecuentes y los personajes, proyectados con PCA. Los personajes de la merienda (hatter, hare, dormouse, march) forman un grupo aparte. *Turtle* queda junto a *mock* y *rabbit* junto a *white*.

![Word2Vec PCA 2D](resultados/word2vec_pca_2d.png)

### Personajes y sus vecinos en 3D

Cada estrella es un personaje y los puntos del mismo color son sus 6 palabras más cercanas.

![Word2Vec PCA 3D](resultados/word2vec_pca_3d.png)

### Similitud entre personajes

Los pares más parecidos son hatter–dormouse (0.48), hare–dormouse (0.43), hatter–hare (0.42) y king–knave (0.41), es decir, personajes que comparten escenas.

![Similitud entre personajes](resultados/word2vec_similitud_personajes.png)

### TF-IDF frente a Word2Vec

| | TF-IDF | Word2Vec |
|---|---|---|
| Qué representa | Documentos (párrafos) | Palabras |
| Vector | Disperso, 1,086 dimensiones (una por término) | Denso, 100 dimensiones aprendidas |
| Captura | Qué palabras distinguen a un párrafo | Qué palabras se usan en contextos similares |
| Limitación aquí | No sabe que *hatter* y *hare* están relacionados | El libro es corto (~12 mil lemas), así que las similitudes son moderadas |
