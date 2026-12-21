"""
Limpieza de texto: normalización y lematización
Libro: Alice's Adventures in Wonderland, Lewis Carroll (1865)
Fuente: Project Gutenberg (dominio público), copia incluida en el corpus de NLTK.

Pasos:
    1. Carga del texto
    2. Normalización
        2.1 Quitar el encabezado y los títulos de capítulo
        2.2 Pasar a minúsculas
        2.3 Normalizar Unicode (quitar acentos/caracteres raros)
        2.4 Quitar números, signos de puntuación y espacios extra
    3. Tokenización
    4. Eliminación de stopwords y tokens muy cortos
    5. Lematización (WordNet + etiquetado gramatical POS)
    6. Guardar el resultado y mostrar estadísticas

Uso:
    python limpieza_texto.py
"""

import re
import string
import unicodedata
from collections import Counter
from pathlib import Path

import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

ARCHIVO_LIBRO = Path("alice_in_wonderland.txt")
ARCHIVO_SALIDA = Path("alice_in_wonderland_limpio.txt")

RECURSOS_NLTK = {
    "tokenizers/punkt_tab": "punkt_tab",
    "corpora/stopwords": "stopwords",
    "corpora/wordnet": "wordnet",
    "corpora/omw-1.4": "omw-1.4",
    "taggers/averaged_perceptron_tagger_eng": "averaged_perceptron_tagger_eng",
}


def descargar_recursos_nltk():
    """Descarga los recursos de NLTK que hagan falta (solo la primera vez)."""
    for ruta, nombre in RECURSOS_NLTK.items():
        try:
            nltk.data.find(ruta)
        except LookupError:
            try:
                nltk.data.find(ruta + ".zip")
            except LookupError:
                nltk.download(nombre, quiet=True)


# ---------------------------------------------------------------------------
# 1. Carga del texto
# ---------------------------------------------------------------------------
def cargar_texto(ruta: Path) -> str:
    return ruta.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 2. Normalización
# ---------------------------------------------------------------------------
def quitar_encabezado_y_capitulos(texto: str) -> str:
    """Quita la línea de título entre corchetes y los encabezados 'CHAPTER ...'."""
    texto = re.sub(r"^\[.*?\]\s*", "", texto)                      # [Alice's Adventures ...]
    texto = re.sub(r"^\s*CHAPTER [IVXLC]+\.?.*$", "", texto, flags=re.MULTILINE)
    # El capítulo XII tiene su título en una línea aparte y con sangría
    texto = re.sub(r"^\s{4,}Alice's Evidence\s*$", "", texto, flags=re.MULTILINE)
    return texto


def normalizar(texto: str) -> str:
    texto = quitar_encabezado_y_capitulos(texto)

    # Minúsculas
    texto = texto.lower()

    # Unicode: separa acentos y los descarta (é -> e)
    texto = unicodedata.normalize("NFKD", texto)
    texto = texto.encode("ascii", "ignore").decode("ascii")

    # Los guiones y apóstrofes se vuelven espacio para separar palabras
    # ("daisy-chain" -> "daisy chain", "alice's" -> "alice s")
    texto = re.sub(r"[-'`]", " ", texto)

    # Quitar números
    texto = re.sub(r"\d+", " ", texto)

    # Quitar signos de puntuación
    texto = texto.translate(str.maketrans("", "", string.punctuation))

    # Espacios, tabulaciones y saltos de línea múltiples -> un solo espacio
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto


# ---------------------------------------------------------------------------
# 3. Tokenización y 4. Stopwords
# ---------------------------------------------------------------------------
def tokenizar(texto: str) -> list[str]:
    return word_tokenize(texto, language="english")


def quitar_stopwords(tokens: list[str], longitud_minima: int = 2) -> list[str]:
    stop = set(stopwords.words("english"))
    return [t for t in tokens if t not in stop and len(t) >= longitud_minima and t.isalpha()]


# ---------------------------------------------------------------------------
# 5. Lematización
# ---------------------------------------------------------------------------
def etiqueta_wordnet(etiqueta_treebank: str) -> str:
    """Convierte la etiqueta POS de NLTK (Penn Treebank) al formato de WordNet."""
    if etiqueta_treebank.startswith("J"):
        return wordnet.ADJ
    if etiqueta_treebank.startswith("V"):
        return wordnet.VERB
    if etiqueta_treebank.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def lematizar(tokens: list[str]) -> list[str]:
    lematizador = WordNetLemmatizer()
    etiquetados = nltk.pos_tag(tokens, lang="eng")
    return [lematizador.lemmatize(palabra, etiqueta_wordnet(pos)) for palabra, pos in etiquetados]


# ---------------------------------------------------------------------------
# 6. Programa principal
# ---------------------------------------------------------------------------
def main():
    descargar_recursos_nltk()

    texto_original = cargar_texto(ARCHIVO_LIBRO)
    print(f"Caracteres en el texto original: {len(texto_original):,}")
    print("\n--- Fragmento original ---")
    print(texto_original[:400])

    texto_normalizado = normalizar(texto_original)
    print("\n--- Fragmento normalizado ---")
    print(texto_normalizado[:300])

    tokens = tokenizar(texto_normalizado)
    print(f"\nTokens tras normalizar: {len(tokens):,}")

    tokens_sin_stop = quitar_stopwords(tokens)
    print(f"Tokens sin stopwords:   {len(tokens_sin_stop):,}")

    lemas = lematizar(tokens_sin_stop)
    print(f"Lemas:                  {len(lemas):,}")
    print(f"Vocabulario antes de lematizar: {len(set(tokens_sin_stop)):,} palabras distintas")
    print(f"Vocabulario después:            {len(set(lemas)):,} lemas distintos")

    print("\n--- Ejemplos de lematización ---")
    vistos = set()
    for original, lema in zip(tokens_sin_stop, lemas):
        if original != lema and original not in vistos:
            vistos.add(original)
            print(f"  {original:>12} -> {lema}")
        if len(vistos) == 12:
            break

    print("\n--- 15 lemas más frecuentes ---")
    for lema, n in Counter(lemas).most_common(15):
        print(f"  {lema:<10} {n}")

    ARCHIVO_SALIDA.write_text(" ".join(lemas), encoding="utf-8")
    print(f"\nTexto limpio guardado en: {ARCHIVO_SALIDA}")


if __name__ == "__main__":
    main()
