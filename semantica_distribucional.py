"""
Vectorización con semántica distribucional: Word2Vec
Libro: Alice's Adventures in Wonderland, Lewis Carroll (1865)

Hipótesis distribucional: "una palabra se conoce por las palabras que la acompañan".
A diferencia de TF-IDF, que da un vector por documento contando palabras,
Word2Vec aprende un vector denso para cada PALABRA a partir de sus contextos.
Las palabras que aparecen en contextos parecidos quedan cerca en el espacio.

Pasos:
    1. Dividir el libro en oraciones
    2. Limpiar cada oración (normalización + stopwords + lematización)
    3. Entrenar Word2Vec (Skip-gram) sobre las oraciones del libro
    4. Explorar: palabras más similares y similitud entre personajes
    5. Visualizar el espacio vectorial (PCA 2D, PCA 3D y mapa de similitudes)

Uso:
    python semantica_distribucional.py
"""

from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from nltk.tokenize import sent_tokenize
from sklearn.decomposition import PCA

from limpieza_texto import (
    ARCHIVO_LIBRO,
    cargar_texto,
    descargar_recursos_nltk,
    lematizar,
    normalizar,
    quitar_encabezado_y_capitulos,
    quitar_stopwords,
    tokenizar,
)

CARPETA_SALIDA = Path("resultados")
SEMILLA = 42

PERSONAJES = [
    "alice", "rabbit", "queen", "king", "hatter", "hare", "dormouse", "cat",
    "duchess", "caterpillar", "turtle", "gryphon", "mouse", "knave",
]
PALABRAS_A_EXPLORAR = ["alice", "queen", "hatter", "turtle", "rabbit", "cat", "tea", "head"]


# ---------------------------------------------------------------------------
# 1-2. Oraciones limpias
# ---------------------------------------------------------------------------
def oraciones_limpias(texto: str) -> list[list[str]]:
    texto = quitar_encabezado_y_capitulos(texto)
    oraciones = []
    for oracion in sent_tokenize(texto.replace("\n", " "), language="english"):
        tokens = quitar_stopwords(tokenizar(normalizar(oracion)))
        if len(tokens) >= 2:  # Word2Vec necesita al menos un contexto
            oraciones.append(lematizar(tokens))
    return oraciones


# ---------------------------------------------------------------------------
# 3. Entrenamiento
# ---------------------------------------------------------------------------
def entrenar_word2vec(oraciones: list[list[str]]) -> Word2Vec:
    return Word2Vec(
        sentences=oraciones,
        vector_size=100,   # dimensiones de cada vector de palabra
        window=5,          # contexto: 5 palabras a cada lado
        min_count=3,       # ignora palabras que aparecen menos de 3 veces
        sg=1,              # Skip-gram: funciona mejor con corpus pequeños
        negative=10,
        epochs=150,        # el libro es corto, así que damos muchas pasadas
        seed=SEMILLA,
        workers=1,         # un solo hilo para que el resultado sea reproducible
    )


# ---------------------------------------------------------------------------
# 5. Gráficas
# ---------------------------------------------------------------------------
def grafica_pca_2d(modelo: Word2Vec, palabras: list[str], ruta: Path):
    vectores = np.array([modelo.wv[p] for p in palabras])
    pca = PCA(n_components=2, random_state=SEMILLA)
    coords = pca.fit_transform(vectores)
    var = pca.explained_variance_ratio_ * 100

    fig, ax = plt.subplots(figsize=(13, 9))
    es_personaje = np.array([p in PERSONAJES for p in palabras])
    ax.scatter(coords[~es_personaje, 0], coords[~es_personaje, 1], s=25, color="#4C72B0", alpha=0.7,
               label="Palabras frecuentes")
    ax.scatter(coords[es_personaje, 0], coords[es_personaje, 1], s=60, color="#DD5555",
               label="Personajes")
    for (x, y), palabra, pers in zip(coords, palabras, es_personaje):
        ax.annotate(palabra, (x, y), xytext=(4, 3), textcoords="offset points",
                    fontsize=10 if pers else 8, fontweight="bold" if pers else "normal",
                    color="#AA2222" if pers else "#222222")
    ax.set_xlabel(f"PC1 ({var[0]:.1f}%)")
    ax.set_ylabel(f"PC2 ({var[1]:.1f}%)")
    ax.set_title("Word2Vec: espacio semántico de Alice in Wonderland (PCA 2D)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def grafica_pca_3d(modelo: Word2Vec, palabras_semilla: list[str], ruta: Path, vecinos: int = 6):
    """Cada personaje con sus palabras más cercanas, del mismo color, en 3D."""
    grupos = []
    for semilla in palabras_semilla:
        cercanas = [p for p, _ in modelo.wv.most_similar(semilla, topn=vecinos)]
        grupos.append((semilla, [semilla] + cercanas))

    todas = [p for _, g in grupos for p in g]
    pca = PCA(n_components=3, random_state=SEMILLA)
    coords = pca.fit_transform(np.array([modelo.wv[p] for p in todas]))
    var = pca.explained_variance_ratio_ * 100

    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(projection="3d")
    cmap = plt.get_cmap("tab10")
    i = 0
    for n, (semilla, grupo) in enumerate(grupos):
        c = coords[i:i + len(grupo)]
        ax.scatter(c[1:, 0], c[1:, 1], c[1:, 2], color=cmap(n), s=25, alpha=0.7)
        ax.scatter(c[0, 0], c[0, 1], c[0, 2], color=cmap(n), s=140, marker="*", edgecolor="black",
                   label=semilla)
        for (x, y, z), palabra in zip(c, grupo):
            ax.text(x, y, z, f" {palabra}", fontsize=9 if palabra == semilla else 7,
                    fontweight="bold" if palabra == semilla else "normal", color=cmap(n))
        i += len(grupo)
    ax.set_xlabel(f"PC1 ({var[0]:.1f}%)")
    ax.set_ylabel(f"PC2 ({var[1]:.1f}%)")
    ax.set_zlabel(f"PC3 ({var[2]:.1f}%)")
    ax.set_title(f"Word2Vec en 3D: personajes y sus {vecinos} palabras más cercanas")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), title="Personaje")
    ax.view_init(elev=22, azim=-55)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close(fig)


def grafica_similitud(modelo: Word2Vec, palabras: list[str], ruta: Path):
    matriz = np.array([[modelo.wv.similarity(a, b) for b in palabras] for a in palabras])
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(matriz, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(palabras)), palabras, rotation=45, ha="right")
    ax.set_yticks(range(len(palabras)), palabras)
    for i in range(len(palabras)):
        for j in range(len(palabras)):
            ax.text(j, i, f"{matriz[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if matriz[i, j] < 0.6 else "black")
    fig.colorbar(im, ax=ax, label="Similitud coseno")
    ax.set_title("Word2Vec: similitud coseno entre personajes")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    return pd.DataFrame(matriz, index=palabras, columns=palabras)


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
def main():
    descargar_recursos_nltk()
    CARPETA_SALIDA.mkdir(exist_ok=True)

    oraciones = oraciones_limpias(cargar_texto(ARCHIVO_LIBRO))
    print(f"Oraciones para entrenar: {len(oraciones):,}")
    print(f"Ejemplo: {oraciones[0]}\n")

    modelo = entrenar_word2vec(oraciones)
    print(f"Vocabulario del modelo: {len(modelo.wv):,} palabras, vectores de {modelo.wv.vector_size} dimensiones")
    print(f"Vector de 'alice' (primeras 8 dimensiones): {np.round(modelo.wv['alice'][:8], 3)}\n")

    print("Palabras más similares (similitud coseno):")
    filas = []
    for palabra in PALABRAS_A_EXPLORAR:
        similares = modelo.wv.most_similar(palabra, topn=6)
        print(f"  {palabra:>8}: " + ", ".join(f"{p} ({s:.2f})" for p, s in similares))
        filas += [{"palabra": palabra, "similar": p, "similitud": round(s, 4)} for p, s in similares]
    pd.DataFrame(filas).to_csv(CARPETA_SALIDA / "word2vec_palabras_similares.csv", index=False)

    print("\nComparaciones:")
    for a, b in [("king", "queen"), ("hatter", "hare"), ("turtle", "gryphon"), ("alice", "tea")]:
        print(f"  similitud({a}, {b}) = {modelo.wv.similarity(a, b):.2f}")
    print(f"  Palabra que no encaja en [king, queen, knave, tea]: "
          f"{modelo.wv.doesnt_match(['king', 'queen', 'knave', 'tea'])}")

    # Gráficas
    frecuencias = Counter(p for o in oraciones for p in o)
    frecuentes = [p for p, _ in frecuencias.most_common(70) if p in modelo.wv]
    palabras_2d = list(dict.fromkeys(frecuentes + [p for p in PERSONAJES if p in modelo.wv]))
    grafica_pca_2d(modelo, palabras_2d, CARPETA_SALIDA / "word2vec_pca_2d.png")
    grafica_pca_3d(modelo, ["alice", "queen", "hatter", "turtle", "rabbit"],
                   CARPETA_SALIDA / "word2vec_pca_3d.png")
    grafica_similitud(modelo, [p for p in PERSONAJES if p in modelo.wv],
                      CARPETA_SALIDA / "word2vec_similitud_personajes.png")

    modelo.save(str(CARPETA_SALIDA / "word2vec_alicia.model"))
    print(f"\nModelo y gráficas guardados en '{CARPETA_SALIDA}/'")


if __name__ == "__main__":
    main()
