"""
Vectorización: TF-IDF + PCA en 3 dimensiones
Libro: Alice's Adventures in Wonderland, Lewis Carroll (1865)

Continúa el proceso de limpieza_texto.py:
    1. Dividir el libro en capítulos y cada capítulo en párrafos (documentos)
    2. Limpiar cada párrafo (normalización + stopwords + lematización)
    3. TF-IDF: convertir cada párrafo en un vector de pesos por palabra
    4. PCA: reducir los miles de dimensiones de TF-IDF a 3 componentes
    5. Visualizar en 3D (PNG estático + HTML interactivo)

Uso:
    python vectorizacion.py
"""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer

from limpieza_texto import (
    ARCHIVO_LIBRO,
    cargar_texto,
    descargar_recursos_nltk,
    lematizar,
    normalizar,
    quitar_stopwords,
    tokenizar,
)

CARPETA_SALIDA = Path("resultados")
MIN_LEMAS_POR_PARRAFO = 5
ROMANOS = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]


# ---------------------------------------------------------------------------
# 1. Capítulos y párrafos
# ---------------------------------------------------------------------------
def dividir_en_capitulos(texto: str) -> list[dict]:
    """Devuelve una lista de {numero, titulo, cuerpo} a partir de los encabezados CHAPTER."""
    patron = re.compile(r"^\s*CHAPTER ([IVXLC]+)\.?[ \t]*(.*)$", re.MULTILINE)
    encabezados = list(patron.finditer(texto))
    capitulos = []
    for i, m in enumerate(encabezados):
        inicio = m.end()
        fin = encabezados[i + 1].start() if i + 1 < len(encabezados) else len(texto)
        cuerpo = texto[inicio:fin]
        titulo = m.group(2).strip()
        if not titulo:  # Capítulo XII: el título está en la siguiente línea no vacía
            primera_linea = next(l for l in cuerpo.splitlines() if l.strip())
            titulo = primera_linea.strip()
            cuerpo = cuerpo.replace(primera_linea, "", 1)
        capitulos.append({
            "numero": ROMANOS.index(m.group(1)) + 1,
            "titulo": titulo,
            "cuerpo": cuerpo,
        })
    return capitulos


def dividir_en_parrafos(cuerpo: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", cuerpo) if p.strip()]


# ---------------------------------------------------------------------------
# 2. Limpieza de cada párrafo (reutiliza las funciones de limpieza_texto.py)
# ---------------------------------------------------------------------------
def limpiar(parrafo: str) -> str:
    tokens = quitar_stopwords(tokenizar(normalizar(parrafo)))
    return " ".join(lematizar(tokens)) if tokens else ""


def construir_corpus() -> pd.DataFrame:
    texto = cargar_texto(ARCHIVO_LIBRO)
    filas = []
    for cap in dividir_en_capitulos(texto):
        for parrafo in dividir_en_parrafos(cap["cuerpo"]):
            limpio = limpiar(parrafo)
            if len(limpio.split()) >= MIN_LEMAS_POR_PARRAFO:
                filas.append({
                    "capitulo": cap["numero"],
                    "titulo": cap["titulo"],
                    "parrafo_original": parrafo,
                    "texto_limpio": limpio,
                })
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# 3-4. TF-IDF y PCA
# ---------------------------------------------------------------------------
def vectorizar_tfidf(corpus: pd.Series):
    vectorizador = TfidfVectorizer(
        min_df=2,        # ignora palabras que aparecen en un solo párrafo
        max_df=0.5,      # ignora palabras presentes en más de la mitad de los párrafos
        sublinear_tf=True,
    )
    matriz = vectorizador.fit_transform(corpus)
    return vectorizador, matriz


def reducir_pca(matriz, n_componentes: int = 3):
    pca = PCA(n_components=n_componentes, random_state=42)
    # PCA de scikit-learn necesita una matriz densa (TF-IDF es dispersa)
    coordenadas = pca.fit_transform(matriz.toarray())
    return pca, coordenadas


def palabras_por_componente(pca: PCA, vocabulario: np.ndarray, n: int = 8) -> dict:
    """Palabras con mayor peso (positivo y negativo) en cada componente principal."""
    resumen = {}
    for i, comp in enumerate(pca.components_, start=1):
        orden = np.argsort(comp)
        resumen[f"PC{i}"] = {
            "positivas": list(vocabulario[orden[::-1][:n]]),
            "negativas": list(vocabulario[orden[:n]]),
        }
    return resumen


def palabras_clave_por_capitulo(df: pd.DataFrame, n: int = 6) -> pd.DataFrame:
    """TF-IDF a nivel capítulo: las palabras más distintivas de cada uno."""
    textos = df.groupby("capitulo")["texto_limpio"].apply(" ".join)
    vec = TfidfVectorizer(max_df=0.8, sublinear_tf=True)
    m = vec.fit_transform(textos)
    vocab = vec.get_feature_names_out()
    filas = []
    for idx, cap in enumerate(textos.index):
        fila = m[idx].toarray().ravel()
        top = vocab[np.argsort(fila)[::-1][:n]]
        filas.append({"capitulo": cap, "palabras_clave": ", ".join(top)})
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# 5. Visualización 3D
# ---------------------------------------------------------------------------
def grafica_png(df: pd.DataFrame, pca: PCA, ruta: Path):
    var = pca.explained_variance_ratio_ * 100
    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(projection="3d")
    cmap = plt.get_cmap("tab20", 12)
    for cap in sorted(df["capitulo"].unique()):
        sub = df[df["capitulo"] == cap]
        ax.scatter(sub["PC1"], sub["PC2"], sub["PC3"], s=14, alpha=0.75,
                   color=cmap(cap - 1), label=f"{ROMANOS[cap - 1]}. {sub['titulo'].iloc[0]}")
    ax.set_xlabel(f"PC1 ({var[0]:.1f}%)")
    ax.set_ylabel(f"PC2 ({var[1]:.1f}%)")
    ax.set_zlabel(f"PC3 ({var[2]:.1f}%)")
    ax.set_title("Alice in Wonderland: párrafos en 3D (TF-IDF + PCA)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.05, 1), fontsize=8, title="Capítulo")
    ax.view_init(elev=20, azim=-60)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close(fig)


def grafica_html(df: pd.DataFrame, pca: PCA, ruta: Path):
    var = pca.explained_variance_ratio_ * 100
    datos = df.copy()
    datos["Capítulo"] = datos.apply(lambda r: f"{ROMANOS[r.capitulo - 1]}. {r.titulo}", axis=1)
    datos["Fragmento"] = datos["parrafo_original"].str.replace(r"\s+", " ", regex=True).str.slice(0, 120) + "…"
    orden = [f"{ROMANOS[i]}. {t}" for i, t in
             datos.drop_duplicates("capitulo").sort_values("capitulo")[["capitulo", "titulo"]]
             .apply(lambda r: (r.capitulo - 1, r.titulo), axis=1)]
    fig = px.scatter_3d(
        datos, x="PC1", y="PC2", z="PC3", color="Capítulo",
        category_orders={"Capítulo": orden},
        hover_data={"Fragmento": True, "PC1": ":.3f", "PC2": ":.3f", "PC3": ":.3f", "Capítulo": False},
        labels={"PC1": f"PC1 ({var[0]:.1f}%)", "PC2": f"PC2 ({var[1]:.1f}%)", "PC3": f"PC3 ({var[2]:.1f}%)"},
        title="Alice in Wonderland: párrafos en 3D (TF-IDF + PCA)",
        color_discrete_sequence=px.colors.qualitative.Light24,
    )
    fig.update_traces(marker=dict(size=3.5, opacity=0.8))
    fig.update_layout(legend_title_text="Capítulo", height=750)
    fig.write_html(ruta, include_plotlyjs="cdn")


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
def main():
    descargar_recursos_nltk()
    CARPETA_SALIDA.mkdir(exist_ok=True)

    df = construir_corpus()
    print(f"Documentos (párrafos con ≥{MIN_LEMAS_POR_PARRAFO} lemas): {len(df)}")
    print(df.groupby("capitulo").size().rename("párrafos").to_frame().T.to_string(), "\n")

    vectorizador, matriz = vectorizar_tfidf(df["texto_limpio"])
    vocabulario = vectorizador.get_feature_names_out()
    print(f"Matriz TF-IDF: {matriz.shape[0]} documentos x {matriz.shape[1]} términos")
    densidad = matriz.nnz / (matriz.shape[0] * matriz.shape[1]) * 100
    print(f"Densidad: {densidad:.2f}% de celdas distintas de cero\n")

    pca, coords = reducir_pca(matriz, 3)
    df[["PC1", "PC2", "PC3"]] = coords
    var = pca.explained_variance_ratio_
    print("Varianza explicada por componente:",
          ", ".join(f"PC{i + 1}={v * 100:.2f}%" for i, v in enumerate(var)),
          f"(total {var.sum() * 100:.2f}%)\n")

    print("Palabras con más peso en cada componente:")
    for pc, palabras in palabras_por_componente(pca, vocabulario).items():
        print(f"  {pc} (+): {', '.join(palabras['positivas'])}")
        print(f"  {pc} (-): {', '.join(palabras['negativas'])}")

    claves = palabras_clave_por_capitulo(df)
    print("\nPalabras más distintivas de cada capítulo (TF-IDF por capítulo):")
    for _, fila in claves.iterrows():
        print(f"  {ROMANOS[fila.capitulo - 1]:>4}: {fila.palabras_clave}")

    # Guardar resultados
    df[["capitulo", "titulo", "PC1", "PC2", "PC3", "texto_limpio"]].to_csv(
        CARPETA_SALIDA / "pca_3d_parrafos.csv", index=False)
    claves.to_csv(CARPETA_SALIDA / "palabras_clave_por_capitulo.csv", index=False)
    grafica_png(df, pca, CARPETA_SALIDA / "tfidf_pca_3d.png")
    grafica_html(df, pca, CARPETA_SALIDA / "tfidf_pca_3d.html")
    print(f"\nResultados guardados en la carpeta '{CARPETA_SALIDA}/'")


if __name__ == "__main__":
    main()
