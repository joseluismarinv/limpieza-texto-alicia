"""
Proyecto completo de procesamiento de texto: Alice's Adventures in Wonderland

Ejecuta todo el flujo en orden:
    1. Carga de los datos + limpieza (normalización y lematización)  -> limpieza_texto.py
    2. Vectorización TF-IDF + PCA 3D                                  -> vectorizacion.py
    3. Vectorización con semántica distribucional (Word2Vec)          -> semantica_distribucional.py

Uso:
    python main.py
"""

import limpieza_texto
import semantica_distribucional
import vectorizacion


def titulo(texto: str):
    print("\n" + "=" * 70 + f"\n{texto}\n" + "=" * 70)


if __name__ == "__main__":
    titulo("1. CARGA Y LIMPIEZA (normalización + lematización)")
    limpieza_texto.main()

    titulo("2. VECTORIZACIÓN TF-IDF + PCA 3D")
    vectorizacion.main()

    titulo("3. SEMÁNTICA DISTRIBUCIONAL (Word2Vec)")
    semantica_distribucional.main()
