# escanear_biblioteca.py
import os
import glob
import json
from pathlib import Path

print("="*65)
print("INVENTARIO DE BIBLIOTECA GANN-JENKINS")
print("="*65)

CARPETAS = [
    Path.home() / 'Downloads',
    Path.home() / 'Documents',
    Path.home() / 'Desktop',
    Path.home() / 'OneDrive',
]

EXTENSIONES = ['*.pdf', '*.epub', '*.docx', '*.txt', '*.mobi']

KEYWORDS = [
    'gann', 'jenkins', 'square', 'nine', 'wheel', 'cycle',
    'time', 'price', 'commodity', 'stock', 'market', 'trend',
    'trading', 'forecast', 'astro', 'harmony', 'vibrat',
    'geometry', 'geometr', 'angle', 'angulo', 'fibonacci',
    'elliot', 'elliott', 'wyckoff', 'livermore', 'murrey',
    'tunnel', 'ticker', 'tape', 'magic', 'secret',
    'technical', 'analysis', 'chart', 'candle', 'pattern',
    'crypto', 'bitcoin', 'bolsa', 'inversion', 'mercado',
]

documentos = []

for carpeta in CARPETAS:
    if not carpeta.exists():
        continue
    for ext in EXTENSIONES:
        for ruta in glob.glob(str(carpeta / '**' / ext),
                               recursive=True):
            nombre = os.path.basename(ruta).lower()
            if any(kw in nombre for kw in KEYWORDS):
                tam = os.path.getsize(ruta) / (1024*1024)
                documentos.append({
                    'ruta': ruta,
                    'nombre': os.path.basename(ruta),
                    'tam_mb': round(tam, 1),
                })

print(f"\nDocumentos encontrados: {len(documentos)}\n")

documentos.sort(key=lambda x: x['nombre'].lower())

for i, doc in enumerate(documentos, 1):
    print(f"  {i:3d}. [{doc['tam_mb']:>5.1f} MB] {doc['nombre']}")
    print(f"       {doc['ruta']}")

with open('biblioteca_encontrada.json', 'w', encoding='utf-8') as f:
    json.dump(documentos, f, indent=2, ensure_ascii=False)

print(f"\nLista guardada en: biblioteca_encontrada.json")
