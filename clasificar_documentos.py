"""
clasificar_documentos.py — Clasifica documentos por relevancia a vacios v5.1.
"""
import json
import os
from pathlib import Path

with open('biblioteca_encontrada.json') as f:
    documentos = json.load(f)

print("="*65)
print("CLASIFICACION POR RELEVANCIA -- VACIOS v5.1")
print("="*65)

VACIOS = {
    'V1_foldback': [
        'foldback', 'mirror', 'symmetry', 'palindrome',
        'reverse', 'reflection', 'lindsay', 'fold back'
    ],
    'V2_arco_radio': [
        'arc', 'arco', 'radius', 'radio', 'circle', 'compass',
        'swing arc', 'delta', 'scale unit', 'semicircle'
    ],
    'V3_proporcionalidad': [
        'proportion', 'proporcion', 'accumulation range',
        'measured move', 'amplitude', 'alpha', 'extent',
        'magnitude', 'equal move'
    ],
    'V4_sub_dolar': [
        'penny', 'fractional', 'cent', 'low price',
        'cheap stock', 'fraction', 'logarithm', 'log scale',
        'under one dollar'
    ],
    'V5_ciclos_crypto': [
        'volatile', 'volatility', 'crash', 'panic',
        'bear cycle', 'bull cycle', 'duration', 'length cycle',
        'rapid decline', 'fast market'
    ],
    'V6_acumulacion': [
        'accumulation', 'acumulacion', 'distribution period',
        'base', 'congestion', 'range bound', 'sideways',
        'consolidation', 'narrow range', 'dead market'
    ],
    'V7_commodities': [
        'grain', 'wheat', 'corn', 'cotton', 'coffee',
        'oil', 'commodity', 'commodities', 'soybeans',
        'livestock', 'gold', 'silver', 'sugar'
    ],
}

import pdfplumber

def extraer_texto_pdf(ruta, max_paginas=15):
    texto = ''
    try:
        with pdfplumber.open(ruta) as pdf:
            for i, page in enumerate(pdf.pages):
                if i >= max_paginas:
                    break
                t = page.extract_text()
                if t:
                    texto += t + ' '
    except Exception as e:
        pass
    return texto.lower()

# Filtrar solo documentos relevantes (Gann/Jenkins)
docs_relevantes = []
for d in documentos:
    n = d['nombre'].lower()
    if any(k in n for k in ['gann', 'jenkins', 'murrey', 'wyckoff',
                              'fibonacci', 'elliott', 'cycle', 'geometry',
                              'commodity', 'square', 'angle', 'livermore',
                              'trading method', 'pattern price time',
                              'crypto']):
        docs_relevantes.append(d)

print(f"\nAnalizando {len(docs_relevantes)} documentos relevantes...")

resultados = []

for i, doc in enumerate(docs_relevantes):
    ruta = doc['ruta']
    nombre = doc['nombre']
    print(f"  [{i+1}/{len(docs_relevantes)}] {nombre[:50]}...", end=' ')

    if ruta.endswith('.pdf'):
        texto = extraer_texto_pdf(ruta)
    elif ruta.endswith('.txt'):
        try:
            with open(ruta, encoding='utf-8', errors='ignore') as f:
                texto = f.read(50000).lower()
        except:
            texto = ''
    elif ruta.endswith('.epub'):
        texto = nombre.lower()  # Solo nombre para epubs
    else:
        texto = nombre.lower()

    puntuacion = {}
    total = 0
    for vacio, keywords in VACIOS.items():
        hits = sum(1 for kw in keywords if kw in texto)
        puntuacion[vacio] = hits
        total += hits

    print(f"hits={total}")

    if total > 0:
        resultados.append({
            'nombre': nombre,
            'ruta': ruta,
            'tam_mb': doc['tam_mb'],
            'total_hits': total,
            'por_vacio': puntuacion,
            'vacios_relevantes': [v for v, h in puntuacion.items() if h > 0],
        })

resultados.sort(key=lambda x: x['total_hits'], reverse=True)

print(f"\n{'='*65}")
print(f"Documentos con contenido relevante: {len(resultados)}")
print(f"{'='*65}")

for r in resultados:
    print(f"\n  {r['nombre']} [{r['tam_mb']} MB]")
    print(f"     Total hits: {r['total_hits']}")
    for v, h in r['por_vacio'].items():
        if h > 0:
            print(f"     {v}: {h} referencias")

with open('clasificacion_biblioteca.json', 'w', encoding='utf-8') as f:
    json.dump(resultados, f, indent=2, ensure_ascii=False)

print(f"\n{'='*65}")
print("TOP 10 PRIORIDADES PARA ANALISIS:")
print("-"*65)
for i, r in enumerate(resultados[:10], 1):
    print(f"  {i:2d}. {r['nombre']}")
    print(f"      Vacios: {', '.join(r['vacios_relevantes'])}")

print(f"\nClasificacion guardada: clasificacion_biblioteca.json")
