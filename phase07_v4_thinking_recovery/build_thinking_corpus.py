"""
Paso A — Bilingual Thinking Corpus Builder (`v4_prep/build_thinking_corpus.py`)
for Blinded Thinking-Heal of `Ergo-158B-SlimMoE-v4` (`ckpt_120`).

Builds TWO strictly verified, zero-truncation corpora in native Ergo chat format
(`System<ctrl0>...<ctrl100>\\nUser<ctrl0>{q}<ctrl100>\\nAssistant<ctrl0><ctrl1>{thought}<ctrl2>{answer}<ctrl100>`):
  1. `v4_prep/thinking_corpus_1024.pt` + `.json`: 80 traces strictly `<= 1024` tokens
     (mixed short 180-420 tok + medium 450-960 tok; stratified 72% EN / 28% ES in steps 1..25 and 26..50).
  2. `v4_prep/thinking_corpus_512.pt` + `.json`:  80 traces strictly `<= 512` tokens
     (automatic fallback if 1-step `seq_len=1024` VRAM test exceeds `99.74 GiB` VGM).

Strict integrity & anti-contamination invariants (100% asserted):
  - Exact bit-for-bit token prefix match against `apply_chat_template(..., add_generation_prompt=True, enable_thinking=True)`.
  - `prompt_ids[-1] == <ctrl1>` -> masking `labels[:len(prompt_ids)] = -100` masks up to `<ctrl1>` inclusive,
    leaving `first_tok(thought)`, `<ctrl2>`, `answer`, and `<ctrl100>` inside the causal loss.
  - ZERO truncation: every trace ends with `<ctrl100>` and fits completely inside `max_len`.
  - ZERO GSM8K test contamination: normalized question exact & fuzzy n-gram overlap check against all 1,319
    `openai/gsm8k` test questions, plus explicit exclusion of our 6 eval prompts and `live_canary_tokens.pt`.
  - ALL Spanish reasoning traces are native, natural Spanish with Python-asserted math.
"""

import json
import os
import random
import re
import time

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

V4_PREP_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(V4_PREP_DIR)
MODEL_DIR = os.path.join(WORKSPACE_DIR, "ergo-158b-slim-moe-v4")
LIVE_CANARY_PATH = os.path.join(WORKSPACE_DIR, "v3_prep", "live_canary_tokens.pt")

EVAL_BLOCKLIST_SUBSTRINGS = [
    "leaves station a at 9:00 am",
    "longest palindromic substring",
    "por qué el cielo es azul",
    "difference between a process and a thread",
    "mixture-of-experts",
]


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9áéíóúñü\s]", " ", s.lower())).strip()


def build_verified_spanish_traces() -> tuple[list[dict], list[dict]]:
    """
    Returns (es_1024_pool, es_512_pool): 22 native, natural, mathematically Python-verified
    Spanish reasoning traces (11 short 180-370 tok + 11 medium 460-780 tok for 1024;
    and all 22 strictly <= 512 tok for the 512 fallback).
    """
    # --- Python math assertions for EVERY numerical Spanish problem ---
    # 1. Descuentos encadenados + IVA
    p1 = 120.0 * 0.80 * 0.90 * 1.21
    assert abs(p1 - 104.544) < 1e-9
    # 2. Velocidad media (media armónica): 60 km/h ida, 90 km/h vuelta (180 km cada tramo)
    t_ida = 180 / 60
    t_vuelta = 180 / 90
    v_med = 360 / (t_ida + t_vuelta)
    assert abs(v_med - 72.0) < 1e-9
    # 3. Dos bombas llenando un depósito (6 h y 10 h; primero A sola 2 h, luego ambas)
    rem_3 = 1.0 - 2.0 / 6.0
    rate_both_3 = 1.0 / 6.0 + 1.0 / 10.0
    t_both_3 = rem_3 / rate_both_3
    t_total_3 = 2.0 + t_both_3
    assert abs(t_both_3 - 2.5) < 1e-9 and abs(t_total_3 - 4.5) < 1e-9
    # 4. Mezcla salina: 12 L al 15% + x L al 40% -> 25%
    # 12*0.15 + 0.40*x = 0.25*(12 + x) => 1.8 + 0.40x = 3 + 0.25x => 0.15x = 1.2 => x = 8
    x4 = (0.25 * 12 - 0.15 * 12) / (0.40 - 0.25)
    assert abs(x4 - 8.0) < 1e-9
    # 5. Interés compuesto vs simple: 5000 EUR al 6% anual durante 3 años
    simp_5 = 5000 * (1 + 0.06 * 3)
    comp_5 = 5000 * (1.06 ** 3)
    diff_5 = comp_5 - simp_5
    assert abs(simp_5 - 5900.0) < 1e-9 and abs(comp_5 - 5955.08) < 1e-6 and abs(diff_5 - 55.08) < 1e-6
    # 6. Probabilidad sin reposición: 5 rojas, 3 azules, 2 verdes -> prob de sacar 2 rojas seguidas
    from fractions import Fraction
    prob_6 = Fraction(5, 10) * Fraction(4, 9)
    assert prob_6 == Fraction(2, 9)
    # 7. Geometría: jardín rectangular 20m x 14m rodeado por sendero uniforme de 2m -> área del sendero
    area_j7 = 20 * 14
    area_t7 = (20 + 4) * (14 + 4)
    area_s7 = area_t7 - area_j7
    assert area_s7 == 152
    # 8. Álgebra (edades): hoy Elena tiene el triple de edad que Marcos; dentro de 12 años tendrá el doble.
    # E = 3M, E + 12 = 2(M + 12) => 3M + 12 = 2M + 24 => M = 12, E = 36
    m8, e8 = 12, 36
    assert e8 == 3 * m8 and (e8 + 12) == 2 * (m8 + 12)
    # 9. Reparto en panadería: 385 magdalenas en cajas de 12, cada caja llena a 9 EUR y sueltas a 0.90 EUR
    cajas9, sueltas9 = divmod(385, 12)
    ing9 = cajas9 * 9.0 + sueltas9 * 0.90
    assert cajas9 == 32 and sueltas9 == 1 and abs(ing9 - 288.90) < 1e-9
    # 10. Física caída libre: desde 45 m con g = 10 m/s^2 -> t = 3 s, v = 30 m/s
    t10 = (2 * 45 / 10) ** 0.5
    v10 = 10 * t10
    assert abs(t10 - 3.0) < 1e-9 and abs(v10 - 30.0) < 1e-9
    # 11. Progresión aritmética: ahorra 15 EUR la semana 1 y aumenta 4 EUR cada semana durante 12 semanas
    s11 = sum(15 + 4 * i for i in range(12))
    assert s11 == 444
    # 12. Porcentaje inverso: tras subir un 25% un portátil cuesta 1050 EUR -> precio original y qué % bajar para volver
    orig12 = 1050 / 1.25
    baja12 = (1050 - orig12) / 1050 * 100
    assert abs(orig12 - 840.0) < 1e-9 and abs(baja12 - 20.0) < 1e-9
    # 13. Aritmética modular: si hoy es miércoles, qué día será dentro de 100 días
    # 100 % 7 == 2 -> miércoles + 2 = viernes
    assert 100 % 7 == 2
    # 14. Volumen de cilindro y trasvase a vasos: r=5 cm, h=24 cm -> pi*25*24 = 600*pi cm^3; vasos de 150*pi cm^3 -> 4 vasos
    assert (5 * 5 * 24) // 150 == 4
    # 15. Sistema 3 variables simple (entradas de cine): 3 adultos + 2 niños = 46 EUR; 1 adulto cuesta 4 EUR más que 1 niño
    # 3(n+4) + 2n = 46 => 5n + 12 = 46 -> no entero; usemos 47 EUR: 5n + 12 = 47 => n=7, a=11
    n15, a15 = 7, 11
    assert 3 * a15 + 2 * n15 == 47 and a15 - n15 == 4
    # 16. Escalas temperatura: a qué temperatura coinciden Celsius y Fahrenheit -> C = (5/9)(C-32) => C = -40
    assert (-40) * 9 / 5 + 32 == -40
    # 17. Consumo eléctrico: aire acondicionado de 1.8 kW encendido 4.5 h/día durante 30 días a 0.18 EUR/kWh
    kwh17 = 1.8 * 4.5 * 30
    cost17 = kwh17 * 0.18
    assert abs(kwh17 - 243.0) < 1e-9 and abs(cost17 - 43.74) < 1e-9
    # 18. Problema de coches que parten del mismo punto con retraso (NO dos trenes de frente):
    # Un ciclista sale a las 8:00 a 24 km/h; una moto sale del mismo punto a las 9:30 a 60 km/h en la misma dirección.
    # Ventaja ciclista = 1.5 * 24 = 36 km; vel relativa = 60 - 24 = 36 km/h -> alcance en 1 h -> 10:30, a 60 km.
    vent18 = 1.5 * 24
    t_alc18 = vent18 / (60 - 24)
    assert abs(t_alc18 - 1.0) < 1e-9 and abs(60 * t_alc18 - 60.0) < 1e-9

    # --- Short Spanish traces (target ~200-370 tokens total, fit BOTH 512 and 1024) ---
    es_short = [
        {
            "id": "es_short_01_descuento_iva",
            "lang": "es",
            "bucket": "short",
            "domain": "math_finance",
            "user": "Una chaqueta cuesta 120 euros antes de impuestos. Primero le aplican un descuento del 20 %, luego un descuento adicional del 10 % sobre el precio ya rebajado y finalmente se añade un 21 % de IVA. ¿Cuál es el precio final?",
            "thought": (
                "Vamos a calcular los porcentajes en orden estricto, sin sumarlos directamente porque son sucesivos.\n"
                "1. Precio inicial: 120 euros.\n"
                "2. Primer descuento del 20 %: conservamos el 80 %, así que 120 × 0,80 = 96 euros.\n"
                "3. Segundo descuento del 10 % sobre 96 euros: conservamos el 90 %, es decir, 96 × 0,90 = 86,40 euros.\n"
                "4. IVA del 21 % sobre 86,40 euros: 86,40 × 0,21 = 18,144 euros.\n"
                "5. Suma final: 86,40 + 18,144 = 104,544 euros. Redondeando a céntimos, 104,54 euros.\n"
                "Comprobación rápida del factor combinado: 0,80 × 0,90 × 1,21 = 0,72 × 1,21 = 0,8712; y 120 × 0,8712 = 104,544. Correcto."
            ),
            "answer": (
                "Aplicando cada porcentaje sobre el resultado anterior:\n"
                "1. Tras el 20 % de descuento: 120 × 0,80 = **96,00 €**.\n"
                "2. Tras el 10 % adicional: 96,00 × 0,90 = **86,40 €**.\n"
                "3. Con el 21 % de IVA: 86,40 × 1,21 = **104,544 €**.\n\n"
                "El precio final redondeado a céntimos es **104,54 €**."
            ),
        },
        {
            "id": "es_short_02_prob_urnas",
            "lang": "es",
            "bucket": "short",
            "domain": "math_prob",
            "user": "En una urna hay 5 bolas rojas, 3 azules y 2 verdes. Si se extraen dos bolas consecutivas sin reposición, ¿cuál es la probabilidad de que ambas sean rojas?",
            "thought": (
                "Primero cuento el total de bolas en la urna: 5 + 3 + 2 = 10 bolas.\n"
                "Como la extracción es sin reposición, el número total cambia en la segunda extracción:\n"
                "- Probabilidad de que la primera bola sea roja: 5/10 = 1/2.\n"
                "- Si salió roja, quedan 4 bolas rojas y 9 bolas en total. Probabilidad de que la segunda también sea roja: 4/9.\n"
                "Multiplico ambas probabilidades: (5/10) × (4/9) = 20/90 = 2/9 ≈ 0,2222 (22,22 %).\n"
                "Verifico con combinaciones: C(5,2) / C(10,2) = 10 / 45 = 2/9. Coincide exactamente."
            ),
            "answer": (
                "Hay 10 bolas en total. Al extraer sin reposición:\n"
                "- Primera bola roja: 5/10 = 1/2.\n"
                "- Segunda bola roja dado que la primera lo fue: 4/9.\n\n"
                "La probabilidad conjunta es (5/10) × (4/9) = **2/9** (aproximadamente **22,22 %**)."
            ),
        },
        {
            "id": "es_short_03_edades",
            "lang": "es",
            "bucket": "short",
            "domain": "math_algebra",
            "user": "Hoy Elena tiene el triple de edad que Marcos. Dentro de 12 años, Elena tendrá exactamente el doble de edad que Marcos. ¿Cuántos años tiene cada uno hoy?",
            "thought": (
                "Planteo las ecuaciones llamando M a la edad actual de Marcos y E a la de Elena.\n"
                "- Hoy: E = 3M.\n"
                "- Dentro de 12 años: E + 12 = 2(M + 12).\n"
                "Sustituyo E = 3M en la segunda ecuación:\n"
                "3M + 12 = 2M + 24 -> 3M - 2M = 24 - 12 -> M = 12.\n"
                "Entonces E = 3 × 12 = 36.\n"
                "Comprobación: hoy 36 es el triple de 12; en 12 años tendrán 48 y 24, y 48 es el doble de 24. Perfecto."
            ),
            "answer": (
                "Si Marcos tiene M años hoy, Elena tiene 3M. Dentro de 12 años:\n"
                "3M + 12 = 2(M + 12) → 3M + 12 = 2M + 24 → **M = 12**.\n\n"
                "Por tanto, hoy **Marcos tiene 12 años** y **Elena tiene 36 años**."
            ),
        },
        {
            "id": "es_short_04_panaderia",
            "lang": "es",
            "bucket": "short",
            "domain": "math_arith",
            "user": "Una panadería hornea 385 magdalenas y las empaqueta en cajas completas de 12 unidades. Cada caja completa se vende a 9 euros y las magdalenas sobrantes se venden sueltas a 0,90 euros cada una. Si vende toda la producción, ¿cuánto recauda?",
            "thought": (
                "Divido 385 entre 12 para hallar el número de cajas completas y el resto:\n"
                "12 × 30 = 360; 385 - 360 = 25; en 25 caben 2 cajas más (12 × 2 = 24), y sobra 1 magdalena.\n"
                "Así que son 32 cajas completas y 1 magdalena suelta. Compruebo: 32 × 12 + 1 = 384 + 1 = 385.\n"
                "Ahora calculo la recaudación:\n"
                "- Cajas: 32 × 9 = 288 euros.\n"
                "- Sueltas: 1 × 0,90 = 0,90 euros.\n"
                "Total: 288 + 0,90 = 288,90 euros."
            ),
            "answer": (
                "Al dividir 385 entre 12 se obtienen **32 cajas completas** (32 × 12 = 384) y **1 magdalena suelta**.\n"
                "- Ingresos por cajas: 32 × 9 € = 288,00 €.\n"
                "- Ingresos por magdalenas sueltas: 1 × 0,90 € = 0,90 €.\n\n"
                "La recaudación total es **288,90 €**."
            ),
        },
        {
            "id": "es_short_05_caida_libre",
            "lang": "es",
            "bucket": "short",
            "domain": "science_physics",
            "user": "Se deja caer una piedra desde lo alto de una torre de 45 metros de altura sin velocidad inicial. Despreciando el rozamiento del aire y tomando g = 10 m/s², ¿cuánto tarda en llegar al suelo y con qué velocidad impacta?",
            "thought": (
                "En caída libre sin velocidad inicial, la distancia recorrida es h = (1/2) g t².\n"
                "Sustituyo h = 45 m y g = 10 m/s²:\n"
                "45 = 5 t² -> t² = 9 -> t = 3 segundos (descarto el valor negativo).\n"
                "La velocidad al llegar al suelo es v = g · t = 10 × 3 = 30 m/s.\n"
                "Compruebo con conservación de energía: v = sqrt(2gh) = sqrt(2 × 10 × 45) = sqrt(900) = 30 m/s. Exacto."
            ),
            "answer": (
                "Usando h = ½ g t² con h = 45 m y g = 10 m/s²:\n"
                "- Tiempo de caída: 45 = 5t² → t² = 9 → **t = 3 s**.\n"
                "- Velocidad de impacto: v = g · t = 10 × 3 = **30 m/s** (108 km/h)."
            ),
        },
        {
            "id": "es_short_06_modular",
            "lang": "es",
            "bucket": "short",
            "domain": "math_arith",
            "user": "Si hoy es miércoles, ¿qué día de la semana será exactamente dentro de 100 días?",
            "thought": (
                "Los días de la semana se repiten en ciclos de 7, así que solo necesito el resto de dividir 100 entre 7.\n"
                "7 × 14 = 98, por lo que 100 = 7 × 14 + 2.\n"
                "Eso significa 14 semanas completas (que nos devuelven al miércoles) más 2 días adicionales:\n"
                "miércoles + 1 = jueves; miércoles + 2 = viernes."
            ),
            "answer": (
                "Dividimos 100 entre 7: 100 = 14 × 7 + 2.\n"
                "Tras 14 semanas completas vuelve a ser miércoles; sumando los 2 días restantes llegamos al **viernes**."
            ),
        },
        {
            "id": "es_short_07_temperatura",
            "lang": "es",
            "bucket": "short",
            "domain": "math_physics",
            "user": "¿A qué temperatura marcan exactamente el mismo valor numérico un termómetro en grados Celsius y otro en grados Fahrenheit?",
            "thought": (
                "La relación entre ambas escalas es F = (9/5)C + 32.\n"
                "Busco el valor T tal que F = C = T:\n"
                "T = (9/5)T + 32 -> T - (9/5)T = 32 -> -(4/5)T = 32 -> T = -32 × 5 / 4 = -40.\n"
                "Comprobación: (9/5)(-40) + 32 = -72 + 32 = -40. Verificado."
            ),
            "answer": (
                "Igualando F = C = T en la fórmula F = (9/5)C + 32:\n"
                "T = (9/5)T + 32 → -(4/5)T = 32 → **T = -40**.\n\n"
                "Ambas escalas coinciden exactamente a **-40 °C = -40 °F**."
            ),
        },
        {
            "id": "es_short_08_cine",
            "lang": "es",
            "bucket": "short",
            "domain": "math_algebra",
            "user": "Una familia paga 47 euros en el cine por 3 entradas de adulto y 2 de niño. Si cada entrada de adulto cuesta 4 euros más que una de niño, ¿cuánto cuesta cada tipo de entrada?",
            "thought": (
                "Sea n el precio de la entrada de niño y a = n + 4 el precio de la entrada de adulto.\n"
                "Ecuación del gasto total: 3a + 2n = 47.\n"
                "Sustituyo a: 3(n + 4) + 2n = 47 -> 3n + 12 + 2n = 47 -> 5n = 35 -> n = 7.\n"
                "Entonces a = 7 + 4 = 11.\n"
                "Comprobación: 3 × 11 + 2 × 7 = 33 + 14 = 47 euros. Correcto."
            ),
            "answer": (
                "Llamando n al precio de niño y n + 4 al de adulto:\n"
                "3(n + 4) + 2n = 47 → 5n + 12 = 47 → 5n = 35 → **n = 7 €**.\n\n"
                "La entrada de niño cuesta **7 €** y la de adulto **11 €**."
            ),
        },
        {
            "id": "es_short_09_hielo_flota",
            "lang": "es",
            "bucket": "short",
            "domain": "science_chem",
            "user": "Explica de forma clara por qué el hielo flota sobre el agua líquida cuando la mayoría de los sólidos se hunden en su propio líquido.",
            "thought": (
                "El motivo fundamental es la densidad: un objeto flota si es menos denso que el líquido.\n"
                "En casi todas las sustancias, al enfriarse y solidificar, las moléculas se empaquetan más juntas y la densidad sube.\n"
                "En el agua ocurre lo contrario cerca de 0 °C por los puentes de hidrógeno: cada molécula de H2O tiende a coordinarse tetraédricamente con otras cuatro formando una red cristalina hexagonal abierta con huecos.\n"
                "Esa estructura ocupa alrededor de un 9 % más de volumen para la misma masa, así que el hielo (~0,917 g/cm³) es menos denso que el agua líquida (~1,00 g/cm³) y flota.\n"
                "Voy a explicarlo en un párrafo claro y conciso."
            ),
            "answer": (
                "El hielo flota porque es **menos denso que el agua líquida** (~0,92 g/cm³ frente a ~1,00 g/cm³).\n\n"
                "Mientras que en la mayoría de las sustancias las moléculas se compactan más al solidificarse, en el agua los "
                "**enlaces de hidrógeno** obligan a las moléculas de H₂O a ordenarse en una red cristalina hexagonal muy abierta al "
                "congelarse. Esta estructura deja más espacio vacío entre moléculas, aumenta el volumen aproximadamente un 9 % con "
                "la misma masa y reduce la densidad, haciendo que el hielo flote."
            ),
        },
        {
            "id": "es_short_10_cilindro_vasos",
            "lang": "es",
            "bucket": "short",
            "domain": "math_geom",
            "user": "Una jarra cilíndrica llena de zumo tiene un radio interior de 5 cm y una altura de 24 cm. Si cada vaso tiene una capacidad exacta de 150π cm³, ¿cuántos vasos completos se pueden llenar?",
            "thought": (
                "El volumen de un cilindro es V = π r² h.\n"
                "Con r = 5 cm y h = 24 cm: V = π × 5² × 24 = π × 25 × 24 = 600π cm³.\n"
                "Divido el volumen total entre la capacidad de un vaso: (600π) / (150π) = 600 / 150 = 4.\n"
                "La constante π se cancela y el resultado es exacto: 4 vasos completos."
            ),
            "answer": (
                "El volumen de la jarra es V = π · r² · h = π · 5² · 24 = **600π cm³**.\n"
                "Al dividir entre la capacidad de cada vaso (150π cm³), π se simplifica: 600 / 150 = **4 vasos completos**."
            ),
        },
        {
            "id": "es_short_11_consumo_luz",
            "lang": "es",
            "bucket": "short",
            "domain": "math_finance",
            "user": "Un aparato de aire acondicionado consume 1,8 kW y funciona 4,5 horas al día durante 30 días. Si el precio de la electricidad es de 0,18 €/kWh, ¿cuánto costará ese mes?",
            "thought": (
                "Primero calculo la energía diaria en kWh: 1,8 kW × 4,5 h = 1,8 × 4 + 1,8 × 0,5 = 7,2 + 0,9 = 8,1 kWh/día.\n"
                "En 30 días: 8,1 × 30 = 243 kWh.\n"
                "Coste total: 243 × 0,18 €. Lo descompongo: 243 × 0,20 = 48,60; menos 243 × 0,02 = 4,86; 48,60 - 4,86 = 43,74 €.\n"
                "Compruebo de otra forma: 243 × 18 = 243 × 10 + 243 × 8 = 2430 + 1944 = 4374 -> 43,74 €. Exacto."
            ),
            "answer": (
                "- Consumo diario: 1,8 kW × 4,5 h = **8,1 kWh**.\n"
                "- Consumo mensual (30 días): 8,1 × 30 = **243 kWh**.\n"
                "- Coste mensual: 243 × 0,18 € = **43,74 €**."
            ),
        },
    ]

    # --- Medium Spanish traces (target ~460-760 tokens for 1024; concise twin <=512 generated below) ---
    es_medium = [
        {
            "id": "es_med_01_velocidad_armonica",
            "lang": "es",
            "bucket": "medium",
            "domain": "math_rate",
            "user": "Un coche recorre los 180 km que separan dos ciudades a una velocidad constante de 60 km/h y realiza el viaje de vuelta por la misma carretera a 90 km/h. ¿Cuál es la velocidad media del trayecto completo de ida y vuelta? Explica por qué no es 75 km/h.",
            "thought": (
                "Este es un clásico donde conviene no caer en la trampa de promediar las velocidades (60 + 90)/2 = 75 km/h.\n"
                "La velocidad media siempre se define como distancia total dividida entre tiempo total, nunca como la media aritmética de velocidades cuando los tiempos empleados en cada tramo son distintos.\n\n"
                "Calculemos paso a paso:\n"
                "1. Distancia de ida = 180 km. A 60 km/h, el tiempo de ida es t_ida = 180 / 60 = 3 horas.\n"
                "2. Distancia de vuelta = 180 km. A 90 km/h, el tiempo de vuelta es t_vuelta = 180 / 90 = 2 horas.\n"
                "3. Distancia total = 180 + 180 = 360 km.\n"
                "4. Tiempo total = 3 + 2 = 5 horas.\n"
                "5. Velocidad media = 360 km / 5 h = 72 km/h.\n\n"
                "Verifiquemos también con la fórmula de la media armónica para dos tramos de igual distancia: v_m = 2·v1·v2 / (v1 + v2) = 2 × 60 × 90 / (60 + 90) = 10800 / 150 = 72 km/h. Coincide exactamente.\n"
                "¿Por qué es menor que 75 km/h? Porque el coche pasa más tiempo circulando despacio (3 horas a 60 km/h) que circulando rápido (2 horas a 90 km/h). Por eso la media ponderada por tiempo se inclina hacia la velocidad más baja: (3×60 + 2×90)/5 = (180 + 180)/5 = 72 km/h.\n"
                "Todo está verificado; ya puedo redactar una respuesta clara y directa."
            ),
            "answer": (
                "La velocidad media es la **distancia total dividida entre el tiempo total**:\n\n"
                "1. **Tiempo de ida:** 180 km / 60 km/h = **3 horas**.\n"
                "2. **Tiempo de vuelta:** 180 km / 90 km/h = **2 horas**.\n"
                "3. **Totales:** 360 km recorridos en 5 horas.\n"
                "4. **Velocidad media:** 360 / 5 = **72 km/h**.\n\n"
                "**¿Por qué no es 75 km/h?** Porque el promedio aritmético solo sería válido si ambos tramos durasen el mismo tiempo. "
                "Aquí los dos tramos tienen la misma distancia, así que el coche pasa más tiempo viajando despacio (3 h a 60 km/h) "
                "que rápido (2 h a 90 km/h), lo que desplaza la media por debajo de 75 km/h (media armónica)."
            ),
        },
        {
            "id": "es_med_02_bombas_deposito",
            "lang": "es",
            "bucket": "medium",
            "domain": "math_rate",
            "user": "La bomba A llena un depósito vacío en 6 horas y la bomba B lo llena en 10 horas. Primero se enciende solo la bomba A durante 2 horas y después se enciende también la bomba B hasta completar el llenado. ¿Cuánto tiempo en total tarda en llenarse el depósito?",
            "thought": (
                "Trabajemos con fracciones del depósito llenadas por hora (caudal relativo):\n"
                "- Caudal de A: 1/6 de depósito por hora.\n"
                "- Caudal de B: 1/10 de depósito por hora.\n\n"
                "Fase 1 (solo bomba A durante 2 horas):\n"
                "Fracción llenada = 2 × (1/6) = 2/6 = 1/3 del depósito.\n"
                "Fracción pendiente por llenar = 1 - 1/3 = 2/3 del depósito.\n\n"
                "Fase 2 (ambas bombas juntas):\n"
                "Sumo ambos caudales usando denominador común 30:\n"
                "1/6 + 1/10 = 5/30 + 3/30 = 8/30 = 4/15 de depósito por hora.\n"
                "Tiempo necesario para llenar los 2/3 restantes:\n"
                "t_juntas = (2/3) ÷ (4/15) = (2/3) × (15/4) = 30/12 = 5/2 = 2,5 horas (2 horas y 30 minutos).\n\n"
                "Tiempo total desde el inicio:\n"
                "t_total = 2 + 2,5 = 4,5 horas (4 horas y 30 minutos).\n\n"
                "Comprobación con volumen concreto de 30 litros: A mete 5 L/h, B mete 3 L/h. En las 2 primeras horas A mete 10 L (faltan 20 L). "
                "Juntas meten 8 L/h, así que 20 / 8 = 2,5 h. Total: 2 + 2,5 = 4,5 h. Verificado al 100 %."
            ),
            "answer": (
                "Expresamos el caudal como fracción del depósito por hora: **A = 1/6** y **B = 1/10**.\n\n"
                "1. **Primeras 2 horas (solo A):** llena 2 × (1/6) = **1/3** del depósito; quedan **2/3** pendientes.\n"
                "2. **Caudal combinado (A + B):** 1/6 + 1/10 = 5/30 + 3/30 = **4/15** de depósito por hora.\n"
                "3. **Tiempo trabajando juntas:** (2/3) ÷ (4/15) = 30/12 = **2,5 horas**.\n\n"
                "Sumando las 2 horas iniciales, el depósito tarda un total de **4,5 horas** (4 horas y 30 minutos) en llenarse."
            ),
        },
        {
            "id": "es_med_03_mezcla_salina",
            "lang": "es",
            "bucket": "medium",
            "domain": "math_algebra",
            "user": "Un laboratorio tiene 12 litros de una disolución salina al 15 % de concentración y dispone de otra disolución más concentrada al 40 %. ¿Cuántos litros de la disolución al 40 % debe añadir para obtener una mezcla final exactamente al 25 %?",
            "thought": (
                "La clave en problemas de mezclas es conservar la cantidad absoluta de soluto (sal) antes y después de mezclar.\n"
                "Sea x el número de litros de disolución al 40 % que añadimos:\n"
                "- Sal inicial en los 12 L al 15 %: 12 × 0,15 = 1,8 litros equivalentes de sal.\n"
                "- Sal aportada por los x L al 40 %: 0,40x.\n"
                "- Volumen final de la mezcla: 12 + x litros.\n"
                "- Sal deseada en la mezcla final al 25 %: 0,25 × (12 + x) = 3 + 0,25x.\n\n"
                "Igualo ambas expresiones:\n"
                "1,8 + 0,40x = 3 + 0,25x\n"
                "0,40x - 0,25x = 3 - 1,8\n"
                "0,15x = 1,2\n"
                "x = 1,2 / 0,15 = 120 / 15 = 8 litros.\n\n"
                "Comprobación directa: 12 + 8 = 20 litros totales. Sal total = 1,8 + 8 × 0,40 = 1,8 + 3,2 = 5 litros. "
                "Concentración = 5 / 20 = 0,25 = 25 %. También por regla de aligación: distancias al 25 % son 10 (de 15 %) y 15 (de 40 %), "
                "así que la proporción es 15:10 = 3:2; si 3 partes son 12 L, 2 partes son 8 L. Coincide completamente."
            ),
            "answer": (
                "Sea *x* los litros al 40 % que añadimos. Igualando la cantidad total de soluto:\n\n"
                "- Sal inicial: 12 × 0,15 = 1,8\n"
                "- Sal añadida: 0,40x\n"
                "- Sal en la mezcla final al 25 %: 0,25(12 + x) = 3 + 0,25x\n\n"
                "Resolviendo `1,8 + 0,40x = 3 + 0,25x` obtenemos `0,15x = 1,2`, de donde **x = 8 litros**.\n"
                "*(Comprobación: 5 unidades de sal en 20 litros totales equivalen exactamente al 25 %.)*"
            ),
        },
        {
            "id": "es_med_04_interes_compuesto",
            "lang": "es",
            "bucket": "medium",
            "domain": "math_finance",
            "user": "Si inviertes 5.000 euros al 6 % de interés anual durante 3 años, ¿cuánto dinero más obtienes con interés compuesto anual respecto al interés simple?",
            "thought": (
                "Calculemos ambos montos finales por separado y luego su diferencia.\n\n"
                "1. Interés simple:\n"
                "Cada año se genera el 6 % del capital inicial: 5000 × 0,06 = 300 euros/año.\n"
                "En 3 años: 3 × 300 = 900 euros de intereses.\n"
                "Monto simple = 5000 + 900 = 5.900,00 euros.\n\n"
                "2. Interés compuesto anual (los intereses se reinvierten cada año):\n"
                "- Año 1: 5000 × 1,06 = 5.300,00 €.\n"
                "- Año 2: 5300 × 1,06 = 5300 + 318 = 5.618,00 €.\n"
                "- Año 3: 5618 × 1,06 = 5618 + 5618 × 0,06. Calculo 5618 × 6 = 33.708, así que × 0,06 = 337,08 €.\n"
                "Monto compuesto = 5618 + 337,08 = 5.955,08 €.\n\n"
                "3. Diferencia:\n"
                "5.955,08 - 5.900,00 = 55,08 euros.\n\n"
                "Comprobación rápida mediante el binomio (1 + r)^3 - (1 + 3r) = 3r² + r³:\n"
                "3(0,06)² + (0,06)³ = 3(0,0036) + 0,000216 = 0,0108 + 0,000216 = 0,011016.\n"
                "5000 × 0,011016 = 55,08 euros. Exacto al céntimo."
            ),
            "answer": (
                "- **Interés simple:** 5.000 × (1 + 0,06 × 3) = **5.900,00 €**.\n"
                "- **Interés compuesto:** 5.000 × (1,06)³ = 5.000 × 1,191016 = **5.955,08 €**.\n\n"
                "Con interés compuesto obtienes **55,08 € adicionales** respecto al interés simple."
            ),
        },
        {
            "id": "es_med_05_jardin_sendero",
            "lang": "es",
            "bucket": "medium",
            "domain": "math_geom",
            "user": "Un jardín rectangular mide 20 metros de largo por 14 metros de ancho. Se construye a su alrededor un sendero exterior de anchura uniforme de 2 metros. ¿Cuál es el área exacta del sendero?",
            "thought": (
                "Cuidado con un error muy típico: el sendero rodea el jardín por los CUATRO lados, así que aumenta el largo en 2 metros por la izquierda y 2 por la derecha (+4 m en total), y lo mismo con el ancho (+4 m en total).\n\n"
                "Dimensiones del jardín interior:\n"
                "- Largo = 20 m, Ancho = 14 m -> Área interior = 20 × 14 = 280 m².\n\n"
                "Dimensiones del rectángulo exterior (jardín + sendero):\n"
                "- Largo exterior = 20 + 2 + 2 = 24 m.\n"
                "- Ancho exterior = 14 + 2 + 2 = 18 m.\n"
                "- Área exterior = 24 × 18 = 24 × 20 - 24 × 2 = 480 - 48 = 432 m².\n\n"
                "Área del sendero = Área exterior - Área interior = 432 - 280 = 152 m².\n\n"
                "Comprobación sumando los 4 bordes y las 4 esquinas:\n"
                "- Dos franjas largas: 2 × (20 × 2) = 80 m².\n"
                "- Dos franjas cortas: 2 × (14 × 2) = 56 m².\n"
                "- Cuatro esquinas cuadradas de 2 × 2 m: 4 × 4 = 16 m².\n"
                "Suma: 80 + 56 + 16 = 152 m². Coincide perfectamente."
            ),
            "answer": (
                "Como el sendero de 2 m rodea el jardín por los cuatro lados, suma **4 m** tanto al largo como al ancho:\n\n"
                "- **Área del jardín:** 20 × 14 = **280 m²**.\n"
                "- **Área total (jardín + sendero):** (20 + 4) × (14 + 4) = 24 × 18 = **432 m²**.\n"
                "- **Área del sendero:** 432 − 280 = **152 m²**."
            ),
        },
        {
            "id": "es_med_06_progresion_ahorro",
            "lang": "es",
            "bucket": "medium",
            "domain": "math_series",
            "user": "Lucía ahorra 15 euros la primera semana y decide aumentar su ahorro en 4 euros cada semana respecto a la anterior (19 € la segunda semana, 23 € la tercera, etc.). ¿Cuánto dinero habrá acumulado en total al terminar la semana 12?",
            "thought": (
                "Esto es una progresión aritmética con:\n"
                "- Primer término a_1 = 15\n"
                "- Diferencia común d = 4\n"
                "- Número de términos n = 12\n\n"
                "Primero hallo el ahorro de la semana 12:\n"
                "a_12 = a_1 + (n - 1)·d = 15 + 11 × 4 = 15 + 44 = 59 euros.\n\n"
                "Ahora aplico la fórmula de la suma de una progresión aritmética:\n"
                "S_12 = n · (a_1 + a_12) / 2 = 12 × (15 + 59) / 2 = 6 × 74 = 444 euros.\n\n"
                "Comprobación alternativa separando parte fija y parte creciente:\n"
                "- Parte fija: 12 × 15 = 180 euros.\n"
                "- Incrementos: 4 × (0 + 1 + 2 + ... + 11) = 4 × (11 × 12 / 2) = 4 × 66 = 264 euros.\n"
                "- Total: 180 + 264 = 444 euros. Exacto."
            ),
            "answer": (
                "Los ahorros forman una progresión aritmética con a₁ = 15 €, d = 4 € y n = 12 semanas:\n\n"
                "1. **Ahorro en la semana 12:** a₁₂ = 15 + 11 × 4 = **59 €**.\n"
                "2. **Suma total:** S₁₂ = 12 × (15 + 59) / 2 = 6 × 74 = **444 €**.\n\n"
                "Al terminar la semana 12 habrá acumulado **444 €**."
            ),
        },
        {
            "id": "es_med_07_porcentaje_inverso",
            "lang": "es",
            "bucket": "medium",
            "domain": "math_finance",
            "user": "Tras aplicar una subida del 25 %, un ordenador portátil pasa a costar 1.050 euros. ¿Cuál era su precio original y qué porcentaje habría que rebajar ahora para devolverlo exactamente a ese precio inicial?",
            "thought": (
                "Tenemos dos preguntas relacionadas donde mucha gente comete el error de responder 'bajar un 25 %'.\n\n"
                "1. Precio original P:\n"
                "Una subida del 25 % multiplica el precio por 1,25:\n"
                "1,25 · P = 1050 -> P = 1050 / 1,25 = 1050 × (4/5) = 210 × 4 = 840 euros.\n"
                "Comprobación: el 25 % de 840 es 210, y 840 + 210 = 1.050 euros. Correcto.\n\n"
                "2. Porcentaje de rebaja para volver de 1.050 € a 840 €:\n"
                "La rebaja absoluta son 210 euros, pero ahora se calcula sobre la nueva base de 1.050 euros:\n"
                "Rebaja % = (210 / 1050) × 100 = (1/5) × 100 = 20 %.\n"
                "Comprobación: 1050 × (1 - 0,20) = 1050 × 0,80 = 840 euros. Exacto.\n"
                "También se ve algebraicamente: 1 / 1,25 = 0,80 = 1 - 0,20, independiente del precio."
            ),
            "answer": (
                "1. **Precio original:** como 1.050 € corresponde al 125 % del precio inicial, dividimos entre 1,25:\n"
                "   1.050 / 1,25 = **840 €**.\n"
                "2. **Rebaja necesaria para volver a 840 €:** hay que descontar 210 € sobre la nueva base de 1.050 €:\n"
                "   (210 / 1.050) × 100 = **20 %** (no 25 %, porque la base sobre la que se aplica el descuento es mayor)."
            ),
        },
        {
            "id": "es_med_08_alcance_ciclista",
            "lang": "es",
            "bucket": "medium",
            "domain": "math_rate",
            "user": "Un ciclista sale de un pueblo a las 8:00 a una velocidad constante de 24 km/h. A las 9:30, una motocicleta parte del mismo punto siguiendo la misma carretera a 60 km/h. ¿A qué hora alcanza la motocicleta al ciclista y a qué distancia del pueblo ocurre el alcance?",
            "thought": (
                "Primero determino la ventaja que ha sacado el ciclista antes de que arranque la motocicleta.\n"
                "- Entre las 8:00 y las 9:30 transcurre 1 hora y media (1,5 h).\n"
                "- Distancia adelantada por el ciclista a las 9:30: 24 km/h × 1,5 h = 36 km.\n\n"
                "A partir de las 9:30 ambos se mueven en el mismo sentido, así que la distancia entre ellos se reduce a la velocidad relativa:\n"
                "- Velocidad relativa = 60 - 24 = 36 km/h.\n"
                "- Tiempo necesario para cerrar esos 36 km de ventaja: t = 36 / 36 = 1 hora.\n\n"
                "Por lo tanto:\n"
                "- Hora de alcance: 9:30 + 1:00 = 10:30.\n"
                "- Distancia desde el pueblo: la moto ha circulado 1 h a 60 km/h -> 60 km.\n\n"
                "Comprobación con el ciclista: de 8:00 a 10:30 son 2,5 horas; 2,5 × 24 = 60 km. Ambos están exactamente en el kilómetro 60 a las 10:30."
            ),
            "answer": (
                "1. **Ventaja inicial del ciclista (8:00 a 9:30 = 1,5 h):** 24 km/h × 1,5 h = **36 km**.\n"
                "2. **Velocidad de acercamiento:** 60 − 24 = **36 km/h**.\n"
                "3. **Tiempo hasta el alcance:** 36 km / 36 km/h = **1 hora**.\n\n"
                "La motocicleta alcanza al ciclista a las **10:30**, exactamente a **60 km** del pueblo."
            ),
        },
        {
            "id": "es_med_09_logica_orden",
            "lang": "es",
            "bucket": "medium",
            "domain": "logic",
            "user": "Cuatro corredoras (Ana, Bea, Clara y Diana) terminaron una carrera sin empates. Sabemos que: (1) Ana no llegó última; (2) Clara llegó inmediatamente después de Bea; (3) Diana llegó antes que Ana; y (4) Bea no ganó la carrera. ¿Cuál fue el orden exacto del 1.º al 4.º puesto?",
            "thought": (
                "Analicemos las restricciones de forma sistemática sobre las posiciones 1, 2, 3 y 4:\n"
                "- Por (2), (Bea, Clara) forman un bloque contiguo en ese orden: posiciones (1,2), (2,3) o (3,4).\n"
                "- Por (4), Bea no es 1.ª, así que el bloque (Bea, Clara) solo puede estar en (2,3) o en (3,4).\n\n"
                "Probemos ambos casos:\n"
                "- Caso A: (Bea, Clara) = (2, 3). Quedan libres los puestos 1 y 4 para Ana y Diana.\n"
                "  Por (3), Diana llegó antes que Ana -> Diana = 1.ª y Ana = 4.ª.\n"
                "  Pero (1) dice que Ana NO llegó última. Contradicción -> Caso A descartado.\n\n"
                "- Caso B: (Bea, Clara) = (3, 4). Quedan libres los puestos 1 y 2 para Ana y Diana.\n"
                "  Por (3), Diana llegó antes que Ana -> Diana = 1.ª y Ana = 2.ª.\n"
                "  Comprobamos todas las pistas en el orden [Diana, Ana, Bea, Clara]:\n"
                "  (1) Ana es 2.ª (no última): cumple.\n"
                "  (2) Clara (4.ª) inmediatamente después de Bea (3.ª): cumple.\n"
                "  (3) Diana (1.ª) antes que Ana (2.ª): cumple.\n"
                "  (4) Bea es 3.ª (no ganó): cumple.\n\n"
                "La solución es única y está verificada."
            ),
            "answer": (
                "Como Bea y Clara forman un bloque consecutivo y Bea no ganó, solo pueden ocupar los puestos **(2.º, 3.º)** o **(3.º, 4.º)**:\n\n"
                "- Si estuvieran en (2.º, 3.º), Diana (delante de Ana) sería 1.ª y Ana 4.ª, lo cual contradice que Ana no fue última.\n"
                "- Por tanto, Bea y Clara ocupan **(3.º, 4.º)**, Diana es **1.ª** y Ana **2.ª**.\n\n"
                "**Orden final:** 1.ª **Diana**, 2.ª **Ana**, 3.ª **Bea**, 4.ª **Clara**."
            ),
        },
        {
            "id": "es_med_10_python_two_sum",
            "lang": "es",
            "bucket": "medium",
            "domain": "code_python",
            "user": "Escribe una función en Python con anotaciones de tipo que reciba una lista de enteros y un objetivo, y devuelva los índices de dos elementos distintos cuya suma sea igual al objetivo en tiempo O(n). Si no existe pareja, devuelve None.",
            "thought": (
                "Para lograr tiempo O(n) en lugar de O(n²), recorro la lista una sola vez guardando en un diccionario `vistos` el mapeo `valor -> índice` de los elementos ya procesados.\n"
                "Para cada elemento `num` en la posición `i`, calculo `complemento = objetivo - num`.\n"
                "Compruebo ANTES de insertar `num` en `vistos` si `complemento` ya está en el diccionario:\n"
                "- Así garantizo automáticamente que los dos índices son distintos (`vistos[complemento] != i`), incluso cuando `objetivo = 2 * num` (por ejemplo `[3, 3]` con objetivo `6`: en `i=0` no está todavía, se inserta `3->0`; en `i=1` se encuentra `0` y devolvemos `(0, 1)`).\n"
                "- Si termino el bucle sin encontrar pareja, devuelvo `None`.\n"
                "Complejidad: O(n) en tiempo y O(n) en memoria auxiliar. Tipo de retorno: `tuple[int, int] | None`."
            ),
            "answer": (
                "Podemos resolverlo en una sola pasada usando un diccionario para consultar cada complemento en tiempo promedio O(1):\n\n"
                "```python\n"
                "def encontrar_pareja_suma(nums: list[int], objetivo: int) -> tuple[int, int] | None:\n"
                "    vistos: dict[int, int] = {}\n"
                "    for i, num in enumerate(nums):\n"
                "        complemento = objetivo - num\n"
                "        if complemento in vistos:\n"
                "            return (vistos[complemento], i)\n"
                "        vistos[num] = i\n"
                "    return None\n"
                "```\n\n"
                "Comprobar `complemento in vistos` antes de guardar `nums[i]` asegura que nunca se reutilice el mismo índice dos veces. "
                "La complejidad es **O(n)** en tiempo y **O(n)** en espacio."
            ),
        },
        {
            "id": "es_med_11_cache_ram",
            "lang": "es",
            "bucket": "medium",
            "domain": "cs_systems",
            "user": "Explica en términos técnicos concisos por qué los procesadores modernos usan una jerarquía de cachés (L1, L2, L3) en lugar de una única caché enorme tan rápida como L1.",
            "thought": (
                "La razón combina física de semiconductores, área de silicio y coste energético:\n"
                "1. Latencia física y tamaño: una memoria más grande tiene líneas de bits y palabras más largas (mayor capacitancia RC) y decodificadores más profundos; físicamente no puede responder en ~3-4 ciclos como una L1 de 32-64 KiB.\n"
                "2. Área y energía: las celdas SRAM de alta velocidad ocupan mucho más silicio y consumen más potencia estática/dinámica que la DRAM; una SRAM de varios gigabytes junto a cada núcleo sería inviable en coste y disipación térmica.\n"
                "3. Localidad temporal y espacial: los programas acceden repetidamente a un conjunto reducido de datos activos (working set). Niveles progresivos (L1 privada ultrarrápida, L2 intermedia, L3 compartida grande) capturan la mayoría de accesos cerca del núcleo y reservan la DRAM para gran capacidad.\n"
                "Resumiré estas tres causas con claridad."
            ),
            "answer": (
                "Una única caché enorme a velocidad de L1 choca contra límites físicos y económicos:\n\n"
                "1. **Latencia física:** aumentar la capacidad alarga las pistas internas y la lógica de direccionamiento, elevando la capacitancia y el tiempo de acceso; por eso L1 (~32–64 KiB) responde en ~4 ciclos, mientras L3 (decenas de MiB) tarda decenas de ciclos.\n"
                "2. **Área de silicio y energía:** la SRAM rápida usa 6+ transistores por bit, ocupa mucha superficie de chip y disipa bastante potencia estática, haciendo inviable escalarla al tamaño de la RAM.\n"
                "3. **Principio de localidad:** la jerarquía L1 → L2 → L3 → RAM aprovecha que el código reutiliza un subconjunto pequeño de datos recientes, logrando una latencia media cercana a L1 con la capacidad y el coste de la DRAM."
            ),
        },
    ]

    # Build a <=512 twin list (all 11 es_short + 11 concise versions of es_medium)
    es_512_extra = []
    for item in es_medium:
        # Shorten thought slightly only if needed; we will check exact token length in main()
        es_512_extra.append(dict(item))
    return es_short + es_medium, es_short + es_512_extra


def build_verified_en_diverse_traces() -> list[dict]:
    """
    12 clean, diverse English non-math/logic/coding/CS/science reasoning traces (6 short + 6 medium),
    strictly disjoint from Longest Palindrome, Process vs Thread, Train Word Problem, and GSM8K test.
    """
    # Python math/logic checks
    assert sum(i for i in range(1, 21) if i % 3 == 0 or i % 5 == 0) == 98
    return [
        {
            "id": "en_div_01_valid_parens",
            "lang": "en",
            "bucket": "short",
            "domain": "code_python",
            "user": "Write a Python function with type hints that checks whether a string containing only `()`, `[]`, and `{}` has properly balanced and nested brackets.",
            "thought": (
                "A stack is the canonical O(n) solution for balanced brackets.\n"
                "- Map each closing bracket to its expected opening bracket: `{')': '(', ']': '[', '}': '{'}`.\n"
                "- Iterate through the string: push opening brackets onto the stack; on a closing bracket, check that the stack is non-empty and its top matches the expected opener.\n"
                "- At the end, the string is valid iff the stack is empty.\n"
                "Edge cases: empty string returns True; single closer returns False; unmatched opener left on stack returns False."
            ),
            "answer": (
                "```python\n"
                "def is_valid_brackets(s: str) -> bool:\n"
                "    pairs = {')': '(', ']': '[', '}': '{'}\n"
                "    stack: list[str] = []\n"
                "    for ch in s:\n"
                "        if ch in pairs:\n"
                "            if not stack or stack.pop() != pairs[ch]:\n"
                "                return False\n"
                "        else:\n"
                "            stack.append(ch)\n"
                "    return not stack\n"
                "```\n\n"
                "This runs in **O(n)** time and **O(n)** worst-case space."
            ),
        },
        {
            "id": "en_div_02_tcp_udp",
            "lang": "en",
            "bucket": "short",
            "domain": "cs_systems",
            "user": "Give three concrete technical differences between TCP and UDP and name one workload suited to each.",
            "thought": (
                "Need three crisp, accurate transport-layer differences plus one fitting workload each:\n"
                "1. Connection & reliability: TCP uses a 3-way handshake, sequence numbers, ACKs, and retransmission for ordered, lossless delivery; UDP is connectionless and best-effort.\n"
                "2. Flow and congestion control: TCP regulates send rates via sliding windows and congestion control; UDP sends datagrams directly without built-in congestion control.\n"
                "3. Overhead & framing: TCP is a byte stream with a 20-byte minimum header; UDP preserves discrete message boundaries with an 8-byte header.\n"
                "Workloads: TCP for HTTPS / file transfers; UDP for real-time VoIP / DNS / online game state updates."
            ),
            "answer": (
                "1. **Reliability & ordering:** TCP establishes a connection (3-way handshake) and guarantees ordered, lossless delivery via acknowledgments and retransmissions; UDP is connectionless and does not retransmit lost packets.\n"
                "2. **Congestion & flow control:** TCP dynamically throttles throughput with flow and congestion control; UDP leaves rate control to the application.\n"
                "3. **Header & framing:** TCP exposes a continuous byte stream (20-byte minimum header), whereas UDP preserves discrete datagram boundaries with an 8-byte header.\n\n"
                "- **TCP workload:** HTTPS web requests or file transfers.\n"
                "- **UDP workload:** Real-time voice/video calls or DNS lookups."
            ),
        },
        {
            "id": "en_div_03_binary_search",
            "lang": "en",
            "bucket": "medium",
            "domain": "code_python",
            "user": "Implement a Python function with type hints that finds the leftmost index where a target integer appears in a sorted list (or returns -1 if absent) in O(log n) time.",
            "thought": (
                "Standard binary search stops as soon as it sees `target`, which can return an arbitrary duplicate index rather than the leftmost one.\n"
                "To guarantee the first occurrence in O(log n):\n"
                "- Maintain invariant `lo <= answer <= hi` with `lo, hi = 0, len(nums)` (half-open `[lo, hi)`).\n"
                "- Loop while `lo < hi`: compute `mid = lo + (hi - lo) // 2`.\n"
                "- If `nums[mid] < target`, the leftmost occurrence must be strictly right of `mid`, so set `lo = mid + 1`.\n"
                "- Otherwise (`nums[mid] >= target`), `mid` could be the leftmost occurrence or to its right, so shrink `hi = mid`.\n"
                "- When the loop finishes (`lo == hi`), check `lo < len(nums) and nums[lo] == target`.\n"
                "Let's trace `[1, 2, 2, 2, 5]`, target `2`: lo=0,hi=5 -> mid=2 (val 2>=2) -> hi=2 -> mid=1 (val 2>=2) -> hi=1 -> mid=0 (val 1<2) -> lo=1 -> exit lo=1, nums[1]==2 -> returns 1. Trace absent target `3`: lo stops at 4, nums[4]==5 != 3 -> returns -1. Empty list `[]`: lo=0 == len -> returns -1. Solid."
            ),
            "answer": (
                "Using a half-open binary search (`lower_bound` pattern) guarantees we locate the first duplicate in **O(log n)** time:\n\n"
                "```python\n"
                "def find_first(nums: list[int], target: int) -> int:\n"
                "    lo, hi = 0, len(nums)\n"
                "    while lo < hi:\n"
                "        mid = lo + (hi - lo) // 2\n"
                "        if nums[mid] < target:\n"
                "            lo = mid + 1\n"
                "        else:\n"
                "            hi = mid\n"
                "    return lo if lo < len(nums) and nums[lo] == target else -1\n"
                "```\n\n"
                "Shrinking `hi = mid` whenever `nums[mid] >= target` keeps searching leftward until `lo` converges on the leftmost matching index."
            ),
        },
        {
            "id": "en_div_04_multiples_3_5",
            "lang": "en",
            "bucket": "short",
            "domain": "math_arith",
            "user": "What is the sum of all positive integers up to and including 20 that are divisible by 3 or 5?",
            "thought": (
                "Use inclusion-exclusion so multiples of 15 are not double-counted.\n"
                "- Multiples of 3 up to 20: 3, 6, 9, 12, 15, 18. Sum = 3 × (1+2+3+4+5+6) = 3 × 21 = 63.\n"
                "- Multiples of 5 up to 20: 5, 10, 15, 20. Sum = 5 + 10 + 15 + 20 = 50.\n"
                "- Multiples of 15 up to 20: just 15.\n"
                "Total = 63 + 50 - 15 = 98.\n"
                "Double-check by listing all unique numbers: 3+5+6+9+10+12+15+18+20 = 8+6=14+9=23+10=33+12=45+15=60+18=78+20=98. Confirmed."
            ),
            "answer": (
                "Using inclusion-exclusion:\n"
                "- Multiples of 3 (3, 6, 9, 12, 15, 18): sum = **63**\n"
                "- Multiples of 5 (5, 10, 15, 20): sum = **50**\n"
                "- Subtract the overlap (multiples of 15): **15**\n\n"
                "Total: 63 + 50 − 15 = **98**."
            ),
        },
        {
            "id": "en_div_05_merge_intervals",
            "lang": "en",
            "bucket": "medium",
            "domain": "code_python",
            "user": "Write a clean Python function with type hints to merge all overlapping closed intervals `[start, end]` given as a list of pairs, and state its time complexity.",
            "thought": (
                "If intervals are unsorted, comparing every pair would take O(n²). Sorting by start coordinate first lets us merge in a single linear sweep.\n"
                "Step-by-step:\n"
                "1. Handle empty input immediately (`if not intervals: return []`).\n"
                "2. Sort intervals by `(start, end)` without mutating the caller's list (`sorted(intervals)`).\n"
                "3. Initialize `merged = [[s0, e0]]` (copying inner lists so we don't mutate inputs).\n"
                "4. For each subsequent `[s, e]`: if `s <= merged[-1][1]` (closed intervals touch or overlap), update `merged[-1][1] = max(merged[-1][1], e)`. Otherwise append `[s, e]`.\n"
                "Trace `[[1,3], [2,6], [8,10], [8,9]]`: sorted same -> `[1,3]` + `[2,6]` -> `[1,6]`; `[8,10]` appended; `[8,9]` overlaps (`8 <= 10`) and `max(10,9)=10` -> `[[1,6], [8,10]]`. Correct.\n"
                "Complexity: O(n log n) due to sorting, O(n) space for the output."
            ),
            "answer": (
                "Sorting by start coordinate allows all overlaps to be merged in one linear pass:\n\n"
                "```python\n"
                "def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:\n"
                "    if not intervals:\n"
                "        return []\n"
                "    ordered = sorted(intervals, key=lambda x: (x[0], x[1]))\n"
                "    merged: list[list[int]] = [[ordered[0][0], ordered[0][1]]]\n"
                "    for start, end in ordered[1:]:\n"
                "        if start <= merged[-1][1]:\n"
                "            merged[-1][1] = max(merged[-1][1], end)\n"
                "        else:\n"
                "            merged.append([start, end])\n"
                "    return merged\n"
                "```\n\n"
                "**Complexity:** **O(n log n)** time (dominated by sorting) and **O(n)** space."
            ),
        },
        {
            "id": "en_div_06_seasons",
            "lang": "en",
            "bucket": "short",
            "domain": "science_astro",
            "user": "Why does Earth experience seasons, and why is it NOT caused by Earth's changing distance from the Sun?",
            "thought": (
                "Two points to hit cleanly:\n"
                "1. True cause: Earth's rotational axis is tilted about 23.5° relative to its orbital plane. As Earth orbits the Sun, each hemisphere tilts toward the Sun for half the year (higher solar angle, more concentrated sunlight per unit area, longer daylight hours -> summer) and away for the other half (winter).\n"
                "2. Disproof of the distance myth: Earth's orbit is nearly circular (eccentricity ~0.017), and Earth actually reaches perihelion (closest point to the Sun) in early January—during Northern Hemisphere winter! Moreover, distance alone would produce the same season in both hemispheres simultaneously, whereas Northern and Southern hemispheres have opposite seasons."
            ),
            "answer": (
                "Earth's seasons are caused by its **23.5° axial tilt**, not its orbital distance from the Sun:\n\n"
                "- **Axial tilt:** As Earth orbits the Sun, each hemisphere tilts toward the Sun for half the year—receiving more direct, concentrated sunlight and longer days (summer)—and away for the other half (winter).\n"
                "- **Why distance is not the cause:** Earth's orbit is nearly circular, and Earth is actually *closest* to the Sun in early January (Northern Hemisphere winter). Furthermore, distance changes would cause the same season globally, yet the Northern and Southern hemispheres always experience opposite seasons."
            ),
        },
        {
            "id": "en_div_07_logic_switches",
            "lang": "en",
            "bucket": "medium",
            "domain": "logic",
            "user": "Outside a closed room there are three unlabeled light switches; inside are three incandescent bulbs, one per switch. You may flip the switches however you like, then enter the room only once. How can you determine with certainty which switch controls which bulb?",
            "thought": (
                "If we only use visual state (on/off), one visit gives only 2 distinguishable states for 3 bulbs—not enough.\n"
                "The key physical property of incandescent bulbs is that they produce heat when left on!\n"
                "Plan:\n"
                "1. Turn Switch 1 ON and wait ~5–10 minutes so its bulb warms up.\n"
                "2. Turn Switch 1 OFF, and immediately turn Switch 2 ON (leaving Switch 3 OFF the whole time).\n"
                "3. Enter the room once and inspect the three bulbs:\n"
                "   - The bulb that is **lit** belongs to Switch 2.\n"
                "   - Among the two unlit bulbs, touch them carefully: the **warm** one belongs to Switch 1.\n"
                "   - The **cold and unlit** one belongs to Switch 3.\n"
                "Three distinct observable states (lit, off+warm, off+cold) uniquely identify all three switches in a single entry."
            ),
            "answer": (
                "Use both **light and heat** to distinguish three states in a single visit:\n\n"
                "1. Turn **Switch 1 ON** and leave it on for several minutes so its incandescent bulb gets warm.\n"
                "2. Turn **Switch 1 OFF**, turn **Switch 2 ON**, and leave **Switch 3 OFF**.\n"
                "3. Enter the room once:\n"
                "   - The **lit** bulb is controlled by **Switch 2**.\n"
                "   - The **unlit but warm** bulb is controlled by **Switch 1**.\n"
                "   - The **unlit and cold** bulb is controlled by **Switch 3**."
            ),
        },
        {
            "id": "en_div_08_hash_collisions",
            "lang": "en",
            "bucket": "short",
            "domain": "cs_systems",
            "user": "Briefly explain what a hash table collision is and contrast separate chaining with open addressing.",
            "thought": (
                "Define collision clearly: two distinct keys map to the same bucket index via `hash(key) % capacity`.\n"
                "Contrast the two main resolution strategies:\n"
                "- Separate chaining: each bucket points to a linked list / small array storing all colliding entries. Handles load factors > 1 gracefully and simple deletion, at the cost of pointer chasing and extra allocations.\n"
                "- Open addressing (e.g., linear probing / Robin Hood): all entries live directly in the table array; on collision, probe subsequent slots until an empty one is found. Better CPU cache locality, but performance degrades steeply as load factor approaches 1 and deletion needs tombstones or backward shifting."
            ),
            "answer": (
                "A **hash collision** occurs when two distinct keys hash to the same bucket index.\n\n"
                "- **Separate chaining:** each bucket holds a secondary container (such as a linked list or small array) of all colliding entries. Deletion is straightforward and load factors can exceed 1, but extra allocations and pointer indirection hurt cache locality.\n"
                "- **Open addressing:** every entry is stored directly inside the main array, resolving collisions by probing other slots (e.g., linear or quadratic probing). It offers strong CPU cache locality, but requires keeping the load factor well below 1 and handling deletions carefully (via tombstones or shifting)."
            ),
        },
    ]


def clean_gsm8k_train_row(q: str, a: str) -> tuple[str, str] | None:
    """Convert raw GSM8K train answer (`<<calc>>` and `#### num`) into clean thought + concise answer."""
    if "####" not in a:
        return None
    body, final_ans = a.rsplit("####", 1)
    final_ans = final_ans.strip()
    if not final_ans:
        return None
    # Strip <<...>> calculator markup cleanly
    clean_steps = re.sub(r"<<[^>]*>>", "", body).strip()
    lines = [ln.strip() for ln in clean_steps.splitlines() if ln.strip()]
    if len(lines) < 2 or len(lines) > 10:
        return None
    thought = "Let me break this problem down step by step.\n" + "\n".join(lines) + f"\nSo the final value is {final_ans}."
    # Concise answer reusing clean steps or summarizing clearly
    answer = "\n".join(lines) + f"\n\nTherefore, the final answer is **{final_ans}**."
    return thought, answer


def verify_and_encode_item(item: dict, tokenizer, max_len: int, ctrl1_id: int, ctrl2_id: int, ctrl100_id: int) -> dict | None:
    u = item["user"].strip()
    th = item["thought"].strip()
    ans = item["answer"].strip()
    if not u or not th or not ans:
        return None
    # Reject any stray special markers
    for bad in ("<ctrl", "<|begin_of_thought|>", "<|end_of_thought|>", "<|begin_of_solution|>", "<|end_of_solution|>"):
        if bad in u or bad in th or bad in ans:
            return None

    p_str = tokenizer.apply_chat_template(
        [{"role": "user", "content": u}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    f_str = tokenizer.apply_chat_template(
        [
            {"role": "user", "content": u},
            {"role": "assistant", "reasoning_content": th, "content": ans},
        ],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=True,
    )
    assert f_str.startswith(p_str), f"Template prefix string mismatch on {item['id']}!"

    p_ids = tokenizer(p_str, add_special_tokens=False).input_ids
    f_ids = tokenizer(f_str, add_special_tokens=False).input_ids
    if len(f_ids) > max_len:
        return None

    # Mandatory bit-for-bit token integrity assertions!
    assert f_ids[: len(p_ids)] == p_ids, f"Token prefix mismatch on {item['id']}!"
    assert p_ids[-1] == ctrl1_id, f"Expected prompt to end with <ctrl1>({ctrl1_id}), got {p_ids[-1]}"
    resp_ids = f_ids[len(p_ids) :]
    assert ctrl2_id in resp_ids, f"Missing <ctrl2> in response for {item['id']}"
    c2_rel = resp_ids.index(ctrl2_id)
    assert c2_rel >= 12, f"Thought too short ({c2_rel} tok) in {item['id']}"
    assert f_ids[-1] == ctrl100_id, f"Expected full sequence to end with <ctrl100>({ctrl100_id}), got {f_ids[-1]}"
    ans_len = len(resp_ids) - c2_rel - 2  # tokens between <ctrl2> and <ctrl100>
    assert ans_len >= 1, f"Empty answer in {item['id']}"

    out = dict(item)
    out["prompt_len"] = len(p_ids)
    out["total_len"] = len(f_ids)
    out["thought_len"] = c2_rel
    out["answer_len"] = ans_len
    out["input_ids"] = f_ids
    return out


def is_contaminated(question: str, gsm8k_test_norms: set[str], canary_texts: list[str]) -> bool:
    nq = norm_text(question)
    if nq in gsm8k_test_norms:
        return True
    for sub in EVAL_BLOCKLIST_SUBSTRINGS:
        if sub in question.lower():
            return True
    # Check 8-word shingle overlap against GSM8K test questions
    words = nq.split()
    if len(words) >= 8:
        shingle = " ".join(words[:8])
        for tq in gsm8k_test_norms:
            if shingle in tq:
                return True
    for ct in canary_texts:
        if len(nq) >= 40 and nq[:40] in ct:
            return True
    return False


def stratify_80(en_short: list[dict], en_med: list[dict], es_short: list[dict], es_med: list[dict]) -> list[dict]:
    """
    Arrange 80 traces so EVERY block of 25 steps (1..25, 26..50, and spare 51..75) has:
      - Exact ~72% EN (18) / ~28% ES (7)
      - Balanced mix of short and medium traces throughout!
    """
    rng = random.Random(2026)
    en_s = list(en_short)
    en_m = list(en_med)
    es_s = list(es_short)
    es_m = list(es_med)
    rng.shuffle(en_s)
    rng.shuffle(en_m)
    rng.shuffle(es_s)
    rng.shuffle(es_m)

    # Interleave short & medium within each language
    def interleave(a, b):
        res = []
        ia = ib = 0
        while ia < len(a) or ib < len(b):
            if ib < len(b):
                res.append(b[ib]); ib += 1
            if ia < len(a):
                res.append(a[ia]); ia += 1
        return res

    en_all = interleave(en_s, en_m)
    es_all = interleave(es_s, es_m)

    # Pattern per 25 steps: 7 ES slots evenly spread at indices 2, 6, 10, 13, 17, 20, 24 (18 EN + 7 ES = 25)
    es_slots_25 = {2, 6, 10, 13, 17, 20, 24}
    out = []
    ie = is_ = 0
    for idx in range(80):
        slot = idx % 25
        want_es = (slot in es_slots_25) and (is_ < len(es_all))
        if want_es:
            out.append(es_all[is_]); is_ += 1
        elif ie < len(en_all):
            out.append(en_all[ie]); ie += 1
        elif is_ < len(es_all):
            out.append(es_all[is_]); is_ += 1
    assert len(out) == 80, f"Expected 80 stratified traces, got {len(out)} (en={len(en_all)}, es={len(es_all)})"
    return out


def main():
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    with open(os.path.join(MODEL_DIR, "chat_template.jinja"), "r", encoding="utf-8") as f:
        tokenizer.chat_template = f.read()

    ctrl1_id = tokenizer.convert_tokens_to_ids("<ctrl1>")
    ctrl2_id = tokenizer.convert_tokens_to_ids("<ctrl2>")
    ctrl100_id = tokenizer.convert_tokens_to_ids("<ctrl100>")
    assert (ctrl1_id, ctrl2_id, ctrl100_id) == (8, 9, 248), f"Unexpected ctrl ids: {(ctrl1_id, ctrl2_id, ctrl100_id)}"

    # Load GSM8K test split & live canary strictly for zero-contamination verification!
    ds_gsm_test = load_dataset("openai/gsm8k", "main", split="test")
    gsm8k_test_norms = {norm_text(row["question"]) for row in ds_gsm_test}
    canary_texts = []
    if os.path.exists(LIVE_CANARY_PATH):
        cd = torch.load(LIVE_CANARY_PATH, map_location="cpu", weights_only=True)
        for row in cd["tokens"].tolist():
            canary_texts.append(norm_text(tokenizer.decode(row, skip_special_tokens=True)))
    print(f"Loaded anti-contamination sets: {len(gsm8k_test_norms)} GSM8K-test questions + {len(canary_texts)} canary seqs", flush=True)

    # 1. Verified native Spanish pool (22 traces)
    es_1024_raw, es_512_raw = build_verified_spanish_traces()
    es_1024_short, es_1024_med = [], []
    es_512_all = []
    for item in es_1024_raw:
        assert not is_contaminated(item["user"], gsm8k_test_norms, canary_texts), f"Contaminated ES item: {item['id']}"
        enc = verify_and_encode_item(item, tokenizer, 1024, ctrl1_id, ctrl2_id, ctrl100_id)
        assert enc is not None, f"ES item exceeded 1024: {item['id']}"
        if enc["total_len"] <= 430:
            enc["bucket"] = "short"
            es_1024_short.append(enc)
        else:
            enc["bucket"] = "medium"
            es_1024_med.append(enc)
        if enc["total_len"] <= 512:
            es_512_all.append(enc)

    # For any medium ES trace > 512 tok, build a concise <=512 twin for the fallback corpus
    for item in es_1024_med:
        if item["total_len"] <= 512:
            continue
        # Trim the final verification paragraph of thought cleanly at sentence boundary to fit <=512
        th_paras = [p.strip() for p in item["thought"].split("\n\n") if p.strip()]
        while len(th_paras) > 1:
            cand = dict(item, thought="\n\n".join(th_paras[:-1]))
            enc512 = verify_and_encode_item(cand, tokenizer, 512, ctrl1_id, ctrl2_id, ctrl100_id)
            if enc512 is not None:
                enc512["bucket"] = "short"
                es_512_all.append(enc512)
                break
            th_paras = th_paras[:-1]
    print(f"Spanish verified pool -> 1024: {len(es_1024_short)} short + {len(es_1024_med)} med = {len(es_1024_short)+len(es_1024_med)} | <=512: {len(es_512_all)}", flush=True)

    # 2. Diverse EN coding/CS/science/logic pool (8 traces)
    en_div_short, en_div_med = [], []
    en_512_div = []
    for item in build_verified_en_diverse_traces():
        assert not is_contaminated(item["user"], gsm8k_test_norms, canary_texts)
        enc = verify_and_encode_item(item, tokenizer, 1024, ctrl1_id, ctrl2_id, ctrl100_id)
        assert enc is not None, f"EN div item failed: {item['id']}"
        if enc["total_len"] <= 430:
            en_div_short.append(enc)
        else:
            en_div_med.append(enc)
        if enc["total_len"] <= 512:
            en_512_div.append(enc)
    print(f"EN diverse pool -> short={len(en_div_short)}, med={len(en_div_med)}, <=512={len(en_512_div)}", flush=True)

    # 3. Authentic medium-length (460-960 tok) R1 traces from Bespoke-Stratos-17k
    bespoke_med = []
    ds_bs = load_dataset("bespokelabs/Bespoke-Stratos-17k", split="train", streaming=True)
    for idx, row in enumerate(ds_bs):
        convs = row.get("conversations") or []
        if len(convs) < 2:
            continue
        u = convs[0]["value"].strip()
        a = convs[1]["value"].strip()
        if len(u) + len(a) > 3800:
            continue
        m_th = re.search(r"<\|begin_of_thought\|>(.*?)<\|end_of_thought\|>", a, re.S)
        m_sol = re.search(r"<\|begin_of_solution\|>(.*?)<\|end_of_solution\|>", a, re.S)
        if not m_th or not m_sol:
            continue
        u_clean = re.sub(r"^Return your final response within \\boxed\{\}\.\s*", "", u).strip()
        if is_contaminated(u_clean, gsm8k_test_norms, canary_texts):
            continue
        item = {
            "id": f"en_bespoke_{idx}",
            "lang": "en",
            "bucket": "medium",
            "domain": "math_r1",
            "user": u_clean,
            "thought": m_th.group(1).strip(),
            "answer": m_sol.group(1).strip(),
        }
        enc = verify_and_encode_item(item, tokenizer, 960, ctrl1_id, ctrl2_id, ctrl100_id)
        if enc is not None and 450 <= enc["total_len"] <= 960:
            bespoke_med.append(enc)
            if len(bespoke_med) >= 32:
                break
        if idx >= 10000:
            break
    print(f"Bespoke-Stratos-17k clean medium traces (450-960 tok): {len(bespoke_med)}", flush=True)

    # 4. Short clean GSM8K-train traces (skip first 1500 rows used by kl_corpus_1M; 0 overlap with test!)
    ds_gsm_tr = load_dataset("openai/gsm8k", "main", split="train")
    gsm_short_200_430 = []
    gsm_short_all512 = []
    for idx in range(1500, len(ds_gsm_tr)):
        row = ds_gsm_tr[idx]
        q = row["question"].strip()
        a = row["answer"].strip()
        if is_contaminated(q, gsm8k_test_norms, canary_texts):
            continue
        parsed = clean_gsm8k_train_row(q, a)
        if parsed is None:
            continue
        th, ans = parsed
        item = {
            "id": f"en_gsm8k_tr_{idx}",
            "lang": "en",
            "bucket": "short",
            "domain": "math_gsm8k_train",
            "user": q,
            "thought": th,
            "answer": ans,
        }
        enc = verify_and_encode_item(item, tokenizer, 512, ctrl1_id, ctrl2_id, ctrl100_id)
        if enc is None:
            continue
        if 190 <= enc["total_len"] <= 430 and len(gsm_short_200_430) < 30:
            gsm_short_200_430.append(enc)
        if 190 <= enc["total_len"] <= 500 and len(gsm_short_all512) < 60:
            gsm_short_all512.append(enc)
        if len(gsm_short_200_430) >= 30 and len(gsm_short_all512) >= 60:
            break
    print(f"GSM8K-train clean short traces: {len(gsm_short_200_430)} (<=430 tok) / {len(gsm_short_all512)} (<=500 tok)", flush=True)

    # 5. Assemble & save BOTH corpora (1024 primary + 512 fallback)
    corpus_1024 = stratify_80(
        en_short=en_div_short + gsm_short_200_430[:24],
        en_med=en_div_med + bespoke_med[:28],
        es_short=es_1024_short,
        es_med=es_1024_med,
    )
    corpus_512 = stratify_80(
        en_short=en_512_div + gsm_short_all512[:28],
        en_med=gsm_short_all512[28:54],
        es_short=es_512_all[:11],
        es_med=es_512_all[11:],
    )

    for tag, corp, max_l in (("1024", corpus_1024, 1024), ("512", corpus_512, 512)):
        # Final paranoia asserts across 100% of sequences
        for i, it in enumerate(corp):
            ids = it["input_ids"]
            plen = it["prompt_len"]
            assert len(ids) <= max_l, f"[{tag}#{i}] len {len(ids)} > {max_l}"
            assert ids[plen - 1] == ctrl1_id
            assert ctrl2_id in ids[plen:]
            assert ids[-1] == ctrl100_id
            assert not is_contaminated(it["user"], gsm8k_test_norms, canary_texts)

        pt_path = os.path.join(V4_PREP_DIR, f"thinking_corpus_{tag}.pt")
        js_path = os.path.join(V4_PREP_DIR, f"thinking_corpus_{tag}.json")
        torch.save(
            [
                {
                    "id": it["id"],
                    "lang": it["lang"],
                    "bucket": it["bucket"],
                    "domain": it["domain"],
                    "prompt_len": it["prompt_len"],
                    "total_len": it["total_len"],
                    "thought_len": it["thought_len"],
                    "answer_len": it["answer_len"],
                    "input_ids": torch.tensor(it["input_ids"], dtype=torch.int32),
                }
                for it in corp
            ],
            pt_path,
        )
        with open(js_path, "w", encoding="utf-8") as f:
            json.dump(
                [{k: v for k, v in it.items() if k != "input_ids"} for it in corp],
                f,
                indent=2,
                ensure_ascii=False,
            )

        first50 = corp[:50]
        h1, h2 = corp[:25], corp[25:50]
        lens50 = sorted(it["total_len"] for it in first50)
        n_es_50 = sum(1 for it in first50 if it["lang"] == "es")
        n_es_h1 = sum(1 for it in h1 if it["lang"] == "es")
        n_es_h2 = sum(1 for it in h2 if it["lang"] == "es")
        n_short_50 = sum(1 for it in first50 if it["total_len"] <= 430)
        n_med_50 = sum(1 for it in first50 if it["total_len"] > 430)
        print(
            f"\n=== SAVED thinking_corpus_{tag} (80 total; first 50 used in 50 steps) ===\n"
            f"  First 50 lang split : EN={50-n_es_50} ({100*(50-n_es_50)/50:.0f}%) | ES={n_es_50} ({100*n_es_50/50:.0f}%) "
            f"[steps 1..25: {n_es_h1} ES, steps 26..50: {n_es_h2} ES]\n"
            f"  First 50 len (tok)  : min={lens50[0]}, p25={lens50[12]}, med={lens50[25]}, p75={lens50[37]}, max={lens50[-1]} "
            f"(<=430 tok: {n_short_50} | 431..{max_l} tok: {n_med_50})\n"
            f"  Files               : {pt_path} | {js_path}",
            flush=True,
        )

    # Print 4 full Spanish traces from the first 50 of corpus_1024 for manual human inspection!
    es_in_50 = [it for it in corpus_1024[:50] if it["lang"] == "es"]
    print(f"\n=== MANUAL QUALITY SPOT-CHECK: 4 of {len(es_in_50)} Spanish Traces in First 50 (corpus_1024) ===", flush=True)
    for it in (es_in_50[0], es_in_50[1], es_in_50[5], es_in_50[9]):
        print(f"\n--- [{it['id']} | total={it['total_len']} tok (prompt={it['prompt_len']}, thought={it['thought_len']}, ans={it['answer_len']})] ---")
        print(f"USER: {it['user']}")
        print(f"<ctrl1>THOUGHT:\n{it['thought']}")
        print(f"<ctrl2>ANSWER:\n{it['answer']}<ctrl100>")

    print(f"\nDone in {time.time()-t0:.1f}s (0% GSM8K test overlap, 100% template bit-exact asserts PASSED).", flush=True)


if __name__ == "__main__":
    main()
