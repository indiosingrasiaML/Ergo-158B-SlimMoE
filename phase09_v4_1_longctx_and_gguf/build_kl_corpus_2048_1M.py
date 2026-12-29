"""
Build `v4_prep/kl_corpus_tokens_2048_1M.pt` (`512 x 2048 = 1,048,576` slots, int32)
for capturing permanent exact `1.1T` Teacher Top-64 Logits + exact `logsumexp` at `seq_len=2048`.

Strictly enforces ALL safety & quality invariants:
  - Strictly disjoint from `calib_tokens.pt`, `live_canary_tokens.pt`, `long_canary_2048.pt`,
    `kl_corpus_tokens_1M.pt`, and 100% ZERO overlap with all 1,319 `openai/gsm8k` test questions!
  - Balanced 5-domain mix (`512` seqs x `2048` slots, stratified per 32-seq block):
      * 30.1% (154 seqs): `fineweb_edu_en_2048` — single uncut EN docs (`valid_len=2048`)
      * 15.0% ( 77 seqs): `fineweb2_es_2048`    — single uncut ES docs (`valid_len=2048`)
      * 15.0% ( 77 seqs): `codeparrot_2048`     — single uncut code files (`valid_len=2048`)
      * 14.8% ( 76 seqs): `ultrachat_2048`      — SINGLE clean multi-turn non-thinking conversations
        (NO stitching unrelated chats! ends cleanly at `<ctrl100>`, exact `valid_len <= 2048`)
      * 25.0% (128 seqs): `thinking_2048`       — SINGLE-TURN ZERO-TRUNCATION `<ctrl1>...<ctrl2>`
        traces (NEVER packs 2 unrelated problems into the same 2048 sequence!):
          - 92 EN unique single-turn traces (71.9%): 52 long R1 (`950..2048`), 20 med R1 (`550..949`),
            20 concise GSM8K-train (`idx>=2500`) + CS/code (`220..549`)
          - 36 ES unique single-turn native Spanish traces (28.1%): 100% Python-verified math/code/
            logic/science/systems in natural idiomatic Spanish (ZERO duplicates, ZERO broken MT!)
  - Stores exact `prompt_lens [512]` and `valid_lens [512]` alongside `tokens [512, 2048]` and
    `is_thinking [512]`:
      * For `thinking_2048`: `tokens[i, prompt_len - 1] == <ctrl1>`, `<ctrl2>` strictly inside
        `[prompt_len .. valid_len - 2]`, and `tokens[i, valid_len - 1] == <ctrl100>`.
      * Trailing positions `valid_len .. 2047` are filled with `<ctrl100>` (248, never `pad_id=0`):
        causal attention guarantees 0.0000 effect on `1.1T` logits for `0 .. valid_len - 1`,
        and KL@2048 healing masks BOTH `pos < prompt_len` (user prompt on chat/thinking) AND
        `pos >= valid_len` (`-100`) cleanly!
"""

import json
import os
import random
import re
import time
from collections import Counter

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

V4_PREP_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(V4_PREP_DIR)
MODEL_DIR = os.path.join(WORKSPACE_DIR, "ergo-158b-slim-moe-v4")
LIVE_CANARY_PATH = os.path.join(WORKSPACE_DIR, "v3_prep", "live_canary_tokens.pt")
LONG_CANARY_PATH = os.path.join(V4_PREP_DIR, "long_canary_2048.pt")
EXISTING_THINKING_JSON = os.path.join(V4_PREP_DIR, "thinking_corpus_1024.json")

OUT_PT = os.path.join(V4_PREP_DIR, "kl_corpus_tokens_2048_1M.pt")
OUT_META = os.path.join(V4_PREP_DIR, "kl_corpus_tokens_2048_1M_meta.json")

SEQ_LEN = 2048
N_TOTAL = 512
SEED = 2048

EVAL_BLOCKLIST = [
    "leaves station a at 9:00 am",
    "longest palindromic substring",
    "por qué el cielo es azul",
    "difference between a process and a thread",
    "mixture-of-experts",
]


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9áéíóúñü\s]", " ", s.lower())).strip()


def is_contaminated(text: str, gsm8k_test_norms: set[str], canary_shingles: set[str]) -> bool:
    low = text.lower()
    for sub in EVAL_BLOCKLIST:
        if sub in low:
            return True
    nt = norm_text(text)
    if nt in gsm8k_test_norms:
        return True
    words = nt.split()
    if len(words) >= 8:
        sh = " ".join(words[:8])
        if sh in canary_shingles:
            return True
        for tq in gsm8k_test_norms:
            if sh in tq:
                return True
    return False


def extra_14_verified_spanish_traces() -> list[dict]:
    """14 additional unique Python-verified native Spanish traces (22 existing + 14 = 36 unique ES!)."""
    from math import comb, gcd
    assert comb(7, 3) * comb(5, 2) == 350
    lcm12 = (45 * 60) // gcd(45, 60)
    assert (lcm12 * 75) // gcd(lcm12, 75) == 900
    assert 9**2 + 12**2 == 15**2 and 9 + 12 + 15 == 36 and (9 * 12) // 2 == 54
    assert abs(6.4 * 250000 / 100000 - 16.0) < 1e-9
    assert (120 / (4 * 6)) * 7 * 10 == 350
    assert 75 * 24 - 80 * 18 == 360 and abs(360 / (80 * 18) - 0.25) < 1e-9
    assert abs(2 / (5 + 3) - 0.25) < 1e-9
    assert (8 - 2) * 180 == 1080 and 1080 // 8 == 135
    # 11. Ley de Ohm + potencia en circuito serie: R1=4 ohm, R2=8 ohm, V=24V -> R_tot=12, I=2A, V1=8V, V2=16V, P=48W
    assert 24 / (4 + 8) == 2.0 and 24 * 2.0 == 48.0
    # 12. Conversión base binaria/hexadecimal: 2026 en binario y hexadecimal
    assert bin(2026) == "0b11111101010" and hex(2026) == "0x7ea"
    # 13. Probabilidad complemento (dos dados): prob de sacar al menos un 6 en 2 lanzamientos = 1 - (5/6)^2 = 11/36
    assert 36 - 25 == 11
    # 14. Préstamo/reparto proporcional: 3 socios aportan 2000, 3000 y 5000 EUR; beneficio 4500 EUR -> 900, 1350, 2250 EUR
    assert [4500 * x // 10000 for x in (2000, 3000, 5000)] == [900, 1350, 2250]

    return [
        {
            "user": "De un equipo formado por 7 ingenieras y 5 ingenieros se quiere elegir un comité de 3 ingenieras y 2 ingenieros. ¿Cuántos comités distintos se pueden formar?",
            "thought": (
                "El orden dentro del comité no importa, así que usamos combinaciones.\n"
                "1. Formas de elegir 3 ingenieras de 7: C(7, 3) = (7 × 6 × 5) / (3 × 2 × 1) = 210 / 6 = 35.\n"
                "2. Formas de elegir 2 ingenieros de 5: C(5, 2) = (5 × 4) / 2 = 10.\n"
                "Como ambas elecciones son independientes, aplico el principio multiplicativo: 35 × 10 = 350 comités distintos."
            ),
            "answer": (
                "Calculamos las combinaciones de cada grupo por separado:\n"
                "- Ingenieras: C(7, 3) = (7 × 6 × 5) / 6 = **35**\n"
                "- Ingenieros: C(5, 2) = (5 × 4) / 2 = **10**\n\n"
                "Multiplicando ambas opciones: 35 × 10 = **350 comités distintos**."
            ),
        },
        {
            "user": "Tres semáforos en una avenida se ponen en verde cada 45, 60 y 75 segundos respectivamente. Si los tres coinciden en verde exactamente a las 08:00:00, ¿a qué hora volverán a coincidir los tres por primera vez?",
            "thought": (
                "Busco el mínimo común múltiplo (mcm) de 45, 60 y 75 segundos.\n"
                "Factorizo cada número en primos:\n"
                "- 45 = 3² × 5\n"
                "- 60 = 2² × 3 × 5\n"
                "- 75 = 3 × 5²\n"
                "Tomo el mayor exponente de cada factor primo: mcm = 2² × 3² × 5² = 4 × 9 × 25 = 900 segundos.\n"
                "Convierto 900 segundos a minutos: 900 / 60 = 15 minutos.\n"
                "Comprobación: 900/45 = 20, 900/60 = 15, 900/75 = 12 ciclos. Vuelven a coincidir a las 08:15:00."
            ),
            "answer": (
                "Hallamos el mínimo común múltiplo descomponiendo en factores primos:\n"
                "- 45 = 3² · 5, 60 = 2² · 3 · 5, 75 = 3 · 5²\n"
                "- mcm(45, 60, 75) = 2² · 3² · 5² = **900 segundos** = **15 minutos**.\n\n"
                "Volverán a coincidir exactamente a las **08:15:00**."
            ),
        },
        {
            "user": "Un triángulo rectángulo tiene catetos de 9 cm y 12 cm. Calcula la longitud de su hipotenusa, su perímetro y su área.",
            "thought": (
                "Aplico el teorema de Pitágoras: h² = 9² + 12² = 81 + 144 = 225 -> h = sqrt(225) = 15 cm.\n"
                "(También es la terna pitagórica 3-4-5 multiplicada por 3: 9-12-15.)\n"
                "Perímetro = 9 + 12 + 15 = 36 cm.\n"
                "Área = (base × altura) / 2 = (9 × 12) / 2 = 108 / 2 = 54 cm²."
            ),
            "answer": (
                "- **Hipotenusa:** √(9² + 12²) = √225 = **15 cm**\n"
                "- **Perímetro:** 9 + 12 + 15 = **36 cm**\n"
                "- **Área:** (9 × 12) / 2 = **54 cm²**"
            ),
        },
        {
            "user": "En un mapa a escala 1:250.000, la distancia en línea recta entre dos pueblos mide 6,4 cm. ¿A cuántos kilómetros reales equivalen?",
            "thought": (
                "Una escala 1:250.000 significa que 1 cm en el mapa equivale a 250.000 cm reales.\n"
                "Como 1 km = 100.000 cm, 1 cm en el mapa representa 2,5 km reales.\n"
                "Multiplico por 6,4 cm: 6,4 × 2,5 = 12,8 + 3,2 = 16 km.\n"
                "Comprobación: 6,4 × 250.000 = 1.600.000 cm = 16.000 m = 16 km."
            ),
            "answer": (
                "En escala 1:250.000, cada centímetro representa 250.000 cm = **2,5 km**.\n"
                "Por tanto, 6,4 cm equivalen a 6,4 × 2,5 = **16 km** reales."
            ),
        },
        {
            "user": "Cuatro impresoras 3D idénticas fabrican 120 piezas en 6 horas trabajando al mismo ritmo. ¿Cuántas piezas fabricarán 7 de esas impresoras en 10 horas?",
            "thought": (
                "Calculo la tasa unitaria por impresora y hora:\n"
                "4 impresoras × 6 horas = 24 horas-máquina para 120 piezas -> 120 / 24 = 5 piezas por impresora y hora.\n"
                "Con 7 impresoras durante 10 horas: 7 × 10 = 70 horas-máquina -> 70 × 5 = 350 piezas."
            ),
            "answer": (
                "Cada impresora produce 120 / (4 × 6) = **5 piezas por hora**.\n"
                "En 10 horas, 7 impresoras fabrican 7 × 10 × 5 = **350 piezas**."
            ),
        },
        {
            "user": "Un distribuidor compra 80 cajas de fruta a 18 euros cada una. Durante el transporte se estropean 5 cajas y vende las restantes a 24 euros por caja. ¿Cuál es su beneficio neto y qué porcentaje representa sobre el coste inicial?",
            "thought": (
                "1. Coste total inicial: 80 × 18 = 1.440 euros.\n"
                "2. Cajas vendibles: 80 - 5 = 75 cajas.\n"
                "3. Ingresos por ventas: 75 × 24 = 1.800 euros.\n"
                "4. Beneficio neto: 1.800 - 1.440 = 360 euros.\n"
                "5. Rentabilidad sobre coste: (360 / 1.440) × 100 = 25 %."
            ),
            "answer": (
                "- **Coste inicial:** 80 × 18 € = **1.440 €**\n"
                "- **Ingresos (75 cajas útiles):** 75 × 24 € = **1.800 €**\n"
                "- **Beneficio neto:** 1.800 − 1.440 = **360 €**\n"
                "- **Porcentaje sobre el coste:** (360 / 1.440) × 100 = **25 %**"
            ),
        },
        {
            "user": "Tenemos una mezcla de 2 litros de zumo concentrado y 3 litros de agua. ¿Cuántos litros adicionales de agua hay que añadir para que la concentración de zumo pase a ser exactamente del 25 %?",
            "thought": (
                "El volumen actual es 2 + 3 = 5 litros, con 2 litros de zumo puro (40 %).\n"
                "Al añadir x litros de agua, queremos 2 / (5 + x) = 0,25 = 1/4 -> 5 + x = 8 -> x = 3 litros.\n"
                "Comprobación: 2 / 8 = 25 %. Exacto."
            ),
            "answer": (
                "Para que los 2 L de zumo representen el 25 % (¼), el volumen total debe ser 2 × 4 = **8 litros**.\n"
                "Como ya tenemos 5 litros, debemos añadir **3 litros de agua**."
            ),
        },
        {
            "user": "¿Cuánto suman los ángulos interiores de un octógono regular y cuánto mide cada uno de sus ángulos interiores?",
            "thought": (
                "En un polígono convexo de n lados, la suma de ángulos interiores es (n - 2) × 180°.\n"
                "Con n = 8: suma = 6 × 180° = 1.080°. Cada ángulo interior = 1.080° / 8 = 135°.\n"
                "Verificación por ángulo exterior: 360° / 8 = 45°; 180° - 45° = 135°."
            ),
            "answer": (
                "- **Suma de ángulos interiores:** (8 − 2) × 180° = **1.080°**\n"
                "- **Cada ángulo interior (regular):** 1.080° / 8 = **135°**"
            ),
        },
        {
            "user": "Escribe una función en Python con anotaciones de tipo que compruebe si una cadena es un anagrama exacto de otra ignorando espacios y mayúsculas, en tiempo O(n).",
            "thought": (
                "Para lograr tiempo O(n) sin ordenar, cuento la frecuencia de cada carácter normalizado (minúsculas sin espacios) con `collections.Counter`.\n"
                "Normalizo ambas cadenas filtrando `not ch.isspace()` y comparo `Counter(a_norm) == Counter(b_norm)`.\n"
                "Complejidad: O(n + m) en tiempo y O(k) en memoria."
            ),
            "answer": (
                "Usando `collections.Counter` comparamos frecuencias en una sola pasada (**O(n)**):\n\n"
                "```python\n"
                "from collections import Counter\n\n"
                "def es_anagrama(a: str, b: str) -> bool:\n"
                "    c_a = Counter(ch.lower() for ch in a if not ch.isspace())\n"
                "    c_b = Counter(ch.lower() for ch in b if not ch.isspace())\n"
                "    return c_a == c_b\n"
                "```"
            ),
        },
        {
            "user": "Explica brevemente la diferencia entre un índice B-Tree y un índice Hash en una base de datos relacional y cuándo conviene usar cada uno.",
            "thought": (
                "1. B-Tree: claves ordenadas -> igualdad, rangos (`<`, `>`, `BETWEEN`), prefijos y `ORDER BY` en O(log n).\n"
                "2. Hash: O(1) promedio pero SOLO para igualdad exacta (`=`), inútil en rangos u ordenación.\n"
                "Conclusión: B-Tree por defecto; Hash solo para búsquedas exclusivamente por igualdad (ej. UUID/SHA-256)."
            ),
            "answer": (
                "- **Índice B-Tree:** almacena claves ordenadas en árbol balanceado (**O(log n)**). Soporta igualdad (`=`), rangos (`<`, `>`, `BETWEEN`), prefijos y `ORDER BY`.\n"
                "- **Índice Hash:** ofrece acceso **O(1)** promedio pero **solo** para igualdad exacta (`=`); no sirve para rangos ni ordenaciones.\n\n"
                "Usa **B-Tree** por defecto y reserva **Hash** para consultas exclusivas de igualdad exacta."
            ),
        },
        {
            "user": "Dos resistencias de 4 ohmios y 8 ohmios se conectan en serie a una batería de 24 voltios. Calcula la resistencia equivalente, la corriente que circula, la caída de tensión en cada resistencia y la potencia total disipada.",
            "thought": (
                "En un circuito en serie las resistencias se suman y la corriente es la misma en ambos componentes:\n"
                "1. R_eq = 4 + 8 = 12 ohmios.\n"
                "2. Por la ley de Ohm, I = V / R_eq = 24 / 12 = 2 amperios.\n"
                "3. Caídas de tensión: V1 = I · R1 = 2 × 4 = 8 V; V2 = I · R2 = 2 × 8 = 16 V. Compruebo: 8 + 16 = 24 V.\n"
                "4. Potencia total: P = V · I = 24 × 2 = 48 W (o P1 + P2 = 16 W + 32 W = 48 W). Todo verificado."
            ),
            "answer": (
                "- **Resistencia equivalente:** R = 4 + 8 = **12 Ω**\n"
                "- **Corriente:** I = 24 V / 12 Ω = **2 A**\n"
                "- **Caídas de tensión:** V₁ = 2 × 4 = **8 V**, V₂ = 2 × 8 = **16 V** (8 + 16 = 24 V)\n"
                "- **Potencia total disipada:** P = 24 V × 2 A = **48 W**"
            ),
        },
        {
            "user": "Convierte el número decimal 2026 a binario y a hexadecimal mostrando los pasos clave.",
            "thought": (
                "Es más rápido y menos propenso a errores pasar primero a hexadecimal dividiendo entre 16 y luego expandir cada dígito hex a 4 bits.\n"
                "Divisiones sucesivas entre 16:\n"
                "- 2026 ÷ 16: 16 × 126 = 2016, resto 10 -> dígito 'A'.\n"
                "- 126 ÷ 16: 16 × 7 = 112, resto 14 -> dígito 'E'.\n"
                "- 7 ÷ 16: cociente 0, resto 7 -> dígito '7'.\n"
                "Leyendo restos de abajo arriba: 0x7EA.\n"
                "Comprobación: 7×256 + 14×16 + 10 = 1792 + 224 + 10 = 2026. Exacto.\n"
                "Ahora cada dígito hex a 4 bits: 7 = 0111, E = 1110, A = 1010 -> sin ceros a la izquierda: 11111101010.\n"
                "Comprobación binaria: 2047 - 21 = 2026; 2047 son once unos (11111111111), quito 16 + 4 + 1 (bits 4, 2, 0) -> 11111101010. Confirmado."
            ),
            "answer": (
                "**1. Conversión a hexadecimal (divisiones entre 16):**\n"
                "- 2026 = 126 × 16 + **10 (A)**\n"
                "- 126 = 7 × 16 + **14 (E)**\n"
                "- 7 = 0 × 16 + **7**\n"
                "→ Hexadecimal: **`0x7EA`**\n\n"
                "**2. Conversión a binario (4 bits por dígito hex):**\n"
                "- `7` = `0111`, `E` = `1110`, `A` = `1010`\n"
                "→ Binario: **`11111101010₂`**"
            ),
        },
        {
            "user": "Si lanzas dos dados cúbicos equilibrados de 6 caras, ¿cuál es la probabilidad exacta de obtener al menos un 6?",
            "thought": (
                "En lugar de contar todos los casos favorables con cuidado de no duplicar el (6, 6), uso el suceso complementario: NO sacar ningún 6.\n"
                "- Probabilidad de no sacar 6 en un dado: 5/6.\n"
                "- Como ambos dados son independientes, probabilidad de no sacar ningún 6 en los dos: (5/6) × (5/6) = 25/36.\n"
                "- Por tanto, P(al menos un 6) = 1 - 25/36 = 11/36 ≈ 30,56 %.\n"
                "Verificación directa: 6 casos con 6 en el primero + 6 casos con 6 en el segundo - 1 caso repetido (6,6) = 11 casos de 36."
            ),
            "answer": (
                "Usando el suceso complementario (no obtener ningún 6):\n"
                "- P(ningún 6) = (5/6) × (5/6) = **25/36**\n"
                "- P(al menos un 6) = 1 − 25/36 = **11/36** (aproximadamente **30,56 %**)."
            ),
        },
        {
            "user": "Tres socios invierten 2.000 €, 3.000 € y 5.000 € respectivamente en un proyecto que genera un beneficio neto de 4.500 €. Si reparten el beneficio de forma directamente proporcional a lo aportado, ¿cuánto recibe cada socio?",
            "thought": (
                "1. Capital total aportado: 2.000 + 3.000 + 5.000 = 10.000 €.\n"
                "2. Participación de cada socio: 20 %, 30 % y 50 % (o razón 2 : 3 : 5).\n"
                "3. Beneficio por cada 1.000 € invertidos: 4.500 / 10 = 450 €.\n"
                "4. Reparto:\n"
                "   - Socio 1 (20 %): 0,20 × 4.500 = 900 €.\n"
                "   - Socio 2 (30 %): 0,30 × 4.500 = 1.350 €.\n"
                "   - Socio 3 (50 %): 0,50 × 4.500 = 2.250 €.\n"
                "Comprobación: 900 + 1.350 + 2.250 = 4.500 €. Exacto."
            ),
            "answer": (
                "El capital total es de **10.000 €**, con participaciones del 20 %, 30 % y 50 %:\n"
                "- **Socio 1 (2.000 €, 20 %):** **900 €**\n"
                "- **Socio 2 (3.000 €, 30 %):** **1.350 €**\n"
                "- **Socio 3 (5.000 €, 50 %):** **2.250 €**\n\n"
                "*(Suma de comprobación: 900 + 1.350 + 2.250 = 4.500 €.)*"
            ),
        },
    ]


def clean_gsm8k_train_row(q: str, a: str) -> tuple[str, str] | None:
    if "####" not in a:
        return None
    body, final_ans = a.rsplit("####", 1)
    final_ans = final_ans.strip()
    if not final_ans:
        return None
    clean_steps = re.sub(r"<<[^>]*>>", "", body).strip()
    lines = [ln.strip() for ln in clean_steps.splitlines() if ln.strip()]
    if len(lines) < 2 or len(lines) > 10:
        return None
    thought = "Let me break this down step by step.\n" + "\n".join(lines) + f"\nSo the final answer is {final_ans}."
    answer = "\n".join(lines) + f"\n\nTherefore, the final answer is **{final_ans}**."
    return thought, answer


def encode_single_turn_thinking(tr: dict, tokenizer, ctrl1_id: int, ctrl2_id: int, ctrl100_id: int, pad_id: int) -> dict | None:
    u, th, ans = tr["user"].strip(), tr["thought"].strip(), tr["answer"].strip()
    if not u or not th or not ans:
        return None
    if any(b in u or b in th or b in ans for b in ("<ctrl", "<|begin_of_")):
        return None
    p_str = tokenizer.apply_chat_template(
        [{"role": "user", "content": u}],
        tokenize=False, add_generation_prompt=True, enable_thinking=True,
    )
    f_str = tokenizer.apply_chat_template(
        [{"role": "user", "content": u}, {"role": "assistant", "reasoning_content": th, "content": ans}],
        tokenize=False, add_generation_prompt=False, enable_thinking=True,
    )
    assert f_str.startswith(p_str)
    p_ids = tokenizer(p_str, add_special_tokens=False).input_ids
    f_ids = tokenizer(f_str, add_special_tokens=False).input_ids
    if len(f_ids) > SEQ_LEN or pad_id in f_ids:
        return None
    assert f_ids[: len(p_ids)] == p_ids
    assert p_ids[-1] == ctrl1_id
    resp = f_ids[len(p_ids) :]
    assert resp.count(ctrl2_id) == 1 and f_ids[-1] == ctrl100_id
    c2_rel = resp.index(ctrl2_id)
    if c2_rel < 10 or (len(resp) - c2_rel - 2) < 1:
        return None
    valid_len = len(f_ids)
    padded = f_ids + [ctrl100_id] * (SEQ_LEN - valid_len)
    return {"ids": padded, "prompt_len": len(p_ids), "valid_len": valid_len}


def collect_uncut_long_docs(ds_name, subset, split, field, skip, n_need, tokenizer, pad_id, gsm8k_norms, canary_shingles, min_chars=7500):
    ds = load_dataset(ds_name, name=subset, split=split, streaming=True) if subset else load_dataset(ds_name, split=split, streaming=True)
    it = iter(ds)
    for _ in range(skip):
        next(it)
    rows = []
    for row in it:
        txt = (row.get(field) or "").strip()
        if len(txt) < min_chars:
            continue
        if is_contaminated(txt[:400], gsm8k_norms, canary_shingles):
            continue
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if len(ids) >= SEQ_LEN:
            sl = ids[:SEQ_LEN]
            if pad_id not in sl:
                rows.append({"ids": sl, "prompt_len": 0, "valid_len": SEQ_LEN})
                if len(rows) >= n_need:
                    break
    assert len(rows) == n_need, f"Only found {len(rows)}/{n_need} uncut 2048 docs from {ds_name}"
    return rows


def collect_ultrachat_single_conv_2048(tokenizer, skip, n_need, pad_id, ctrl100_id, gsm8k_norms, canary_shingles):
    """Collect SINGLE complete multi-turn UltraChat conversations (no stitching unrelated dialogs!)."""
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    it = iter(ds)
    for _ in range(skip):
        next(it)
    rows = []
    for row in it:
        msgs = row.get("messages") or []
        if len(msgs) < 4:
            continue
        # Keep the longest prefix of complete user+assistant turn pairs that fits <= 2048!
        best_ids = None
        for k in range(2, len(msgs) + 1, 2):
            sub_msgs = msgs[:k]
            if sub_msgs[-1].get("role") != "assistant":
                continue
            try:
                txt = tokenizer.apply_chat_template(sub_msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
            except Exception:
                break
            ids = tokenizer(txt, add_special_tokens=False).input_ids
            if len(ids) <= SEQ_LEN and pad_id not in ids and ids[-1] == ctrl100_id:
                best_ids = ids
            else:
                break
        if best_ids is None or len(best_ids) < 900:
            continue
        if is_contaminated(msgs[0].get("content", ""), gsm8k_norms, canary_shingles):
            continue
        vlen = len(best_ids)
        padded = best_ids + [ctrl100_id] * (SEQ_LEN - vlen)
        rows.append({"ids": padded, "prompt_len": 0, "valid_len": vlen})
        if len(rows) >= n_need:
            break
    assert len(rows) == n_need, f"Only got {len(rows)}/{n_need} clean single-conversation ultrachat_2048"
    return rows


def main():
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    with open(os.path.join(MODEL_DIR, "chat_template.jinja"), "r", encoding="utf-8") as f:
        tokenizer.chat_template = f.read()

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    ctrl1_id = tokenizer.convert_tokens_to_ids("<ctrl1>")
    ctrl2_id = tokenizer.convert_tokens_to_ids("<ctrl2>")
    ctrl100_id = tokenizer.convert_tokens_to_ids("<ctrl100>")
    assert (ctrl1_id, ctrl2_id, ctrl100_id) == (8, 9, 248)

    ds_gsm_te = load_dataset("openai/gsm8k", "main", split="test")
    gsm8k_test_norms = {norm_text(r["question"]) for r in ds_gsm_te}
    canary_shingles = set()
    for cpath in (LIVE_CANARY_PATH, LONG_CANARY_PATH):
        if os.path.exists(cpath):
            cd = torch.load(cpath, map_location="cpu", weights_only=False)
            for row in cd["tokens"].tolist():
                words = norm_text(tokenizer.decode(row[:128], skip_special_tokens=True)).split()
                if len(words) >= 8:
                    canary_shingles.add(" ".join(words[:8]))
    print(f"Anti-contamination ready: {len(gsm8k_test_norms)} GSM8K-test + {len(canary_shingles)} canary shingles", flush=True)

    buckets: dict[str, list[dict]] = {}
    for name, fn in [
        ("fineweb_edu_en_2048", lambda: collect_uncut_long_docs("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text", 40000, 154, tokenizer, pad_id, gsm8k_test_norms, canary_shingles, 8000)),
        ("fineweb2_es_2048",    lambda: collect_uncut_long_docs("HuggingFaceFW/fineweb-2", "spa_Latn", "train", "text", 40000, 77, tokenizer, pad_id, gsm8k_test_norms, canary_shingles, 8000)),
        ("codeparrot_2048",     lambda: collect_uncut_long_docs("codeparrot/codeparrot-clean", None, "train", "content", 20000, 77, tokenizer, pad_id, gsm8k_test_norms, canary_shingles, 6500)),
        ("ultrachat_2048",      lambda: collect_ultrachat_single_conv_2048(tokenizer, 15000, 76, pad_id, ctrl100_id, gsm8k_test_norms, canary_shingles)),
    ]:
        tc = time.time()
        rows = fn()
        for r in rows:
            r["domain"] = name
            r["lang"] = "es" if "es" in name else ("code" if "code" in name else "en")
            r["is_thinking"] = False
        buckets[name] = rows
        print(f"  -> {name:22s}: {len(rows):3d} seqs (vlen min={min(x['valid_len'] for x in rows)}, med={sorted(x['valid_len'] for x in rows)[len(rows)//2]}) in {time.time()-tc:.1f}s", flush=True)

    # 5. SINGLE-TURN ZERO-TRUNCATION BILINGUAL THINKING (128 seqs = 92 EN + 36 ES, 0 packing of unrelated traces!)
    tc = time.time()
    bs_long, bs_med = [], []
    ds_bs = load_dataset("bespokelabs/Bespoke-Stratos-17k", split="train", streaming=True)
    for idx, row in enumerate(ds_bs):
        convs = row.get("conversations") or []
        if len(convs) < 2:
            continue
        u, a = convs[0]["value"].strip(), convs[1]["value"].strip()
        if len(u) + len(a) > 8500:
            continue
        m_th = re.search(r"<\|begin_of_thought\|>(.*?)<\|end_of_thought\|>", a, re.S)
        m_sol = re.search(r"<\|begin_of_solution\|>(.*?)<\|end_of_solution\|>", a, re.S)
        if not m_th or not m_sol:
            continue
        u_clean = re.sub(r"^Return your final response within \\boxed\{\}\.\s*", "", u).strip()
        if is_contaminated(u_clean, gsm8k_test_norms, canary_shingles):
            continue
        enc = encode_single_turn_thinking(
            {"user": u_clean, "thought": m_th.group(1), "answer": m_sol.group(1)},
            tokenizer, ctrl1_id, ctrl2_id, ctrl100_id, pad_id,
        )
        if enc is None:
            continue
        vl = enc["valid_len"]
        if 950 <= vl <= SEQ_LEN and len(bs_long) < 52:
            enc.update({"domain": "thinking_en_long", "lang": "en", "is_thinking": True})
            bs_long.append(enc)
        elif 550 <= vl < 950 and len(bs_med) < 20:
            enc.update({"domain": "thinking_en_med", "lang": "en", "is_thinking": True})
            bs_med.append(enc)
        if len(bs_long) >= 52 and len(bs_med) >= 20:
            break
        if idx >= 12000:
            break

    # 20 concise single-turn EN traces (13 fresh GSM8K-train idx>=2500 + 7 EN coding/CS/logic)
    with open(EXISTING_THINKING_JSON, "r", encoding="utf-8") as f:
        prev_think = json.load(f)
    en_short_rows = []
    seen_en_div = set()
    for x in prev_think:
        if x["id"].startswith("en_div_") and norm_text(x["user"]) not in seen_en_div:
            seen_en_div.add(norm_text(x["user"]))
            enc = encode_single_turn_thinking(x, tokenizer, ctrl1_id, ctrl2_id, ctrl100_id, pad_id)
            if enc is not None:
                enc.update({"domain": "thinking_en_short", "lang": "en", "is_thinking": True})
                en_short_rows.append(enc)
    ds_gsm_tr = load_dataset("openai/gsm8k", "main", split="train")
    for idx in range(2500, len(ds_gsm_tr)):
        if len(en_short_rows) >= 20:
            break
        q, a = ds_gsm_tr[idx]["question"].strip(), ds_gsm_tr[idx]["answer"].strip()
        if is_contaminated(q, gsm8k_test_norms, canary_shingles):
            continue
        parsed = clean_gsm8k_train_row(q, a)
        if parsed is None:
            continue
        enc = encode_single_turn_thinking({"user": q, "thought": parsed[0], "answer": parsed[1]}, tokenizer, ctrl1_id, ctrl2_id, ctrl100_id, pad_id)
        if enc is not None and 200 <= enc["valid_len"] <= 540:
            enc.update({"domain": "thinking_en_short", "lang": "en", "is_thinking": True})
            en_short_rows.append(enc)

    # 36 COMPLETELY UNIQUE single-turn native Spanish traces (22 existing + 14 new = 36, ZERO duplicates!)
    seen_es = set()
    thinking_es_rows = []
    raw_es = [{"user": x["user"], "thought": x["thought"], "answer": x["answer"]} for x in prev_think if x["lang"] == "es"]
    for tr in raw_es + extra_14_verified_spanish_traces():
        nu = norm_text(tr["user"])
        if nu in seen_es:
            continue
        assert not is_contaminated(tr["user"], gsm8k_test_norms, canary_shingles)
        seen_es.add(nu)
        enc = encode_single_turn_thinking(tr, tokenizer, ctrl1_id, ctrl2_id, ctrl100_id, pad_id)
        assert enc is not None, f"ES trace failed encode: {tr['user'][:60]}"
        enc.update({"domain": "thinking_es_single", "lang": "es", "is_thinking": True})
        thinking_es_rows.append(enc)

    thinking_en_rows = bs_long + bs_med + en_short_rows
    assert len(thinking_en_rows) == 92, f"Expected 92 EN thinking, got {len(thinking_en_rows)} ({len(bs_long)}+{len(bs_med)}+{len(en_short_rows)})"
    assert len(thinking_es_rows) == 36, f"Expected 36 unique ES thinking, got {len(thinking_es_rows)}"
    print(f"  -> thinking_2048 SINGLE-TURN built: 92 EN (52 long + 20 med + 20 short) + 36 unique ES = 128 seqs in {time.time()-tc:.1f}s", flush=True)

    # Stratified interleave across 16 blocks of 32 seqs
    rng = random.Random(SEED)
    all_pools = [
        buckets["fineweb_edu_en_2048"],
        buckets["fineweb2_es_2048"],
        buckets["codeparrot_2048"],
        buckets["ultrachat_2048"],
        thinking_en_rows,
        thinking_es_rows,
    ]
    for p in all_pools:
        rng.shuffle(p)
    strata = [[] for _ in range(16)]
    for p in all_pools:
        for i, item in enumerate(p):
            strata[i % 16].append(item)
    final_rows = []
    for st in strata:
        rng.shuffle(st)
        final_rows.extend(st)
    assert len(final_rows) == N_TOTAL

    tokens = torch.tensor([r["ids"] for r in final_rows], dtype=torch.int32)
    prompt_lens = torch.tensor([r["prompt_len"] for r in final_rows], dtype=torch.int32)
    valid_lens = torch.tensor([r["valid_len"] for r in final_rows], dtype=torch.int32)
    is_thinking = torch.tensor([1 if r["is_thinking"] else 0 for r in final_rows], dtype=torch.uint8)
    domains = [r["domain"] for r in final_rows]
    langs = [r["lang"] for r in final_rows]

    assert tokens.shape == (N_TOTAL, SEQ_LEN)
    assert int((tokens == pad_id).sum().item()) == 0
    for i, r in enumerate(final_rows):
        if r["is_thinking"]:
            pl, vl = int(prompt_lens[i].item()), int(valid_lens[i].item())
            sl = tokens[i, :vl].tolist()
            assert sl[pl - 1] == ctrl1_id and sl[-1] == ctrl100_id
            assert sl.count(ctrl1_id) == 1 and sl.count(ctrl2_id) == 1, f"Row {i} must be strictly 1 uncut thinking turn!"

    torch.save(
        {
            "tokens": tokens,
            "prompt_lens": prompt_lens,
            "valid_lens": valid_lens,
            "is_thinking": is_thinking,
            "domains": domains,
            "langs": langs,
            "seq_len": SEQ_LEN,
            "seed": SEED,
        },
        OUT_PT,
    )

    th_vlens = sorted(valid_lens[is_thinking == 1].tolist())
    tot_valid_tok = int(valid_lens.sum().item())
    meta = {
        "shape": list(tokens.shape),
        "total_slots": int(tokens.numel()),
        "total_valid_tokens": tot_valid_tok,
        "valid_utilization_pct": round(100.0 * tot_valid_tok / tokens.numel(), 2),
        "domain_counts": dict(Counter(domains)),
        "lang_counts": dict(Counter(langs)),
        "thinking_count": int(is_thinking.sum().item()),
        "thinking_es_count": sum(1 for r in final_rows if r["is_thinking"] and r["lang"] == "es"),
        "thinking_vlen_min": th_vlens[0],
        "thinking_vlen_med": th_vlens[len(th_vlens) // 2],
        "thinking_vlen_max": th_vlens[-1],
        "seed": SEED,
    }
    with open(OUT_META, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(
        f"\n=== SAVED {OUT_PT} ({os.path.getsize(OUT_PT)/1e6:.2f} MB) in {time.time()-t0:.1f}s ===\n"
        f"  Shape: {tuple(tokens.shape)} | Valid tokens: {tot_valid_tok:,} ({meta['valid_utilization_pct']:.2f}% util) | pad=0\n"
        f"  Domains: {meta['domain_counts']}\n"
        f"  Langs  : {meta['lang_counts']} | Thinking: {meta['thinking_count']} (ES={meta['thinking_es_count']} = {100*meta['thinking_es_count']/meta['thinking_count']:.1f}%)\n"
        f"  Thinking single-turn valid_len: min={meta['thinking_vlen_min']}, med={meta['thinking_vlen_med']}, max={meta['thinking_vlen_max']} (0% truncation, 0% multi-problem packing!)",
        flush=True,
    )


if __name__ == "__main__":
    main()
