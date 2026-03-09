"""
Matching Familias Revit vs Ref — Hybrid 3-Layer Approach (v2)
  Capa 1: Match exacto por código (Keynote = código concatenado Ref)
  Capa 2: Fuzzy string matching mejorado (rapidfuzz, múltiples scorers)
  Capa 3: AI matching con OpenAI para casos ambiguos (candidatos filtrados por keywords)
"""

import os
import re
import sys
import time
import pandas as pd
from rapidfuzz import fuzz, process
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# ── Config ──────────────────────────────────────────────────────────────────
EXCEL_INPUT = "Comparacion_Familias.xlsx"
EXCEL_OUTPUT = "Consolidado_Familias.xlsx"
FUZZY_THRESHOLD = 70           # score mínimo para aceptar fuzzy match directo
AI_CANDIDATE_COUNT = 15        # top N candidatos a enviar al LLM
OPENAI_MODEL = "gpt-4o-mini"

# ── Logging helpers ─────────────────────────────────────────────────────────
BLUE = "\033[94m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
CYAN = "\033[96m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"


def banner(text):
    width = 64
    print(f"\n{BOLD}{BLUE}{'━' * width}")
    print(f"  {text}")
    print(f"{'━' * width}{RESET}")


def section(number, title):
    print(f"\n{BOLD}{CYAN}{'─' * 50}")
    print(f"  CAPA {number} │ {title}")
    print(f"{'─' * 50}{RESET}")


def log_ok(msg):
    print(f"  {GREEN}✔{RESET} {msg}")


def log_warn(msg):
    print(f"  {YELLOW}⚠{RESET} {msg}")


def log_fail(msg):
    print(f"  {RED}✘{RESET} {msg}")


def log_info(msg):
    print(f"  {DIM}ℹ{RESET} {msg}")


def log_ai(msg):
    print(f"  {CYAN}🤖{RESET} {msg}")


def log_detail(msg):
    print(f"    {DIM}{msg}{RESET}")


def progress_bar(current, total, width=30, label=""):
    pct = current / total if total > 0 else 0
    filled = int(width * pct)
    bar = f"{'█' * filled}{'░' * (width - filled)}"
    sys.stdout.write(f"\r  {DIM}[{bar}] {current}/{total} ({pct*100:.0f}%){RESET} {label}")
    sys.stdout.flush()
    if current == total:
        print()


def elapsed_str(seconds):
    if seconds < 1:
        return f"{seconds*1000:.0f}ms"
    elif seconds < 60:
        return f"{seconds:.1f}s"
    else:
        m, s = divmod(int(seconds), 60)
        return f"{m}m {s}s"


# ── Domain helpers ──────────────────────────────────────────────────────────
def normalize(text):
    """Normaliza un nombre para mejorar fuzzy matching."""
    if pd.isna(text):
        return ""
    s = str(text).lower().strip()
    s = re.sub(r"[_\-/\\|]", " ", s)          # separadores → espacio
    s = re.sub(r"\s+", " ", s)                 # múltiples espacios
    return s


def best_fuzzy_score(query, candidate):
    """Retorna un score robusto combinando múltiples scorers.
    Penaliza cuando las longitudes son muy diferentes (evita falsos positivos)."""
    q, c = normalize(query), normalize(candidate)
    q_words = set(q.split())
    c_words = set(c.split())
    len_ratio = min(len(q), len(c)) / max(len(q), len(c)) if max(len(q), len(c)) > 0 else 0

    score_sort = fuzz.token_sort_ratio(q, c)

    score_set = fuzz.token_set_ratio(q, c)
    if len_ratio < 0.5:
        score_set = score_set * (0.5 + len_ratio * 0.5)

    significant_overlap = len({w for w in q_words & c_words if len(w) > 3})
    significant_total = len({w for w in q_words | c_words if len(w) > 3})
    word_bonus = (significant_overlap / significant_total * 15) if significant_total > 0 else 0

    base_score = max(score_sort, score_set)
    return min(100, base_score + word_bonus)


ABBREVIATIONS = {
    "lg": ["low", "glass"],
    "al": ["aluminium", "aluminum"],
    "gyp": ["gypsum"],
    "stl": ["steel"],
}


def get_keywords(text):
    """Extrae keywords relevantes de un nombre de familia, expandiendo abreviaturas."""
    s = normalize(text)
    s = re.sub(r"\d+\s*mm", "", s)
    words = set(s.split())
    words -= {"on", "in", "of", "the", "a", "an", "and", "&", "with", "for", "to", "-"}
    expanded = set()
    for w in words:
        if w in ABBREVIATIONS:
            expanded.update(ABBREVIATIONS[w])
        else:
            expanded.add(w)
    return expanded


def find_keyword_candidates(type_name, ref_list, top_n=30):
    """Filtra candidatos de Ref que comparten keywords con el tipo Revit."""
    type_kw = get_keywords(type_name)
    if not type_kw:
        return ref_list

    scored = []
    for ref_name in ref_list:
        ref_kw = get_keywords(ref_name)
        overlap = len(type_kw & ref_kw)
        if overlap > 0:
            scored.append((ref_name, overlap))

    if not scored:
        return ref_list

    scored.sort(key=lambda x: -x[1])
    return [s[0] for s in scored[:top_n]]


# ══════════════════════════════════════════════════════════════════════════════
#   INICIO DEL PROCESO
# ══════════════════════════════════════════════════════════════════════════════
t_start = time.time()

banner("MATCHING FAMILIAS REVIT vs REF")
print(f"  {DIM}Archivo entrada : {EXCEL_INPUT}")
print(f"  Archivo salida : {EXCEL_OUTPUT}")
print(f"  Modelo AI      : {OPENAI_MODEL}")
print(f"  Fuzzy threshold: {FUZZY_THRESHOLD}{RESET}")

# ── 1. Cargar datos ────────────────────────────────────────────────────────
section("0", "CARGA DE DATOS")
t0 = time.time()

log_info(f"Leyendo {EXCEL_INPUT}...")
df_ref = pd.read_excel(EXCEL_INPUT, sheet_name="Ref")
df_revit = pd.read_excel(EXCEL_INPUT, sheet_name="Revit")

digit_cols = [str(i) for i in range(1, 10)]
df_ref["Ref_Code"] = df_ref[digit_cols].astype(str).apply(lambda r: "".join(r), axis=1)
df_ref["Ref_Code"] = df_ref["Ref_Code"].str.strip()

df_revit["Keynote"] = (
    df_revit["Keynote"]
    .astype(str)
    .str.strip()
    .str.replace(r"\.0$", "", regex=True)
    .apply(lambda x: x.split()[0] if x != "nan" and " " in x else x)
)

ref_code_to_name = dict(zip(df_ref["Ref_Code"], df_ref["Project Segment"]))
ref_names = df_ref["Project Segment"].dropna().unique().tolist()
ref_name_to_code = dict(zip(df_ref["Project Segment"], df_ref["Ref_Code"]))

n_ref = len(df_ref)
n_revit = len(df_revit)
n_ref_codes = len(ref_code_to_name)
n_revit_kn = df_revit["Keynote"].nunique()
n_revit_no_kn = (df_revit["Keynote"] == "nan").sum()
n_revit_no_type = df_revit["Type"].isna().sum()

log_ok(f"Pestaña Ref   : {n_ref:,} filas, {n_ref_codes:,} códigos únicos")
log_ok(f"Pestaña Revit : {n_revit:,} filas, {n_revit_kn:,} keynotes únicos")
if n_revit_no_kn > 0:
    log_warn(f"Revit filas sin Keynote: {n_revit_no_kn:,}")
if n_revit_no_type > 0:
    log_warn(f"Revit filas sin Type   : {n_revit_no_type:,} (no se podrán matchear)")
log_info(f"Carga completada en {elapsed_str(time.time() - t0)}")

# ── 2. Capa 1 — Match por código ──────────────────────────────────────────
section("1", "MATCH POR CÓDIGO (Keynote = Ref Code)")
t1 = time.time()

log_info("Cruzando Revit.Keynote con código concatenado de Ref...")

df_revit["Ref_Match"] = df_revit["Keynote"].map(ref_code_to_name)
df_revit["Ref_Code"] = df_revit["Keynote"].where(df_revit["Ref_Match"].notna(), other=None)
df_revit["Match_Method"] = df_revit["Ref_Match"].apply(lambda x: "code" if pd.notna(x) else None)
df_revit["Match_Score"] = df_revit["Ref_Match"].apply(lambda x: 100 if pd.notna(x) else None)

matched_code = df_revit["Ref_Match"].notna().sum()
matched_code_types = df_revit.loc[df_revit["Match_Method"] == "code", "Type"].nunique()

log_ok(f"Matcheados: {matched_code:,}/{n_revit:,} filas ({matched_code/n_revit*100:.1f}%)")
log_info(f"Tipos únicos matcheados: {matched_code_types:,}")
log_info(f"Capa 1 completada en {elapsed_str(time.time() - t1)}")

# ── 3. Capa 2 — Fuzzy matching mejorado ────────────────────────────────────
section("2", "FUZZY STRING MATCHING")
t2 = time.time()

mask_unmatched = df_revit["Ref_Match"].isna()
unmatched_types = [t for t in df_revit.loc[mask_unmatched, "Type"].unique()
                   if pd.notna(t) and str(t).strip() != ""]
total_unmatched_rows = mask_unmatched.sum()

log_info(f"Filas pendientes: {total_unmatched_rows:,}")
log_info(f"Tipos únicos a procesar: {len(unmatched_types)}")
log_info(f"Catálogo Ref: {len(ref_names):,} nombres para comparar")
print()

fuzzy_results = {}
ai_pending = []

for i, type_name in enumerate(unmatched_types):
    type_str = str(type_name)

    keyword_candidates = find_keyword_candidates(type_str, ref_names)

    best_match = None
    best_score = 0

    for candidate in keyword_candidates:
        score = best_fuzzy_score(type_str, candidate)
        if score > best_score:
            best_score = score
            best_match = candidate

    if best_score < FUZZY_THRESHOLD:
        result = process.extractOne(
            normalize(type_str), ref_names,
            scorer=fuzz.token_set_ratio
        )
        if result and result[1] > best_score:
            best_match, best_score = result[0], result[1]

        result2 = process.extractOne(
            normalize(type_str), ref_names,
            scorer=fuzz.token_sort_ratio
        )
        if result2 and result2[1] > best_score:
            best_match, best_score = result2[0], result2[1]

    affected_rows = (df_revit.loc[mask_unmatched, "Type"] == type_name).sum()

    if best_score >= FUZZY_THRESHOLD:
        ref_code = ref_name_to_code.get(best_match, "")
        fuzzy_results[type_str] = (best_match, round(best_score, 1), ref_code)
        log_ok(f"'{type_str}'")
        log_detail(f"→ '{best_match}' [{ref_code}]  score={best_score:.1f}  ({affected_rows:,} filas)")
    else:
        ai_pending.append(type_str)
        log_fail(f"'{type_str}'  (mejor: '{best_match}' score={best_score:.1f})")
        log_detail(f"→ Derivado a AI  ({affected_rows:,} filas)")

# Aplicar fuzzy results
applied_fuzzy = 0
for idx in df_revit.index:
    if pd.notna(df_revit.at[idx, "Ref_Match"]):
        continue
    type_name = str(df_revit.at[idx, "Type"]) if pd.notna(df_revit.at[idx, "Type"]) else None
    if type_name and type_name in fuzzy_results:
        match_name, score, code = fuzzy_results[type_name]
        df_revit.at[idx, "Ref_Match"] = match_name
        df_revit.at[idx, "Ref_Code"] = code
        df_revit.at[idx, "Match_Method"] = "fuzzy"
        df_revit.at[idx, "Match_Score"] = score
        applied_fuzzy += 1

matched_fuzzy = (df_revit["Match_Method"] == "fuzzy").sum()
print()
log_ok(f"Total matcheados fuzzy: {matched_fuzzy:,} filas ({len(fuzzy_results)} tipos)")
if ai_pending:
    log_warn(f"Pendientes para AI: {len(ai_pending)} tipos")
    pending_rows = sum(
        (df_revit.loc[df_revit["Ref_Match"].isna(), "Type"] == t).sum()
        for t in ai_pending
    )
    log_detail(f"({pending_rows:,} filas en total)")
log_info(f"Capa 2 completada en {elapsed_str(time.time() - t2)}")

# ── 4. Capa 3 — AI matching con OpenAI ────────────────────────────────────
section("3", "AI MATCHING (OpenAI)")
t3 = time.time()

api_key = os.getenv("OPENAI_API_KEY", "")
if ai_pending and api_key and api_key != "tu_api_key_aqui":
    log_info(f"Modelo: {OPENAI_MODEL}")
    log_info(f"Tipos a procesar: {len(ai_pending)}")
    log_info(f"Candidatos por consulta: hasta {AI_CANDIDATE_COUNT}")
    print()

    client = OpenAI(api_key=api_key)
    ai_results = {}
    ai_none = []

    for i, type_name in enumerate(ai_pending):
        affected_rows = (df_revit.loc[df_revit["Ref_Match"].isna(), "Type"] == type_name).sum()

        kw_cands = find_keyword_candidates(type_name, ref_names, top_n=15)
        fuzzy_cands = process.extract(
            normalize(type_name), ref_names,
            scorer=fuzz.token_set_ratio, limit=10
        )
        fuzzy_cand_names = [c[0] for c in fuzzy_cands]

        seen = set()
        combined = []
        for c in kw_cands + fuzzy_cand_names:
            if c not in seen:
                seen.add(c)
                combined.append(c)
        combined = combined[:AI_CANDIDATE_COUNT]

        log_ai(f"[{i+1}/{len(ai_pending)}] Consultando: '{type_name}'")
        log_detail(f"{len(combined)} candidatos enviados al modelo")

        prompt = (
            f"I have a Revit building element called:\n"
            f'  "{type_name}"\n\n'
            f"Which of the following reference catalog entries is the BEST match? "
            f"These are construction/architecture family names for a building project. Consider:\n"
            f"- 'Internal mullion' in Revit likely corresponds to 'Glass wall with X mullions' in the catalog\n"
            f"- 'Single Glazed panel' may correspond to 'Single - Glass doors' or 'Glass doors'\n"
            f"- 'LG Mullion' means 'Low Glass' mullion - match to 'Low glass walls' family\n"
            f"- Slight naming differences are OK (e.g. 'both' vs 'on both', 'glazed' vs 'glass')\n"
            f"- Material should match when possible (aluminium, steel, wood/timber)\n"
            f"- Pick the most generic/parent category if an exact match is not available\n\n"
            f"ONLY respond 'NONE' if truly no option is even remotely related.\n\n"
            f"Options:\n"
        )
        for j, cand in enumerate(combined, 1):
            code = ref_name_to_code.get(cand, "?")
            prompt += f"  {j}. [{code}] {cand}\n"
        prompt += (
            f"\nRespond with ONLY the option number (1-{len(combined)}) or 'NONE'."
        )

        try:
            t_call = time.time()
            response = client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=10,
            )
            call_time = time.time() - t_call
            answer = response.choices[0].message.content.strip()

            if answer.isdigit() and 1 <= int(answer) <= len(combined):
                chosen = combined[int(answer) - 1]
                chosen_code = ref_name_to_code.get(chosen, "")
                ai_results[type_name] = (chosen, chosen_code)
                log_ok(f"→ '{chosen}' [{chosen_code}]  ({affected_rows:,} filas)  {DIM}[{elapsed_str(call_time)}]{RESET}")
            else:
                ai_none.append(type_name)
                log_warn(f"→ NONE — sin match en catálogo  ({affected_rows:,} filas)  {DIM}[{elapsed_str(call_time)}]{RESET}")
        except Exception as e:
            log_fail(f"→ Error API: {e}")

    # Aplicar AI results
    for idx in df_revit.index:
        if pd.notna(df_revit.at[idx, "Ref_Match"]):
            continue
        type_name = str(df_revit.at[idx, "Type"]) if pd.notna(df_revit.at[idx, "Type"]) else None
        if type_name and type_name in ai_results:
            match_name, code = ai_results[type_name]
            df_revit.at[idx, "Ref_Match"] = match_name
            df_revit.at[idx, "Ref_Code"] = code
            df_revit.at[idx, "Match_Method"] = "ai"
            df_revit.at[idx, "Match_Score"] = 95

    matched_ai = (df_revit["Match_Method"] == "ai").sum()
    print()
    log_ok(f"Total matcheados AI: {matched_ai:,} filas ({len(ai_results)} tipos)")
    if ai_none:
        log_warn(f"Sin match posible: {len(ai_none)} tipos")
        for t in ai_none:
            n = (df_revit["Type"] == t).sum()
            log_detail(f"'{t}' ({n:,} filas)")
    log_info(f"Capa 3 completada en {elapsed_str(time.time() - t3)}")

elif ai_pending:
    log_warn(f"API key no configurada — {len(ai_pending)} tipos pendientes")
    log_detail("Configura OPENAI_API_KEY en el archivo .env")
else:
    log_ok("No hay tipos pendientes para AI")

# ── 5. Resumen y exportación ──────────────────────────────────────────────
banner("RESUMEN FINAL")

total = len(df_revit)
by_method = df_revit["Match_Method"].value_counts()
unmatched_total = df_revit["Ref_Match"].isna().sum()
matched_total = total - unmatched_total
unmatched_with_type = df_revit[df_revit["Ref_Match"].isna() & df_revit["Type"].notna()
                                & (df_revit["Type"].astype(str) != "nan")]
unmatched_no_type = unmatched_total - len(unmatched_with_type)

# Barra visual de progreso general
pct_match = matched_total / total * 100
bar_len = 40
bar_filled = int(bar_len * matched_total / total)
bar_str = f"{'█' * bar_filled}{'░' * (bar_len - bar_filled)}"
color = GREEN if pct_match >= 95 else YELLOW if pct_match >= 80 else RED
print(f"\n  {BOLD}Match Rate: {color}{pct_match:.1f}%{RESET}  {DIM}[{bar_str}]{RESET}  {matched_total:,}/{total:,} filas\n")

# Tabla de resultados
print(f"  {BOLD}{'Método':<12} {'Filas':>8} {'%':>8} {'Tipos únicos':>14}{RESET}")
print(f"  {'─' * 44}")
for method, label, clr in [("code", "Código", GREEN), ("fuzzy", "Fuzzy", CYAN), ("ai", "AI", YELLOW)]:
    if method in by_method.index:
        count = by_method[method]
        n_types = df_revit.loc[df_revit["Match_Method"] == method, "Type"].nunique()
        print(f"  {clr}{label:<12}{RESET} {count:>8,} {count/total*100:>7.1f}% {n_types:>14,}")

if unmatched_total > 0:
    print(f"  {RED}{'Sin match':<12}{RESET} {unmatched_total:>8,} {unmatched_total/total*100:>7.1f}%")
    if len(unmatched_with_type) > 0:
        for t in unmatched_with_type["Type"].unique():
            n = (unmatched_with_type["Type"] == t).sum()
            print(f"  {DIM}  └─ '{t}': {n:,} filas{RESET}")
    if unmatched_no_type > 0:
        print(f"  {DIM}  └─ Sin Type (genéricos): {unmatched_no_type:,} filas{RESET}")

print(f"  {'─' * 44}")
print(f"  {BOLD}{'TOTAL':<12} {total:>8,}{RESET}")

# ── Exportar ────────────────────────────────────────────────────────────────
print()
section("", "EXPORTACIÓN")
t_exp = time.time()

# Limpiar columnas para exportación
for col in ["Keynote", "Ref_Code"]:
    df_revit[col] = (
        df_revit[col]
        .astype(str)
        .str.replace(r"\.0$", "", regex=True)
    )
    df_revit.loc[df_revit[col].isin(["None", "nan", ""]), col] = None

# Preparar pestaña Ref con columna Keynote
df_ref_out = df_ref.copy()
# Insertar Keynote como primera columna después de Column1 (col A)
# Keynote = concatenación de columnas '1'-'9' (B-J)
df_ref_out.insert(1, "Keynote", df_ref_out["Ref_Code"])
# Eliminar columnas de dígitos individuales y Ref_Code auxiliar
df_ref_out = df_ref_out.drop(columns=digit_cols + ["Ref_Code"])

log_info(f"Escribiendo {EXCEL_OUTPUT}...")
log_detail("Pestaña 'Resultado': Revit con columnas de match")
log_detail(f"Pestaña 'Ref': catálogo de referencia con Keynote ({len(df_ref_out):,} filas)")

with pd.ExcelWriter(EXCEL_OUTPUT, engine="openpyxl") as writer:
    # Pestaña 1: Resultado (Revit matcheado)
    df_revit.to_excel(writer, index=False, sheet_name="Resultado")
    ws = writer.sheets["Resultado"]
    for col_name in ["Keynote", "Ref_Code"]:
        if col_name in df_revit.columns:
            col_idx = df_revit.columns.get_loc(col_name) + 1
            for row in range(2, len(df_revit) + 2):
                cell = ws.cell(row=row, column=col_idx)
                if cell.value is not None:
                    val = cell.value
                    if isinstance(val, float) and val == int(val):
                        val = str(int(val))
                    else:
                        val = str(val)
                    cell.value = val
                    cell.number_format = "@"

    # Pestaña 2: Ref con Keynote concatenado
    df_ref_out.to_excel(writer, index=False, sheet_name="Ref")
    ws_ref = writer.sheets["Ref"]
    # Forzar Keynote como texto en la pestaña Ref (col 2)
    keynote_col_idx = df_ref_out.columns.get_loc("Keynote") + 1
    for row in range(2, len(df_ref_out) + 2):
        cell = ws_ref.cell(row=row, column=keynote_col_idx)
        if cell.value is not None:
            val = cell.value
            if isinstance(val, float) and val == int(val):
                val = str(int(val))
            else:
                val = str(val)
            cell.value = val
            cell.number_format = "@"

log_ok(f"Archivo generado: {BOLD}{EXCEL_OUTPUT}{RESET}")
log_info(f"Exportación completada en {elapsed_str(time.time() - t_exp)}")

# ── Cierre ──────────────────────────────────────────────────────────────────
t_total = time.time() - t_start
banner(f"PROCESO COMPLETADO — Tiempo total: {elapsed_str(t_total)}")
print()
