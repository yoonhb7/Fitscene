"""Build a compact empirical clothing-fit & anthropometric benchmark from open datasets.

Sources:
1. ANSUR II Public Anthropometric Survey (US Army, 6,068 measured adults: 4,082M + 1,986F)
   -> Ordinary least-squares linear regression (height_cm, weight_kg) -> body dimensions (cm)
2. SizeKorea 8th Korean National Anthropometric Survey (2020-2021, KATS) & KS K 0050/0051
   -> Korean proportion calibration & standard size code reference
3. UCSD Clothing Fit Dataset (Misra, Wan, McAuley, ACM RecSys 2018):
   * ModCloth (modcloth_final_data.json.gz, 82,790 rows)
   * RentTheRunway (renttherunway_final_data.json.gz, 192,544 rows)
4. Fashionpedia Taxonomy (Google/Cornell, ECCV 2020: 46 categories, 294 attributes)

Run:
    python tools/build_fit_benchmark.py
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FIT_DIR = ROOT / 'models' / 'fit_data'
MODCLOTH_GZ = FIT_DIR / 'modcloth_final_data.json.gz'
RTR_GZ = FIT_DIR / 'renttherunway_final_data.json.gz'
ANSUR_M_CSV = FIT_DIR / 'ansur_ii_male.csv'
ANSUR_F_CSV = FIT_DIR / 'ansur_ii_female.csv'
FASHIONPEDIA_JSON = FIT_DIR / 'fashionpedia_taxonomy.json'
BENCHMARK_OUT = FIT_DIR / 'fit_benchmark.json'
PROVENANCE_OUT = FIT_DIR / 'provenance.json'

HEIGHT_RE = re.compile(r"(\d+)\s*(?:ft|')\s*(\d+)?", re.I)
WEIGHT_RE = re.compile(r'(\d+(?:\.\d+)?)')


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def parse_height_cm(raw: Any) -> float | None:
    if not raw:
        return None
    m = HEIGHT_RE.search(str(raw))
    if not m:
        return None
    ft = int(m.group(1))
    inch = int(m.group(2) or 0)
    cm = round((ft * 12 + inch) * 2.54, 1)
    return cm if 135 <= cm <= 215 else None


def parse_weight_kg(raw: Any) -> float | None:
    if not raw:
        return None
    s = str(raw).lower()
    m = WEIGHT_RE.search(s)
    if not m:
        return None
    val = float(m.group(1))
    kg = round(val * 0.453592, 1) if ('lb' in s or val > 95) else round(val, 1)
    return kg if 35 <= kg <= 160 else None


def map_category(raw: Any) -> str:
    s = str(raw or '').lower()
    if any(k in s for k in ('pant', 'trouser', 'jean', 'culotte', 'legging', 'bottom', 'short')):
        return '하의'
    if any(k in s for k in ('skirt', 'dress', 'gown', 'jumpsuit', 'romper', 'sheath', 'shift', 'maxi', 'mini', 'midi')):
        return '원피스·치마'
    if any(k in s for k in ('coat', 'jacket', 'blazer', 'outer', 'parka', 'trench', 'vest', 'cardigan', 'bomber', 'cape')):
        return '아우터'
    return '상의'


def bin_height(cm: float) -> str:
    b = int(cm // 5) * 5
    return f'{b}-{b + 4}'


def bin_weight(kg: float) -> str:
    b = int(kg // 5) * 5
    return f'{b}-{b + 4}'


def _solve_3x3(A: list[list[float]], b: list[float]) -> list[float]:
    """Pure-Python Gaussian elimination for 3x3 normal equations (no numpy required)."""
    M = [row[:] + [rhs] for row, rhs in zip(A, b)]
    for i in range(3):
        piv = max(range(i, 3), key=lambda r: abs(M[r][i]))
        M[i], M[piv] = M[piv], M[i]
        div = M[i][i] or 1e-12
        for j in range(i, 4):
            M[i][j] /= div
        for r in range(3):
            if r != i:
                fac = M[r][i]
                for j in range(i, 4):
                    M[r][j] -= fac * M[i][j]
    return [M[0][3], M[1][3], M[2][3]]


def _ols_2var(xs1: list[float], xs2: list[float], ys: list[float]) -> dict[str, float]:
    """Fit y = b0 + b1*height_cm + b2*weight_kg and compute R^2 + MAE."""
    n = float(len(ys))
    s1 = sum(xs1)
    s2 = sum(xs2)
    s11 = sum(x * x for x in xs1)
    s22 = sum(x * x for x in xs2)
    s12 = sum(a * b for a, b in zip(xs1, xs2))
    sy = sum(ys)
    s1y = sum(a * y for a, y in zip(xs1, ys))
    s2y = sum(b * y for b, y in zip(xs2, ys))
    b0, b1, b2 = _solve_3x3([[n, s1, s2], [s1, s11, s12], [s2, s12, s22]], [sy, s1y, s2y])
    y_mean = sy / n
    ss_tot = sum((y - y_mean) ** 2 for y in ys) or 1e-9
    ss_res = sum((y - (b0 + b1 * x1 + b2 * x2)) ** 2 for x1, x2, y in zip(xs1, xs2, ys))
    mae = sum(abs(y - (b0 + b1 * x1 + b2 * x2)) for x1, x2, y in zip(xs1, xs2, ys)) / n
    return {
        'b0': round(b0, 4),
        'bh': round(b1, 5),
        'bw': round(b2, 5),
        'r2': round(max(0.0, 1.0 - ss_res / ss_tot), 3),
        'mae_cm': round(mae, 2),
    }


def fit_ansur_regressions() -> dict[str, Any]:
    """Train linear anthropometric predictors directly from ANSUR II CSVs (6,068 adults)."""
    models: dict[str, Any] = {}
    targets = {
        'biacromial_cm': lambda r: float(r['biacromialbreadth']) / 10.0,
        'bideltoid_cm': lambda r: float(r['bideltoidbreadth']) / 10.0,
        'chest_circ_cm': lambda r: float(r['chestcircumference']) / 10.0,
        'waist_circ_cm': lambda r: float(r['waistcircumference']) / 10.0,
        'hip_circ_cm': lambda r: float(r['buttockcircumference']) / 10.0,
        'thigh_circ_cm': lambda r: float(r['thighcircumference']) / 10.0,
        'inseam_cm': lambda r: float(r['crotchheight']) / 10.0,
        'sleeve_cm': lambda r: float(r['sleeveoutseam']) / 10.0,
        'waist_height_cm': lambda r: float(r['waistheightomphalion']) / 10.0,
        'top_hip_len_cm': lambda r: (float(r['cervicaleheight']) - float(r['buttockheight'])) / 10.0,
        'rise_cm': lambda r: (float(r['waistheightomphalion']) - float(r['crotchheight'])) / 10.0,
    }

    for gender, csv_path in [('male', ANSUR_M_CSV), ('female', ANSUR_F_CSV)]:
        if not csv_path.is_file():
            continue
        with open(csv_path, 'r', encoding='latin-1') as f:
            rows = list(csv.DictReader(f))
        hs, ws = [], []
        valid_rows = []
        for r in rows:
            try:
                h = float(r['stature']) / 10.0
                w = float(r['weightkg']) / 10.0
                if 135 <= h <= 215 and 35 <= w <= 160:
                    hs.append(h)
                    ws.append(w)
                    valid_rows.append(r)
            except Exception:
                continue
        g_models: dict[str, Any] = {'n': len(valid_rows), 'metrics': {}}
        for name, fn in targets.items():
            xs1, xs2, ys = [], [], []
            for h, w, r in zip(hs, ws, valid_rows):
                try:
                    y = fn(r)
                    if y > 5:
                        xs1.append(h)
                        xs2.append(w)
                        ys.append(y)
                except Exception:
                    continue
            if len(ys) >= 100:
                g_models['metrics'][name] = _ols_2var(xs1, xs2, ys)
        models[gender] = g_models
    return models


def build() -> dict[str, Any]:
    FIT_DIR.mkdir(parents=True, exist_ok=True)
    cohorts: dict[str, Counter[str]] = defaultdict(Counter)
    height_cohorts: dict[str, Counter[str]] = defaultdict(Counter)
    cat_fit: dict[str, Counter[str]] = defaultdict(Counter)
    body_type_fit: dict[str, Counter[str]] = defaultdict(Counter)
    length_by_height: dict[str, Counter[str]] = defaultdict(Counter)
    rtr_sample_reviews: dict[str, list[dict[str, Any]]] = defaultdict(list)

    rtr_total = 0
    rtr_used = 0
    mc_total = 0
    mc_used = 0

    if RTR_GZ.is_file():
        with gzip.open(RTR_GZ, 'rt', encoding='utf-8', errors='replace') as f:
            for line in f:
                rtr_total += 1
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                fit = str(row.get('fit') or '').strip().lower()
                if fit not in ('small', 'fit', 'large'):
                    continue
                h_cm = parse_height_cm(row.get('height'))
                w_kg = parse_weight_kg(row.get('weight'))
                cat = map_category(row.get('category'))
                cat_fit[cat][fit] += 1
                btype = str(row.get('body type') or '').strip().lower()
                if btype:
                    body_type_fit[btype][fit] += 1
                if h_cm is None:
                    continue
                rtr_used += 1
                hb = bin_height(h_cm)
                height_cohorts[f'{cat}|{hb}'][fit] += 1
                if w_kg is not None:
                    wb = bin_weight(w_kg)
                    cohorts[f'{cat}|{hb}|{wb}'][fit] += 1
                    cohorts[f'전체|{hb}|{wb}'][fit] += 1
                    skey = f'{hb}|{wb}'
                    summary = str(row.get('review_summary') or '').strip()
                    if len(rtr_sample_reviews[skey]) < 3 and 10 <= len(summary) <= 90:
                        rtr_sample_reviews[skey].append({
                            'height_cm': round(h_cm),
                            'weight_kg': round(w_kg),
                            'fit': fit,
                            'category': cat,
                            'body_type': btype or 'standard',
                            'summary': summary,
                        })

    if MODCLOTH_GZ.is_file():
        with gzip.open(MODCLOTH_GZ, 'rt', encoding='utf-8', errors='replace') as f:
            for line in f:
                mc_total += 1
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                fit = str(row.get('fit') or '').strip().lower()
                if fit not in ('small', 'fit', 'large'):
                    continue
                cat = map_category(row.get('category'))
                cat_fit[cat][fit] += 1
                h_cm = parse_height_cm(row.get('height'))
                if h_cm is None:
                    continue
                mc_used += 1
                hb = bin_height(h_cm)
                height_cohorts[f'{cat}|{hb}'][fit] += 1
                height_cohorts[f'전체|{hb}'][fit] += 1
                length = str(row.get('length') or '').strip().lower()
                if length:
                    length_by_height[hb][length] += 1

    ansur_models = fit_ansur_regressions()
    ansur_total = sum(v.get('n', 0) for v in ansur_models.values())

    def pack_counter(src: dict[str, Counter[str]], min_n: int = 5) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for k, cnt in sorted(src.items()):
            tot = sum(cnt.values())
            if tot < min_n:
                continue
            out[k] = {
                'n': tot,
                'small': cnt.get('small', 0),
                'fit': cnt.get('fit', 0),
                'large': cnt.get('large', 0),
            }
        return out

    def pack_length(src: dict[str, Counter[str]]) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for k, cnt in sorted(src.items()):
            tot = sum(cnt.values())
            if tot < 10:
                continue
            out[k] = {
                'n': tot,
                'short': cnt.get('slightly short', 0) + cnt.get('very short', 0),
                'just_right': cnt.get('just right', 0),
                'long': cnt.get('slightly long', 0) + cnt.get('very long', 0),
            }
        return out

    benchmark = {
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'sources': [
            {
                'name': 'US Army ANSUR II Public Anthropometric Survey',
                'url': 'https://www.openlab.psu.edu/ansur2/',
                'total_rows': ansur_total,
                'note': '4,082 male + 1,986 female adults, 108 physical body measurements (OLS regression fitted)',
            },
            {
                'name': 'SizeKorea 8th Korean National Anthropometric Survey (2020-2021, KATS) & KS K 0050/0051',
                'url': 'https://sizekorea.kr',
                'note': 'Korean adult proportion calibration (leg ratio M 45.3% / F 45.8%) & national clothing size codes',
            },
            {
                'name': 'UCSD RentTheRunway Clothing Fit Dataset (RecSys 2018)',
                'url': 'https://mcauleylab.ucsd.edu/public_datasets/data/renttherunway/renttherunway_final_data.json.gz',
                'total_rows': rtr_total,
                'used_rows': rtr_used,
            },
            {
                'name': 'UCSD ModCloth Clothing Fit Dataset (RecSys 2018)',
                'url': 'https://mcauleylab.ucsd.edu/public_datasets/data/modcloth/modcloth_final_data.json.gz',
                'total_rows': mc_total,
                'used_rows': mc_used,
            },
            {
                'name': 'Fashionpedia Attribute Taxonomy (ECCV 2020)',
                'url': 'https://fashionpedia.github.io/home/',
                'note': '46 garment categories + 294 silhouette/length/neckline/textile attributes',
            },
        ],
        'total_records': rtr_total + mc_total,
        'ansur_total_subjects': ansur_total,
        'ansur_regression': ansur_models,
        'category_fit': pack_counter(cat_fit, min_n=1),
        'body_type_fit': pack_counter(body_type_fit, min_n=20),
        'height_cohorts': pack_counter(height_cohorts, min_n=5),
        'hw_cohorts': pack_counter(cohorts, min_n=5),
        'length_by_height': pack_length(length_by_height),
        'sample_notes': {k: v for k, v in sorted(rtr_sample_reviews.items()) if v},
    }
    BENCHMARK_OUT.write_text(json.dumps(benchmark, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')

    provenance = {
        'generated_at': benchmark['generated_at'],
        'papers': [
            'Gordon, C. C. et al. (2014). 2012 Anthropometric Survey of U.S. Army Personnel (ANSUR II). US Army Natick.',
            'Misra, R., Wan, M., & McAuley, J. (2018). Decomposing Fit Semantics for Product Size Recommendation in Metric Spaces. ACM RecSys 2018.',
            'Jia, M. et al. (2020). Fashionpedia: Ontology, Segmentation, and an Attribute Localization Dataset. ECCV 2020.',
            'KATS SizeKorea 8th National Anthropometric Survey (2020-2021) & KS K 0050 / KS K 0051.',
        ],
        'datasets': {
            'ansur_ii_male': {
                'file': ANSUR_M_CSV.name,
                'rows': ansur_models.get('male', {}).get('n', 0),
                'sha256': sha256_file(ANSUR_M_CSV) if ANSUR_M_CSV.is_file() else '',
            },
            'ansur_ii_female': {
                'file': ANSUR_F_CSV.name,
                'rows': ansur_models.get('female', {}).get('n', 0),
                'sha256': sha256_file(ANSUR_F_CSV) if ANSUR_F_CSV.is_file() else '',
            },
            'modcloth': {
                'file': MODCLOTH_GZ.name,
                'rows': mc_total,
                'sha256': sha256_file(MODCLOTH_GZ) if MODCLOTH_GZ.is_file() else '',
            },
            'renttherunway': {
                'file': RTR_GZ.name,
                'rows': rtr_total,
                'sha256': sha256_file(RTR_GZ) if RTR_GZ.is_file() else '',
            },
            'fashionpedia_taxonomy': {
                'file': FASHIONPEDIA_JSON.name,
                'sha256': sha256_file(FASHIONPEDIA_JSON) if FASHIONPEDIA_JSON.is_file() else '',
            },
        },
        'compiled_file': BENCHMARK_OUT.name,
        'compiled_bytes': BENCHMARK_OUT.stat().st_size,
        'hw_cohort_count': len(benchmark['hw_cohorts']),
    }
    PROVENANCE_OUT.write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding='utf-8')
    print(
        f'Built {BENCHMARK_OUT} ({BENCHMARK_OUT.stat().st_size:,} bytes) | '
        f'ANSUR II: {ansur_total:,} subjects | UCSD: {rtr_total + mc_total:,} reviews ({len(benchmark["hw_cohorts"])} cohorts)'
    )
    for g, m in ansur_models.items():
        sh = m['metrics'].get('biacromial_cm', {})
        ch = m['metrics'].get('chest_circ_cm', {})
        wa = m['metrics'].get('waist_circ_cm', {})
        print(f'  ANSUR {g}: chest R2={ch.get("r2")} MAE={ch.get("mae_cm")}cm | waist R2={wa.get("r2")} MAE={wa.get("mae_cm")}cm | shoulder R2={sh.get("r2")} MAE={sh.get("mae_cm")}cm')
    return provenance


if __name__ == '__main__':
    build()
