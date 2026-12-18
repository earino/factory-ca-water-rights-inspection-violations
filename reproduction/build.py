import re
from pathlib import Path
import pandas as pd
from source_io import fetch

SOURCE_URL = 'https://publish.data.ca.gov/dataset/7bc64fdf-19a2-4fc2-bc97-352b5ec9d9a2/resource/33c5f7f4-a6eb-4010-8612-4d3217cc7a6c/download/water-rights-inspections.csv'
MEMBER = 'water-rights-inspections.csv'
TARGET = 'violation'
ID_COL = 'INVESTIGATION_ID'
TIME_COL = 'INSPECTION_DATE'
FEATURES = ['INVESTIGATION_TYPE', 'INSPECTION_METHOD', 'NUM_POI', 'POI_COUNTY_1', 'POI_SOURCE_1', 'PRIMARY_POI_1', 'INVEST_SECTION_OR_OFFICE', 'INVESTIGATION_SWEEP', 'RESOURCE_VALUE_PRIORITY', 'ASSOCIATED_WR_COUNT']
REQUIRED = ['INSPECTION_ID', ID_COL, TIME_COL, 'INVESTIGATION_CLOSURE_DATE', 'NUM_OF_VIOLATIONS', 'INVESTIGATION_TYPE', 'INSPECTION_METHOD', 'NUM_POI', 'POI_COUNTY_1', 'POI_SOURCE_1', 'PRIMARY_POI_1', 'INVEST_SECTION_OR_OFFICE', 'INVESTIGATION_SWEEP', 'RESOURCE_VALUE_PRIORITY', 'ASSOCIATED_WR_TO_INV']
OUTPUT_COLUMNS = [ID_COL, TIME_COL, TARGET] + FEATURES
TRAIN_END = '2017-01-01T00:00:00.000'
EVAL_START = '2017-07-01T00:00:00.000'
EVAL_END = '2021-01-01T00:00:00.000'
HOLDOUT_START = '2021-07-01T00:00:00.000'

def _clip(s):
    return s[:4000]

def _fail(headers, missing, detail):
    return AssertionError(_clip(f'Required source field or join check failed. observed_headers={headers!r}; missing_names={missing!r}; selected_archive_member={MEMBER!r}; detail={detail!r}'))

def _check(name, observed, expected, passed, kind=None):
    item = {'check': name, 'observed': str(observed), 'expected': str(expected), 'passed': bool(passed)}
    if kind is not None: item['kind'] = kind
    return item

def _assert(checks, headers):
    failed = [c for c in checks if not c['passed']]
    if failed: raise AssertionError(_clip(f'Source checks failed. observed_headers={headers!r}; missing_names=[]; selected_archive_member={MEMBER!r}; failed_checks={failed!r}'))

def _counts(s):
    raw = s.fillna('').astype(str).str.strip()
    num = pd.to_numeric(raw, errors='coerce')
    nonempty = raw.ne('')
    return num, nonempty & num.isna(), num.notna() & (num < 0), num.notna() & ((num % 1) != 0)

def _wr(v):
    t = '' if v is None else str(v).strip()
    return pd.NA if t == '' else sum(1 for p in t.split(',') if p.strip())

def _iso(s):
    return s.dt.strftime('%Y-%m-%dT%H:%M:%S.%f').str[:-3]

def build(output: Path, cache: Path):
    output = Path(output); cache = Path(cache)
    (output / 'public').mkdir(parents=True, exist_ok=True)
    (output / 'private').mkdir(parents=True, exist_ok=True)
    src = Path(fetch(SOURCE_URL, cache, MEMBER))
    df = pd.read_csv(src, dtype=str, keep_default_na=False, na_filter=False, encoding='utf-8-sig')
    headers = list(df.columns)
    missing = [c for c in REQUIRED if c not in headers]
    if missing: raise _fail(headers, missing, 'required names absent from the downloaded CSV header')
    checks = []
    checks.append(_check('Required source fields are present', f'{len(headers)} observed headers; missing {missing}', 'all fields needed by the frozen construction are present', len(missing) == 0))
    total = len(df)
    checks.append(_check('Source CSV contains data rows', f'{total} data rows', 'publisher reports 10,677 rows in the frozen CSV; a nonzero source is required', total > 0))
    df['_id'] = df[ID_COL].fillna('').astype(str).str.strip()
    df['_iid'] = df['INSPECTION_ID'].fillna('').astype(str).str.strip()
    df['_ord'] = range(len(df))
    df['_dt'] = pd.to_datetime(df[TIME_COL].replace('', pd.NA), errors='coerce')
    df['_close'] = pd.to_datetime(df['INVESTIGATION_CLOSURE_DATE'].replace('', pd.NA), errors='coerce')
    num, invalid, negative, fractional = _counts(df['NUM_OF_VIOLATIONS'])
    df['_num'] = num
    id_n = int(df['_id'].ne('').sum()); dt_n = int(df['_dt'].notna().sum()); close_n = int(df['_close'].notna().sum())
    checks.append(_check('Investigation identifier is present', f'{id_n} nonempty rows of {total}', 'at least one nonempty INVESTIGATION_ID', id_n > 0))
    checks.append(_check('Inspection date parses', f'{dt_n} valid rows of {total}', 'at least one valid INSPECTION_DATE', dt_n > 0))
    checks.append(_check('Investigation closure date parses', f'{close_n} valid rows of {total}', 'at least one valid INVESTIGATION_CLOSURE_DATE', close_n > 0))
    bad = df.loc[invalid | negative | fractional, 'NUM_OF_VIOLATIONS'].head(10).tolist()
    mn = num.min() if num.notna().any() else 'NA'; mx = num.max() if num.notna().any() else 'NA'
    count_ok = not (invalid.any() or negative.any() or fractional.any())
    checks.append(_check('Violation count is a nonnegative integer count where present', f'invalid {int(invalid.sum())}; negative {int(negative.sum())}; fractional {int(fractional.sum())}; bad examples {bad}; min {mn}; max {mx}', 'blank counts are allowed and excluded; nonblank counts are nonnegative integers in violation units', count_ok, kind='unit'))
    type_values = set(df['INVESTIGATION_TYPE'].fillna('').astype(str).str.strip())
    te = [v for v in ['Compliance', 'Unauthorized Diversion', 'Revocation - Voluntary'] if v in type_values]
    checks.append(_check('Documented INVESTIGATION_TYPE examples occur', str(te), 'at least one of Compliance, Unauthorized Diversion or Revocation - Voluntary appears', len(te) > 0))
    county_values = set(df['POI_COUNTY_1'].fillna('').astype(str).str.strip())
    ce = [v for v in ['Sonoma', 'Napa', 'San Joaquin'] if v in county_values]
    checks.append(_check('Documented POI_COUNTY_1 examples occur', str(ce), 'at least one of Sonoma, Napa or San Joaquin appears', len(ce) > 0))
    observed_counts = sorted(set(int(v) for v in num.dropna().tolist()))
    ne = [v for v in [0, 1, 2] if v in observed_counts]
    checks.append(_check('Documented NUM_OF_VIOLATIONS examples occur', str(ne), 'documented values 0, 1 and 2 appear among nonblank counts', len(ne) == 3))
    mask = df['_id'].ne('') & df['_dt'].notna() & df['_close'].notna()
    candidate = df.loc[mask].copy()
    miss_id = int(df['_id'].eq('').sum()); miss_dt = int(df['_dt'].isna().sum()); miss_close = int(df['_close'].isna().sum())
    checks.append(_check('Population exclusions are recorded rather than imputed', f'missing ID {miss_id}; invalid inspection date {miss_dt}; missing closure date {miss_close}; candidate rows {len(candidate)}', 'rows missing ID, inspection date or closure date are excluded from the construction, not filled', len(candidate) > 0))
    agg = candidate.groupby('_id', sort=False)['_num'].max(min_count=1) if len(candidate) else pd.Series(dtype='float64')
    unknown = int(agg.isna().sum()) if len(agg) else 0
    candidate = candidate.sort_values(['_id', '_dt', '_iid', '_ord'], kind='mergesort')
    selected = candidate.drop_duplicates('_id', keep='first').set_index('_id').copy()
    selected['_max'] = agg.reindex(selected.index)
    selected = selected.loc[selected['_max'].notna()].copy()
    selected[TARGET] = (selected['_max'] > 0).astype('int64')
    for f in FEATURES:
        selected[f] = selected['ASSOCIATED_WR_TO_INV'].map(_wr) if f == 'ASSOCIATED_WR_COUNT' else selected[f].fillna('').astype(str).str.strip()
    selected[TIME_COL] = _iso(selected['_dt'])
    selected = selected.sort_values(['_dt', '_id'], kind='mergesort')
    out = selected[OUTPUT_COLUMNS].copy()
    train = out.loc[out[TIME_COL] < TRAIN_END].copy()
    eval_frame = out.loc[(out[TIME_COL] >= EVAL_START) & (out[TIME_COL] < EVAL_END)].copy()
    holdout = out.loc[out[TIME_COL] >= HOLDOUT_START].copy()
    embargo = out.loc[((out[TIME_COL] >= TRAIN_END) & (out[TIME_COL] < EVAL_START)) | ((out[TIME_COL] >= EVAL_END) & (out[TIME_COL] < HOLDOUT_START))].copy()
    tvals = sorted(int(v) for v in out[TARGET].unique().tolist())
    pos = int(out[TARGET].sum()); neg = int(len(out) - pos)
    checks.append(_check('Binary target contains only explicit zero and positive labels', f'values {tvals}; positives {pos}; negatives {neg}; unknown investigations excluded {unknown}', 'target values are only 0 and 1; all-null violation counts are excluded rather than labeled negative', set(tvals).issubset({0, 1}) and pos > 0 and neg > 0))
    cov = {}
    for f in FEATURES:
        cov[f] = int(out[f].notna().sum()) if f == 'ASSOCIATED_WR_COUNT' else int(out[f].astype(str).str.strip().ne('').sum())
    checks.append(_check('Every declared feature has at least one non-missing value', str(cov), 'all declared feature columns have at least one non-missing value in the constructed table', all(v > 0 for v in cov.values())))
    raw_n = int(selected['ASSOCIATED_WR_TO_INV'].fillna('').astype(str).str.strip().ne('').sum())
    der_n = int(selected['ASSOCIATED_WR_COUNT'].notna().sum())
    checks.append(_check('Derived ASSOCIATED_WR_COUNT tracks raw associated water-right field presence', f'raw nonempty {raw_n}; derived nonnull {der_n}', 'the derived count is present exactly when the raw ASSOCIATED_WR_TO_INV text is nonblank; blank raw text remains missing', raw_n == der_n))
    leaked = sorted(set(FEATURES) & {TARGET, 'NUM_OF_VIOLATIONS', 'INVESTIGATION_CLOSURE_DATE', 'ENF_CASE_CLOSURE_DATE'})
    checks.append(_check('Declared features exclude the target and post-outcome closure fields', str(leaked), 'no target, violation-count or investigation-closure field appears in features', len(leaked) == 0))
    dup = int(out[ID_COL].duplicated().sum())
    checks.append(_check('Investigation identifiers are unique in the constructed table', f'{dup} duplicate rows', 'zero duplicate INVESTIGATION_ID values', dup == 0))
    a = out[[TIME_COL, ID_COL]].reset_index(drop=True)
    b = out.sort_values([TIME_COL, ID_COL], kind='mergesort')[[TIME_COL, ID_COL]].reset_index(drop=True)
    checks.append(_check('Output rows are deterministically sorted by inspection time then investigation ID', 'stable sort comparison', 'the written row order matches a stable sort on INSPECTION_DATE then INVESTIGATION_ID', a.equals(b)))
    checks.append(_check('Output columns exactly match the declared ID, time, target and feature names', str(list(out.columns)), str(OUTPUT_COLUMNS), list(out.columns) == OUTPUT_COLUMNS))
    parts = [('train', train), ('eval', eval_frame), ('holdout', holdout)]
    counts = {n: len(f) for n, f in parts}
    unassigned = len(out) - len(train) - len(eval_frame) - len(holdout) - len(embargo)
    checks.append(_check('Fixed chronological splits cover all non-embargo rows', f'{counts}; embargo rows {len(embargo)}; unassigned rows {unassigned}', 'train before 2017-01-01, eval from 2017-07-01 to before 2021-01-01, holdout from 2021-07-01; embargo rows excluded; no unassigned rows', len(train) > 0 and len(eval_frame) > 0 and len(holdout) > 0 and unassigned == 0))
    for n, f in parts:
        p = int(f[TARGET].sum()) if len(f) else 0
        q = int(len(f) - p)
        checks.append(_check(f'{n} split contains both target classes', f'positives {p}; negatives {q}', 'at least one positive and one negative row in the split', p > 0 and q > 0))
    tok = bool((train[TIME_COL] < TRAIN_END).all()) if len(train) else False
    eok = bool(((eval_frame[TIME_COL] >= EVAL_START) & (eval_frame[TIME_COL] < EVAL_END)).all()) if len(eval_frame) else False
    hok = bool((holdout[TIME_COL] >= HOLDOUT_START).all()) if len(holdout) else False
    checks.append(_check('Split boundary rules are enforced', f'train ok {tok}; eval ok {eok}; holdout ok {hok}', 'half-open train, eval and holdout windows exactly match the frozen split policy', tok and eok and hok))
    eids = set(embargo[ID_COL]); wids = set(train[ID_COL]) | set(eval_frame[ID_COL]) | set(holdout[ID_COL])
    overlap = eids & wids
    checks.append(_check('Embargo windows are excluded from all written splits', f'embargo rows {len(embargo)}; overlap with written IDs {len(overlap)}', 'rows from 2017-01-01 to before 2017-07-01 and 2021-01-01 to before 2021-07-01 are not written', len(overlap) == 0))
    z = selected.loc[selected[TARGET] == 0, '_max']
    p = selected.loc[selected[TARGET] == 1, '_max']
    zok = bool((z == 0).all()) if len(z) else True
    pok = bool((p > 0).all()) if len(p) else True
    pmin = p.min() if len(p) else 'NA'
    checks.append(_check('Label boundary uses explicit zero and positive investigation counts', f'zero rows {len(z)}; positive rows {len(p)}; zero max values {sorted(set(z.tolist())) if len(z) else []}; positive max min {pmin}', 'zero labels have investigation maximum exactly zero; positive labels have investigation maximum greater than zero; blanks excluded', zok and pok))
    checks.append(_check('No label-derived rate or aggregate feature is shipped', str(FEATURES), 'features are source attributes only; no target-group rate columns', not any('rate' in f.lower() for f in FEATURES)))
    _assert(checks, headers)
    train.to_csv(output / 'public' / 'train.csv', index=False, lineterminator=chr(10), encoding='utf-8')
    eval_frame.to_csv(output / 'public' / 'eval.csv', index=False, lineterminator=chr(10), encoding='utf-8')
    holdout.to_csv(output / 'private' / 'holdout.csv', index=False, lineterminator=chr(10), encoding='utf-8')
    return checks