"""Offline checks on aggregate evidence. No participant inputs or model fitting."""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONTRASTS = ('amyloid', 'mri_image', 'anatomy_panel', 'amyloid_image', 'plasma',
             'tau_cox', 'tau_forest', 'tau_mri', 'screening_tau')
FORBIDDEN = {'patient_hash', 'subject_id', 'participant_id', 'subjects', 'scan_key',
             'individual_predictions', 'predictions', 'censoring_reference',
             'train_subjects', 'test_subjects', 'raw_id', 'raw_path', 'event',
             'time_days', 'original_subject_id'}


def load(path):
    def reject(value):
        raise ValueError(f'NONFINITE_JSON:{value}')
    return json.loads(Path(path).read_text('utf-8'), parse_constant=reject)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def scan(value, location='root'):
    if isinstance(value, dict):
        for key, child in value.items():
            require(key.lower() not in FORBIDDEN, f'ROW_LEVEL_FIELD:{location}/{key}')
            scan(child, location + '/' + key)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            scan(child, location + '/' + str(index))
    elif isinstance(value, float):
        require(math.isfinite(value), f'NONFINITE:{location}')
    elif isinstance(value, str):
        import re
        require(not re.search(r'(?i)(?:[A-Z]:[\\/]|/Users/|/home/)', value),
                f'LOCAL_PATH:{location}')


def verify(root=ROOT):
    root = Path(root)
    provenance = load(root / 'provenance.json')
    require(provenance['no_cnn_training'] and not provenance['external_validation'], 'CLAIM_SCOPE')
    for row in provenance['artifact_source_hashes']:
        p = root / row['path']
        require(p.resolve().is_relative_to(root.resolve()) and not p.is_symlink(), 'UNSAFE_SOURCE_PATH')
        require(hashlib.sha256(p.read_bytes()).hexdigest() == row['sha256'], 'SOURCE_HASH:' + row['path'])
    found = {p.stem.removesuffix('_performance') for p in (root / 'tables/review').glob('*_performance.json')}
    require(found == set(CONTRASTS), 'NINE_MATCHED_CONTRASTS_REQUIRED')
    original = load(root / 'tables/frozen_contrasts.json') | load(root / 'tables/new_comparisons.json')
    for key in CONTRASTS:
        d = load(root / f'tables/review/{key}_performance.json')
        require(len(d['folds']) == 5 and {v['fold'] for v in d['folds']} == set(range(1, 6)), key + ':FOLDS')
        require(sum(v['n'] for v in d['folds']) == d['n'], key + ':PARTICIPANTS')
        require(sum(v['events3'] for v in d['folds']) == d['events3'], key + ':EVENTS')
        require(d['valid_ibs_draws'] == 20000 and 0 < d['valid_uno_draws'] <= 20000, key + ':RESAMPLE_SUPPORT')
        require(0 < d['null_ibs'] <= 1, key + ':NULL_IBS')
        require(all(0 <= v <= 1 for v in d['ibs'] + d['uno']), key + ':METRIC_RANGE')
        require(abs(d['delta_ipa_points'] - 100 * (d['ibs'][0] - d['ibs'][1]) / d['null_ibs']) < 1e-9, key + ':IPA_IDENTITY')
        require(abs(d['delta_uno'] - (d['uno'][1] - d['uno'][0])) < 1e-10, key + ':C_IDENTITY')
        for field in ('ibs', 'uno'):
            require(all(abs(a-b) < 1e-10 for a,b in zip(d[field], original[key][field])), key + ':ORIGINAL_POINT_ESTIMATE')
        for field in ('ibs', 'uno', 'ipa'):
            ci = d[f'delta_{field}_intervals']
            require(ci['18'][0] <= ci['9'][0] <= ci['1'][0] < ci['1'][1] <= ci['9'][1] <= ci['18'][1], key + ':INTERVAL_NESTING')
    calibrations = list((root / 'tables/review').glob('*_calibration.json'))
    require(len(calibrations) == 18, 'EIGHTEEN_CALIBRATION_ARMS_REQUIRED')
    for path in calibrations:
        d = load(path)
        require(len(d['folds']) == 5 and d['valid_bootstrap'] == 2000, path.name + ':CALIBRATION_SUPPORT')
        require(d['not_recalibrated_for_evaluation'], path.name + ':TEST_RECALIBRATION')
    for path in (root / 'tables').rglob('*.json'):
        scan(load(path), path.name)
    scan(provenance, 'provenance')
    return {'status': 'PASS_AGGREGATE_CONSISTENCY_ONLY', 'contrasts': 9,
            'calibration_arms': 18, 'claim_status': 'POST_HOC_INTERNAL_EXPLORATORY',
            'participant_reanalysis_performed': False, 'external_validation': False}


if __name__ == '__main__':
    print(json.dumps(verify()))
