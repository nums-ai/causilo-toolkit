"""Validate supplied private human-audit records; never certify human evidence.

The source inventory is JSON ``{"rows": [{"row_id": str, "observed_label":
label}, ...]}``. Rankings bind that inventory and original file hashes, with
queues containing queue_id, role, review_ids and (for candidate/comparators)
ranked_row_ids, a full inventory permutation whose prefix is the review queue.
All hashes of JSON values use canonical_sha256; artifact hashes use raw bytes.

Decisions bind source/ranking hashes and contain exactly the review-queue union.
Each record repeats its source row_id/observed_label and two reviewer votes.
Two matching definitive votes are required; an adjudicator may not override
agreement. For disagreement the distinct third must match a definitive primary;
disagreements without a third vote are unresolved; ambiguous votes stay unconfirmed.
An error is confirmed only with evidence_ref, a different corrected_label,
corrected_label_verified=true and correction_verification_ref. Each ranked
queue also records producer/backend/model/mode/checkpoint/OOF/split provenance.
Optional provenance files establish byte identity only. These are
recorded assertions, not verification of their truth or human independence.
Labels are nonempty strings or finite JSON numbers, never booleans. Strings
are exact class values; equal numeric values (including 1 and 1.0) are the same
label. No dataset taxonomy or admissible replacement class is invented here;
the correction's validity within the real taxonomy needs external verification.

CLI output contains aggregate counts only. Inputs and per-row evidence stay
private. This evaluator is separate from the synthetic/full-goal gate.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re


POLICY = 'two_definitive_agree_v2'
SAMPLING = 'sha256_seed_row_id_v1'


def canonical_sha256(value):
    """SHA256 of sorted-key, compact UTF-8 JSON, with no NaN or ASCII escaping."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _hash(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def _label(value):
    return _text(value) or type(value) is int or (type(value) is float and math.isfinite(value))


def _same_label(left, right):
    if type(left) in (int, float) and type(right) in (int, float):
        return left == right
    return canonical_sha256(left) == canonical_sha256(right)


def _ids(values):
    return (isinstance(values, list) and all(_text(v) for v in values)
            and len(values) == len(set(values)))


def _read(path):
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            _require(key not in result, 'Duplicate JSON object keys are forbidden.')
            result[key] = value
        return result
    def invalid_constant(_):
        raise ValueError('Nonfinite JSON values are forbidden.')
    return json.loads(Path(path).read_text(), object_pairs_hook=unique_keys,
                      parse_constant=invalid_constant)


def random_control_ids(row_ids, seed, budget):
    """Frozen uniform hash-order control over the complete source inventory."""
    return sorted(row_ids, key=lambda row: (canonical_sha256([SAMPLING, seed, row]), row))[:budget]


def _instant(value):
    _require(_text(value), 'Frozen timestamps must be explicit UTC instants.')
    try:
        parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError as error:
        raise ValueError('Invalid frozen timestamp.') from error
    _require(parsed.tzinfo is not None and parsed.utcoffset() == timezone.utc.utcoffset(parsed),
             'Frozen timestamps must be explicit UTC instants.')
    return parsed


def evaluate_audit(manifest_path, *, source_paths, rankings_path, decisions_path, provenance_paths=None):
    """Check private files against a frozen manifest; return aggregates only.

    source_paths maps the exact declared source filenames to local private paths.
    One declared file is the bound JSON row inventory. Its derivation from raw
    originals, permission, real reviewer identity, blinding and freeze chronology
    still require external evidence review. No caller flag can enable a claim.
    """
    manifest, rankings, decisions = map(_read, (manifest_path, rankings_path, decisions_path))
    _require(all(isinstance(v, dict) and type(v.get('schema_version')) is int and v['schema_version'] == 1
                 for v in (manifest, rankings, decisions)), 'Require schema_version=1 objects.')
    _require(manifest.get('decision_policy') == POLICY, 'Unknown decision policy.')
    _require(_instant(manifest.get('rankings_frozen_at')) <
             _instant(manifest.get('adjudication_started_at')),
             'Rankings must be recorded frozen before adjudication starts.')
    source = manifest.get('source', {})
    _require(isinstance(source, dict), 'Source declaration is required.')
    hashes = source.get('files_sha256')
    _require(isinstance(hashes, dict) and hashes and
             all(_text(k) and _hash(v) for k, v in hashes.items()), 'Invalid source hashes.')
    _require(set(source_paths) == set(hashes), 'Supply exactly the frozen source files.')
    _require(all(file_sha256(source_paths[k]) == v for k, v in hashes.items()),
             'Source bytes differ from the frozen hashes.')
    _require(source.get('permitted_use') == 'research_benchmark' and
             isinstance(source.get('provenance_urls'), list) and source['provenance_urls'] and
             all(_text(v) and v.startswith('https://') for v in source['provenance_urls']) and
             isinstance(source.get('terms_evidence'), list) and source['terms_evidence'] and
             all(_text(v) for v in source['terms_evidence']),
             'Require recorded source provenance and research permission evidence.')
    _require(source.get('rows_file') in hashes, 'Declare the private source row inventory file.')
    inventory = _read(source_paths[source['rows_file']])
    _require(isinstance(inventory, dict) and isinstance(inventory.get('rows'), list)
             and inventory['rows'], 'Source row inventory is required.')
    rows = inventory['rows']
    _require(all(isinstance(row, dict) and set(row) == {'row_id', 'observed_label'} and
                 _text(row['row_id']) and _label(row['observed_label']) for row in rows),
             'Source rows require unique IDs and nonmissing observed labels.')
    row_ids = [row['row_id'] for row in rows]
    _require(_ids(row_ids), 'Duplicate source row IDs.')
    labels = {row['row_id']: row['observed_label'] for row in rows}
    ranking_hash = manifest.get('rankings_sha256')
    _require(_hash(ranking_hash) and file_sha256(rankings_path) == ranking_hash,
             'Ranking artifact bytes differ from the frozen hash.')
    _require(rankings.get('source_sha256') == hashes and
             canonical_sha256(rankings.get('rows')) == canonical_sha256(rows),
             'Rankings must bind the exact source hashes and ordered row inventory.')
    _require(decisions.get('source_sha256') == hashes and decisions.get('rankings_sha256') == ranking_hash,
             'Decisions must bind the frozen source and ranking artifacts.')
    budget = manifest.get('review_budget')
    _require(type(budget) is int and 0 < budget <= len(rows), 'Review budget must be positive.')
    queues = rankings.get('queues')
    _require(isinstance(queues, list) and queues and all(isinstance(q, dict) for q in queues),
             'Explicit review queues are required.')
    _require(_ids([q.get('queue_id') for q in queues]), 'Review queue IDs must be unique.')
    roles = [q.get('role') for q in queues]
    _require(roles.count('candidate') == 1 and roles.count('random_control') == 1 and
             roles.count('comparator') >= 1 and set(roles) <= {'candidate', 'comparator', 'random_control'},
             'Require one candidate, fixed comparators and one random control.')
    _require(manifest.get('queues_sha256') == canonical_sha256(queues),
             'Queues differ from their frozen hash.')
    random = manifest.get('random_control', {})
    _require(isinstance(random, dict) and random.get('sampling') == SAMPLING and
             type(random.get('seed')) is int, 'Declare the frozen random-control sampling rule/seed.')
    union, artifact_hashes = set(), set()
    for queue in queues:
        ids = queue.get('review_ids')
        _require(_ids(ids) and len(ids) == budget and set(ids) <= set(row_ids),
                 'Every queue must contain the same positive budget of distinct source IDs.')
        if queue['role'] == 'random_control':
            _require(ids == random_control_ids(row_ids, random['seed'], budget),
                     'Random control differs from its frozen full-source sample.')
        else:
            ranking = queue.get('ranked_row_ids')
            _require(_ids(ranking) and set(ranking) == set(row_ids) and ranking[:budget] == ids,
                     'Review queue must be the prefix of its complete frozen ranking.')
            _require(_text(queue.get('method')) and _hash(queue.get('config_sha256')),
                     'Record method and configuration identity for every ranking.')
            provenance = queue.get('provenance', {})
            _require(isinstance(provenance, dict) and set(provenance) == {
                         'backend', 'model_version', 'checkpoint_identity', 'execution_mode', 'method_version',
                         'producer_commit', 'oof_cache_sha256', 'split_sha256', 'package_versions'} and
                     all(_text(provenance.get(k)) for k in
                         ('backend', 'model_version', 'checkpoint_identity', 'execution_mode', 'method_version')) and
                     isinstance(provenance.get('producer_commit'), str) and
                     re.fullmatch('[0-9a-f]{40}', provenance['producer_commit']) is not None and
                     all(_hash(provenance.get(k)) for k in ('oof_cache_sha256', 'split_sha256')) and
                     isinstance(provenance.get('package_versions'), dict) and provenance['package_versions'] and
                     all(_text(k) and _text(v) for k, v in provenance['package_versions'].items()),
                     'Record backend, model, checkpoint, mode, method, commit, OOF/split and package provenance.')
            artifact_hashes.update((queue['config_sha256'], provenance['oof_cache_sha256'], provenance['split_sha256']))
        union.update(ids)
    provenance_paths = {} if provenance_paths is None else provenance_paths
    _require(isinstance(provenance_paths, dict) and set(provenance_paths) <= artifact_hashes,
             'Provenance files must name declared config, OOF or split hashes only.')
    _require(all(file_sha256(path) == digest for digest, path in provenance_paths.items()),
             'Supplied provenance artifact bytes differ from their declared hash.')
    _require(manifest.get('reviewed_union_sha256') == canonical_sha256(sorted(union)),
             'Review union differs from its frozen hash.')
    reviewers = manifest.get('reviewers', {})
    _require(isinstance(reviewers, dict) and _ids(reviewers.get('primary')) and
             len(reviewers['primary']) == 2 and _text(reviewers.get('adjudicator')) and
             reviewers['adjudicator'] not in reviewers['primary'],
             'Require two distinct primary reviewers and a distinct third adjudicator.')
    records = decisions.get('records')
    _require(isinstance(records, list) and all(isinstance(r, dict) for r in records),
             'Private decision records are required.')
    _require(_ids([r.get('row_id') for r in records]) and
             set(r['row_id'] for r in records) == union,
             'Decisions must contain exactly the review union, once per row.')
    outcomes = {}
    for record in records:
        row = record['row_id']
        _require('observed_label' in record and _same_label(record['observed_label'], labels[row]),
                 'Decision observed label differs from the bound source row.')
        votes = record.get('reviews')
        _require(isinstance(votes, list) and len(votes) == 2 and all(isinstance(v, dict) for v in votes) and
                 _ids([v.get('reviewer_id') for v in votes]) and
                 set(v['reviewer_id'] for v in votes) == set(reviewers['primary']),
                 'Require both declared primary reviewers exactly once.')
        _require(all(v.get('decision') in ('error', 'correct', 'ambiguous') for v in votes),
                 'Invalid primary decision.')
        first, second = (v['decision'] for v in votes)
        third = record.get('adjudication')
        if first == second and first != 'ambiguous':
            _require(third is None, 'Adjudication cannot override two agreeing definitive reviewers.')
            outcome = first
        elif third is None:
            outcome = 'ambiguous' if first == second == 'ambiguous' else 'unresolved'
        else:
            _require(isinstance(third, dict) and third.get('reviewer_id') == reviewers['adjudicator'] and
                     third.get('decision') in ('error', 'correct', 'ambiguous'),
                     'Resolution requires the declared distinct third reviewer.')
            decision = third['decision']
            if decision != 'ambiguous' and decision in (first, second):
                outcome = decision
            else:
                outcome = 'ambiguous' if decision == 'ambiguous' or first == second == 'ambiguous' else 'unresolved'
        if outcome == 'error':
            _require(_text(record.get('evidence_ref')) and _label(record.get('corrected_label')) and
                     not _same_label(record['corrected_label'], labels[row]) and
                     record.get('corrected_label_verified') is True and
                     _text(record.get('correction_verification_ref')),
                     'Confirmed errors require evidence and a verified different corrected label.')
        outcomes[row] = outcome
    arms = {}
    for queue in queues:
        counts = {name: sum(outcomes[row] == name for row in queue['review_ids'])
                  for name in ('error', 'correct', 'ambiguous', 'unresolved')}
        arms[queue['queue_id']] = dict(role=queue['role'], reviews=budget,
                                      confirmed_errors=counts.pop('error'), **counts)
        arms[queue['queue_id']]['confirmed_errors_per_100_reviews'] = (
            100 * arms[queue['queue_id']]['confirmed_errors'] / budget)
        if queue['role'] != 'random_control':
            arms[queue['queue_id']].update(method=queue['method'], config_sha256=queue['config_sha256'],
                                          provenance=queue['provenance'],
                                          provenance_execution_verification='declared; externally unverified')
    candidate = next(v for v in arms.values() if v['role'] == 'candidate')
    strongest = max(v['confirmed_errors'] for v in arms.values() if v['role'] == 'comparator')
    gain = 100 * (candidate['confirmed_errors'] - strongest) / budget
    return dict(scope='supplied private audit record validation only', arms=arms,
                review_budget=budget, reviewed_union_rows=len(union),
                unique_outcomes={k: sum(v == k for v in outcomes.values())
                                 for k in ('error', 'correct', 'ambiguous', 'unresolved')},
                comparator_scope='strongest among supplied frozen comparator queues only',
                gain_vs_strongest_supplied_comparator_per_100_reviews=gain,
                target_gain_per_100_reviews=5, numeric_target_met=(20 * (candidate['confirmed_errors'] - strongest) >= budget),
                claim_allowed=False, external_evidence_verification='pending',
                verified_provenance_file_sha256=sorted(provenance_paths),
                provenance_file_verification='Matching bytes establish file identity only, not source execution or aligned OOF generation.',
                limitations='Supplied records cannot establish genuine human independence, blinding, '
                            'source permission, source-inventory derivation, freeze chronology or correction truth.',
                manifest_sha256=file_sha256(manifest_path), rankings_sha256=ranking_hash,
                decisions_sha256=file_sha256(decisions_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--rankings', type=Path, required=True)
    parser.add_argument('--decisions', type=Path, required=True)
    parser.add_argument('--source-file', action='append', required=True, metavar='NAME=PRIVATE_PATH')
    parser.add_argument('--provenance-file', action='append', default=[], metavar='SHA256=PRIVATE_PATH',
                        help='Optionally verify declared config/OOF/split artifact bytes; never execution certification.')
    parser.add_argument('--output', type=Path, help='Aggregate JSON only; per-row inputs stay private.')
    args = parser.parse_args()
    sources = {}
    for item in args.source_file:
        name, separator, path = item.partition('=')
        if not separator or not name or not path or name in sources:
            parser.error('Declare each source filename exactly once as NAME=PRIVATE_PATH.')
        sources[name] = Path(path)
    provenance = {}
    for item in args.provenance_file:
        digest, separator, path = item.partition('=')
        if not separator or not _hash(digest) or not path or digest in provenance:
            parser.error('Declare each provenance artifact once as SHA256=PRIVATE_PATH.')
        provenance[digest] = Path(path)
    private_inputs = [args.manifest, args.rankings, args.decisions, *sources.values(), *provenance.values()]
    if args.output and args.output.resolve() in {p.resolve() for p in private_inputs}:
        parser.error('Aggregate output must not overwrite a private input artifact.')
    try:
        result = evaluate_audit(args.manifest, source_paths=sources, rankings_path=args.rankings,
                                decisions_path=args.decisions, provenance_paths=provenance)
    except (ValueError, TypeError, KeyError, OSError) as error:
        # Do not print private paths, row IDs or evidence from malformed inputs.
        parser.exit(2, f'Audit record validation failed ({type(error).__name__}); inspect private inputs.\n')
    body = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if args.output:
        args.output.write_text(body)
    else:
        print(body, end='')


if __name__ == '__main__':
    main()
