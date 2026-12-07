"""Tiny generated audit contracts only: no real rows or human evidence."""
import copy
import json
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest

from tfm_toolkit.tools.evaluation.label_error_detection.audit import (
    canonical_sha256, evaluate_audit, file_sha256, random_control_ids,
)


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.rows = [{'row_id': f'generated-{i}', 'observed_label': 'a'} for i in range(4)]
        self.ids = [r['row_id'] for r in self.rows]
        self.write('original.csv', 'generated fixture only\n')
        self.write('rows.json', {'rows': self.rows})
        self.sources = {name: self.root / name for name in ('original.csv', 'rows.json')}
        hashes = {name: file_sha256(path) for name, path in self.sources.items()}
        queues = []
        for name, ids in [('candidate', self.ids), ('comparator', list(reversed(self.ids)))]:
            queues.append(dict(queue_id=name, role=name, review_ids=ids[:2], ranked_row_ids=ids,
                               method='generated-only', config_sha256=canonical_sha256({}),
                               provenance=dict(backend='fixture', model_version='fixture', checkpoint_identity='fixture',
                                               execution_mode='fixture', method_version='fixture', producer_commit='1'*40,
                                               oof_cache_sha256='2'*64, split_sha256='3'*64, package_versions={'fixture': '1'})))
        queues.append(dict(queue_id='random', role='random_control',
                           review_ids=random_control_ids(self.ids, 42, 2)))
        self.rankings = dict(schema_version=1, source_sha256=hashes, rows=copy.deepcopy(self.rows), queues=queues)
        self.manifest = dict(schema_version=1, source=dict(files_sha256=hashes, rows_file='rows.json',
                             permitted_use='research_benchmark', provenance_urls=['https://example.invalid/fixture'],
                             terms_evidence=['generated assertion, not permission evidence']),
                             review_budget=2, decision_policy='two_definitive_agree_v2',
                             reviewers=dict(primary=['generated-r1', 'generated-r2'], adjudicator='generated-r3'),
                             random_control=dict(seed=42, sampling='sha256_seed_row_id_v1'),
                             rankings_frozen_at='2026-01-01T00:00:00Z',
                             adjudication_started_at='2026-01-02T00:00:00Z')
        self.decisions = dict(schema_version=1, source_sha256=hashes,
                              records=[self.record(row, 'error' if i < 2 else 'correct')
                                       for i, row in enumerate(self.ids)])
        self.seal()

    def write(self, name, value):
        (self.root / name).write_text(value if isinstance(value, str) else json.dumps(value))

    def record(self, row, decision):
        return dict(row_id=row, observed_label='a',
                    reviews=[dict(reviewer_id=r, decision=decision) for r in ('generated-r1', 'generated-r2')],
                    evidence_ref='private:generated-evidence', corrected_label='b',
                    corrected_label_verified=True, correction_verification_ref='private:generated-verification')

    def seal(self):
        self.write('rankings.json', self.rankings)
        self.manifest['rankings_sha256'] = file_sha256(self.root / 'rankings.json')
        self.manifest['queues_sha256'] = canonical_sha256(self.rankings['queues'])
        union = sorted({r for q in self.rankings['queues'] for r in q['review_ids']})
        self.manifest['reviewed_union_sha256'] = canonical_sha256(union)
        self.decisions['rankings_sha256'] = self.manifest['rankings_sha256']

    def evaluate(self):
        self.write('manifest.json', self.manifest)
        self.write('decisions.json', self.decisions)
        return evaluate_audit(self.root / 'manifest.json', source_paths=self.sources,
                              rankings_path=self.root / 'rankings.json', decisions_path=self.root / 'decisions.json')

    def test_target_and_random_control_are_aggregate_only_never_claim(self):
        result = self.evaluate()
        self.assertEqual(result['arms']['candidate']['confirmed_errors_per_100_reviews'], 100)
        self.assertEqual(result['arms']['comparator']['confirmed_errors_per_100_reviews'], 0)
        self.assertTrue(result['numeric_target_met'])
        self.assertFalse(result['claim_allowed'])
        self.assertEqual(result['arms']['random']['reviews'], 2)
        for row_id in self.ids:
            self.assertNotIn(row_id, json.dumps(result))
        self.assertNotIn('private:', json.dumps(result))

    def test_boolean_schema_version_is_not_version_one(self):
        for artifact in (self.manifest, self.rankings, self.decisions):
            artifact['schema_version'] = True
            self.seal()
            with self.assertRaisesRegex(ValueError, 'schema_version'):
                self.evaluate()
            artifact['schema_version'] = 1
            self.seal()

    def test_cli_emits_only_aggregates_and_refuses_private_input_overwrite(self):
        self.evaluate()
        command = [sys.executable, '-m', 'tfm_toolkit.tools.evaluation.label_error_detection.audit',
                   '--manifest', str(self.root / 'manifest.json'), '--rankings', str(self.root / 'rankings.json'),
                   '--decisions', str(self.root / 'decisions.json')]
        for name, path in self.sources.items():
            command.extend(['--source-file', f'{name}={path}'])
        result = subprocess.run(command, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(json.loads(result.stdout)['claim_allowed'])
        for row in self.ids:
            self.assertNotIn(row, result.stdout)
        before = (self.root / 'decisions.json').read_bytes()
        result = subprocess.run(command + ['--output', str(self.root / 'decisions.json')],
                                capture_output=True, text=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual((self.root / 'decisions.json').read_bytes(), before)

    def test_provenance_cannot_export_arbitrary_row_data(self):
        self.rankings['queues'][0]['provenance']['row_ids'] = self.ids
        self.seal()
        with self.assertRaisesRegex(ValueError, 'provenance'):
            self.evaluate()

    def test_no_gain_against_supplied_comparator(self):
        for record in self.decisions['records']:
            record['reviews'] = [dict(reviewer_id=r, decision='error') for r in ('generated-r1', 'generated-r2')]
        result = self.evaluate()
        self.assertEqual(result['gain_vs_strongest_supplied_comparator_per_100_reviews'], 0)
        self.assertFalse(result['numeric_target_met'])

    def test_strongest_of_multiple_supplied_comparators_controls_target(self):
        second = copy.deepcopy(self.rankings['queues'][0])
        second.update(queue_id='second-comparator', role='comparator')
        self.rankings['queues'].append(second)
        self.seal()
        result = self.evaluate()
        self.assertFalse(result['numeric_target_met'])
        self.assertEqual(result['gain_vs_strongest_supplied_comparator_per_100_reviews'], 0)

    def test_equal_numeric_label_representations_are_not_corrections(self):
        self.rows[0]['observed_label'] = 1
        self.write('rows.json', {'rows': self.rows})
        hashes = {name: file_sha256(path) for name, path in self.sources.items()}
        self.manifest['source']['files_sha256'] = hashes
        self.rankings.update(source_sha256=hashes, rows=copy.deepcopy(self.rows))
        self.decisions['source_sha256'] = hashes
        self.decisions['records'][0].update(observed_label=1, corrected_label=1.0)
        self.seal()
        with self.assertRaisesRegex(ValueError, 'verified different'):
            self.evaluate()

    def test_disagreement_requires_third_to_resolve(self):
        record = self.decisions['records'][0]
        record['reviews'][1]['decision'] = 'correct'
        self.assertEqual(self.evaluate()['arms']['candidate']['unresolved'], 1)
        record['adjudication'] = dict(reviewer_id='generated-r3', decision='error')
        self.assertEqual(self.evaluate()['arms']['candidate']['confirmed_errors'], 2)
        record['adjudication']['decision'] = 'correct'
        self.assertEqual(self.evaluate()['arms']['candidate']['confirmed_errors'], 1)

    def test_lone_error_with_ambiguous_vote_is_not_confirmation(self):
        record = self.decisions['records'][0]
        record['reviews'][1]['decision'] = 'ambiguous'
        self.assertEqual(self.evaluate()['arms']['candidate']['unresolved'], 1)
        record['adjudication'] = dict(reviewer_id='generated-r3', decision='ambiguous')
        self.assertEqual(self.evaluate()['arms']['candidate']['ambiguous'], 1)
        record['adjudication']['decision'] = 'error'
        self.assertEqual(self.evaluate()['arms']['candidate']['confirmed_errors'], 2)

    def test_two_ambiguous_remain_unconfirmed(self):
        for vote in self.decisions['records'][0]['reviews']:
            vote['decision'] = 'ambiguous'
        self.assertEqual(self.evaluate()['arms']['candidate']['ambiguous'], 1)

    def test_third_only_definitive_vote_cannot_confirm_error(self):
        record = self.decisions['records'][0]
        for vote in record['reviews']:
            vote['decision'] = 'ambiguous'
        record['adjudication'] = dict(reviewer_id='generated-r3', decision='error')
        result = self.evaluate()
        self.assertEqual(result['arms']['candidate']['confirmed_errors'], 1)
        self.assertEqual(result['arms']['candidate']['ambiguous'], 1)
        record['reviews'][0]['decision'] = 'correct'
        self.assertEqual(self.evaluate()['arms']['candidate']['unresolved'], 1)

    def test_provenance_identity_is_required_and_optional_bytes_are_verified(self):
        provenance = self.rankings['queues'][0].pop('provenance')
        self.seal()
        with self.assertRaisesRegex(ValueError, 'provenance'):
            self.evaluate()
        self.rankings['queues'][0]['provenance'] = provenance
        self.write('oof.bin', 'generated cache bytes only')
        digest = file_sha256(self.root / 'oof.bin')
        provenance['oof_cache_sha256'] = digest
        self.seal()
        result = self.evaluate()
        self.assertEqual(result['verified_provenance_file_sha256'], [])
        self.assertFalse(result['claim_allowed'])
        inputs = dict(source_paths=self.sources, rankings_path=self.root / 'rankings.json',
                      decisions_path=self.root / 'decisions.json', provenance_paths={digest: self.root / 'oof.bin'})
        result = evaluate_audit(self.root / 'manifest.json', **inputs)
        self.assertEqual(result['verified_provenance_file_sha256'], [digest])
        self.write('oof.bin', 'tampered generated bytes')
        with self.assertRaisesRegex(ValueError, 'artifact bytes'):
            evaluate_audit(self.root / 'manifest.json', **inputs)

    def test_adjudicator_cannot_override_agreement(self):
        self.decisions['records'][0]['adjudication'] = dict(reviewer_id='generated-r3', decision='correct')
        with self.assertRaisesRegex(ValueError, 'override'):
            self.evaluate()

    def test_missing_duplicate_or_extra_decision_rows_fail(self):
        original = copy.deepcopy(self.decisions['records'])
        for records in (original[:-1], original + [original[0]],
                        original + [self.record('unknown-generated', 'correct')]):
            self.decisions['records'] = records
            with self.assertRaisesRegex(ValueError, 'exactly the review union'):
                self.evaluate()

    def test_reviewer_identity_checks(self):
        self.manifest['reviewers']['adjudicator'] = 'generated-r1'
        with self.assertRaisesRegex(ValueError, 'distinct'):
            self.evaluate()
        self.manifest['reviewers']['adjudicator'] = 'generated-r3'
        self.decisions['records'][0]['reviews'][1]['reviewer_id'] = 'generated-r1'
        with self.assertRaisesRegex(ValueError, 'primary reviewers'):
            self.evaluate()
        self.decisions['records'][0]['reviews'][1] = dict(reviewer_id='generated-r2', decision='correct')
        self.decisions['records'][0]['adjudication'] = dict(reviewer_id='generated-r1', decision='error')
        with self.assertRaisesRegex(ValueError, 'distinct third'):
            self.evaluate()

    def test_queue_budget_duplicates_ranking_and_control_fail_closed(self):
        original = copy.deepcopy(self.rankings)
        for mutate in (
            lambda q: q[0]['review_ids'].pop(),
            lambda q: q[0]['review_ids'].__setitem__(1, q[0]['review_ids'][0]),
            lambda q: q[1].__setitem__('queue_id', q[0]['queue_id']),
            lambda q: q[0].__setitem__('ranked_row_ids', list(reversed(self.ids))),
            lambda q: q[2].__setitem__('review_ids', list(reversed(q[2]['review_ids']))),
        ):
            self.rankings = copy.deepcopy(original)
            mutate(self.rankings['queues'])
            self.seal()
            with self.assertRaises(ValueError):
                self.evaluate()
        self.rankings = original
        self.seal()
        for budget in (0, True, 3):
            self.manifest['review_budget'] = budget
            with self.assertRaises(ValueError):
                self.evaluate()

    def test_errors_require_evidence_verified_different_correction(self):
        record = self.decisions['records'][0]
        for key, value in [('evidence_ref', ''), ('corrected_label', None), ('corrected_label', 'a'),
                           ('corrected_label_verified', False), ('correction_verification_ref', '')]:
            original = record[key]
            record[key] = value
            with self.assertRaisesRegex(ValueError, 'verified different'):
                self.evaluate()
            record[key] = original

    def test_source_ranking_queue_union_hashes_checked_against_files(self):
        self.write('original.csv', 'tampered generated fixture')
        with self.assertRaisesRegex(ValueError, 'Source bytes'):
            self.evaluate()
        self.write('original.csv', 'generated fixture only\n')
        self.write('rankings.json', {})
        with self.assertRaises(ValueError):
            self.evaluate()
        self.seal()
        for field in ('queues_sha256', 'reviewed_union_sha256'):
            original = self.manifest[field]
            self.manifest[field] = '0' * 64
            with self.assertRaises(ValueError):
                self.evaluate()
            self.manifest[field] = original

    def test_source_inventory_and_decision_labels_must_match(self):
        self.rankings['rows'][0]['observed_label'] = 'changed'
        self.seal()
        with self.assertRaisesRegex(ValueError, 'row inventory'):
            self.evaluate()
        self.rankings['rows'] = copy.deepcopy(self.rows)
        self.seal()
        self.decisions['records'][0]['observed_label'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'bound source row'):
            self.evaluate()

    def test_permission_and_freeze_are_required_but_not_certified(self):
        self.manifest['source']['terms_evidence'] = []
        with self.assertRaisesRegex(ValueError, 'permission evidence'):
            self.evaluate()
        self.manifest['source']['terms_evidence'] = ['generated-only']
        self.manifest['rankings_frozen_at'] = self.manifest['adjudication_started_at']
        with self.assertRaisesRegex(ValueError, 'before adjudication'):
            self.evaluate()


if __name__ == '__main__':
    unittest.main()
