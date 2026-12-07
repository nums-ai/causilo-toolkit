"""Tiny mocked network/archive contracts only; no source data is downloaded."""
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from tfm_toolkit.tools.evaluation.label_error_detection import fetch_sources as f


class Response(io.BytesIO):
    status = 200
    headers = {'ETag': 'fixture'}
    def __init__(self, data, url):
        super().__init__(data)
        self.url = url
    def geturl(self):
        return self.url


@contextmanager
def allocation():
    with patch.object(f.platform, 'system', return_value='Linux'), patch.dict(os.environ, {'SLURM_JOB_ID': '1234', 'SLURM_CPUS_PER_TASK': '2', 'SLURMD_NODENAME': 'fixture-worker', 'SLURM_JOB_NODELIST': 'fixture-worker'}):
        yield


class SourceFetchContracts(unittest.TestCase):
    def test_remote_cpu_guard_precedes_any_io(self):
        with patch.object(f, 'urlopen', side_effect=AssertionError('network forbidden')), tempfile.TemporaryDirectory() as temp:
            with patch.object(f.platform, 'system', return_value='Darwin'), self.assertRaisesRegex(RuntimeError, 'remote Linux'):
                f.acquire_source('car_evaluation', temp, cpus=2)
            with allocation(), self.assertRaisesRegex(RuntimeError, 'equal allocated'):
                f.acquire_source('car_evaluation', temp, cpus=1)
            with allocation(), self.assertRaises(RuntimeError):
                f.acquire_source('car_evaluation', temp, cpus=14)
            with allocation(), patch.dict(os.environ, {'SLURMD_NODENAME': ''}), self.assertRaisesRegex(RuntimeError, 'worker context'):
                f.acquire_source('car_evaluation', temp, cpus=2)
            self.assertEqual(list(Path(temp).iterdir()), [])

    def test_uci_receipt_preserves_filename_hash_count_and_terms(self):
        spec = dict(f.SOURCES['car_evaluation'], rows={'car.data': 2})
        raw = b'vhigh,vhigh,2,2,small,low,unacc\nlow,low,4,4,big,high,acc\n'
        terms = b'This dataset is licensed under https://creativecommons.org/licenses/by/4.0/'
        def fetch(url, timeout):
            return Response(terms if url == spec['uci_page'] else raw, url)
        with tempfile.TemporaryDirectory() as temp, allocation(), patch.dict(f.SOURCES, {'car_evaluation': spec}), patch.object(f, 'urlopen', side_effect=fetch):
            receipt = f.acquire_source('car_evaluation', temp, cpus=2)
            final = Path(temp) / 'car_evaluation'
            self.assertEqual((final / 'car.data').read_bytes(), raw)
            self.assertEqual(receipt['source_sha256']['car.data'], hashlib.sha256(raw).hexdigest())
            self.assertEqual(receipt['observed_rows'], {'car.data': 2})
            self.assertEqual(receipt['permitted_use'], 'research_benchmark')
            self.assertIn(spec['uci_page'], receipt['terms_evidence'])
            self.assertEqual(json.loads((final / 'receipt.json').read_text()), receipt)
            with self.assertRaises(FileExistsError):
                f.acquire_source('car_evaluation', temp, cpus=2)

    def test_counts_hash_replay_and_missing_terms_fail_without_final_receipt(self):
        raw = b'vhigh,vhigh,2,2,small,low,unacc\n'
        for mode in ['count', 'hash', 'terms']:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temp, allocation():
                spec = dict(f.SOURCES['car_evaluation'], rows={'car.data': 2 if mode == 'count' else 1})
                with patch.dict(f.SOURCES, {'car_evaluation': spec}), patch.object(f, 'urlopen', side_effect=lambda url, timeout: Response(raw, url)):
                    expected = {'car.data': '0' * 64} if mode == 'hash' else None
                    with self.assertRaises((ValueError, RuntimeError)):
                        f.acquire_source('car_evaluation', temp, cpus=2, expected_hashes=expected)
                self.assertFalse((Path(temp) / 'car_evaluation').exists())

    def test_prepared_credit_is_never_automatically_approved(self):
        with tempfile.TemporaryDirectory() as temp, allocation(), patch.object(f, 'urlopen', side_effect=AssertionError('no Kaggle network')):
            root = Path(temp)
            original = root / 'creditcard.csv'
            original.write_text(','.join(f.CREDIT_COLUMNS) + '\n' + ','.join(['0'] * len(f.CREDIT_COLUMNS)) + '\n')
            spec = dict(f.SOURCES['credit_fraud'], rows={'creditcard.csv': 1})
            with patch.dict(f.SOURCES, {'credit_fraud': spec}):
                with self.assertRaisesRegex(RuntimeError, 'user-prepared'):
                    f.acquire_source('credit_fraud', root / 'out', cpus=2)
                receipt = f.acquire_source('credit_fraud', root / 'out', cpus=2, prepared_credit=original)
            for field in ['permitted_use', 'terms_evidence', 'provenance_urls']:
                self.assertNotIn(field, receipt)
            self.assertEqual(receipt['source_authority_verification'], 'pending')
            self.assertIn('pending', receipt['retrievals'][0]['authority_verification'])

    def test_compas_exact_hash_does_not_establish_data_rights(self):
        raw = (','.join(f.COMPAS_COLUMNS) + '\n' + ','.join(['0'] * len(f.COMPAS_COLUMNS)) + '\n').encode()
        spec = dict(f.SOURCES['compas'], rows={'propublica_data_for_fairml.csv': 1})
        with tempfile.TemporaryDirectory() as temp, allocation(), patch.dict(f.SOURCES, {'compas': spec}), patch.object(f, 'urlopen', side_effect=lambda url, timeout: Response(raw, url)):
            with self.assertRaisesRegex(ValueError, 'COMPAS source SHA256'):
                f.acquire_source('compas', temp, cpus=2)
            with patch.object(f, 'COMPAS_SHA256', hashlib.sha256(raw).hexdigest()):
                receipt = f.acquire_source('compas', temp, cpus=2)
            self.assertIn('separate third-party data rights', receipt['terms_verification'])
            self.assertEqual(receipt['source_revision'], f.FAIRML_REVISION)
            self.assertNotIn('permitted_use', receipt)
            self.assertNotIn('terms_evidence', receipt)

    def test_zip_extracts_only_exact_original_member(self):
        with tempfile.TemporaryDirectory() as temp, allocation():
            root = Path(temp)
            archive = root / 'fixture.zip'
            with zipfile.ZipFile(archive, 'w') as z:
                z.writestr(f.DRY_BEAN_MEMBER, b'tiny xlsx stand-in; not actual data')
                z.writestr('../../escape', b'forbidden')
            output = root / 'Dry_Bean_Dataset.xlsx'
            f._extract_bean(archive, output, cpus=2)
            self.assertEqual(output.read_bytes(), b'tiny xlsx stand-in; not actual data')
            self.assertEqual(sorted(p.name for p in root.iterdir()), ['Dry_Bean_Dataset.xlsx', 'fixture.zip'])
            with zipfile.ZipFile(archive, 'w') as z:
                z.writestr('wrong.xlsx', b'wrong')
            with self.assertRaisesRegex(ValueError, 'exactly one'):
                f._extract_bean(archive, root / 'other.xlsx', cpus=2)
            with zipfile.ZipFile(archive, 'w') as z:
                z.writestr(f.DRY_BEAN_MEMBER, b'1234')
            with patch.object(f, 'MAX_XLSX', 3), self.assertRaises(ValueError):
                f._extract_bean(archive, root / 'oversized.xlsx', cpus=2)

    def test_download_rejects_mirrors_partial_and_oversized_responses(self):
        with tempfile.TemporaryDirectory() as temp, allocation():
            path = Path(temp) / 'source'
            with patch.object(f, 'urlopen', return_value=Response(b'x', 'https://mirror.invalid/source')), self.assertRaises(RuntimeError):
                f._download('https://archive.ics.uci.edu/source', path, limit=10, cpus=2)
            response = Response(b'x', 'https://archive.ics.uci.edu/source')
            response.status = 206
            with patch.object(f, 'urlopen', return_value=response), self.assertRaises(RuntimeError):
                f._download(response.url, path, limit=10, cpus=2)
            with patch.object(f, 'urlopen', return_value=Response(b'1234', 'https://archive.ics.uci.edu/source')), self.assertRaises(ValueError):
                f._download('https://archive.ics.uci.edu/source', path, limit=3, cpus=2)

    def test_adult_counts_all_original_test_rows_without_upstream_header_drop(self):
        with tempfile.TemporaryDirectory() as temp, allocation():
            path = Path(temp) / 'adult.test'
            row = ','.join(['value'] * len(f.ADULT_COLUMNS))
            path.write_text('|1x3 Cross validator\n' + row + '\n' + row + '\n\n')
            self.assertEqual(f._rows(path, columns=f.ADULT_COLUMNS, header=False, adult_test=True, cpus=2), 2)

    def test_fixed_inventory_full_counts(self):
        self.assertEqual({name: sum(spec['rows'].values()) for name, spec in f.SOURCES.items()}, {
            'adult': 48842, 'mushrooms': 8124, 'car_evaluation': 1728,
            'dry_bean': 13611, 'compas': 6172, 'credit_fraud': 284807,
        })
        self.assertIn(f.FAIRML_REVISION, next(iter(f.SOURCES['compas']['urls'].values())))


if __name__ == '__main__':
    unittest.main()
