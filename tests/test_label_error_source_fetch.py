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
    with patch.object(f, '_load_source_locks', return_value={}), patch.object(f.platform, 'system', return_value='Linux'), patch.dict(os.environ, {'SLURM_JOB_ID': '1234', 'SLURM_CPUS_PER_TASK': '2', 'SLURMD_NODENAME': 'fixture-worker', 'SLURM_JOB_NODELIST': 'fixture-worker'}):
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

    def test_required_packaged_lock_cannot_disappear_or_be_malformed(self):
        with tempfile.TemporaryDirectory() as temp:
            package = Path(temp)
            with patch.object(f, 'files', return_value=package), self.assertRaisesRegex(ValueError, 'Required packaged'):
                f._load_source_locks()
            path = package / 'dataset_sources.lock.json'
            for content in ['not-json', '{"version":2,"datasets":{}}', '{"version":1,"datasets":[]}', '{"version":1,"datasets":{}}']:
                path.write_text(content)
                with patch.object(f, 'files', return_value=package), self.assertRaises(ValueError):
                    f._load_source_locks()
            entries = {name: {'sha256': {filename: '0' * 64 for filename in f.SOURCES[name]['rows']},
                              'full_source_rows': f.SOURCES[name]['rows']}
                       for name in ('adult', 'mushrooms', 'car_evaluation', 'dry_bean')}
            path.write_text(json.dumps({'version': 1, 'datasets': entries}))
            with patch.object(f, 'files', return_value=package):
                self.assertEqual(f._load_source_locks(), entries)

    def test_canonical_lock_mismatch_and_explicit_override_are_rejected(self):
        raw = b'vhigh,vhigh,2,2,small,low,unacc\n'
        actual = hashlib.sha256(raw).hexdigest()
        spec = dict(f.SOURCES['car_evaluation'], rows={'car.data': 1})
        lock = {'car_evaluation': {'sha256': {'car.data': '0' * 64}, 'full_source_rows': {'car.data': 1}}}
        with tempfile.TemporaryDirectory() as temp, allocation(), patch.dict(f.SOURCES, {'car_evaluation': spec}), patch.object(f, '_load_source_locks', return_value=lock), patch.object(f, 'urlopen', side_effect=lambda url, timeout: Response(raw, url)) as network:
            with self.assertRaisesRegex(ValueError, 'canonical repository source SHA256'):
                f.acquire_source('car_evaluation', temp, cpus=2)
            network.reset_mock()
            with self.assertRaisesRegex(ValueError, 'cannot override'):
                f.acquire_source('car_evaluation', temp, cpus=2, expected_hashes={'car.data': actual})
            network.assert_not_called()
            lock['car_evaluation']['full_source_rows']['car.data'] = 1728
            with self.assertRaisesRegex(ValueError, 'lock schema/record counts'):
                f.acquire_source('car_evaluation', temp, cpus=2)
            network.assert_not_called()

    def test_fixed_inventory_full_counts(self):
        self.assertEqual({name: sum(spec['rows'].values()) for name, spec in f.SOURCES.items()}, {
            'adult': 48842, 'mushrooms': 8124, 'car_evaluation': 1728,
            'dry_bean': 13611, 'compas': 6172, 'credit_fraud': 284807,
        })
        self.assertIn(f.FAIRML_REVISION, next(iter(f.SOURCES['compas']['urls'].values())))


class OfficialCreditContracts(unittest.TestCase):
    def fixture(self):
        csv_bytes = (','.join(f.CREDIT_COLUMNS) + '\n' +
                     ','.join(['0'] * len(f.CREDIT_COLUMNS)) + '\n' +
                     ','.join(['1'] * len(f.CREDIT_COLUMNS)) + '\n').encode()
        metadata = {'ownerRef': 'mlg-ulb', 'ref': 'mlg-ulb/creditcardfraud',
                    'currentVersionNumber': 3, 'totalBytes': len(csv_bytes),
                    'licenseName': f.KAGGLE_LICENSE,
                    'versions': [{'versionNumber': 3, 'status': 'Ready'}]}
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
            archive.writestr('creditcard.csv', csv_bytes)
            archive.writestr('../../do-not-extract', b'forbidden')
        return csv_bytes, metadata, buffer.getvalue()

    def responder(self, metadata, archive, *, target=None, extra_redirect=False):
        target = target or ('https://storage.googleapis.com:443' + f.KAGGLE_OBJECT_PATH +
                            '?X-Goog-Signature=DO_NOT_RECORD&X-Goog-Credential=OPAQUE')
        calls = []
        def open_response(url, *, cpus):
            calls.append(url)
            if url == f.KAGGLE_METADATA_URL:
                response = Response(json.dumps(metadata).encode(), url)
                response.headers = {'Content-Type': 'application/json'}
            elif url == f.KAGGLE_DOWNLOAD_URL:
                response = Response(b'API body is not read', url)
                response.status = 302
                response.headers = {'Location': target}
            elif url == target:
                response = Response(archive, url)
                response.headers = {'Content-Type': 'application/zip', 'Content-Length': str(len(archive))}
                if extra_redirect:
                    response.status = 302
                    response.headers = {'Location': 'https://mirror.invalid/forbidden'}
            else:
                raise AssertionError('No arbitrary request is permitted')
            return response
        return open_response, calls

    def test_official_opt_in_streams_fixed_source_and_redacts_signed_query(self):
        csv_bytes, metadata, archive = self.fixture()
        responder, calls = self.responder(metadata, archive)
        spec = dict(f.SOURCES['credit_fraud'], rows={'creditcard.csv': 2})
        with tempfile.TemporaryDirectory() as temp, allocation(), patch.dict(f.SOURCES, {'credit_fraud': spec}), patch.object(f, 'KAGGLE_CSV_BYTES', len(csv_bytes)), patch.object(f, '_kaggle_open', side_effect=responder):
            receipt = f.acquire_source('credit_fraud', temp, cpus=2, official_credit=True)
            final = Path(temp) / 'credit_fraud'
            self.assertEqual((final / 'creditcard.csv').read_bytes(), csv_bytes)
            self.assertEqual((final / 'archive.zip').read_bytes(), archive)
            original_metadata = (final / 'publisher-metadata.json').read_bytes()
            self.assertEqual(receipt['publisher_metadata_sha256'], hashlib.sha256(original_metadata).hexdigest())
            self.assertEqual(receipt['source_sha256'], {'creditcard.csv': hashlib.sha256(csv_bytes).hexdigest()})
            self.assertEqual(receipt['archive_sha256'], {'archive.zip': hashlib.sha256(archive).hexdigest()})
            self.assertEqual(receipt['observed_rows'], {'creditcard.csv': 2})
            self.assertEqual(receipt['permitted_use'], 'research_benchmark')
            self.assertIn('aggregate_results_only', receipt['publication_scope'])
            self.assertFalse(receipt['canonical_csv_sha256_known'])
            serialized = json.dumps(receipt)
            self.assertNotIn('DO_NOT_RECORD', serialized)
            self.assertNotIn('OPAQUE', serialized)
            self.assertEqual(receipt['retrievals'][1]['resolved_url'], 'https://storage.googleapis.com' + f.KAGGLE_OBJECT_PATH)
            self.assertEqual(len(calls), 3)
            self.assertNotIn('do-not-extract', [item.name for item in final.iterdir()])

    def test_metadata_identity_changes_fail_before_archive_request(self):
        csv_bytes, original, archive = self.fixture()
        changes = [dict(ownerRef='mirror'), dict(ref='mirror/creditcardfraud'),
                   dict(currentVersionNumber=4), dict(currentVersionNumber=True),
                   dict(totalBytes=len(csv_bytes) + 1), dict(licenseName='CC0'),
                   dict(versions=[{'versionNumber': 3, 'status': 'Pending'}])]
        for changed in changes:
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as temp, allocation(), patch.object(f, 'KAGGLE_CSV_BYTES', len(csv_bytes)):
                metadata = dict(original, **changed)
                responder, calls = self.responder(metadata, archive)
                with patch.object(f, '_kaggle_open', side_effect=responder), self.assertRaisesRegex(ValueError, 'identity'):
                    f.acquire_source('credit_fraud', temp, cpus=2, official_credit=True)
                self.assertEqual(calls, [f.KAGGLE_METADATA_URL])
                self.assertFalse((Path(temp) / 'credit_fraud').exists())

    def test_special_redirect_allowance_is_exact_and_single_hop(self):
        csv_bytes, metadata, archive = self.fixture()
        targets = ['http://storage.googleapis.com' + f.KAGGLE_OBJECT_PATH,
                   'https://storage.googleapis.com:444' + f.KAGGLE_OBJECT_PATH,
                   'https://mirror.invalid' + f.KAGGLE_OBJECT_PATH,
                   'https://storage.googleapis.com/wrong.zip?DO_NOT_RECORD',
                   'https://user:password@storage.googleapis.com' + f.KAGGLE_OBJECT_PATH,
                   'https://storage.googleapis.com' + f.KAGGLE_OBJECT_PATH + '#fragment']
        for target in targets:
            with self.subTest(target=target), tempfile.TemporaryDirectory() as temp, allocation(), patch.object(f, 'KAGGLE_CSV_BYTES', len(csv_bytes)):
                responder, calls = self.responder(metadata, archive, target=target)
                with patch.object(f, '_kaggle_open', side_effect=responder), self.assertRaisesRegex(RuntimeError, 'authority/path') as raised:
                    f.acquire_source('credit_fraud', temp, cpus=2, official_credit=True)
                self.assertNotIn('DO_NOT_RECORD', str(raised.exception))
                self.assertEqual(len(calls), 2)
        with tempfile.TemporaryDirectory() as temp, allocation(), patch.object(f, 'KAGGLE_CSV_BYTES', len(csv_bytes)):
            responder, calls = self.responder(metadata, archive, extra_redirect=True)
            with patch.object(f, '_kaggle_open', side_effect=responder), self.assertRaisesRegex(RuntimeError, 'another redirect'):
                f.acquire_source('credit_fraud', temp, cpus=2, official_credit=True)
            self.assertEqual(len(calls), 3)

    def test_size_limits_and_exact_root_member(self):
        csv_bytes, metadata, archive = self.fixture()
        with tempfile.TemporaryDirectory() as temp, allocation(), patch.object(f, 'KAGGLE_CSV_BYTES', len(csv_bytes)):
            responder, _ = self.responder(metadata, archive)
            with patch.object(f, '_kaggle_open', side_effect=responder), patch.object(f, 'MAX_KAGGLE_ARCHIVE', 2), self.assertRaisesRegex(ValueError, 'oversized'):
                f.acquire_source('credit_fraud', temp, cpus=2, official_credit=True)
            root = Path(temp)
            for filename, content in [('wrong.csv', csv_bytes), ('creditcard.csv', b'wrong size')]:
                path = root / 'fixture.zip'
                with zipfile.ZipFile(path, 'w') as zipped:
                    zipped.writestr(filename, content)
                with self.assertRaisesRegex(ValueError, 'pinned size'):
                    f._extract_credit(path, root / 'creditcard.csv', cpus=2)
            # Duplicate root entries are rejected; traversal-only paths are never extracted.
            path = root / 'fixture.zip'
            with zipfile.ZipFile(path, 'w') as zipped:
                zipped.writestr('creditcard.csv', csv_bytes)
                with self.assertWarns(UserWarning):
                    zipped.writestr('creditcard.csv', csv_bytes)
            with self.assertRaises(ValueError):
                f._extract_credit(path, root / 'creditcard.csv', cpus=2)
            with zipfile.ZipFile(path, 'w') as zipped:
                zipped.writestr('../creditcard.csv', csv_bytes)
            with self.assertRaises(ValueError):
                f._extract_credit(path, root / 'creditcard.csv', cpus=2)
            response = Response(b'1234', 'https://storage.googleapis.com' + f.KAGGLE_OBJECT_PATH)
            response.headers = {}
            with self.assertRaisesRegex(ValueError, 'bounded download'):
                f._stream_kaggle(response, root / 'too-large.zip', limit=3, cpus=2)

    def test_opt_in_is_mutually_exclusive_and_requires_worker_context(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(f, '_kaggle_open', side_effect=AssertionError('network forbidden')):
            with patch.object(f.platform, 'system', return_value='Darwin'), self.assertRaises(RuntimeError):
                f.acquire_source('credit_fraud', temp, cpus=2, official_credit=True)
            with allocation():
                for name, prepared, flag in [('mushrooms', None, True), ('credit_fraud', '/unused/creditcard.csv', True),
                                              ('credit_fraud', None, 'yes')]:
                    with self.assertRaises(ValueError):
                        f.acquire_source(name, temp, cpus=2, prepared_credit=prepared, official_credit=flag)
        self.assertEqual(f.KAGGLE_CSV_BYTES, 150828752)
        self.assertEqual(f.MAX_KAGGLE_ARCHIVE, 128 * 1024 * 1024)

    def test_no_auth_opener_and_sanitized_errors(self):
        from urllib.error import URLError
        captured = {}
        class Opener:
            def open(self, request, timeout):
                captured['request'] = request
                raise URLError('signed?DO_NOT_RECORD')
        with allocation(), patch.object(f, 'build_opener', return_value=Opener()) as build, self.assertRaises(RuntimeError) as raised:
            f._kaggle_open('https://storage.googleapis.com' + f.KAGGLE_OBJECT_PATH + '?DO_NOT_RECORD', cpus=2)
        self.assertNotIn('DO_NOT_RECORD', str(raised.exception))
        self.assertEqual(build.call_args.args[0].proxies, {})
        self.assertIsInstance(build.call_args.args[1], f._NoRedirect)
        self.assertNotIn('Authorization', captured['request'].headers)
        self.assertNotIn('Cookie', captured['request'].headers)


if __name__ == '__main__':
    unittest.main()
