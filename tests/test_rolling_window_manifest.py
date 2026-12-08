"""Compact manifest ranks, exact dependencies, atomicity and streaming release."""

from dataclasses import replace
from hashlib import sha256
import gc
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
import weakref

from tfm_toolkit.tools.evaluation.rolling_forecast_backtests import Observation, Window
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.window_manifest import SQLiteWindowManifest


def window(origin=3,series="A",value=42.125,targets=(4.,None)):
    return Window.from_observations(configuration="fixture/D",series_id=series,target="target",origin=origin,
        timestamps=(origin+1,origin+2),targets=targets,
        observations=(Observation(origin-1,value,origin-1),Observation(origin,3.,origin),
                      Observation(origin+1,8.,origin-1,"calendar")))


class WindowManifestTests(unittest.TestCase):
    def test_normal_metadata_typed_ranks_order_and_exact_validation(self):
        data=[window(10),window(-2),window(2),window(3,"Ω")]
        provenance={"dataset":"synthetic","revision":"α","hashes":["abc"],"settings":{"seed":42}}
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"manifest.sqlite"
            with SQLiteWindowManifest.build(path,iter(data),provenance,
                    locator=lambda w,i:{"dataset":"source.arrow","row":i}) as manifest:
                self.assertEqual(manifest.count,4)
                self.assertEqual(manifest._connection.execute("PRAGMA cache_size").fetchone()[0],-8192)
                self.assertEqual(manifest._connection.execute("PRAGMA temp_store").fetchone()[0],1)
                self.assertEqual(manifest._connection.execute("PRAGMA journal_mode").fetchone()[0],"delete")
                self.assertEqual(manifest.metadata["provenance"],provenance)
                expected=sorted(data,key=lambda w:w.inputs.key)
                self.assertEqual([record["origin"] for record in manifest.iter_records()],[-2,2,10,3])
                for rank,item in enumerate(expected):
                    self.assertEqual(manifest.rank(item.inputs.key),rank)
                    record=manifest.validate(item)
                    self.assertEqual(record["timestamps"],item.inputs.timestamps)
                    self.assertEqual((record["valid_targets"],record["missing_targets"]),(1,1))
                    self.assertEqual((record["history_length"],record["known_future_length"]),(2,1))
                self.assertEqual([r["source_index"] for r in manifest.iter_records(False)],[0,1,2,3])
                self.assertEqual(manifest.fingerprint(),sha256(path.read_bytes()).hexdigest())
                altered=manifest.metadata
                altered["provenance"]["revision"]="changed"
                self.assertEqual(manifest.metadata["provenance"]["revision"],"α")
                with self.assertRaises(sqlite3.OperationalError):
                    manifest._connection.execute("DELETE FROM windows")
            with SQLiteWindowManifest(path) as reopened:
                self.assertEqual(reopened.count,4)
            with sqlite3.connect(path) as check:
                columns={row[1] for row in check.execute("PRAGMA table_info(windows)")}
                self.assertNotIn("history_json",columns)
                self.assertNotIn("targets_json",columns)
                texts=" ".join(str(v) for row in check.execute("SELECT * FROM windows") for v in row)
                self.assertNotIn("42.125",texts)

    def test_source_order_does_not_change_canonical_logical_digest_or_rank(self):
        data=[window(10),window(-2),window(2)]
        with tempfile.TemporaryDirectory() as directory:
            with SQLiteWindowManifest.build(Path(directory)/"a.sqlite",data,{"data":"same"}) as a:
                with SQLiteWindowManifest.build(Path(directory)/"b.sqlite",reversed(data),{"data":"same"}) as b:
                    self.assertEqual(a.metadata["canonical_sha256"],b.metadata["canonical_sha256"])
                    self.assertNotEqual(a.metadata["source_order_sha256"],b.metadata["source_order_sha256"])
                    for item in data:
                        self.assertEqual(a.rank(item.inputs.key),b.rank(item.inputs.key))

    def test_missing_keys_and_changed_inputs_targets_timestamps_are_rejected(self):
        data=window()
        with tempfile.TemporaryDirectory() as directory:
            with SQLiteWindowManifest.build(Path(directory)/"m.sqlite",[data],{}) as manifest:
                with self.assertRaises(KeyError):
                    manifest.rank(("fixture/D","unknown","target",3))
                with self.assertRaises(KeyError):
                    manifest.validate(replace(data,inputs=replace(data.inputs,series_id="unknown")))
                changes=[replace(data,targets=(9.,None)),replace(data,inputs=replace(data.inputs,timestamps=(4,6))),
                    replace(data,inputs=replace(data.inputs,history=(replace(data.inputs.history[0],value=99.),)+data.inputs.history[1:])),
                    replace(data,inputs=replace(data.inputs,known_future=(replace(data.inputs.known_future[0],value=99.),)))]
                for changed in changes:
                    with self.subTest(changed=changed),self.assertRaisesRegex(ValueError,"differ"):
                        manifest.validate(changed)

    def test_duplicate_invalid_metadata_and_bad_future_boundary_leave_no_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory)
            for name,values,metadata,locator in [
                ("duplicate",[window(),window()],{},None),
                ("nonjson",[window()],{"object":object()},None),
                ("nan",[window()],{"number":float("nan")},None),
                ("keys",[window()],{1:"not a JSON key"},None),
                ("locator",[window()],{},lambda w,i:{"bad":object()}),
            ]:
                with self.subTest(name=name),self.assertRaises(ValueError):
                    SQLiteWindowManifest.build(base/(name+".sqlite"),values,metadata,locator)
                self.assertFalse((base/(name+".sqlite")).exists())
            valid=window()
            # Constructed public input can still be malformed before execution;
            # manifest build must revalidate rather than trusting old validation.
            object.__setattr__(valid.inputs,"history",valid.inputs.history+(Observation(4,999.,4),))
            with self.assertRaises(ValueError):
                SQLiteWindowManifest.build(base/"future.sqlite",[valid],{})
            self.assertEqual(list(base.iterdir()),[])

    def test_signed_int64_origin_is_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            for origin in (2**63,-2**63-1,True):
                item=window(origin)
                with self.subTest(origin=origin),self.assertRaisesRegex(ValueError,"signed-int64"):
                    SQLiteWindowManifest.build(Path(directory)/"invalid.sqlite",[item],{})

    def test_interrupted_build_no_overwrite_and_publication_race_preserve_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory)
            path=base/"manifest.sqlite"
            def interrupted():
                yield window()
                raise InterruptedError("source interrupted")
            with self.assertRaises(InterruptedError):
                SQLiteWindowManifest.build(path,interrupted(),{})
            self.assertEqual(list(base.iterdir()),[])
            path.write_bytes(b"prior destination")
            with self.assertRaises(FileExistsError):
                SQLiteWindowManifest.build(path,[window()],{})
            self.assertEqual(path.read_bytes(),b"prior destination")
            path.unlink()
            def race(pointer,index):
                path.write_bytes(b"other publisher")
                return {}
            with self.assertRaises(FileExistsError):
                SQLiteWindowManifest.build(path,[window()],{},race)
            self.assertEqual(path.read_bytes(),b"other publisher")
            self.assertEqual([p.name for p in base.iterdir()],["manifest.sqlite"])

    def test_reader_detects_count_or_structural_metadata_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"manifest.sqlite"
            SQLiteWindowManifest.build(path,[window()],{}).close()
            with sqlite3.connect(path) as edit:
                edit.execute("UPDATE windows SET history_length=999")
            with self.assertRaisesRegex(ValueError,"structural digest"):
                SQLiteWindowManifest(path)
            path.unlink()
            SQLiteWindowManifest.build(path,[window()],{}).close()
            with sqlite3.connect(path) as edit:
                edit.execute("DELETE FROM windows")
            with self.assertRaisesRegex(ValueError,"count"):
                SQLiteWindowManifest(path)
            path.unlink()
            SQLiteWindowManifest.build(path,[window()],{}).close()
            with sqlite3.connect(path) as edit:
                metadata=json.loads(edit.execute("SELECT metadata FROM header").fetchone()[0])
                metadata["schema"]=2
                edit.execute("UPDATE header SET metadata=?",(json.dumps(metadata),))
            with self.assertRaisesRegex(ValueError,"header"):
                SQLiteWindowManifest(path)

    def test_generator_windows_are_released_between_items(self):
        references=[]
        def streamed():
            for index in range(8):
                gc.collect()
                self.assertTrue(all(ref() is None for ref in references))
                item=window(3+index)
                references.append(weakref.ref(item))
                yield item
                del item
        with tempfile.TemporaryDirectory() as directory:
            with SQLiteWindowManifest.build(Path(directory)/"stream.sqlite",streamed(),{}) as manifest:
                self.assertEqual(manifest.count,8)
            gc.collect()
            self.assertTrue(all(ref() is None for ref in references))


if __name__=="__main__":
    unittest.main()
