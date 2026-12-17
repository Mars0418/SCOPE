import importlib.util,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from cvgte.training import read_jsonl
SPEC=importlib.util.spec_from_file_location('xyz_geo_shards',Path(__file__).resolve().parents[1]/'scripts/xyz_geometry_shards.py')
shards=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(shards)

class ShardTests(unittest.TestCase):
    def test_actual_locked_partition_is_disjoint(self):
        report=shards.check();self.assertTrue(report['disjoint']);self.assertEqual(sum(report['counts'].values()),2024)
    def test_worker_metadata_separate_and_shared_cache(self):
        with tempfile.TemporaryDirectory() as temporary:
            out=Path(temporary);(out/'geometry_cache').mkdir();destinations=[]
            def fake_prepare(directory,smoke=False):
                selected=shards.data.read_jsonl(shards.data.DIRECT/'manifest.jsonl')
                self.assertTrue(all(r['scene']==directory.name for r in selected))
                self.assertEqual((directory/'geometry_cache').resolve(),(out/'geometry_cache').resolve())
                destinations.append(str(directory));return dict(count=len(selected))
            with patch.object(shards,'OUT',out),patch.object(shards,'check',return_value={}),patch.object(shards.data,'prepare',side_effect=fake_prepare):
                for scene in shards.SCENES:shards.worker(scene)
            self.assertEqual(len(set(destinations)),4)
    def test_merge_preserves_original_order_and_unique_writer(self):
        original=read_jsonl(shards.data.DIRECT/'manifest.jsonl')
        with tempfile.TemporaryDirectory() as temporary:
            out=Path(temporary);(out/'geometry_cache').mkdir()
            (out/'geometry_provenance.json').write_text(json.dumps(dict(digest='same')))
            for scene in shards.SCENES:
                directory=out/'shards'/scene;directory.mkdir(parents=True)
                (directory/'prepare_summary.json').write_text(json.dumps(dict(depth_failures=[])))
                (directory/'geometry_provenance.json').write_text(json.dumps(dict(digest='same')))
            def rows(path):
                if Path(path)==shards.data.DIRECT/'manifest.jsonl':return original
                scene=Path(path).parent.name
                # Reverse worker order intentionally; merger must restore exact original order.
                return [dict(r,geometry_cache_path='old') for r in original[::-1] if r['scene']==scene]
            with patch.object(shards,'OUT',out),patch.object(shards,'check',return_value={}),patch.object(shards,'read_jsonl',side_effect=rows):shards.merge()
            merged=read_jsonl(out/'manifest.jsonl')
            self.assertEqual([r['sample_id'] for r in merged],[r['sample_id'] for r in original])
            self.assertEqual(len({r['sample_id'] for r in merged}),2024)
            summary=json.loads((out/'prepare_summary.json').read_text())
            self.assertEqual(summary['counts'],dict(train=1234,val=208,test=582))
if __name__=='__main__':unittest.main()
