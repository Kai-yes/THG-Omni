"""Offline checks for the real training/evaluation helpers on artificial records."""
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import demo, prepare_nextqa, score_intentbench
from scripts.nextqa import S03_build_nextqa_scene_graph as scene
from scripts.nextqa import S06_build_nextqa_predicted_graphs as merge
from scripts.intentbench import S21_score_frozen_intentbench as score
from run_thg_nextqa_graph_controls import make_shuffle_map
from run_thg_nextqa_identity_temporal import GRAPH_ROOT, transform_evidence, prepare_samples
from thg_table9_recall import measure
from thg_coverage_groups import classify

class Protocol(unittest.TestCase):
    def test_intent_alignment(self):
        from scripts.intentbench import S19_build_intentbench_scene_graph as s19
        rows = [dict(sample_id=f"IntentBench_{i:06d}") for i in range(2689)]
        aligned = s19.aligned_rows(rows)
        self.assertEqual(len(aligned), 2688)
        self.assertNotIn(rows[2675], aligned)
        self.assertEqual(len(rows), 2689)
        with self.assertRaises(ValueError):
            s19.aligned_rows(aligned)
        with self.assertRaises(ValueError):
            s19.aligned_rows(rows[:-1] + [rows[10]])

    def test_intent_preparation(self):
        from scripts.intentbench import S19_build_intentbench_scene_graph as s19
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            base = Path(directory)
            video = base / "test.mp4"
            video.touch()
            rows = [dict(sample_id=f"IntentBench_{i:06d}", question="Who is speaking?",
                         video_path=str(video)) for i in range(2689)]
            rows[2675]["video_path"] = str(base / "missing.mp4")
            manifest = base / "s18.json"
            manifest.write_text(json.dumps(rows))
            s19.prepare(SimpleNamespace(manifest=manifest, output=base, aligned=True))
            mapping = s19.read_json(base / "sample_task_map.json")
            self.assertEqual(len(mapping), 2688)
            self.assertNotIn(s19.EXCLUDED_ID, {r["sample_id"] for r in mapping})


    def test_production_paths(self):
        self.assertEqual(merge.OUTPUT_ROOT,GRAPH_ROOT)
        self.assertEqual(GRAPH_ROOT.parent.parent.parent,ROOT)

    def test_grounding(self):
        self.assertEqual(scene.infer_prompts('What color is the car?'),['person'])
        self.assertEqual(scene.infer_prompts('Where are the woman, man and boy?'),['woman','man'])
        a,b=demo.track(30,40),demo.track(40,45)
        self.assertEqual({r['relation'] for r in scene.pair_relations(a,b,100,100)},
                         {'near','left_of','above','co_present'})
        a['trajectory'].pop()
        self.assertEqual(scene.pair_relations(a,b,100,100),[])

    def test_question_views(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td)
            vid=d/'synthetic.mp4'
            vid.touch()  # prepare checks file presence only
            raw=[{'video_path':str(vid),'question':q,'sample_id':str(i)} for i,q in
                 enumerate(['What did the man do?', 'Where was the girl?'])]
            manifest=d/'tiny.json'
            manifest.write_text(json.dumps(raw))
            with redirect_stdout(StringIO()):
                scene.prepare(SimpleNamespace(manifest=manifest,expected_rows=2,output=d,expected_videos=1))
            tasks=json.loads((d/'grounding_tasks.json').read_text())
            self.assertEqual(len(tasks),1)
            self.assertEqual(tasks[0]['sam3_prompts'],['man','girl'])
            self.assertEqual([r['sam3_prompts'] for r in json.loads((d/'sample_task_map.json').read_text())],[['man'],['girl']])

    def test_leakage_guard(self):
        with self.assertRaises(RuntimeError):
            scene.assert_no_forbidden_fields([{'nested':{'solution':'x'}}])

    def test_ablation_isolation(self):
        obj=demo.example()
        clean=obj['thg_wo_identity']['temporal_evidence']
        self.assertEqual(clean['node_id'],'person')
        self.assertNotIn('person_1',clean['free_description'])
        self.assertEqual(clean['start_ratio'],.25)
        untimed=obj['thg_wo_temporal']['temporal_evidence']
        self.assertEqual(untimed['node_id'],'person_1')
        self.assertNotIn('evidence_ratios',untimed)
        self.assertNotIn('start_ratio',untimed)
        raw=json.dumps(obj['claim'])
        self.assertEqual(transform_evidence(raw,'thg_matched_graph',[]),(raw,0))

    def test_shuffle(self):
        samples=[{'sample_id':str(i),'video_id':str(i//2)} for i in range(8)]
        mapping=make_shuffle_map(samples)
        self.assertEqual(set(mapping),set(mapping.values()))
        self.assertTrue(all(int(a)//2!=int(b)//2 for a,b in mapping.items()))
        self.assertEqual(mapping,make_shuffle_map(samples))
        with self.assertRaises(RuntimeError):
            make_shuffle_map(samples[:3])

    def test_temporal_sets(self):
        self.assertEqual([r['group'] for r in demo.example()['coverage']],['None','Partial','Full'])
        x=measure([(0,.4),(.25,.5),(.75,1)],[(0,.25),(.75,1)])
        self.assertAlmostEqual(x['share'],.75)
        self.assertAlmostEqual(x['tiou'],2/3)
        self.assertEqual(classify(x['recall']),'Full')
        self.assertEqual(measure([],[(0,1)])['zero'],1)

    def test_label_sets(self):
        self.assertEqual(score.normalize_letters(['C','A','C']),('A','C'))
        self.assertAlmostEqual(score.f1_set(['A'],['A','C']),2/3)

    def test_aligned_scoring(self):
        ds=['Socialiq']*2356+['EMER']*133+['MDPE']*200
        qa=[dict(source=k,answer='yes' if k=='MDPE' else ['A']) for k in ds]
        manifest=[dict(sample_id=f'IntentBench_{i:06d}',original_row_index=i) for i in range(len(ds))]
        preds=[dict(id=x['sample_id'],prediction='yes',prediction_set=['A']) for x in manifest]
        preds.pop(2675)
        preds[0]['prediction_set']=None
        result=score_intentbench.score(preds,manifest,qa)
        self.assertAlmostEqual(result['overall_pct'],100*2687/2688)
        self.assertEqual(result['invalid_counted_as_zero'],{'Socialiq':1})
        with self.assertRaises(ValueError):
            score_intentbench.score(preds[:-1]+preds[:1],manifest,qa)

    def test_manifest_separation(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            (folder/'42.mp4').touch()
            row=dict(video='42',qid='9',type='CH',answer='3',question='Who waved?',
                     **{f'a{i}':str(i) for i in range(5)})
            index={'NExTQA_test_00000':dict(question_sha256=prepare_nextqa.hashlib.sha256(b'Who waved?').hexdigest())}
            samples,answers,_=prepare_nextqa.convert([row],folder,index)
            self.assertNotIn('answer',samples[0])
            self.assertEqual(answers[0]['answer_index'],3)
            path=folder/'test.json'
            path.write_text(json.dumps(samples))
            self.assertEqual(len(prepare_samples(path)),1)
            row['question']='Different?'
            with self.assertRaises(ValueError):
                prepare_nextqa.convert([row],folder,index)

    def test_group_sizes(self):
        with tempfile.TemporaryDirectory() as tmp:
            data=json.loads(subprocess.check_output([sys.executable,'-B',str(ROOT/'score_nextqa_human_groups.py'),
                            '--labels-only','--output-dir',tmp],text=True))
            self.assertEqual(data['uncertain_questions'],38)
            self.assertEqual(data['group_counts'],dict(all_resolved_questions=8526,person_identification=23,
                human_action=6130,temporal_reasoning=4298,human_interaction=833,general_non_human=1662,other_human=663))

if __name__=='__main__':
    unittest.main()
