"""Demonstrate the graph and scoring functions using invented data only."""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.nextqa import S03_build_nextqa_scene_graph as scene
from scripts.nextqa import S06_build_nextqa_predicted_graphs as semantic
from run_thg_nextqa_identity_temporal import transform_evidence
from thg_table9_recall import measure
from thg_coverage_groups import classify

def track(x,y):
    return dict(trajectory=[dict(frame=t,center=[x+t,y]) for t in range(3)])

def example():
    a,b = track(20,30),track(42,38)
    claim = semantic.semantic_claims({'annotation':{'action_segments':[{
        'node_id':'person_1', 'free_description':'person_1 waves', 'start_ratio':.25, 'end_ratio':.5,
        'evidence_ratios':[.375]}]}})[0]
    result = {'input':'synthetic example', 'prompts':scene.infer_prompts('Why did the man wave to the woman?'),
              'relations':scene.pair_relations(a,b,100,100),'claim':claim}
    for arm in ['thg_wo_identity','thg_wo_temporal']:
        text,changes = transform_evidence(json.dumps(claim),arm,['person_1'])
        result[arm] = json.loads(text)
    result['coverage'] = []
    for segments in [[],[(.25,.375)],[(.125,.5)]]:
        score=measure(segments,[(.25,.5)])
        result['coverage'].append(dict(selected=segments, group=classify(score['recall']),
                                       recall=score['recall'],tIoU=score['tiou']))
    return result

if __name__=='__main__':
    print(json.dumps(example(),indent=2))
