"""Score a new 2,688-row prediction file on the aligned IntentBench subset."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import thg_paths as paths
from scripts.intentbench import S21_score_frozen_intentbench as s21

MANIFEST = paths.ROOT/'outputs/intentbench/s18_frozen_manifest/intentbench_s18_inference_safe_2689.json'

def unique(rows):
    by_id = {}
    for r in rows:
        sid = s21.sample_id(r)
        if not sid or sid in by_id:
            raise ValueError('Missing or duplicate ID')
        by_id[sid] = r
    return by_id

def score(predictions, manifest, qa):
    predictions, manifest = unique(predictions), unique(manifest)
    if len(manifest)!=2689 or len(qa)!=2689 or len(predictions)!=2688 or set(predictions)!=set(manifest)-{'IntentBench_002675'}:
        raise ValueError('Expect 2689 aligned rows and all predictions except IntentBench_002675')
    indices = [r['original_row_index'] for r in manifest.values()]
    if any(type(i) is not int for i in indices) or set(indices)!=set(range(2689)):
        raise ValueError('Expected a unique QA index for each item')
    totals, scores, invalid = Counter(),Counter(),Counter()
    if len({p.get('condition') for p in predictions.values()}) != 1:
        raise ValueError('Use one prediction condition at a time')
    for sid, row in predictions.items():
        item = manifest[sid]
        ref = qa[item['original_row_index']]
        ds = ref['source']
        if ds not in s21.EXPECTED_COUNTS or item.get('source',item.get('dataset',ds))!=ds or row.get('dataset',ds)!=ds:
            raise ValueError(f'Dataset mismatch for {sid}')
        totals[ds]+=1
        gold = (s21.normalize_yes_no if ds=='MDPE' else s21.normalize_letters)(ref['answer'])
        try:
            if ds=='MDPE':
                answer=s21.normalize_yes_no(row.get('prediction'))
            else:
                values = row.get('prediction_set')
                if not isinstance(values,list) or not values or any(str(v).strip().upper() not in set('ABCDEF') for v in values):
                    raise ValueError('Missing or invalid parsed option list')
                answer=s21.normalize_letters(values)
                if ds=='Socialiq' and len(answer)!=1:
                    raise ValueError('Expected a single choice')
        except (ValueError,RuntimeError):
            invalid[ds]+=1
            continue
        if ds=='EMER':
            scores[ds]+=s21.f1_set(answer,gold)
            scores['exact']+=answer==gold
            scores['precision']+=s21.precision_set(answer,gold)
            scores['recall']+=s21.recall_set(answer,gold)
        else:
            scores[ds]+=answer==gold
    if dict(totals)!=s21.EXPECTED_COUNTS:
        raise ValueError('Source counts differ from the aligned protocol')
    return dict(counts=totals, invalid_counted_as_zero=invalid,
                accuracy_or_sample_f1_pct={k:100*scores[k]/n for k,n in totals.items()},
                emer_pct={k:100*scores[k]/totals['EMER'] for k in ('precision','recall','exact')},
                overall_pct=100*sum(scores[k] for k in totals)/len(predictions))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('predictions',type=Path)
    p.add_argument('--manifest',type=Path,default=MANIFEST)
    p.add_argument('--qa',type=Path,default=paths.INTENT/'videos/qa.json')
    args=p.parse_args()
    rows=s21.load_json(args.predictions)
    manifest=s21.resolve_manifest_rows(s21.load_json(args.manifest))
    result=score(rows,manifest,s21.load_json(args.qa))
    result.update(prediction_sha256=s21.sha256(args.predictions),manifest_sha256=s21.sha256(args.manifest),
                  qa_sha256=s21.sha256(args.qa),qa_matches_reference=s21.sha256(args.qa)==s21.EXPECTED_QA_HASH)
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main()
