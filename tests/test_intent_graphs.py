"""Exercise the IntentBench file handoff using temporary synthetic inputs."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.intentbench import S19_build_intentbench_scene_graph as geometry
from scripts.intentbench import S31R_build_predicted_intentbench_graphs as merge
from scripts.intentbench import S31V_build_shuffled_graph_control as shuffle


class IntentGraphFiles(unittest.TestCase):
    def test_merge_and_shuffle(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            s18, s19 = root / "manifest.json", root / "geometry"
            jobs, annotations = root / "jobs.jsonl", root / "annotations.json"
            matched, shuffled = root / "matched", root / "shuffled"
            rows = [dict(sample_id=f"IntentBench_{i:06d}") for i in range(2689)]
            s18.write_text(json.dumps(rows))
            ids = [row["sample_id"] for row in geometry.aligned_rows(rows)]
            (s19 / "graphs").mkdir(parents=True)
            for sid in ids:
                (s19 / "graphs" / f"{sid}.json").write_text(json.dumps({
                    "sample_id": sid, "structured_evidence_text": "Synthetic track " + sid
                }))
            videos = [
                dict(annotation_job_id=str(i), video_key=str(i), sample_ids=ids[i::632],
                     source_group=str(i % 3), benchmark_ground_truth_used=False,
                     benchmark_question_text_used=False, benchmark_options_used=False,
                     benchmark_solution_used=False, historical_prediction_used=False)
                for i in range(632)
            ]
            jobs.write_text("\n".join(json.dumps(v) for v in videos))
            annotations.write_text(json.dumps([
                dict(annotation_job_id=str(i), schema_valid=True, annotation={})
                for i in range(632)
            ]))
            with patch.object(geometry, "DEFAULT_MANIFEST", s18), patch.multiple(
                merge, S19_ROOT=s19, S31P_MANIFEST=jobs, S31Q_ANNOTATIONS=annotations,
                OUTPUT_ROOT=matched
            ):
                merge.main()
            with patch.multiple(shuffle, MANIFEST=jobs, SOURCE_ROOT=matched, OUTPUT_ROOT=shuffled):
                shuffle.main()
            pairs = json.loads((shuffled / "s31v_shuffle_mapping.json").read_text())
            self.assertEqual(len(pairs), 2688)
            self.assertEqual(set(ids), {p["target_sample_id"] for p in pairs})
            self.assertTrue(all(p["target_video_key"] != p["donor_video_key"] for p in pairs))
            for folder in (matched, shuffled):
                self.assertTrue((folder / "s19_exclusion_aware_audit.json").is_file())
                self.assertEqual({p.stem for p in (folder / "graphs").glob("*.json")}, set(ids))
