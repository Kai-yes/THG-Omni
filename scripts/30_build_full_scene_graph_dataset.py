import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import thg_paths as _thg

import json
from pathlib import Path


# =====================================================
# PATHS
# =====================================================

SAMPLE_PATH = _thg.ROOT / 'outputs/sample_lists/all_samples.json'


NODE_DIR = _thg.ROOT / 'outputs/video_scene_graph/full_nodes'


REL_DIR = _thg.ROOT / 'outputs/video_scene_graph/full_relations'


OUTPUT_DIR = _thg.ROOT / 'outputs/video_scene_graph/full_dataset'

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


OUTPUT_PATH = OUTPUT_DIR / "full_video_scene_graph_dataset.json"



# =====================================================
# Utils
# =====================================================

def load_json(path):

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as f:
        return json.load(f)



def save_json(data,path):

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=2
        )



# =====================================================
# Main
# =====================================================

def main():

    print("="*80)
    print("Building full video scene graph dataset")
    print("="*80)


    samples = load_json(SAMPLE_PATH)


    sample_map = {
        x["sample_id"]:x
        for x in samples
    }


    nodes_files = list(
        NODE_DIR.glob("*_nodes.json")
    )


    results=[]

    missing_nodes=0
    missing_relations=0


    for idx,node_file in enumerate(nodes_files,1):

        sid = node_file.name.replace(
            "_nodes.json",
            ""
        )


        print(
            f"[{idx}/{len(nodes_files)}]",
            sid
        )


        if sid not in sample_map:
            print(
                "[WARN] sample missing",
                sid
            )
            continue


        sample = sample_map[sid]


        # -------------------------
        # nodes
        # -------------------------

        nodes_data = load_json(
            node_file
        )


        # -------------------------
        # relations
        # -------------------------

        relation_file = (
            REL_DIR /
            f"{sid}_relations.json"
        )


        if relation_file.exists():

            relation_data = load_json(
                relation_file
            )

            relations = relation_data.get(
                "relations",
                []
            )

        else:

            missing_relations += 1

            relations=[]



        graph_item={

            "sample_id":
                sid,


            "dataset":
                sample["dataset"],


            "video":
                sample["relative_video_path"],


            "video_path":
                sample.get(
                    "video_path",
                    ""
                ),


            "question":
                sample.get(
                    "problem",
                    ""
                ),


            "options":
                sample.get(
                    "options",
                    []
                ),


            "answer":
                sample.get(
                    "answer",
                    ""
                ),



            "scene_graph":
            {

                "nodes":
                    nodes_data["nodes"],


                "relations":
                    relations

            },


            "source":

            {

                "sam3_grounding":
                    nodes_data.get(
                        "grounding_file",
                        ""
                    ),

                "node_file":
                    str(node_file),

                "relation_file":
                    str(relation_file)

            }

        }


        results.append(
            graph_item
        )



    save_json(
        results,
        OUTPUT_PATH
    )


    print()
    print("="*80)
    print("[OK] Full scene graph dataset generated")
    print("="*80)

    print(
        "Samples:",
        len(results)
    )

    print(
        "Missing relations:",
        missing_relations
    )

    print(
        "Output:",
        OUTPUT_PATH
    )


    if results:

        print("\nPreview:")

        x=results[0]

        print(
            "id:",
            x["sample_id"]
        )

        print(
            "nodes:",
            len(
                x["scene_graph"]["nodes"]
            )
        )

        print(
            "relations:",
            len(
                x["scene_graph"]["relations"]
            )
        )



if __name__=="__main__":

    main()
