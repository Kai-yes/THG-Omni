"""
Build Full Video Scene Graph Nodes from SAM3 grounding results.

Input:
    SAM3 full person grounding json files

Output:
    Full scene graph node json files

Node types:
    - person
    - scene
"""


import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import thg_paths as _thg

import json
from pathlib import Path


# ======================================================
# Paths
# ======================================================

INPUT_DIR = _thg.ROOT / 'outputs/sam3_grounding/full'


OUTPUT_DIR = _thg.ROOT / 'outputs/video_scene_graph/full_nodes'

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ======================================================
# Utility
# ======================================================


def load_json(path):

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as f:
        return json.load(f)



def save_json(data, path):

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



def normalize_category(prompt):

    """
    SAM3 prompt -> semantic node category
    """

    p = str(prompt).lower()

    if p in [
        "man",
        "woman",
        "boy",
        "girl",
        "person"
    ]:
        return "person"

    return p



def infer_scene(question):

    """
    Lightweight scene estimation.

    Later can be replaced by VLM.
    """

    q = question.lower()


    keywords = {

        "office":
            [
                "office",
                "desk",
                "work"
            ],

        "kitchen":
            [
                "kitchen",
                "cook"
            ],

        "living_room":
            [
                "living room",
                "sofa",
                "couch"
            ],

        "outdoor":
            [
                "outside",
                "street",
                "park"
            ],

        "room":
            [
                "room",
                "indoor"
            ]

    }


    for scene, words in keywords.items():

        for w in words:

            if w in q:
                return scene


    return "unknown_scene"



# ======================================================
# Node Construction
# ======================================================


def build_person_node(track):


    trajectory=[]


    for obj in track.get("objects", []):

        trajectory.append(
            {

                "frame":
                    obj["frame"],


                "bbox":
                    obj["bbox"],


                "center":
                    obj["center"],


                "mask_area_ratio":
                    obj.get(
                        "mask_area_ratio",
                        0
                    ),


                "bbox_area_ratio":
                    obj.get(
                        "bbox_area_ratio",
                        0
                    )

            }
        )


    node={


        "node_id":
            track["track_name"],


        "node_type":
            "person",


        "category":
            track.get(
                "prompt",
                "person"
            ),


        "semantic_category":
            normalize_category(
                track.get(
                    "prompt",
                    "person"
                )
            ),


        "trajectory":
            trajectory,


        "temporal_info":
        {

            "first_frame":
                track.get(
                    "first_frame",
                    -1
                ),


            "last_frame":
                track.get(
                    "last_frame",
                    -1
                ),


            "num_frames":
                track.get(
                    "num_frames",
                    0
                ),


            "coverage_ratio":
                track.get(
                    "coverage_ratio",
                    0
                )

        },


        "visual_quality":
        {

            "mean_mask_area_ratio":
                track.get(
                    "mean_mask_area_ratio",
                    0
                ),


            "mean_bbox_area_ratio":
                track.get(
                    "mean_bbox_area_ratio",
                    0
                ),


            "quality_score":
                track.get(
                    "quality_score",
                    0
                )

        }

    }


    return node



def build_scene_node(question):


    return {


        "node_id":
            "scene_1",


        "node_type":
            "scene",


        "category":
            infer_scene(question)

    }



# ======================================================
# Process one file
# ======================================================


def process_file(path):


    data = load_json(path)


    nodes=[]


    # ------------------------------
    # Person nodes
    # ------------------------------

    for track in data.get(
        "tracks",
        []
    ):

        nodes.append(
            build_person_node(track)
        )



    # ------------------------------
    # Scene node
    # ------------------------------

    nodes.append(
        build_scene_node(
            data.get(
                "question",
                ""
            )
        )
    )



    graph={


        "sample_id":
            data["sample_id"],


        "dataset":
            data["dataset"],


        "video":
            data["video"],


        "question":
            data.get(
                "question",
                ""
            ),


        "answer":
            data.get(
                "answer",
                ""
            ),


        "video_meta":
            data.get(
                "video_meta",
                {}
            ),


        "nodes":
            nodes

    }


    return graph



# ======================================================
# Main
# ======================================================


def main():


    files=list(
        INPUT_DIR.glob(
            "*_sam3_person_grounding.json"
        )
    )


    print("="*80)
    print("[INFO] Full Scene Graph Node Building")
    print("="*80)

    print(
        "Input grounding files:",
        len(files)
    )


    count=0


    for idx, path in enumerate(files,1):


        graph=process_file(path)


        out_path = (
            OUTPUT_DIR /
            f"{graph['sample_id']}_nodes.json"
        )


        save_json(
            graph,
            out_path
        )


        count+=1


        if idx % 200 == 0:

            print(
                f"[{idx}/{len(files)}]"
            )


    print()
    print("="*80)
    print("[OK] Full scene graph nodes generated")
    print("="*80)

    print(
        "Output:",
        OUTPUT_DIR
    )

    print(
        "Files:",
        count
    )



if __name__=="__main__":

    main()
