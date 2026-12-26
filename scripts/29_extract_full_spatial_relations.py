import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import thg_paths as _thg

import json
import math
from pathlib import Path


# =========================================================
# PATHS
# =========================================================

INPUT_DIR = _thg.ROOT / 'outputs/video_scene_graph/full_nodes'


OUTPUT_DIR = _thg.ROOT / 'outputs/video_scene_graph/full_relations'

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =========================================================
# PARAMETERS
# =========================================================

NEAR_THRESHOLD = 0.35
FAR_THRESHOLD = 0.65

MIN_COMMON_FRAMES = 3


# =========================================================
# Geometry
# =========================================================

def center_distance(c1, c2):

    return math.sqrt(
        (c1[0]-c2[0])**2 +
        (c1[1]-c2[1])**2
    )


def normalize_distance(
    c1,
    c2,
    width,
    height
):

    d = center_distance(c1, c2)

    diag = math.sqrt(
        width ** 2 +
        height ** 2
    )

    if diag == 0:
        return 1.0

    return d / diag



# =========================================================
# Person-person relation
# =========================================================

def compute_person_relation(
    node1,
    node2,
    width,
    height
):

    traj1 = {
        x["frame"]: x
        for x in node1["trajectory"]
    }

    traj2 = {
        x["frame"]: x
        for x in node2["trajectory"]
    }


    common_frames = (
        set(traj1.keys())
        &
        set(traj2.keys())
    )


    if len(common_frames) < MIN_COMMON_FRAMES:
        return []


    near_count = 0
    far_count = 0

    left_count = 0
    right_count = 0

    above_count = 0
    below_count = 0


    for f in common_frames:

        c1 = traj1[f]["center"]
        c2 = traj2[f]["center"]


        dist = normalize_distance(
            c1,
            c2,
            width,
            height
        )


        if dist < NEAR_THRESHOLD:
            near_count += 1


        if dist > FAR_THRESHOLD:
            far_count += 1


        # horizontal
        if c1[0] < c2[0]:
            left_count += 1
        else:
            right_count += 1


        # vertical
        if c1[1] < c2[1]:
            above_count += 1
        else:
            below_count += 1



    total = len(common_frames)

    relations = []


    if near_count / total > 0.5:
        relations.append("near")

    elif far_count / total > 0.5:
        relations.append("far")


    if left_count / total > 0.6:
        relations.append("left_of")

    elif right_count / total > 0.6:
        relations.append("right_of")


    if above_count / total > 0.6:
        relations.append("above")

    elif below_count / total > 0.6:
        relations.append("below")


    # 只表示同时存在，不表示互动
    relations.append(
        "co_present"
    )


    return relations



# =========================================================
# Process one graph
# =========================================================

def process_file(path):

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as f:
        data = json.load(f)


    nodes = data["nodes"]


    persons = [
        n for n in nodes
        if n["node_type"] == "person"
    ]


    scenes = [
        n for n in nodes
        if n["node_type"] == "scene"
    ]


    relations = []


    width = data["video_meta"]["width"]
    height = data["video_meta"]["height"]


    # -----------------------------
    # person-person
    # -----------------------------

    for i in range(len(persons)):

        for j in range(i+1, len(persons)):

            p1 = persons[i]
            p2 = persons[j]


            rels = compute_person_relation(
                p1,
                p2,
                width,
                height
            )


            for r in rels:

                relations.append(
                    {
                        "subject":
                            p1["node_id"],

                        "relation":
                            r,

                        "object":
                            p2["node_id"],

                        "confidence":
                            1.0
                    }
                )


    # -----------------------------
    # person-scene
    # -----------------------------

    for p in persons:

        for s in scenes:

            relations.append(
                {
                    "subject":
                        p["node_id"],

                    "relation":
                        "located_in",

                    "object":
                        s["node_id"],

                    "confidence":
                        1.0
                }
            )


    output = {

        "sample_id":
            data["sample_id"],

        "dataset":
            data["dataset"],

        "video":
            data["video"],

        "nodes_file":
            str(path),

        "relations":
            relations
    }


    return output



# =========================================================
# Main
# =========================================================

def main():

    files = list(
        INPUT_DIR.glob(
            "*_nodes.json"
        )
    )


    print("="*80)
    print("Input nodes:", len(files))
    print("="*80)


    success = 0


    for idx, f in enumerate(files,1):

        print(
            f"[{idx}/{len(files)}]",
            f.name
        )


        try:

            result = process_file(f)


            out = (
                OUTPUT_DIR /
                f.name.replace(
                    "_nodes.json",
                    "_relations.json"
                )
            )


            with open(
                out,
                "w",
                encoding="utf-8"
            ) as fw:

                json.dump(
                    result,
                    fw,
                    ensure_ascii=False,
                    indent=2
                )


            success += 1


        except Exception as e:

            print(
                "[FAILED]",
                f.name,
                e
            )


    print("\n"+"="*80)
    print("[OK] Full spatial relations finished")
    print("="*80)
    print("Success:", success)
    print("Output:", OUTPUT_DIR)



if __name__ == "__main__":
    main()
