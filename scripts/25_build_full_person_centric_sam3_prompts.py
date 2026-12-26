import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import thg_paths as _thg

import json
import re
from pathlib import Path
from collections import Counter


# =========================
# PATHS
# =========================

SAMPLE_PATH = _thg.ROOT / 'outputs/sample_lists/all_samples.json'


OUTPUT_DIR = _thg.ROOT / 'outputs/sam3_prompts'

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


OUTPUT_PATH = OUTPUT_DIR / (
    "full_person_centric_sam3_prompts.json"
)



# =========================
# Prompt rules
# =========================

EXPLICIT_HUMAN_RULES = [

    ("woman",
     [
         "woman",
         "women",
         "female",
         "lady",
         "mother",
         "wife"
     ]),

    ("man",
     [
         "man",
         "men",
         "male",
         "guy",
         "father",
         "husband"
     ]),

    ("boy",
     [
         "boy",
         "son"
     ]),

    ("girl",
     [
         "girl",
         "daughter"
     ])
]



ROLE_TO_PERSON_KEYWORDS = [

    "doctor",
    "physician",
    "nurse",
    "patient",

    "teacher",
    "student",
    "classmate",

    "protagonist",
    "character",
    "individual",

    "people",
    "person",

    "someone",
    "speaker",
    "listener"
]



# =========================
# Utils
# =========================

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



def normalize_text(text):

    text = str(text).lower()

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text



def contains_phrase(text,phrase):

    phrase = normalize_text(phrase)

    pattern = r"\b" + re.escape(phrase) + r"\b"

    return re.search(
        pattern,
        text
    ) is not None



# =========================
# Prompt generation
# =========================

def generate_prompts(sample):

    question = sample.get(
        "problem",
        ""
    )

    q = normalize_text(question)


    prompts=[]

    matched=[]



    # 1. question explicit human category

    for prompt,keywords in EXPLICIT_HUMAN_RULES:

        for kw in keywords:

            if contains_phrase(q,kw):

                if prompt not in prompts:

                    prompts.append(prompt)


                matched.append(
                    {
                        "source":"question",
                        "prompt":prompt,
                        "matched_keyword":kw
                    }
                )

                break



    # 2. role words

    if not prompts:

        for kw in ROLE_TO_PERSON_KEYWORDS:

            if contains_phrase(q,kw):

                prompts.append(
                    "person"
                )

                matched.append(
                    {
                        "source":"question",
                        "prompt":"person",
                        "matched_keyword":kw
                    }
                )

                break



    # 3. default

    if not prompts:

        prompts.append(
            "person"
        )

        matched.append(
            {
                "source":"default",
                "prompt":"person",
                "matched_keyword":"default_person"
            }
        )



    # keep small number of prompts

    prompts = prompts[:2]


    return prompts,matched



# =========================
# Main
# =========================

def main():

    samples = load_json(
        SAMPLE_PATH
    )


    outputs=[]



    for sample in samples:


        prompts,matched = generate_prompts(
            sample
        )


        item={

            "sample_id":
                sample["sample_id"],


            "dataset":
                sample["dataset"],


            "relative_video_path":
                sample["relative_video_path"],


            "video_path":
                sample["video_path"],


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


            "sam3_prompts":
                prompts,


            "prompt_strategy":
                "question_guided_person_centric_v2_full",


            "matched_rules":
                matched
        }


        outputs.append(
            item
        )



    save_json(
        outputs,
        OUTPUT_PATH
    )


    print("="*80)

    print(
        "[OK] Full person-centric SAM3 prompts generated"
    )

    print("="*80)


    print(
        "Samples:",
        len(outputs)
    )


    print(
        "Output:",
        OUTPUT_PATH
    )



    counter=Counter()


    for x in outputs:

        for p in x["sam3_prompts"]:

            counter[p]+=1


    print("\nPrompt distribution:")

    print(counter)



    print("\nPreview:")


    for x in outputs[:10]:

        print("-"*80)

        print(
            x["sample_id"]
        )

        print(
            x["dataset"]
        )

        print(
            x["question"]
        )

        print(
            x["sam3_prompts"]
        )



if __name__=="__main__":

    main()
