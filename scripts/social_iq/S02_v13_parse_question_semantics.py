#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Social-IQ S02-v1.1
==================

Question-only social query parser.

Changes from S02-v1:
1. Preserve descriptive person noun phrases:
      "the man in plaid"
      "the woman with glasses"
      "the man in the jeans"
   instead of collapsing all of them to "the man" / "the woman".

2. Conservative mention -> referent organization.
   Pronouns are resolved ONLY when there is exactly one compatible explicit
   referent. Otherwise they remain unresolved.

3. Add question-side semantics directly motivated by S02A input audit:
      reaction_response
      attitude_interpersonal
      dominance_power
      tone_atmosphere
      demeanor_personality
      social_closeness
      care_concern
      nonverbal_signal
      enjoyment_state

Scientific-integrity policy
---------------------------
Uses ONLY sample["problem"].

Does NOT use:
- answer
- final_answer
- solution
- raw
- option text
- predictions
- correctness
- SAM3
- scene graph relations
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import thg_paths as _thg

import json
import re
from pathlib import Path
from collections import Counter


# =============================================================================
# PATHS
# =============================================================================

ROOT = _thg.ROOT

INPUT_JSON = (
    ROOT
    / "outputs/sample_lists/social_iq_samples.json"
)

OUTPUT_DIR = (
    ROOT
    / "outputs/social_iq/s02_v13_question_semantics"
)

OUTPUT_JSONL = (
    OUTPUT_DIR
    / "social_iq_s02_v13_question_semantics.jsonl"
)

SUMMARY_JSON = (
    OUTPUT_DIR
    / "social_iq_s02_v13_summary.json"
)

UNCERTAIN_JSONL = (
    OUTPUT_DIR
    / "social_iq_s02_v13_uncertain.jsonl"
)

EXPECTED_SAMPLES = 2737

SCHEMA_VERSION = "social_iq_s02_question_semantics_v1_3"


# =============================================================================
# IO
# =============================================================================

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")

    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(
            obj,
            f,
            ensure_ascii=False,
            indent=2,
        )

    tmp.replace(path)


def save_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")

    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                )
                + "\n"
            )

    tmp.replace(path)


# =============================================================================
# TEXT
# =============================================================================

def normalize(text):
    text = str(text or "")
    text = text.replace("’", "'")
    text = text.replace("“", '"')
    text = text.replace("”", '"')
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clean(text):
    return str(text or "").strip(
        " \t\r\n.,?!:;\"'"
    )


# =============================================================================
# ENTITY EXTRACTION
# =============================================================================

#
# Full descriptive noun phrases.
#
# Stop before common finite verbs / complement markers so patterns do not
# consume the entire question.
#

STOP_WORDS = (
    r"is|are|was|were|does|do|did|"
    r"feel|feels|felt|react|reacts|reacted|"
    r"say|says|said|think|thinks|thought|"
    r"look|looks|looked|seem|seems|"
    r"stand|stands|stood|put|puts|"
    r"move|moves|moved|hope|hopes|"
    r"mean|means|meant|have|has|had|"
    r"care|cares|want|wants|wanted|"
    r"tell|tells|told|ask|asks|asked|"
    r"when|why|how|what|who|which"
)


# Words that signal the end of a descriptive person noun phrase.
#
# Example:
#   "the man in plaid mean it"
#                    ^ stop before "mean"
#
#   "the woman with glasses react when"
#                          ^ stop before "react"
#
# These are question-side syntactic boundary heuristics only.
PERSON_NP_STOP_WORDS = (
    r"is|are|was|were|be|been|being|"
    r"does|do|did|"
    r"feel|feels|felt|"
    r"react|reacts|reacted|reacting|"
    r"say|says|said|saying|"
    r"speak|speaks|spoke|speaking|"
    r"talk|talks|talked|talking|"
    r"think|thinks|thought|thinking|"
    r"mean|means|meant|meaning|"
    r"look|looks|looked|looking|"
    r"seem|seems|seemed|seeming|"
    r"stand|stands|stood|standing|"
    r"sit|sits|sat|sitting|"
    r"put|puts|putting|"
    r"move|moves|moved|moving|"
    r"hope|hopes|hoped|hoping|"
    r"have|has|had|having|"
    r"care|cares|cared|caring|"
    r"want|wants|wanted|wanting|"
    r"tell|tells|told|telling|"
    r"ask|asks|asked|asking|"
    r"answer|answers|answered|answering|"
    r"hesitate|hesitates|hesitated|hesitating|"
    r"come|comes|came|coming|"
    r"go|goes|went|going|"
    r"change|changes|changed|changing|"
    r"touch|touches|touched|touching|"
    r"bring|brings|brought|bringing|"
    r"when|why|how|what|who|which|"
    r"after|before|while|because|that|"
    r"about|towards|toward"
)


def descriptor_pattern(preposition):
    """
    Build a conservative descriptive-person modifier.

    Supports:
      in plaid
      in the jeans
      in the white robe
      with glasses
      with brown hair
      wearing white

    Stops before predicate/clause words.
    """

    return (
        rf"\s+{preposition}\s+"
        rf"(?:the\s+)?"
        rf"(?!(?:{PERSON_NP_STOP_WORDS})\b)"
        rf"[a-z0-9'-]+"
        rf"(?:"
            rf"\s+"
            rf"(?!(?:{PERSON_NP_STOP_WORDS})\b)"
            rf"[a-z0-9'-]+"
        rf"){{0,2}}"
    )


SINGULAR_PERSON_PATTERNS = [

    (
        "male",
        re.compile(
            r"\b("
            r"(?:the|a|this|that|other)\s+"
            r"(?:man|guy|boy|male)"
            r"(?:"
                + descriptor_pattern("in")
                + r"|"
                + descriptor_pattern("with")
                + r"|"
                + descriptor_pattern("wearing")
            + r")?"
            r")\b",
            re.I,
        ),
    ),

    (
        "female",
        re.compile(
            r"\b("
            r"(?:the|a|this|that|other)\s+"
            r"(?:woman|girl|female)"
            r"(?:"
                + descriptor_pattern("in")
                + r"|"
                + descriptor_pattern("with")
                + r"|"
                + descriptor_pattern("wearing")
            + r")?"
            r")\b",
            re.I,
        ),
    ),
]


#
# Explicit social roles.
#

ROLE_PATTERN = re.compile(
    r"\b("
    r"friend|coworker|co-worker|colleague|boss|employee|"
    r"teacher|student|doctor|patient|parent|mother|father|"
    r"mom|dad|brother|sister|son|daughter|boyfriend|"
    r"girlfriend|husband|wife|partner|teammate|opponent|"
    r"customer|worker|sheriff|broker"
    r")\b",
    re.I,
)


#
# Explicit groups/plurals.
#

GROUP_PATTERNS = [

    re.compile(
        r"\b("
        r"the people|these people|those people|people|"
        r"the two people|both people|both of them|"
        r"everyone|everybody|the group|the team|"
        r"the participants|the characters|the individuals"
        r")\b",
        re.I,
    ),

    re.compile(
        r"\b("
        r"the men|men|three men|two men|"
        r"the women|women|two women|"
        r"the residents|residents"
        r")\b",
        re.I,
    ),
]


PRONOUN_PATTERN = re.compile(
    r"\b("
    r"he|him|his|"
    r"she|her|hers|"
    r"they|them|their"
    r")\b",
    re.I,
)


def pronoun_gender(token):
    token = normalize(token)

    if token in {"he", "him", "his"}:
        return "male"

    if token in {"she", "her", "hers"}:
        return "female"

    if token in {"they", "them", "their"}:
        return "group"

    return "unknown"


def extract_mentions(question):

    mentions = []

    # ------------------------------------------------------------------
    # Descriptive singular persons
    # ------------------------------------------------------------------

    occupied = []

    for gender, pattern in SINGULAR_PERSON_PATTERNS:

        for match in pattern.finditer(question):

            phrase = clean(match.group(1))

            mentions.append({
                "mention": phrase,
                "normalized_mention": normalize(phrase),
                "mention_type": "explicit_person",
                "gender_class": gender,
                "number": "singular",
                "span": [match.start(1), match.end(1)],
            })

            occupied.append(
                (match.start(1), match.end(1))
            )

    # ------------------------------------------------------------------
    # Explicit groups
    # ------------------------------------------------------------------

    for pattern in GROUP_PATTERNS:

        for match in pattern.finditer(question):

            phrase = clean(match.group(1))

            mentions.append({
                "mention": phrase,
                "normalized_mention": normalize(phrase),
                "mention_type": "explicit_group",
                "gender_class": "group",
                "number": "plural",
                "span": [match.start(1), match.end(1)],
            })

    # ------------------------------------------------------------------
    # Social role nouns not already inside extracted full person phrases.
    # ------------------------------------------------------------------

    for match in ROLE_PATTERN.finditer(question):

        start, end = match.span(1)

        inside_existing = any(
            s <= start and end <= e
            for s, e in occupied
        )

        if inside_existing:
            continue

        phrase = clean(match.group(1))

        mentions.append({
            "mention": phrase,
            "normalized_mention": normalize(phrase),
            "mention_type": "explicit_social_role",
            "gender_class": "unknown",
            "number": "singular",
            "span": [start, end],
        })

    # ------------------------------------------------------------------
    # Pronouns
    # ------------------------------------------------------------------

    for match in PRONOUN_PATTERN.finditer(question):

        phrase = clean(match.group(1))

        mentions.append({
            "mention": phrase,
            "normalized_mention": normalize(phrase),
            "mention_type": "pronoun",
            "gender_class": pronoun_gender(phrase),
            "number": (
                "plural"
                if pronoun_gender(phrase) == "group"
                else "singular"
            ),
            "span": [match.start(1), match.end(1)],
        })

    # ------------------------------------------------------------------
    # Sort + deduplicate exact span
    # ------------------------------------------------------------------

    mentions.sort(
        key=lambda x: (
            x["span"][0],
            x["span"][1],
        )
    )

    unique = []
    seen = set()

    for item in mentions:

        key = (
            tuple(item["span"]),
            item["mention_type"],
            item["normalized_mention"],
        )

        if key in seen:
            continue

        seen.add(key)
        unique.append(item)

    return unique


# =============================================================================
# CONSERVATIVE REFERENT ORGANIZATION
# =============================================================================

def build_referents(mentions):
    """
    Conservative organization only.

    Rules:
    1. Explicit noun phrases form referents.
    2. Repeated identical explicit descriptions are merged.
    3. A pronoun is attached only if EXACTLY ONE compatible explicit referent
       exists.
    4. Otherwise pronoun remains unresolved.

    No semantic/video coreference is guessed.
    """

    referents = []
    explicit_key_to_id = {}

    # ------------------------------------------------------------------
    # Explicit mentions
    # ------------------------------------------------------------------

    for mention in mentions:

        if mention["mention_type"] == "pronoun":
            continue

        key = (
            mention["mention_type"],
            mention["normalized_mention"],
        )

        if key not in explicit_key_to_id:

            ref_id = f"qref_{len(referents) + 1}"

            explicit_key_to_id[key] = ref_id

            referents.append({
                "referent_id": ref_id,
                "entity_type": (
                    "person_group"
                    if mention["number"] == "plural"
                    else "person"
                ),
                "gender_class":
                    mention["gender_class"],
                "number":
                    mention["number"],
                "canonical_description":
                    mention["mention"],
                "mentions": [
                    mention["mention"]
                ],
                "mention_spans": [
                    mention["span"]
                ],
                "source":
                    "explicit_question_phrase",
            })

        else:

            ref_id = explicit_key_to_id[key]

            for ref in referents:

                if ref["referent_id"] == ref_id:

                    ref["mentions"].append(
                        mention["mention"]
                    )

                    ref["mention_spans"].append(
                        mention["span"]
                    )

                    break

    # ------------------------------------------------------------------
    # Pronoun attachment
    # ------------------------------------------------------------------

    unresolved_pronouns = []

    for mention in mentions:

        if mention["mention_type"] != "pronoun":
            continue

        gender = mention["gender_class"]

        compatible = []

        for ref in referents:

            if gender == "group":

                if ref["number"] == "plural":
                    compatible.append(ref)

            elif gender in {"male", "female"}:

                if (
                    ref["number"] == "singular"
                    and
                    ref["gender_class"] == gender
                ):
                    compatible.append(ref)

        if len(compatible) == 1:

            compatible[0]["mentions"].append(
                mention["mention"]
            )

            compatible[0]["mention_spans"].append(
                mention["span"]
            )

        else:

            unresolved_pronouns.append({
                "mention":
                    mention["mention"],

                "normalized_mention":
                    mention[
                        "normalized_mention"
                    ],

                "gender_class":
                    gender,

                "span":
                    mention["span"],

                "num_compatible_explicit_referents":
                    len(compatible),

                "candidate_referent_ids":
                    [
                        x["referent_id"]
                        for x in compatible
                    ],

                "resolution_status":
                    (
                        "no_candidate"
                        if len(compatible) == 0
                        else "ambiguous"
                    ),
            })

    return referents, unresolved_pronouns


# =============================================================================
# SEMANTICS
# =============================================================================

SEMANTIC_PATTERNS_RAW = {

    # ------------------------------------------------------------------
    # Original useful S02 classes
    # ------------------------------------------------------------------

    "emotion_affect": [
        r"\bfeel\b",
        r"\bfeels\b",
        r"\bfelt\b",
        r"\bemotion",
        r"\bhappy\b",
        r"\bsad\b",
        r"\bangry\b",
        r"\bupset\b",
        r"\bannoyed\b",
        r"\bexcited\b",
        r"\bnervous\b",
        r"\banxious\b",
        r"\bafraid\b",
        r"\bscared\b",
        r"\bembarrassed\b",
        r"\boffended\b",
        r"\bfrustrated\b",
        r"\bworried\b",
        r"\bcalm\b",
        r"\bproud\b",
        r"\bjealous\b",
        r"\bcomfortable\b",
        r"\buncomfortable\b",
    ],

    "confidence_self_assessment": [
        r"\bconfident\b",
        r"\bconfidence\b",
        r"\bunsure\b",
        r"\buncertain\b",
        r"\bsure of (?:himself|herself|themselves)\b",
    ],

    "motivation_reason": [
        r"\bwhy\b",
        r"\breason\b",
        r"\bmotivat",
        r"\bwhat makes\b",
        r"\bwhat made\b",
    ],

    "intention_goal": [
        r"\bintend",
        r"\bwant(?:s|ed)?\b",
        r"\btrying to\b",
        r"\btry to\b",
        r"\bplan(?:s|ned|ning)? to\b",
        r"\bgoal\b",
        r"\bpurpose\b",
        r"\bhope(?:s|d)?\b",
    ],

    "belief_knowledge": [
        r"\bknow\b",
        r"\bknows\b",
        r"\bknew\b",
        r"\bthink\b",
        r"\bthinks\b",
        r"\bthought\b",
        r"\bbelieve",
        r"\baware\b",
        r"\brealize",
        r"\bunderstand",
        r"\bexpect",
        r"\bassume",
        r"\bmean it\b",
    ],

    "communication": [
        r"\bsay\b",
        r"\bsays\b",
        r"\bsaid\b",
        r"\bspeak",
        r"\btalk",
        r"\bconversation\b",
        r"\bdiscuss",
        r"\bmention",
        r"\bask",
        r"\banswer",
        r"\brespond",
        r"\breply",
        r"\btell",
        r"\bemail\b",
    ],

    "social_relationship": [
        r"\brelationship\b",
        r"\bfriends?\b",
        r"\bcoworkers?\b",
        r"\bco-workers?\b",
        r"\bcolleagues?\b",
        r"\bfamily\b",
        r"\bparents?\b",
        r"\bmother\b",
        r"\bfather\b",
        r"\bbrother\b",
        r"\bsister\b",
        r"\bson\b",
        r"\bdaughter\b",
        r"\bcouple\b",
        r"\bdating\b",
        r"\bmarried\b",
        r"\bboyfriend\b",
        r"\bgirlfriend\b",
        r"\bpartner\b",
    ],

    "interpersonal_attitude": [
        r"\blike(?:s|d)?\b",
        r"\bdislike(?:s|d)?\b",
        r"\blove(?:s|d)?\b",
        r"\bhate(?:s|d)?\b",
        r"\btrust",
        r"\brespect",
        r"\binterested in\b",
        r"\battracted to\b",
    ],

    "cooperation_conflict": [
        r"\bcooperat",
        r"\bcollaborat",
        r"\bwork together\b",
        r"\bteam\b",
        r"\bargu",
        r"\bconflict\b",
        r"\bfight",
        r"\bdisagree",
        r"\bagree",
        r"\bcompete",
    ],

    "social_norm": [
        r"\bappropriate\b",
        r"\binappropriate\b",
        r"\brude\b",
        r"\bpolite\b",
        r"\brespectful\b",
        r"\bdisrespectful\b",
        r"\bacceptable\b",
        r"\bawkward\b",
        r"\bshould\b",
    ],

    "visual_nonverbal_state": [
        r"\bbody language\b",
        r"\bfacial expression\b",
        r"\bexpression\b",
        r"\bgesture",
        r"\bposture\b",
        r"\beye contact\b",
        r"\bsquint",
        r"\bsmile",
        r"\bfrown",
    ],

    "spatial_relation": [
        r"\bleft of\b",
        r"\bright of\b",
        r"\babove\b",
        r"\bbelow\b",
        r"\bbehind\b",
        r"\bin front of\b",
        r"\bnext to\b",
        r"\bnear\b",
        r"\bfar from\b",
    ],

    # ------------------------------------------------------------------
    # S02A-motivated additions
    # ------------------------------------------------------------------

    "reaction_response": [
        r"\breact\b",
        r"\breacts\b",
        r"\breaction\b",
        r"\bresponds? to\b",
        r"\bresponse to\b",
    ],

    "attitude_interpersonal": [
        r"\battitude\b",
        r"\battitudes\b",
        r"\btreat\b",
        r"\btreats\b",
        r"\btreated\b",
        r"\bfeel about\b",
    ],

    "dominance_power": [
        r"\bdominant\b",
        r"\bdomiant\b",   # observed typo in dataset question text
        r"\bdominance\b",
        r"\bmost power\b",
        r"\bpower in\b",
        r"\bin charge\b",
        r"\bleader\b",
    ],

    "tone_atmosphere": [
        r"\boverall tone\b",
        r"\btone of the video\b",
        r"\batmosphere\b",
        r"\bmood of the video\b",
    ],

    "demeanor_personality": [
        r"\bdemeanor\b",
        r"\bdemeanour\b",
        r"\bcome across\b",
        r"\bpersonality\b",
        r"\bseem like\b",
        r"\bseems like\b",
    ],

    "social_closeness": [
        r"\bhow close\b",
        r"\bclose are\b",
        r"\bclose relationship\b",
    ],

    "care_concern": [
        r"\bcare\b",
        r"\bcares\b",
        r"\bconcerned about\b",
        r"\bconcern for\b",
    ],

    "nonverbal_signal": [
        r"\bsigh\b",
        r"\bsighs\b",
        r"\bindicate\b",
        r"\bindicates\b",
        r"\bsignal\b",
        r"\bsignifies\b",
    ],

    "enjoyment_state": [
        r"\bgood time\b",
        r"\bhaving fun\b",
        r"\benjoy(?:s|ed|ing)?\b",
        r"\bfun\b",
    ],
}


SEMANTIC_PATTERNS = {
    semantic: [
        re.compile(p, re.I)
        for p in patterns
    ]
    for semantic, patterns
    in SEMANTIC_PATTERNS_RAW.items()
}


def extract_semantics(question):

    q = normalize(question)

    results = []

    for semantic, patterns in SEMANTIC_PATTERNS.items():

        matched = []

        for pattern in patterns:

            for m in pattern.finditer(q):
                matched.append(
                    m.group(0)
                )

        if matched:

            results.append({
                "semantic_type":
                    semantic,

                "matched_phrases":
                    sorted(set(matched)),

                "source":
                    "question_text",
            })

    return results


# =============================================================================
# TEMPORAL + CAUSAL
# =============================================================================

TEMPORAL = {
    "before": r"\bbefore\b",
    "after": r"\bafter\b",
    "when": r"\bwhen\b",
    "while": r"\bwhile\b",
    "during": r"\bduring\b",
    "first": r"\bfirst\b",
    "last": r"\blast\b",
    "next": r"\bnext\b",
    "beginning": r"\bbeginning\b",
    "end": r"\bend\b",
    "throughout": r"\bthroughout\b",
}


def temporal_constraints(question):

    q = normalize(question)

    output = []

    for name, pattern in TEMPORAL.items():

        if re.search(pattern, q, re.I):

            output.append({
                "temporal_type":
                    name,

                "source":
                    "question_text",
            })

    return output


def causal_requirement(question):

    q = normalize(question)

    matched = []

    for pattern in [
        r"\bwhy\b",
        r"\breason\b",
        r"\bbecause\b",
        r"\bcause",
    ]:

        if re.search(pattern, q, re.I):
            matched.append(pattern)

    return {
        "required": bool(matched),
    }


# =============================================================================
# MODALITY REQUIREMENTS
# =============================================================================

def modality_requirements(question, semantics):

    q = normalize(question)

    semantic_set = {
        x["semantic_type"]
        for x in semantics
    }

    speech = bool(
        re.search(
            r"\b("
            r"say|says|said|talk|conversation|speak|"
            r"ask|answer|tell|email"
            r")\b",
            q,
            re.I,
        )
    )

    audio = bool(
        re.search(
            r"\b("
            r"tone|voice|sound|hear|laugh|cry|"
            r"shout|yell|whisper|sigh"
            r")\b",
            q,
            re.I,
        )
    )

    nonverbal_semantics = {
        "emotion_affect",
        "confidence_self_assessment",
        "reaction_response",
        "visual_nonverbal_state",
        "demeanor_personality",
        "nonverbal_signal",
        "attitude_interpersonal",
        "dominance_power",
        "enjoyment_state",
    }

    visual_nonverbal = bool(
        semantic_set
        &
        nonverbal_semantics
    )

    temporal = bool(
        temporal_constraints(question)
    )

    return {
        "visual_person_tracking": {
            "required_or_relevant": True
        },

        "visual_nonverbal": {
            "required_or_relevant":
                visual_nonverbal
        },

        "speech_language": {
            "required_or_relevant":
                speech
        },

        "audio_vocal": {
            "required_or_relevant":
                audio
        },

        "temporal_video": {
            "required_or_relevant":
                temporal
        },
    }


# =============================================================================
# QUERY STRUCTURE
# =============================================================================

RELATIONAL_SEMANTICS = {
    "social_relationship",
    "interpersonal_attitude",
    "attitude_interpersonal",
    "communication",
    "cooperation_conflict",
    "social_closeness",
    "care_concern",
    "spatial_relation",
}


def query_structure(
    referents,
    unresolved_pronouns,
    semantics,
):

    explicit_groups = [
        r for r in referents
        if r["number"] == "plural"
    ]

    singulars = [
        r for r in referents
        if r["number"] == "singular"
    ]

    if len(referents) == 0:

        entity_structure = (
            "implicit_or_unresolved_entity"
        )

    elif (
        len(explicit_groups) == 1
        and
        len(singulars) == 0
    ):

        entity_structure = (
            "group_reference"
        )

    elif len(referents) == 1:

        entity_structure = (
            "single_referent"
        )

    else:

        entity_structure = (
            "multi_referent"
        )

    semantic_types = {
        x["semantic_type"]
        for x in semantics
    }

    if not semantic_types:

        semantic_structure = (
            "semantics_unresolved"
        )

    elif (
        semantic_types
        &
        RELATIONAL_SEMANTICS
    ):

        semantic_structure = (
            "relation_or_interaction_query"
        )

    else:

        semantic_structure = (
            "state_event_or_attribute_query"
        )

    return {
        "entity_structure":
            entity_structure,

        "semantic_structure":
            semantic_structure,

        "num_explicit_referents":
            len(referents),

        "num_unresolved_pronouns":
            len(unresolved_pronouns),
    }


def parse_status(
    referents,
    unresolved_pronouns,
    semantics,
):

    if referents and semantics:

        if unresolved_pronouns:
            return "parsed_with_unresolved_coreference"

        return "parsed"

    if semantics and not referents:
        return "parsed_semantics_entity_implicit"

    if referents and not semantics:
        return "parsed_entities_semantics_uncertain"

    return "uncertain"


# =============================================================================
# MAIN
# =============================================================================

def main():

    print("=" * 100)
    print("Social-IQ S02-v1.3 - Question Semantic Parser")
    print("=" * 100)

    print()
    print("Policy:")
    print("  problem/question used      : YES")
    print("  answer used                : NO")
    print("  final_answer used          : NO")
    print("  solution used              : NO")
    print("  option text used           : NO")
    print("  SAM3 / graph used          : NO")
    print("  model inference            : NO")
    print()

    samples = load_json(
        INPUT_JSON
    )

    if not isinstance(samples, list):
        raise RuntimeError(
            "Input is not list."
        )

    if len(samples) != EXPECTED_SAMPLES:
        raise RuntimeError(
            f"Expected {EXPECTED_SAMPLES}; got {len(samples)}"
        )

    rows = []
    uncertain = []

    sample_ids = set()

    status_counter = Counter()
    entity_structure_counter = Counter()
    semantic_structure_counter = Counter()
    semantic_counter = Counter()

    referent_count_counter = Counter()
    unresolved_pronoun_counter = Counter()

    questions_with_ambiguous_pronouns = 0

    for sample in samples:

        sid = str(
            sample.get("sample_id", "")
        ).strip()

        question = str(
            sample.get("problem", "")
        ).strip()

        if not sid or not question:
            raise RuntimeError(
                f"Invalid sample: {sid}"
            )

        if sid in sample_ids:
            raise RuntimeError(
                f"Duplicate: {sid}"
            )

        sample_ids.add(sid)

        mentions = extract_mentions(
            question
        )

        referents, unresolved = (
            build_referents(
                mentions
            )
        )

        semantics = extract_semantics(
            question
        )

        temporal = temporal_constraints(
            question
        )

        causal = causal_requirement(
            question
        )

        modalities = modality_requirements(
            question,
            semantics,
        )

        structure = query_structure(
            referents,
            unresolved,
            semantics,
        )

        status = parse_status(
            referents,
            unresolved,
            semantics,
        )

        status_counter[
            status
        ] += 1

        entity_structure_counter[
            structure["entity_structure"]
        ] += 1

        semantic_structure_counter[
            structure["semantic_structure"]
        ] += 1

        referent_count_counter[
            len(referents)
        ] += 1

        unresolved_pronoun_counter[
            len(unresolved)
        ] += 1

        if unresolved:
            questions_with_ambiguous_pronouns += 1

        for sem in semantics:
            semantic_counter[
                sem["semantic_type"]
            ] += 1

        row = {
            "schema_version":
                SCHEMA_VERSION,

            "sample_id":
                sid,

            "dataset":
                "social_iq",

            "question":
                question,

            "normalized_question":
                normalize(question),

            "entity_mentions":
                mentions,

            "question_referents":
                referents,

            "unresolved_pronouns":
                unresolved,

            "requested_semantics":
                semantics,

            "temporal_constraints":
                temporal,

            "causal_requirement":
                causal,

            "modality_requirements":
                modalities,

            "query_structure":
                structure,

            "parse_status":
                status,

            "scientific_integrity": {
                "question_only":
                    True,

                "answer_used":
                    False,

                "final_answer_used":
                    False,

                "solution_used":
                    False,

                "option_text_used":
                    False,

                "sam3_used":
                    False,

                "scene_graph_used":
                    False,

                "prediction_used":
                    False,

                "model_inference":
                    False,
            },
        }

        rows.append(row)

        if status != "parsed":
            uncertain.append(row)

    if len(rows) != EXPECTED_SAMPLES:
        raise RuntimeError(
            "Output count mismatch."
        )

    summary = {
        "schema_version":
            "social_iq_s02_v11_summary_v1",

        "sample_count":
            len(rows),

        "parse_status_counts":
            dict(
                status_counter.most_common()
            ),

        "entity_structure_counts":
            dict(
                entity_structure_counter.most_common()
            ),

        "semantic_structure_counts":
            dict(
                semantic_structure_counter.most_common()
            ),

        "semantic_counts":
            dict(
                semantic_counter.most_common()
            ),

        "explicit_referent_count_distribution": {
            str(k): v
            for k, v in sorted(
                referent_count_counter.items()
            )
        },

        "unresolved_pronoun_count_distribution": {
            str(k): v
            for k, v in sorted(
                unresolved_pronoun_counter.items()
            )
        },

        "questions_with_unresolved_pronouns":
            questions_with_ambiguous_pronouns,

        "scientific_integrity": {
            "question_only":
                True,

            "answer_used":
                False,

            "solution_used":
                False,

            "option_text_used":
                False,

            "model_inference":
                False,
        },

        "development_status":
            (
                "Parser rules were revised after question-side audit "
                "of this Social-IQ set. This set is development-exposed "
                "for parser design and must not be described as an "
                "untouched final evaluation set."
            ),
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_jsonl(
        OUTPUT_JSONL,
        rows,
    )

    save_json(
        SUMMARY_JSON,
        summary,
    )

    save_jsonl(
        UNCERTAIN_JSONL,
        uncertain,
    )

    print("=" * 100)
    print("S02-v1.3 RESULTS")
    print("=" * 100)

    print()
    print("Parse status:")

    for k, v in status_counter.most_common():

        print(
            f"  {k:<45} "
            f"{v:>5} "
            f"({v / EXPECTED_SAMPLES * 100:6.2f}%)"
        )

    print()
    print("Entity structure:")

    for k, v in entity_structure_counter.most_common():

        print(
            f"  {k:<45} {v:>5}"
        )

    print()
    print("Semantic structure:")

    for k, v in semantic_structure_counter.most_common():

        print(
            f"  {k:<45} {v:>5}"
        )

    print()
    print("Requested semantics:")

    for k, v in semantic_counter.most_common():

        print(
            f"  {k:<45} "
            f"{v:>5} "
            f"({v / EXPECTED_SAMPLES * 100:6.2f}%)"
        )

    print()
    print(
        "Questions with unresolved pronouns:",
        questions_with_ambiguous_pronouns,
    )

    print(
        "Uncertain / partial outputs:",
        len(uncertain),
    )

    print()
    print("Output :", OUTPUT_JSONL)
    print("Summary:", SUMMARY_JSON)
    print("Review :", UNCERTAIN_JSONL)

    print()
    print(
        "[PASS] S02-v1.3 completed using "
        "question-side information only."
    )

    print("=" * 100)


if __name__ == "__main__":
    main()
