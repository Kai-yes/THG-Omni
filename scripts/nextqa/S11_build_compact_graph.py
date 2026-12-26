import json
import shutil
from pathlib import Path
from collections import Counter

root = Path("outputs/nextqa")

source = root / "s06_predicted_graph_val_4996"
target = root / "s11_compact_graph_val_4996"
out = target / "graphs"
out.mkdir(parents=True, exist_ok=True)

keep_types = {
    "visible_attribute",
    "action_segment",
    "interaction",
}

before = Counter()
after = Counter()
length_before = []
length_after = []

marker = "Predicted human-centric graph evidence:"

for path in sorted((source / "graphs").glob("*.json")):
    data = json.loads(path.read_text(encoding="utf-8"))
    text = data["structured_evidence_text"]

    if marker in text:
        geometry, semantics = text.split(marker, 1)
    else:
        geometry, semantics = text, ""

    retained = []

    for line in semantics.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue

        try:
            claim = json.loads(line)
        except json.JSONDecodeError:
            raise RuntimeError(f"Invalid claim: {path.name}")

        kind = claim.get("claim_type")
        before[kind] += 1

        if kind in keep_types:
            retained.append(line)
            after[kind] += 1

    compact = (
        geometry.rstrip()
        + "\n"
        + marker
        + "\n"
        + (
            "\n".join(retained)
            if retained
            else "No positive semantic claim was retained."
        )
    )

    data["structured_evidence_text"] = compact

    (out / path.name).write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    length_before.append(len(text))
    length_after.append(len(compact))

shutil.copy2(
    source / "s06_protocol.json",
    target / "s06_protocol.json"
)

print("Compact graphs:", len(length_after))
print("Original mean characters:", round(sum(length_before) / len(length_before), 2))
print("Compact mean characters:", round(sum(length_after) / len(length_after), 2))
print("Original semantic claims:", dict(before))
print("Retained semantic claims:", dict(after))
print("Deleted claim count:", sum(before.values()) - sum(after.values()))
print("COMPACT GRAPH BUILD: PASS")
