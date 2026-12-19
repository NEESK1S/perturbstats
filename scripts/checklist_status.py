#!/usr/bin/env python3
"""Print how many checklist items pass and which one is next."""

import json
from pathlib import Path

checklist = Path(__file__).resolve().parent.parent / "dev" / "feature_list.json"
items = json.loads(checklist.read_text())
done = [i for i in items if i["passes"]]
todo = [i for i in items if not i["passes"]]
print(f"Checklist: {len(done)}/{len(items)} passing.")
if todo:
    print(f"Next: {todo[0]['id']} ({todo[0]['milestone']}): {todo[0]['description']}")
else:
    print("All items pass.")
