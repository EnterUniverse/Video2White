"""Stable geometry names and ownership for selecting coarse environment and auxiliary subjects."""

import json
import sys
from pathlib import Path
import bpy

case = Path(sys.argv[-1])
objects = sorted(
    (o for o in bpy.context.scene.objects if o.type in {"MESH", "CURVE"}), key=lambda o: o.name
)
rows = []
for i, o in enumerate(objects):
    chain = []
    p = o
    tracked = False
    while p:
        chain.append(p.name)
        tracked |= "interaction_role" in p
        p = p.parent
    rows.append(dict(id=i, name=o.name, ancestors=chain[1:], primary=bool(tracked)))
(case / "inventory.json").write_text(json.dumps(rows, indent=2))
