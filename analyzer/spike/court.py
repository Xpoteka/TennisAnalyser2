"""ITF Rules of Tennis 2026, rule 1. Dimensions to the outside of the paint, metres."""

BASE = 23.77 / 2
SERVICE = 6.40
SINGLES = 8.23 / 2
DOUBLES = 10.97 / 2
POST = DOUBLES + 0.914
HEIGHT = 1.07

# Looking from the near baseline towards the net, x increases to the right.
SIDES = {"left_double": -DOUBLES, "left": -SINGLES, "right": SINGLES, "right_double": DOUBLES}
POINTS = {}
LINES = []
for end, sign in (("near", -1), ("far", 1)):
    for name, x in SIDES.items():
        POINTS[f"{end}_base_{name}"] = (x, sign * BASE, 0)
    for name, x in (("left", -SINGLES), ("centre", 0), ("right", SINGLES)):
        POINTS[f"{end}_service_{name}"] = (x, sign * SERVICE, 0)
    LINES.append(((-DOUBLES, sign * BASE, 0), (DOUBLES, sign * BASE, 0)))
    LINES.append(((-SINGLES, sign * SERVICE, 0), (SINGLES, sign * SERVICE, 0)))
for x in SIDES.values():
    LINES.append(((x, -BASE, 0), (x, BASE, 0)))
LINES.append(((0, -SERVICE, 0), (0, SERVICE, 0)))
for side, x in (("left", -POST), ("right", POST)):
    POINTS[f"post_{side}"] = (x, 0, HEIGHT)
    LINES.append(((x, 0, 0), POINTS[f"post_{side}"]))
