"""The public cluster order is the order learned by the six-output classifier."""
GROUPS = {
    "market_energy": ("market", "energy"),
    "health_other": ("health", "other"),
    "sports": ("sports",),
    "politics_world": ("politics", "world"),
    "technology_science": ("technology", "science"),
    "entertainment": ("entertainment",),
}
NAMES = list(GROUPS)
PARENT = {source: name for name, members in GROUPS.items() for source in members}
IDS = {name: i for i, name in enumerate(NAMES)}
