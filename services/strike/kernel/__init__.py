"""The sport-neutral core of Ghost: strikes, sport packs, held-out evaluation and the smallest fix. Owner: aryan.

    event.py     StrikeEvent: one strike's features and outcomes by name, with its label
    pack.py      SportPack and what it declares: features, outcomes, target, gates, blocks, a synthetic world
    data.py      the usable strikes as arrays (a pack's gates, then finite numbers), held out by block
    learn.py     leave one block out and the shuffle test (model/evaluate.py), the GP and own ranges
    search.py    the smallest fix in feature space (model/fix.py's rule)
    columns.py   strikes from a sensor's table through a column map the user writes, and back
    lint.py      what a pack must declare before the kernel trusts it

No sport is named anywhere in this folder, and nothing here imports a pack (tests check both).
"""

from __future__ import annotations
