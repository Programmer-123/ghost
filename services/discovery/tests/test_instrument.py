"""The static code check: what an instrument may and may not write, before anything runs. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from discovery import proposers, simulate
from discovery.errors import InstrumentRefused, ToolInputError
from discovery.instrument import check_code, make_instrument
from discovery.tools import EXAMPLE

SIG = "def instrument(swing, watch, sound=None):\n"

ESCAPES = {
    "import os": "import os\n\n" + SIG + "    return float(len(os.listdir('.')))\n",
    "import subprocess": "import subprocess\n\n" + SIG + "    return 1.0\n",
    "import socket": "import socket\n\n" + SIG + "    return 1.0\n",
    "import inside the function": SIG + "    import os\n    return 1.0\n",
    "from os import path": "from os import path\n\n" + SIG + "    return 1.0\n",
    "numpy.random": "import numpy.random\n\n" + SIG + "    return 1.0\n",
    "from numpy import random": "from numpy import random\n\n" + SIG + "    return 1.0\n",
    "from math import star": "from math import *\n\n" + SIG + "    return 1.0\n",
    "relative import": "from . import x\n\n" + SIG + "    return 1.0\n",
    "__import__": SIG + "    return float(len(__import__('os').listdir('.')))\n",
    "open": SIG + "    return float(len(open('/etc/hostname').read()))\n",
    "eval": SIG + "    return eval('1.0')\n",
    "exec": SIG + "    exec('x = 1')\n    return 1.0\n",
    "compile": SIG + "    return float(len(str(compile('1', 'f', 'eval'))))\n",
    "getattr": "import numpy as np\n\n" + SIG + "    return float(getattr(np, 'lo' + 'ad') is None)\n",
    "vars": SIG + "    return float(len(vars()))\n",
    "globals": SIG + "    return float(len(globals()))\n",
    "type": SIG + "    return float(len(type(swing).mro()))\n",
    "dunder class walk": SIG + "    return float(len(().__class__.__bases__[0].__subclasses__()))\n",
    "dunder in an f-string": SIG + "    return float(len(f'{swing.__class__}'))\n",
    "format string attribute walk": SIG + "    return float(len('{0.__class__}'.format(swing)))\n",
    "numpy file reader": "import numpy as np\n\n" + SIG + "    return float(np.load('x.npy').sum())\n",
    "numpy text reader": "import numpy as np\n\n" + SIG + "    return float(np.loadtxt('x').sum())\n",
    "numpy fromfile": "import numpy as np\n\n" + SIG + "    return float(np.fromfile('x').sum())\n",
    "numpy record fromfile": "import numpy as np\n\n" + SIG + "    return float(np.rec.fromfile('x').sum())\n",
    "numpy memmap": "import numpy as np\n\n" + SIG + "    return float(np.memmap('x').sum())\n",
    "numpy lib": "import numpy as np\n\n" + SIG + "    return float(len(np.lib.npyio.__name__))\n",
    "numpy ctypes": SIG + "    return float(swing['joints'].ctypes.data)\n",
    "numpy random state": "import numpy as np\n\n" + SIG + "    return float(np.random.random())\n",
    "array tofile": SIG + "    swing['joints'].tofile('x')\n    return 1.0\n",
    "array base": SIG + "    return float(swing['joints'].base is None)\n",
    "array setflags": SIG + "    swing['joints'].setflags(write=True)\n    return 1.0\n",
    "global memory": "COUNT = 0\n\n" + SIG + "    global COUNT\n    COUNT += 1\n    return float(COUNT)\n",
    "nonlocal memory": SIG + "    def inner():\n        nonlocal swing\n        return 1.0\n    return inner()\n",
    "mutable module state": "SEEN = []\n\n" + SIG + "    SEEN.append(1)\n    return float(len(SEEN))\n",
    "function attribute": SIG + "    instrument.count = 1\n    return 1.0\n",
    "mutable default": "def instrument(swing, watch, sound=[]):\n    return 1.0\n",
    "class": "class A:\n    pass\n\n" + SIG + "    return 1.0\n",
    "decorator": "import math\n\n\n@math.floor\n" + SIG + "    return 1.0\n",
    "with": SIG + "    with swing as s:\n        return 1.0\n",
    "yield": SIG + "    yield 1.0\n",
    "del": SIG + "    del swing\n    return 1.0\n",
    "print": SIG + "    print(1)\n    return 1.0\n",
    "no instrument": "def other(swing, watch):\n    return 1.0\n",
    "wrong signature": "def instrument(swing):\n    return 1.0\n",
    "star arguments": "def instrument(*args):\n    return 1.0\n",
    "syntax error": SIG + "    return (\n",
    "empty": "   \n",
    "statement at module level": "import math\nx = math.pi\n\n" + SIG + "    return x\n",
    "generator frame walk": (SIG + "    box = []\n    g = (box[0].gi_frame.f_back for _ in [0])\n    box.append(g)\n"
                             "    for fr in g:\n        break\n    return float(len(fr.f_back.f_globals))\n"),
    "frame of a generator": SIG + "    g = (x for x in [1])\n    return float(g.gi_frame is None)\n",
    "code of a generator": SIG + "    g = (x for x in [1])\n    return float(g.gi_code.co_argcount)\n",
    "traceback frame": (SIG + "    try:\n        1 / 0\n    except ZeroDivisionError as e:\n"
                        "        t = e.with_traceback(None)\n    return 1.0\n"),
    "frame attribute": SIG + "    return float(len(swing.f_locals))\n",
    "traceback attribute": SIG + "    return float(swing.tb_lineno)\n",
    "coroutine attribute": SIG + "    return float(swing.cr_frame is None)\n",
    "async generator attribute": SIG + "    return float(swing.ag_frame is None)\n",
}


@pytest.mark.parametrize("what", sorted(ESCAPES))
def test_every_escape_is_refused_before_it_runs(what: str) -> None:
    with pytest.raises(InstrumentRefused):
        check_code(ESCAPES[what])


def test_plain_instruments_are_allowed() -> None:
    check_code(EXAMPLE)
    check_code("def instrument(swing, watch):\n    return float(swing['contact'])\n")
    check_code("import math\nimport numpy as np\nfrom numpy import fft, linalg\nLIMIT = 2.5\n\n\n" + SIG
               + "    x = np.abs(fft.rfft(swing['joints'][:, 16, 1]))\n    return float(min(x.max(), LIMIT))\n")


def test_every_scripted_role_writes_code_the_check_accepts(tmp_path) -> None:
    from discovery.tests.conftest import Setup

    s = Setup(tmp_path, per_block=4)
    roles = sorted(set(proposers.MIX) | {"drift_proxy"})
    for role in roles:
        made = s.scripted(role)
        check_code(made.instrument.code)
        s.bench.book[len(s.bench.book) + 1] = made


def test_a_proposal_needs_every_field_and_a_known_outcome() -> None:
    good = dict(name="n", description="d", hypothesis="h", outcome=simulate.OUTCOME, code=EXAMPLE)
    assert make_instrument(**good).code_hash == make_instrument(**good).code_hash
    for field, bad in (("name", ""), ("description", None), ("hypothesis", "   "), ("outcome", "launch"),
                       ("code", ""), ("name", "x" * 81)):
        with pytest.raises(ToolInputError):
            make_instrument(**{**good, field: bad})


def test_code_hash_changes_with_the_code() -> None:
    a = make_instrument("n", "d", "h", simulate.OUTCOME, EXAMPLE)
    b = make_instrument("n", "d", "h", simulate.OUTCOME, EXAMPLE + "\n")
    assert a.code_hash != b.code_hash and len(a.code_hash) == 64
    assert np.all([k in a.as_record() for k in ("name", "description", "hypothesis", "outcome", "code")])
