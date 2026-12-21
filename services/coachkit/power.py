"""The radar's own power switch: a USB switch board worked by one pin of the Raspberry Pi. Owner: aryan.

The radar starts transmitting the moment it has power, on a frequency the UK does not allow for it, and a Raspberry
Pi takes about 20 seconds to start up. So the radar gets its power through a switch that is off until this code turns
it on, and the first thing the driver then sends is "transmitter off". That cuts the time on the wrong frequency from
the whole start-up to the second or so the radar needs before it takes commands. It does not cut it to nothing: only
a different start-up setting from the maker can. Switching off and on is also how the box cures a radar that hangs.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable

from . import core


def pi_pin(pin: int, run: Callable[..., object] = subprocess.run) -> Callable[[bool], None]:
    """Give back a function that turns the pin on or off with `pinctrl`, which comes with Raspberry Pi OS."""
    if not 0 <= pin <= 27:
        raise core.KitError(f"a Raspberry Pi has GPIO pins 0 to 27, not {pin}")

    def switch(on: bool) -> None:
        try:
            run(["pinctrl", "set", str(pin), "op", "dh" if on else "dl"], check=True, capture_output=True, timeout=5)
        except (OSError, subprocess.SubprocessError) as exc:
            raise core.KitError(f"could not work the radar's power switch on GPIO {pin}") from exc

    return switch
