"""A serial port with nothing but the standard library: open, write, read lines with a timeout. Owner: aryan.

The radar board is a USB serial device (/dev/ttyACM0 on the box). Works on Linux and macOS, and on the pretend board
in fakeradar.py, which is a pair of linked terminals.
"""

from __future__ import annotations

import os
import select
import termios
import time

from . import core


class Port:
    """One open serial device in raw mode."""

    def __init__(self, path: str) -> None:
        self.path = path
        try:
            self.fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        except OSError as exc:
            raise core.KitError(f"cannot open the radar at {path} ({exc.strerror}): is its USB cable in?") from exc
        attr = termios.tcgetattr(self.fd)
        attr[0] = attr[1] = attr[3] = 0  # no input, output or line editing: every byte passes as it is
        attr[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
        attr[6][termios.VMIN], attr[6][termios.VTIME] = 0, 0
        termios.tcsetattr(self.fd, termios.TCSANOW, attr)
        self._buf = b""

    def write(self, text: str) -> None:
        data = text.encode("ascii")
        end = time.monotonic() + 2.0
        while data:
            _, ready, _ = select.select([], [self.fd], [], max(0.0, end - time.monotonic()))
            if not ready:
                raise core.KitError(f"the radar at {self.path} stopped taking commands: unplug it and plug it back in")
            data = data[os.write(self.fd, data):]

    def line(self, timeout_s: float) -> str | None:
        """The next full line without its ending, or None when none came in time."""
        end = time.monotonic() + timeout_s
        while b"\n" not in self._buf:
            left = end - time.monotonic()
            if left <= 0:
                return None
            ready, _, _ = select.select([self.fd], [], [], left)
            if not ready:
                return None
            try:
                got = os.read(self.fd, 65536)
            except BlockingIOError:
                continue
            except OSError as exc:
                raise core.KitError(f"lost the radar at {self.path}: check its USB cable") from exc
            if not got:
                raise core.KitError(f"lost the radar at {self.path}: check its USB cable")
            self._buf += got
        out, self._buf = self._buf.split(b"\n", 1)
        return out.decode("ascii", errors="replace").strip()

    def drain(self, quiet_s: float = 0.05) -> None:
        """Throw away whatever is waiting."""
        while self.line(quiet_s) is not None:
            pass
        self._buf = b""

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def __enter__(self) -> Port:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
