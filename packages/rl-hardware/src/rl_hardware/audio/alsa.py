"""What the two ALSA command-line backends share: finding the tool, its environment, the device name
and stopping its process.

:mod:`~rl_hardware.audio.arecord_microphone` and :mod:`~rl_hardware.audio.aplay_speaker` run ALSA's
``arecord`` and ``aplay`` as child processes. Each is started without a shell, by the absolute path
PATH finds (one found through a relative directory is refused), in the C locale, so that its messages
are read in its own words.

**Device names** are not only names to ALSA: they are its configuration language, in which the
``file`` and ``tee`` plugins write a file or run a command. :func:`check_device` takes only the
devices named in :data:`DEVICE_NAMES`, with plain arguments. It says nothing about what the
machine's own ALSA configuration (``/etc/asound.conf``, ``.asoundrc``) makes those names do.

Standard library only; it imports on Windows.
"""

import os
import re
import shutil
import subprocess  # nosec B404
import warnings
from typing import IO, Protocol

#: The package that provides arecord and aplay.
ALSA_PACKAGE = "alsa-utils"
#: The ALSA devices a name may start with.
DEVICE_NAMES = ("default", "sysdefault", "hw", "plughw", "dmix", "dsnoop", "front")
_ARGUMENT = r"\w+(=\w+)?"
_DEVICE = re.compile(rf"({'|'.join(DEVICE_NAMES)})(:{_ARGUMENT}(,{_ARGUMENT})*)?", re.ASCII)
# How long a stop waits for the process to end after asking, before killing it, and after killing it.
TERMINATE_WAIT_S = 0.5
KILL_WAIT_S = 2.0


class ChildProcess(Protocol):
    """What :func:`stop_process` needs of a child process: :class:`subprocess.Popen` is one. Its
    pipes are its ``stdin``, ``stdout`` and ``stderr``, those it has."""

    @property
    def returncode(self) -> int | None:
        """Its exit code once it has ended and been waited for; None before."""
        ...

    def poll(self) -> int | None:
        """Its exit code if it has ended, else None."""
        ...

    def wait(self, timeout: float | None = None) -> int:
        """Wait for it to end and return its exit code; raises
        :class:`subprocess.TimeoutExpired` after ``timeout`` seconds."""
        ...

    def terminate(self) -> None:
        """Ask it to end (SIGTERM)."""
        ...

    def kill(self) -> None:
        """End it (SIGKILL)."""
        ...


def find_tool(tool: str, error: type[RuntimeError]) -> str:
    """``tool``'s absolute path.

    Raises:
        RuntimeError: As ``error``: ``tool`` is not on PATH, or only through a relative entry.
    """
    found = shutil.which(tool)
    if found is None:
        raise error(
            f"{tool} was not found on PATH: install {ALSA_PACKAGE} "
            f"(sudo apt install {ALSA_PACKAGE})."
        )
    if not os.path.isabs(found):
        raise error(
            f"{tool} was found as {found}, through a relative PATH entry: put only absolute "
            f"directories on PATH ({tool} is /usr/bin/{tool} on Debian and Ubuntu)."
        )
    return found


def check_device(device: str) -> None:
    """Refuse any device but those of :data:`DEVICE_NAMES`, alone or followed by ``:`` and
    comma-separated arguments, each a word or ``KEY=word`` (ASCII letters, digits and ``_``):
    ``default``, ``hw:0``, ``plughw:1,0``, ``plughw:CARD=Device,DEV=0``.

    Raises:
        ValueError: ``device`` is not such a name.
    """
    if not isinstance(device, str) or not _DEVICE.fullmatch(device):
        raise ValueError(
            f"An ALSA device must be a name such as plughw:1,0 or plughw:CARD=Device,DEV=0, one of "
            f"{', '.join(DEVICE_NAMES)} with plain arguments, got {device!r}."
        )


def c_locale() -> dict[str, str]:
    """The environment with the tool's messages in its own, untranslated words."""
    return {**os.environ, "LC_ALL": "C"}


def close_pipes(process: ChildProcess) -> None:
    """Close the pipes ``process`` has. Safe to call twice."""
    for name in ("stdin", "stdout", "stderr"):
        stream: IO[bytes] | None = getattr(process, name, None)
        if stream is not None:
            stream.close()


def stop_process(process: ChildProcess, tool: str) -> None:
    """Terminate, wait, kill if still running, reap, and close the pipes. Safe to call twice. A
    process that outlives the kill by :data:`KILL_WAIT_S` is left with a :class:`RuntimeWarning`."""
    try:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(TERMINATE_WAIT_S)
            except subprocess.TimeoutExpired:
                process.kill()
                try:
                    process.wait(KILL_WAIT_S)
                except subprocess.TimeoutExpired:
                    warnings.warn(
                        f"{tool} is still running {KILL_WAIT_S:g} s after SIGKILL; giving up.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
    finally:
        close_pipes(process)
