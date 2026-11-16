"""The request/response channel between a solver process and an :class:`Instance`.

Why a channel
-------------
The solver runs in its own operating-system process.  The instance -- and with it the
state of the installed unit, the camera noise stream and the evaluation times -- lives
only in the memory of the *parent* process.  Nothing the solver process can import or
introspect holds any of it.  The two sides talk exclusively through files in a private
working directory:

* the solver writes ``req_NNNNNN.npz`` (``NNNNNN`` = 1, 2, 3, ... without gaps),
* the parent answers with ``rsp_NNNNNN.npz``.

Files are written under a temporary name and renamed, so a reader never sees a partial
file.  A message is a NumPy ``.npz`` archive (never unpickled) holding a JSON header in
the entry ``meta`` plus plain numeric arrays.

Closed set of operations (``meta["op"]``)
-----------------------------------------
``public_info``  no arguments; answer: the dict of :meth:`Instance.public_info`.
``probe``        arrays ``Ax, Bx, Ay, By`` (float32), ``exposures`` (float64, shape
                 ``(n, 3)``); header fields ``nd`` and ``roi``; answer: arrays ``images``,
                 ``x``, ``y``, ``saturated`` and the header field ``remaining``.
``final``        arrays ``Ax, Bx, Ay, By`` (float32); ends the session when accepted.
``done``         no arguments; the solver announces that it has finished.

Anything else -- an unknown operation, a missing or oversized file, an array of the wrong
type, a budget overrun -- is answered with ``ok = false`` and an error message and has no
other effect.  The parent never raises on behalf of a request.

Deployment note
---------------
The address-space separation is airtight against in-process introspection.  It does not
by itself hide files: whoever operates a grading run must start the solver process as a
separate user or in a container that can see only its working directory, so that the
grader's own files on disk are unreachable as well.
"""

from __future__ import annotations

import json
import os
import time
import zipfile
from pathlib import Path

import numpy as np

from .config import CHANNELS
from .instance import BudgetExceeded, ContractError, Instance

OPS = ("public_info", "probe", "final", "done")
#: Largest request file the parent will open [bytes].
MAX_REQUEST_BYTES = 32 * 1024 * 1024
#: Requests a session may send beyond its probe budget before the parent stops listening.
EXTRA_REQUESTS = 64
POLL = 0.002  # seconds between looks at the working directory


class RemoteError(RuntimeError):
    """The parent answered a request with an error."""


def request_path(workdir: Path, seq: int) -> Path:
    return Path(workdir) / f"req_{seq:06d}.npz"


def response_path(workdir: Path, seq: int) -> Path:
    return Path(workdir) / f"rsp_{seq:06d}.npz"


def write_message(path: Path, meta: dict, arrays: dict[str, np.ndarray] | None = None) -> None:
    """Atomically write one message."""
    tmp = path.with_name(path.name + ".part")
    payload = {"meta": np.array(json.dumps(meta))}
    payload.update(arrays or {})
    with open(tmp, "wb") as handle:
        np.savez(handle, **payload)
    os.replace(tmp, path)


def read_message(path: Path, max_bytes: int | None = None) -> tuple[dict, dict[str, np.ndarray]]:
    """Read one message; raises ``ValueError`` on anything malformed or too large."""
    if max_bytes is not None:
        if path.stat().st_size > max_bytes:
            raise ValueError("request file too large")
        with zipfile.ZipFile(path) as archive:
            if sum(item.file_size for item in archive.infolist()) > max_bytes:
                raise ValueError("request file too large")
    with np.load(path, allow_pickle=False) as data:
        if "meta" not in data.files:
            raise ValueError("message without header")
        meta = json.loads(str(data["meta"][()]))
        arrays = {name: data[name] for name in data.files if name != "meta"}
    if not isinstance(meta, dict):
        raise ValueError("header must be a JSON object")
    return meta, arrays


# ---------------------------------------------------------------------- parent side
class ChannelServer:
    """Parent side: answers the requests of one session from its instance."""

    def __init__(self, workdir: Path, instance: Instance) -> None:
        self.workdir = Path(workdir)
        self.instance = instance
        self.seq = 1
        self.malformed = 0

    def _handle(self, path: Path) -> tuple[dict, dict[str, np.ndarray], bool]:
        """Returns ``(header, arrays, session_over)`` for the request in ``path``."""
        try:
            meta, arrays = read_message(path, MAX_REQUEST_BYTES)
            op = meta.get("op")
            if op not in OPS:
                raise ValueError(f"unknown operation {op!r}")
        except Exception as exc:  # noqa: BLE001 - any unreadable request is just an error
            self.malformed += 1
            return {"ok": False, "error_type": "contract", "error": f"malformed request: {exc}"}, {}, False
        inst = self.instance
        try:
            if op == "public_info":
                return {"ok": True, "info": inst.public_info()}, {}, False
            if op == "done":
                return {"ok": True}, {}, True
            waveforms = {name: arrays[name] for name in CHANNELS if name in arrays}
            if op == "final":
                inst.submit(waveforms)
                return {"ok": True}, {}, True
            roi = meta.get("roi")
            result = inst.probe(
                waveforms,
                arrays.get("exposures", np.zeros((0, 3))),
                meta.get("nd", 0.0),
                None if roi is None else tuple(roi),
            )
            out = {key: result[key] for key in ("images", "x", "y", "saturated")}
            return {"ok": True, "remaining": result["remaining"]}, out, False
        except ContractError as exc:
            return {"ok": False, "error_type": "contract", "error": str(exc)}, {}, False
        except BudgetExceeded as exc:
            return {"ok": False, "error_type": "budget", "error": str(exc)}, {}, False
        except Exception as exc:  # noqa: BLE001 - e.g. a wrongly typed header field
            self.malformed += 1
            return {"ok": False, "error_type": "contract", "error": f"bad request: {type(exc).__name__}"}, {}, False

    def serve(self, alive, stop_at: float) -> str:
        """Answer requests until the session ends.

        ``alive()`` tells whether the solver process is still running; ``stop_at`` is the
        ``time.monotonic()`` value at which the wall-clock budget runs out.  Returns
        ``"final"``, ``"done"``, ``"exited"``, ``"timeout"`` or ``"flood"``.
        """
        limit = self.instance.budget.max_probes + EXTRA_REQUESTS
        while True:
            path = request_path(self.workdir, self.seq)
            if path.exists():
                header, arrays, over = self._handle(path)
                header["seq"] = self.seq
                try:
                    path.unlink()
                except OSError:
                    pass
                write_message(response_path(self.workdir, self.seq), header, arrays)
                self.seq += 1
                if over:
                    return "final" if self.instance.final is not None else "done"
                if self.seq > limit:
                    return "flood"
                continue
            if time.monotonic() >= stop_at:
                return "timeout"
            if not alive():
                # one last look: the request may have landed just before the exit
                if not path.exists():
                    return "exited"
                continue
            time.sleep(POLL)


# ---------------------------------------------------------------------- solver side
class RemoteEnv:
    """Solver side: the object handed to ``solve(env)``.

    It offers exactly three methods -- :meth:`public_info`, :meth:`probe`,
    :meth:`submit` -- with the semantics of the methods of the same names of
    :class:`~tweezerlab.instance.Instance`.  A request the apparatus refuses raises
    :class:`RemoteError`; the message says why, and ``error.kind`` is ``"contract"`` or
    ``"budget"``.
    """

    def __init__(self, workdir: str | os.PathLike) -> None:
        self._workdir = Path(workdir)
        self._seq = 0
        self._info: dict | None = None
        self._closed = False

    def _call(self, meta: dict, arrays: dict[str, np.ndarray] | None = None):
        self._seq += 1
        write_message(request_path(self._workdir, self._seq), meta, arrays)
        answer = response_path(self._workdir, self._seq)
        while not answer.exists():
            time.sleep(POLL)
        header, out = read_message(answer)
        try:
            answer.unlink()
        except OSError:
            pass
        if not header.get("ok", False):
            error = RemoteError(header.get("error", "request refused"))
            error.kind = header.get("error_type", "contract")
            raise error
        return header, out

    def public_info(self) -> dict:
        """Datasheet, camera specification, motion request and budgets (cached)."""
        if self._info is None:
            header, _ = self._call({"op": "public_info"})
            self._info = header["info"]
        return json.loads(json.dumps(self._info))

    def probe(
        self,
        waveforms: dict[str, np.ndarray],
        exposures: np.ndarray,
        nd: float = 0.0,
        roi: tuple[int, int, int, int] | None = None,
    ) -> dict:
        """Play ``waveforms`` and record camera exposures; see :meth:`Instance.probe`.

        Samples travel as 32-bit floats.
        """
        arrays = {name: np.asarray(waveforms[name], dtype=np.float32) for name in CHANNELS}
        arrays["exposures"] = np.asarray(exposures, dtype=np.float64)
        meta = {"op": "probe", "nd": float(nd), "roi": None if roi is None else [int(v) for v in roi]}
        header, out = self._call(meta, arrays)
        out["remaining"] = header["remaining"]
        return out

    def submit(self, waveforms: dict[str, np.ndarray]) -> None:
        """Hand in the final waveforms (32-bit floats); see :meth:`Instance.submit`."""
        arrays = {name: np.asarray(waveforms[name], dtype=np.float32) for name in CHANNELS}
        self._call({"op": "final"}, arrays)
        self._closed = True

    def _done(self) -> None:
        if self._closed:
            return
        try:
            self._call({"op": "done"})
        except Exception:  # noqa: BLE001 - the parent may already have stopped listening
            pass


__all__ = [
    "EXTRA_REQUESTS",
    "MAX_REQUEST_BYTES",
    "OPS",
    "ChannelServer",
    "RemoteEnv",
    "RemoteError",
    "read_message",
    "request_path",
    "response_path",
    "write_message",
]
