"""Write flushed, chronological CLI progress and human-readable sections to stderr."""

import logging
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter

logger = logging.getLogger("controller.progress")
logger.addHandler(logging.NullHandler())


@dataclass(frozen=True)
class ProgressSection:
    """Group progress output in one atomic record.

    Parameters
    ----------
    title : str
        Record heading.
    details : tuple of str
        Record details.
    rationale : str or None, optional
        Rationale for the record.
    """

    title: str
    details: tuple[str, ...]
    rationale: str | None = None

    def __str__(self) -> str:
        lines = [_sanitize(self.title)]
        lines.extend(f"  {_sanitize(detail)}" for detail in self.details)
        if self.rationale is not None:
            lines.append(f"  Rationale: {_sanitize(self.rationale)}")
        return "\n".join(lines)


@contextmanager
def terminal_progress() -> Iterator[None]:
    """Enable elapsed-time progress on stderr for one CLI invocation, then restore logging."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_ProgressFormatter())
    previous_level = logger.level
    previous_propagate = logger.propagate
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.addHandler(handler)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        handler.close()
        logger.setLevel(previous_level)
        logger.propagate = previous_propagate


def track_progress[T](items: Sequence[T], label: str) -> Iterator[T]:
    """Draw a live progress bar on stderr, or log periodic snapshots if redirected."""
    if not logger.isEnabledFor(logging.INFO):
        yield from items
        return

    total = len(items)
    terminal = sys.stderr.isatty()
    interval = 0.15 if terminal else 5.0
    started = last_update = perf_counter()
    previous_width = 0

    def display(done: int, now: float) -> None:
        nonlocal previous_width
        elapsed = now - started
        eta = _duration(elapsed * (total - done) / done) if done else "--:--"
        filled = 16 * done // total if total else 16
        bar = "#" * filled + "-" * (16 - filled)
        line = f"{label} [{bar}] {done}/{total} | elapsed {_duration(elapsed)} | ETA {eta}"
        if terminal:
            print(f"\r{line.ljust(previous_width)}", end="", file=sys.stderr, flush=True)
            previous_width = len(line)
        else:
            logger.info("%s", line)

    display(0, started)
    try:
        for done, item in enumerate(items, start=1):
            yield item
            now = perf_counter()
            if done in (1, total) or now - last_update >= interval:
                display(done, now)
                last_update = now
    finally:
        if terminal:
            print(file=sys.stderr, flush=True)


def _duration(elapsed: float) -> str:
    minutes, seconds = divmod(int(elapsed), 60)
    return f"{minutes:02d}:{seconds:02d}"


class _ProgressFormatter(logging.Formatter):
    """Timestamp progress and preserve only the line breaks added by sections."""

    def __init__(self) -> None:
        super().__init__()
        self.started = perf_counter()

    def format(self, record: logging.LogRecord) -> str:
        if isinstance(record.msg, ProgressSection):
            message = str(record.msg)
        else:
            message = _sanitize(record.getMessage())
        return f"[{_duration(perf_counter() - self.started)}] {message}"


def _sanitize(message: str) -> str:
    # Proposal rationales and operator paths must not inject terminal controls or log lines.
    message = "".join(character if character.isprintable() else " " for character in message)
    return " ".join(message.split())
