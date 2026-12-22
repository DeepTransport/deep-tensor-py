from __future__ import annotations

import logging


_COLOURS = {
    "ALS": "\033[94m",
    "DIRT": "\033[32m",
    "LIS": "\033[95m",
    "WARNING": "\033[33m",
    "ERROR": "\033[31m"
}
_END_COLOUR = "\033[0m"

_COMPONENTS = ("als", "dirt", "lis")
_LEVELS = {0: logging.WARNING, 1: logging.INFO, 2: logging.DEBUG}


class _Formatter(logging.Formatter):
    """Prefixes each message with a (coloured) tag indicating where it
    came from, e.g., `[ALS]`.
    """

    def format(self, record: logging.LogRecord) -> str:
        tag = _colour(f"[{record.name.split('.')[-1].upper()}]")
        msg = f"{tag} {record.getMessage()}"
        if record.levelno >= logging.WARNING:
            msg += f" ({_colour(record.levelname)})"
        return msg


def _colour(text: str) -> str:
    colour = _COLOURS.get(text.strip("[]"))
    return f"{colour}{text}{_END_COLOUR}" if colour else text


class _Handler(logging.StreamHandler):
    """A stream handler that prints records marked as transient (using 
    `extra=TRANSIENT`) on a single status line, which is overwritten by 
    the next message.
    """

    _on_transient_line = False

    def emit(self, record: logging.LogRecord) -> None:
        try:
            transient = getattr(record, "transient", False)
            if self._on_transient_line:
                self.stream.write("\r\033[K")  # clear the current line
            end = "" if transient else self.terminator
            self.stream.write(self.format(record) + end)
            self._on_transient_line = transient
            self.flush()
        except Exception:
            self.handleError(record)
        return


# Pass as `extra=TRANSIENT` to display a message on the status line
TRANSIENT = {"transient": True}

logger = logging.getLogger("deep_tensor")
_handler = _Handler()
_handler.setFormatter(_Formatter())
logger.addHandler(_handler)
logger.setLevel(logging.INFO)
logger.propagate = False


def _to_level(level: int | str) -> int | str:
    if isinstance(level, str):
        return level.upper()
    return _LEVELS[min(max(int(level), 0), 2)]


def set_verbosity(level: int | str, component: str | None = None) -> None:
    r"""Sets the amount of information printed by deep_tensor.

    Parameters
    ----------
    level:
        The verbosity level. This can be `0` (only warnings are
        printed), `1` (progress information is printed), `2`
        (detailed diagnostic information is also printed), or the name
        of a standard logging level (e.g., `'WARNING'`, `'INFO'`, 
        `'DEBUG'`). Integer values below `0` or above `2` are treated 
        as `0` and `2`, respectively. The default verbosity level is 
        `1`.
    component:
        The component of the package to set the verbosity of (`'als'`,
        `'dirt'` or `'lis'`). If this is not specified, the verbosity
        of the entire package is set (and all component-level settings 
        are cleared).

    Examples
    --------
    ```python
    import deep_tensor as dt
    dt.set_verbosity(0)                     # silence everything except warnings
    dt.set_verbosity(2, component="als")    # provide detailed ALS output only
    ```

    """
    if component is None:
        logger.setLevel(_to_level(level))
        for name in _COMPONENTS:
            logging.getLogger(f"deep_tensor.{name}").setLevel(logging.NOTSET)
        return
    if component not in _COMPONENTS:
        msg = f"Unknown component. Accepted values are {_COMPONENTS}."
        raise ValueError(msg)
    logging.getLogger(f"deep_tensor.{component}").setLevel(_to_level(level))
    return


def format_time(t: float) -> str:
    if t < 60:
        return f"{t:.2f} secs"
    elif t < 3600:
        return f"{t/60.0:2.2f} mins"
    return f"{t/3600.0:2.2f} hours"
