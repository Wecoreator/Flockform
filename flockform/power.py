"""Keep Windows awake while a long-running pipeline is active."""

import ctypes
import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager

logger = logging.getLogger(__name__)

_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001
_POWER_REQUEST_SYSTEM_REQUIRED = 0
_POWER_REQUEST_EXECUTION_REQUIRED = 3
_POWER_REQUEST_CONTEXT_SIMPLE_STRING = 0x00000001


class _DetailedReason(ctypes.Structure):
    _fields_ = [("LocalizedReasonModule", ctypes.c_void_p),
                ("LocalizedReasonId", ctypes.c_ulong),
                ("ReasonStringCount", ctypes.c_ulong),
                ("ReasonStrings", ctypes.POINTER(ctypes.c_wchar_p))]


class _ReasonContext(ctypes.Structure):
    class _Reason(ctypes.Union):
        _fields_ = [("SimpleReasonString", ctypes.c_wchar_p),
                    ("Detailed", _DetailedReason)]

    _fields_ = [("Version", ctypes.c_ulong), ("Flags", ctypes.c_ulong),
                ("Reason", _Reason)]


@contextmanager
def _windows_power_request(kernel32) -> Iterator[None]:
    create = kernel32.PowerCreateRequest
    create.argtypes = [ctypes.POINTER(_ReasonContext)]
    create.restype = ctypes.c_void_p
    set_request = kernel32.PowerSetRequest
    set_request.argtypes = [ctypes.c_void_p, ctypes.c_int]
    set_request.restype = ctypes.c_int
    clear = kernel32.PowerClearRequest
    clear.argtypes = [ctypes.c_void_p, ctypes.c_int]
    clear.restype = ctypes.c_int
    close = kernel32.CloseHandle
    close.argtypes = [ctypes.c_void_p]
    close.restype = ctypes.c_int

    reason = _ReasonContext()
    reason.Flags = _POWER_REQUEST_CONTEXT_SIMPLE_STRING
    reason.Reason.SimpleReasonString = "Graffiti ingestion/pipeline is running"
    handle = create(ctypes.byref(reason))
    if not handle or handle == ctypes.c_void_p(-1).value:
        logger.warning("Could not create Windows power request (error %d)", ctypes.get_last_error())
        yield
        return

    active = []
    try:
        for request in (_POWER_REQUEST_SYSTEM_REQUIRED, _POWER_REQUEST_EXECUTION_REQUIRED):
            if set_request(handle, request):
                active.append(request)
            else:
                logger.warning("Could not set Windows power request %d (error %d)",
                               request, ctypes.get_last_error())
        yield
    finally:
        for request in reversed(active):
            if not clear(handle, request):
                logger.warning("Could not clear Windows power request %d (error %d)",
                               request, ctypes.get_last_error())
        close(handle)


@contextmanager
def prevent_system_sleep() -> Iterator[None]:
    """Prevent Windows idle sleep and execution suspension while work is active.

    The display may still turn off. Explicit sleep/lid actions and Windows'
    battery/Modern Standby limits still apply. Other operating systems are a no-op.
    """
    if sys.platform != "win32":
        yield
        return

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    set_state = kernel32.SetThreadExecutionState
    set_state.argtypes = [ctypes.c_uint]
    set_state.restype = ctypes.c_uint
    previous_state = set_state(_ES_CONTINUOUS | _ES_SYSTEM_REQUIRED)
    active = bool(previous_state)
    if active:
        logger.info("Preventing Windows idle sleep while the pipeline is running")
    else:
        logger.warning("Could not prevent Windows idle sleep (error %d)", ctypes.get_last_error())
    try:
        # ExecutionRequired also asks Windows not to suspend the process on
        # Modern Standby machines. Keep the legacy request as a fallback.
        with _windows_power_request(kernel32):
            yield
    finally:
        if active:
            set_state(_ES_CONTINUOUS | (previous_state & ~_ES_CONTINUOUS))
            logger.info("Restored Windows idle sleep policy")
