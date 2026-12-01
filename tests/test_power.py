import ctypes
from unittest.mock import call, patch

import pytest

from flockform.power import prevent_system_sleep


def test_windows_sleep_request_is_released_even_on_failure():
    with patch("flockform.power.sys.platform", "win32"), patch("flockform.power.ctypes.WinDLL", create=True) as dll:
        set_state = dll.return_value.SetThreadExecutionState
        set_state.side_effect = [0x80000000, 0x80000001]
        dll.return_value.PowerCreateRequest.return_value = 123
        dll.return_value.PowerSetRequest.return_value = 1
        dll.return_value.PowerClearRequest.return_value = 1
        with pytest.raises(RuntimeError, match="processing failed"):
            with prevent_system_sleep():
                raise RuntimeError("processing failed")
        assert [call.args[0] for call in set_state.call_args_list] == [0x80000001, 0x80000000]
        dll.return_value.PowerSetRequest.assert_has_calls([call(123, 0), call(123, 3)])
        dll.return_value.PowerClearRequest.assert_has_calls([call(123, 3), call(123, 0)])
        dll.return_value.CloseHandle.assert_called_once_with(123)


def test_windows_restores_existing_thread_requirements():
    with patch("flockform.power.sys.platform", "win32"), patch("flockform.power.ctypes.WinDLL", create=True) as dll:
        set_state = dll.return_value.SetThreadExecutionState
        set_state.return_value = 0x80000003
        with prevent_system_sleep():
            pass
        assert set_state.call_args_list == [call(0x80000001), call(0x80000003)]


@pytest.mark.parametrize("handle", [None, ctypes.c_void_p(-1).value])
def test_windows_power_request_creation_failure_keeps_legacy_protection(handle):
    with patch("flockform.power.sys.platform", "win32"), patch("flockform.power.ctypes.WinDLL", create=True) as dll, \
            patch("flockform.power.ctypes.get_last_error", return_value=5, create=True):
        dll.return_value.SetThreadExecutionState.return_value = 0x80000000
        dll.return_value.PowerCreateRequest.return_value = handle
        with prevent_system_sleep():
            pass
        dll.return_value.PowerSetRequest.assert_not_called()
        dll.return_value.CloseHandle.assert_not_called()
        assert dll.return_value.SetThreadExecutionState.call_count == 2


def test_windows_only_clears_successful_power_requests():
    with patch("flockform.power.sys.platform", "win32"), patch("flockform.power.ctypes.WinDLL", create=True) as dll, \
            patch("flockform.power.ctypes.get_last_error", return_value=5, create=True):
        dll.return_value.SetThreadExecutionState.return_value = 0x80000000
        dll.return_value.PowerCreateRequest.return_value = 123
        dll.return_value.PowerSetRequest.side_effect = [1, 0]
        with prevent_system_sleep():
            pass
        dll.return_value.PowerClearRequest.assert_called_once_with(123, 0)
        dll.return_value.CloseHandle.assert_called_once_with(123)


def test_other_platforms_do_not_call_windows_api():
    with patch("flockform.power.sys.platform", "linux"), patch("flockform.power.ctypes.WinDLL", create=True) as dll:
        with prevent_system_sleep():
            pass
        dll.assert_not_called()
