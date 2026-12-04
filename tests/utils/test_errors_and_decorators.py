#!/usr/bin/env python

import importlib.util
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UTILS_DIR = ROOT / "src" / "lerobot" / "utils"

# Load errors.py and decorators.py directly without importing heavy package dependencies.
lerobot_pkg = types.ModuleType("lerobot")
lerobot_utils_pkg = types.ModuleType("lerobot.utils")
lerobot_utils_pkg.__path__ = [str(UTILS_DIR)]
sys.modules.setdefault("lerobot", lerobot_pkg)
sys.modules.setdefault("lerobot.utils", lerobot_utils_pkg)

errors_spec = importlib.util.spec_from_file_location("lerobot.utils.errors", UTILS_DIR / "errors.py")
errors_mod = importlib.util.module_from_spec(errors_spec)
sys.modules["lerobot.utils.errors"] = errors_mod
errors_spec.loader.exec_module(errors_mod)

dec_spec = importlib.util.spec_from_file_location("lerobot.utils.decorators", UTILS_DIR / "decorators.py")
dec_mod = importlib.util.module_from_spec(dec_spec)
sys.modules["lerobot.utils.decorators"] = dec_mod
dec_spec.loader.exec_module(dec_mod)


class _DummyDevice:
    def __init__(self, connected: bool = False) -> None:
        self.is_connected = connected

    @dec_mod.check_if_already_connected
    def connect(self) -> str:
        self.is_connected = True
        return "connected"

    @dec_mod.check_if_not_connected
    def read(self) -> str:
        return "ok"


class ErrorsAndDecoratorsTests(unittest.TestCase):
    def test_error_messages_and_attributes(self) -> None:
        timeout_err = errors_mod.DeviceTimeoutError("Sensor read failed", timeout_seconds=1.5)
        self.assertIsInstance(timeout_err, TimeoutError)
        self.assertIn("1.50s", str(timeout_err))
        self.assertEqual(timeout_err.timeout_seconds, 1.5)

        cfg_err = errors_mod.DeviceConfigurationError("Missing port", field="port")
        self.assertIsInstance(cfg_err, ValueError)
        self.assertIn("[field=port]", str(cfg_err))
        self.assertEqual(cfg_err.field, "port")

    def test_connection_decorators(self) -> None:
        dev = _DummyDevice(connected=False)
        with self.assertRaises(errors_mod.DeviceNotConnectedError):
            dev.read()
        self.assertEqual(dev.connect(), "connected")
        self.assertEqual(dev.read(), "ok")
        with self.assertRaises(errors_mod.DeviceAlreadyConnectedError):
            dev.connect()

    def test_retry_on_connection_error(self) -> None:
        attempts = 0

        @dec_mod.retry_on_connection_error(max_attempts=3, delay=0.0)
        def flaky() -> str:
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise ConnectionError("transient")
            return "recovered"

        self.assertEqual(flaky(), "recovered")
        self.assertEqual(attempts, 3)

        with self.assertRaises(ValueError):
            dec_mod.retry_on_connection_error(max_attempts=0)
        with self.assertRaises(ValueError):
            dec_mod.retry_on_connection_error(delay=-0.1)


if __name__ == "__main__":
    unittest.main()
