# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


class DeviceNotConnectedError(ConnectionError):
    """Exception raised when the device is not connected."""

    def __init__(self, message: str = "This device is not connected. Try calling `connect()` first.") -> None:
        self.message = message
        super().__init__(self.message)


class DeviceAlreadyConnectedError(ConnectionError):
    """Exception raised when the device is already connected."""

    def __init__(
        self,
        message: str = "This device is already connected. Try not calling `connect()` twice.",
    ) -> None:
        self.message = message
        super().__init__(self.message)


class DeviceTimeoutError(TimeoutError):
    """Exception raised when a device operation exceeds its timeout."""

    def __init__(
        self,
        message: str = "The device operation timed out.",
        *,
        timeout_seconds: float | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.message = (
            f"{message} (timeout={timeout_seconds:.2f}s)" if timeout_seconds is not None else message
        )
        super().__init__(self.message)


class DeviceConfigurationError(ValueError):
    """Exception raised when a device configuration is invalid or incomplete."""

    def __init__(
        self,
        message: str = "Invalid device configuration.",
        *,
        field: str | None = None,
    ) -> None:
        self.field = field
        self.message = f"{message} [field={field}]" if field is not None else message
        super().__init__(self.message)
