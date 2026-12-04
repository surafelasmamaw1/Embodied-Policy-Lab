#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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

import time
from collections.abc import Callable
from functools import wraps
from typing import ParamSpec, TypeVar

from .errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

P = ParamSpec("P")
R = TypeVar("R")


def check_if_not_connected(func: Callable[P, R]) -> Callable[P, R]:
    """Ensure ``self.is_connected`` is True before invoking the wrapped method."""

    @wraps(func)
    def wrapper(self, *args: P.args, **kwargs: P.kwargs) -> R:
        if not self.is_connected:
            raise DeviceNotConnectedError(
                f"{self.__class__.__name__} is not connected. Run `.connect()` first."
            )
        return func(self, *args, **kwargs)

    return wrapper


def check_if_already_connected(func: Callable[P, R]) -> Callable[P, R]:
    """Ensure ``self.is_connected`` is False before invoking the wrapped method."""

    @wraps(func)
    def wrapper(self, *args: P.args, **kwargs: P.kwargs) -> R:
        if self.is_connected:
            raise DeviceAlreadyConnectedError(f"{self.__class__.__name__} is already connected.")
        return func(self, *args, **kwargs)

    return wrapper


def retry_on_connection_error(
    max_attempts: int = 3,
    delay: float = 0.1,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Retry a callable when a transient ``ConnectionError`` or ``TimeoutError`` occurs."""
    if max_attempts < 1:
        raise ValueError(f"max_attempts must be >= 1, got {max_attempts}")
    if delay < 0:
        raise ValueError(f"delay must be >= 0, got {delay}")

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            last_error: Exception | None = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except (ConnectionError, TimeoutError) as exc:
                    last_error = exc
                    if attempt == max_attempts:
                        raise
                    if delay > 0:
                        time.sleep(delay)
            assert last_error is not None  # pragma: no cover
            raise last_error

        return wrapper

    return decorator
