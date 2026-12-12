# Copyright (c) 2026, Minghua Shen.

from contextlib import contextmanager
from contextvars import ContextVar


_FA3_CUSTOM_MASK = ContextVar("fa3_custom_mask", default=None)


@contextmanager
def fa3_custom_mask(mask):
    token = _FA3_CUSTOM_MASK.set(mask)
    try:
        yield
    finally:
        _FA3_CUSTOM_MASK.reset(token)
