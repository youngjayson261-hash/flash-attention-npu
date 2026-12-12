# Copyright (c) 2026, Minghua Shen.

from contextlib import contextmanager
from contextvars import ContextVar


_FA3_CUSTOM_MASK = ContextVar("fa3_custom_mask", default=None)


@contextmanager
def fa3_custom_mask(mask):
    """Scope a custom mask to ``flash_attn_with_kvcache`` on Ascend 910.

    An int8 tensor is interpreted as blocked bits (1=blocked). A uint8 tensor
    is interpreted as LSB-first packed keep bits (1=visible). The tensor is
    consumed when the Python call is captured or executed; graph replays use
    the captured tensor address and therefore require an in-place static mask.
    """
    token = _FA3_CUSTOM_MASK.set(mask)
    try:
        yield
    finally:
        _FA3_CUSTOM_MASK.reset(token)
