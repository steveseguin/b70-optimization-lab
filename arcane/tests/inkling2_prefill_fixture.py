"""Borrow the native Inkling prefill guard for CPU graph fixtures."""


def prefill_ring_guard(engine_source: str) -> str:
    """Return the complete class from the engine implementation in inkling2_tu.cpp."""
    start = engine_source.index("class PrefillTapRingGuard {")
    end = engine_source.index("\n};", start) + len("\n};")
    return engine_source[start:end]
