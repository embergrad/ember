"""The random initialization of new layers."""

import std.random as random
from std.random._rng import _get_global_random_state


def seed(value: Int):
    """Seed the random numbers that initialize new layers.

    Layers created after the same seed get the same weights.

    Args:
        value: The seed.
    """
    random.seed(value)


def get_rng_state() -> List[Int]:
    """Snapshot the shared Mojo 1.2 Philox stream, including its partial block.

    Returns:
        The two key words, four counter words, four cached words and index.
    """
    var g = _get_global_random_state()[]._generator.copy()
    var words = List[Int]()
    for i in range(2):
        words.append(Int(g._rng._key[i]))
    for i in range(4):
        words.append(Int(g._rng._counter[i]))
    for i in range(4):
        words.append(Int(g._cache[i]))
    words.append(g._cache_index)
    return words^


def set_rng_state(words: List[Int]) raises:
    """Restore a snapshot from get_rng_state between random operations.

    Args:
        words: Philox key, counter, cached block and next lane.

    Raises:
        An error if the length, a word or the cache index is invalid.
    """
    if len(words) != 11 or words[10] > 4:
        raise Error("Invalid Philox state length or cache index")
    for w in words:
        if w < 0 or w > 4294967295:
            raise Error("Invalid Philox state word")
    var g = _get_global_random_state()[]._generator.copy()
    for i in range(2):
        g._rng._key[i] = UInt32(words[i])
    for i in range(4):
        g._rng._counter[i] = UInt32(words[i + 2])
        g._cache[i] = UInt32(words[i + 6])
    g._cache_index = words[10]
    _get_global_random_state()[]._generator = g^
