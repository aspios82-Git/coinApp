from typing import Mapping


COIN_VALUES = (10, 50, 100, 500)


def calculate_total(counts: Mapping[int, int]) -> int:
    unsupported = set(counts) - set(COIN_VALUES)
    if unsupported:
        raise ValueError("Unsupported coin denominations: {}.".format(sorted(unsupported)))

    total = 0
    for denomination in COIN_VALUES:
        count = counts.get(denomination, 0)
        if type(count) is not int or count < 0:
            raise ValueError(
                "The count for {} won coins must be a non-negative integer.".format(
                    denomination
                )
            )
        total += denomination * count
    return total
