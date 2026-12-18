"""Schedule synthetic field requests. No expected answers enter the desktop."""


def scenarios(seed, n):
    for i in range(n):
        yield seed + i, "single", [i]
    if n == 32:
        for i, (mode, indices) in enumerate(
            [
                ("correct", [4, 6]),
                ("correct", [1, 7]),
                ("correct", [5, 2]),
                ("withdraw", [1, 15]),
                ("withdraw", [4, 18]),
                ("instruction", [1]),
                ("repeated", [2]),
                ("outside", [6]),
                ("lost", [7]),
            ]
        ):
            yield seed + 100 + i, mode, indices
