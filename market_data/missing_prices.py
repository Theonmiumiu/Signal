from datetime import date
from typing import Optional


def interpolate_with_neighbor_mean(
    prices: dict[date, Optional[float]],
) -> dict[date, Optional[float]]:
    """Fill isolated gaps with the average of the two observed neighbor prices."""
    trading_days = sorted(prices)
    filled_prices = dict(prices)

    for previous_day, day, next_day in zip(trading_days, trading_days[1:], trading_days[2:]):
        previous_price = prices[previous_day]
        next_price = prices[next_day]
        if prices[day] is None and previous_price is not None and next_price is not None:
            filled_prices[day] = (previous_price + next_price) / 2

    return filled_prices
