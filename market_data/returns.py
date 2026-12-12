from datetime import date
from typing import Optional

from .missing_prices import interpolate_with_neighbor_mean


def calculate_forward_returns(
    prices: dict[date, Optional[float]],
) -> dict[date, Optional[float]]:
    """Calculate next-trading-day returns after filling missing prices."""
    trading_days = sorted(prices)
    filled_prices = interpolate_with_neighbor_mean(prices)

    returns: dict[date, Optional[float]] = dict.fromkeys(trading_days)
    for day, next_day in zip(trading_days, trading_days[1:]):
        start_price = filled_prices[day]
        end_price = filled_prices[next_day]
        if start_price is not None and end_price is not None:
            returns[day] = end_price / start_price - 1

    return returns
