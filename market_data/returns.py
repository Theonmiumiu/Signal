from collections.abc import Mapping
from datetime import date
from typing import Optional


def calculate_forward_returns(
    prices: Mapping[date, Optional[float]],
) -> dict[date, Optional[float]]:
    """Label each next-trading-day return by the date of its starting price."""
    trading_days = sorted(prices)
    returns: dict[date, Optional[float]] = dict.fromkeys(trading_days)

    for day, next_day in zip(trading_days, trading_days[1:]):
        start_price = prices[day]
        end_price = prices[next_day]
        if start_price is not None and end_price is not None:
            returns[day] = end_price / start_price - 1

    return returns
