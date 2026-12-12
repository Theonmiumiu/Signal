from bisect import bisect_left, bisect_right
from datetime import date, datetime, time
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .news import load_news_headlines
from .prices import load_intraday_vwap
from .returns import calculate_forward_returns


def write_training_samples(
    price_path: Path,
    news_path: Path,
    output_path: Path,
    *,
    start: date,
    end: date,
) -> Path:
    """Write one JSON line per training date with a forward return and news window."""
    if start > end:
        raise ValueError("The training start date must be on or before its end date")
    if output_path.resolve() in (price_path.resolve(), news_path.resolve()):
        raise ValueError("The training dataset must use a separate output path")

    prices = load_intraday_vwap(price_path)
    trading_days = sorted(prices)
    training_prices = {day: prices[day] for day in trading_days if start <= day <= end}
    returns = calculate_forward_returns(training_prices)
    news = load_news_headlines(news_path)
    publication_times = [headline.published_at for headline in news]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent) as directory:
        temporary_path = Path(directory) / output_path.name
        with temporary_path.open("w", encoding="utf-8") as file:
            for previous_day, day in zip(trading_days, trading_days[1:]):
                forward_return = returns.get(day)
                if forward_return is None:
                    continue
                lower = datetime.combine(previous_day, time(15))
                upper = datetime.combine(day, time(8, 30))
                first = bisect_right(publication_times, lower)
                last = bisect_left(publication_times, upper)
                sample = {
                    "date": day.isoformat(),
                    "headlines": [headline.title for headline in news[first:last]],
                    "forward_return": forward_return,
                }
                file.write(json.dumps(sample, ensure_ascii=False, allow_nan=False) + "\n")
        temporary_path.replace(output_path)

    return output_path
