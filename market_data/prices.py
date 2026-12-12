from datetime import date, datetime
from pathlib import Path
from typing import Optional

from openpyxl import load_workbook

VWAP_COLUMN = "SHFE：原油：主力合约：盘中加权平均价（日）"


def load_intraday_vwap(path: Path) -> dict[date, Optional[float]]:
    """Read daily intraday VWAP in date order, retaining dates with missing prices."""
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = workbook["导出数据"]
        header = next(sheet.iter_rows(min_row=2, max_row=2, values_only=True), ())
        if VWAP_COLUMN not in header:
            raise ValueError(f"Missing Excel price column: {VWAP_COLUMN}")
        price_index = header.index(VWAP_COLUMN)

        prices: dict[date, Optional[float]] = {}
        for row_number, row in enumerate(sheet.iter_rows(min_row=5, values_only=True), start=5):
            day, price = row[0], row[price_index]
            if day is None and price is None:
                continue
            if isinstance(day, datetime):
                day = day.date()
            if not isinstance(day, date):
                raise ValueError(f"Invalid trading date on Excel row {row_number}")
            if day in prices:
                raise ValueError(f"Duplicate trading date: {day}")
            prices[day] = None if price is None else float(price)
    finally:
        workbook.close()

    return dict(sorted(prices.items()))
