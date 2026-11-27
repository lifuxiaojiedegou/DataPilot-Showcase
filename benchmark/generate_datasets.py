"""Generate the three offline benchmark CSVs using only the standard library."""

import argparse
import csv
from calendar import monthrange
from collections import Counter
from datetime import date, timedelta
from itertools import combinations
from pathlib import Path
from random import Random


SEED = 42
START_DATE = date(2024, 1, 1)
END_DATE = date(2025, 12, 31)
ASSET_IDS = ("A01", "A02", "A03")
COMPANY_IDS = tuple(f"C{index:02d}" for index in range(1, 11))


def calendar_days():
    for day_offset in range((END_DATE - START_DATE).days + 1):
        yield START_DATE + timedelta(days=day_offset)


def scaled_decimal(value, places):
    scale = 10**places
    whole, fractional = divmod(abs(value), scale)
    sign = "-" if value < 0 else ""
    return f"{sign}{whole}.{fractional:0{places}d}"


def grow(value, basis_points):
    return (value * (10_000 + basis_points) + 5_000) // 10_000


def generate_nav(rng):
    missing_days = {
        "A01": {date(2024, 3, 14), date(2024, 9, 17), date(2025, 5, 13)},
        "A02": {date(2024, 5, 22), date(2025, 2, 12), date(2025, 9, 9)},
        "A03": set(),
    }
    observed_percentages = {
        # Two true isolated upward spikes.
        ("A01", date(2024, 8, 14)): 165,
        ("A02", date(2025, 6, 18)): 150,
        # Negative controls: no following observation, two consecutive rises,
        # a downward spike, and an upward move that clears only one threshold.
        ("A01", date(2024, 3, 13)): 160,
        ("A02", date(2025, 8, 19)): 150,
        ("A02", date(2025, 8, 20)): 170,
        ("A02", date(2025, 10, 15)): 65,
        ("A01", date(2025, 8, 7)): 80,
        ("A01", date(2025, 8, 8)): 112,
    }
    market_drift = {
        (2024, 1): 7, (2024, 2): -12, (2024, 3): 9, (2024, 4): 5,
        (2025, 1): -9, (2025, 2): 12, (2025, 3): -3, (2025, 4): 8,
    }
    # Values have integer scales of 10^6 for NAV and 10^4 for index levels.
    nav = [1_000_000] * len(ASSET_IDS)
    index_level = 35_400_000
    market_beta_pct = (107, 63, 123)
    style_loading_pct = (55, -35, 80)
    for day in calendar_days():
        if day.weekday() >= 5:
            continue
        quarter = (day.month - 1) // 3 + 1
        daily_rf = 7_500 - 110 * ((day.year - 2024) * 4 + quarter - 1)
        if day != START_DATE:
            market = market_drift[day.year, quarter] + sum(
                rng.randint(-70, 70) for _ in range(3)
            )
            style = rng.randint(-60, 60)
            index_level = grow(index_level, market)
            for index in range(len(ASSET_IDS)):
                price_move = (
                    market * market_beta_pct[index] // 100
                    + style * style_loading_pct[index] // 100
                    + rng.randint(-65, 65)
                    + index + 1
                )
                nav[index] = grow(nav[index], price_move)
        for asset_id, company_id, price in zip(ASSET_IDS, COMPANY_IDS[:3], nav):
            if day in missing_days[asset_id]:
                continue
            # Adjust only the exported points, keeping the underlying series intact.
            observed = price * observed_percentages.get((asset_id, day), 100) // 100
            yield (
                day.isoformat(), asset_id, company_id, scaled_decimal(observed, 6),
                "BM01", scaled_decimal(index_level, 4), scaled_decimal(daily_rf, 8),
            )


def create_refund_tie(rng, originals, replays, replayed_orders):
    # Count raw records, including replays, exactly as the chart question requests.
    counts = Counter(
        category
        for source in (originals, replays)
        for _, _, day, category, _, _, refunded in source
        if day.startswith("2025-") and category and refunded
    )
    # Prefer a pair whose first appearances oppose dictionary order, so a stable
    # sort by count alone will still fail the secondary-order assertion.
    tied_pair = min(
        combinations(counts, 2), key=lambda pair: (pair[0] < pair[1], abs(counts[pair[1]] - counts[pair[0]])),
    )
    lower, upper = sorted(tied_pair, key=counts.__getitem__)
    gap = counts[upper] - counts[lower]
    if not gap:
        return

    replayed = set(replayed_orders)
    first_refund = next(
        seq for seq, _, day, category, _, _, refunded in originals
        if day.startswith("2025-") and category == lower and refunded
    )
    eligible = [
        index for index, (seq, _, day, category, _, _, refunded) in enumerate(originals)
        if seq > first_refund and seq not in replayed and category == lower and not refunded
    ]
    for index in rng.sample(eligible, gap):
        originals[index] = (*originals[index][:-1], 1)


def generate_retail_orders(rng):
    categories = ("数码", "服饰", "食品", "家居", "美妆")
    regions = ("华东", "华南", "华北", "西南", "华中")
    # Amounts are stored as integer cents until CSV formatting.
    price_bands = ((14_900, 249_900), (4_900, 49_900), (1_980, 18_800),
                   (7_900, 119_900), (3_900, 39_900))
    refund_rates = (6, 14, 3, 7, 5)
    days = tuple(calendar_days())
    day_weights = []
    for day in days:
        weight = 100 + 20 * (day.year == 2025) + 17 * (day.weekday() >= 5)
        if (day.month == 6 and 16 <= day.day <= 20) or (
            day.month == 11 and 9 <= day.day <= 13
        ):
            weight *= 3
        day_weights.append(weight)
    order_days = sorted(rng.choices(days, weights=day_weights, k=20_000))
    seq_2025 = [seq for seq, day in enumerate(order_days, 1) if day.year == 2025]
    overlap = rng.sample(seq_2025, 8)
    overlap_sequences = set(overlap)
    available = [seq for seq in range(1, len(order_days) + 1) if seq not in overlap_sequences]
    missing = rng.sample(available, 132)
    # Two triple-missing rows and two rows of each double-missing pair.
    missing_category = set(missing[:39] + overlap[:4] + overlap[6:8])
    missing_region = set(missing[39:83] + overlap[:6])
    missing_amount = set(missing[83:] + overlap[:2] + overlap[4:8])
    incomplete_sequences = missing_category | missing_region | missing_amount

    originals = []
    for seq, day in enumerate(order_days, start=1):
        category_weights = (22, 23, 19, 18, 18)
        if day.month in (6, 11):
            category_weights = (30, 21, 15, 17, 17)
        category_index = rng.choices(range(len(categories)), weights=category_weights)[0]
        category = categories[category_index]
        region = rng.choices(regions, weights=(34, 22, 19, 13, 12))[0]
        lower, upper = price_bands[category_index]
        mix_a = rng.randint(0, 100)
        mix_b = rng.randint(0, 100)
        price = lower + (upper - lower) * mix_a * mix_b // 10_000
        if day.month in (6, 11) and 9 <= day.day <= 20:
            price = price * 86 // 100
        refunded = int(rng.randrange(100) < refund_rates[category_index])
        originals.append((
            seq, f"O{seq:06d}", day.isoformat(),
            "" if seq in missing_category else category,
            "" if seq in missing_region else region,
            "" if seq in missing_amount else scaled_decimal(price, 2), refunded,
        ))

    replay_candidates = [seq for seq in range(1, len(originals) + 1) if seq not in incomplete_sequences]
    replayed_orders = rng.sample(replay_candidates, 100)
    replay_sequence = replayed_orders + rng.sample(replayed_orders, 20)
    replays = []
    for replay_index, original_seq in enumerate(replay_sequence, start=1):
        _, order_id, day, category, region, amount, refunded = originals[original_seq - 1]
        if replay_index <= 35:
            # A replay can contain a conflicting amount. The first import wins.
            price = int(amount.replace(".", ""))
            amount = scaled_decimal(price * 97 // 100, 2)
        replays.append((len(originals) + replay_index, order_id, day, category, region, amount, refunded))

    create_refund_tie(rng, originals, replays, replayed_orders)
    yield from originals
    yield from replays


def generate_financials(rng):
    # Per company: sector, starting quarterly revenue (millions), annual growth,
    # normal net margin and opening leverage (rates are basis points).
    profiles = (
        ("高端制造", 1_360, 1_150, 980, 4_600),
        ("医药", 920, 780, 1_420, 2_900),
        ("消费", 2_180, 680, 1_190, 4_100),
        ("软件", 420, 1_950, 1_630, 2_400),
        ("公用事业", 1_720, 410, 830, 6_200),
        ("物流", 1_180, 590, 510, 5_300),
        ("新能源", 1_570, 1_260, 540, 5_800),
        ("高端制造", 810, 1_470, 1_140, 3_400),
        ("消费", 2_510, 520, 360, 5_900),
        ("商业地产", 685, -1_650, -310, 8_700),
    )
    seasonality = (8_700, 9_800, 10_100, 11_400)
    for company_id, profile in zip(COMPANY_IDS, profiles):
        sector, base_revenue, annual_growth, margin, leverage = profile
        opening_assets = base_revenue * rng.randint(6, 11) * 1_000_000
        for year in (2024, 2025):
            for quarter in range(1, 5):
                quarter_month = quarter * 3
                period_end = date(year, quarter_month, monthrange(year, quarter_month)[1])
                disclosure_delay = rng.randint(22, 38) + (4 if quarter == 4 else 0)
                published_at = period_end + timedelta(days=disclosure_delay)
                revenue = grow(base_revenue * 1_000_000, annual_growth * (year - 2024))
                revenue = revenue * seasonality[quarter - 1] // 10_000
                revenue = grow(revenue, rng.randint(-370, 370))
                quarter_index = (year - 2024) * 4 + quarter
                assets = grow(opening_assets, (annual_growth // 5) * quarter_index)
                assets = grow(assets, rng.randint(-85, 85))
                liabilities = assets * (leverage + rng.randint(-220, 220)) // 10_000
                if company_id == "C10" and year == 2025 and quarter in (3, 4):
                    # Distressed issuer with a negative opening and positive closing equity.
                    liabilities = assets + (100_000_000 if quarter == 3 else -100_000_000)
                equity = assets - liabilities
                profit = revenue * (margin + rng.randint(-270, 270)) // 10_000
                cash_flow = profit + revenue * rng.randint(-390, 870) // 10_000
                yield (
                    company_id, f"{year}Q{quarter}", period_end.isoformat(),
                    published_at.isoformat(), sector, "CNY", revenue, profit,
                    assets, liabilities, equity, cash_flow,
                )


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).resolve().parent / "data",
        help="Destination for the CSV files (default: data next to this script).",
    )
    output_dir = parser.parse_args().output_dir
    output_dir.mkdir(exist_ok=True, parents=True)
    seed_stream = Random(SEED)
    datasets = (
        ("nav_daily.csv", ("date", "asset_id", "company_id", "nav", "benchmark_id",
                           "benchmark_close", "risk_free_daily"), generate_nav),
        ("retail_orders.csv", ("ingest_seq", "order_id", "order_date", "category",
                               "region", "amount_cny", "is_refunded"), generate_retail_orders),
        ("corp_financials.csv", ("company_id", "quarter", "period_end", "published_at",
                                 "sector", "currency", "revenue_cny", "net_income_cny",
                                 "assets_cny", "liabilities_cny", "equity_cny",
                                 "operating_cash_flow_cny"), generate_financials),
    )
    for filename, columns, generate_rows in datasets:
        write_csv(output_dir / filename, columns, generate_rows(Random(seed_stream.getrandbits(64))))
    print(f"Generated {len(datasets)} CSV files (seed={SEED}) in {output_dir.resolve()}")


if __name__ == "__main__":
    main()
