"""Scrape every LOTO7 draw from sougaku.com into data/loto7_draws.csv.

    python3 -m src.data.scrape             # fetch new draws, reuse cached pages
    python3 -m src.data.scrape --refresh   # download everything again

The list page holds the numbers of every draw. Dates, sales, prizes and the
carryover are only on the per-draw detail pages. Numbers are taken from the
list page and cross-checked against the detail page. Nothing is filled in or
corrected: missing values stay empty and inconsistencies go into the report.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import json
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin

LIST_URL = "http://sougaku.com/loto7/data/list1/"
USER_AGENT = "loto7-dataset-scraper/1.0"
ROOT = Path(__file__).resolve().parents[2]

MAIN = [f"n{i}" for i in range(1, 8)]
BONUS = ["b1", "b2"]
TIERS = range(1, 7)
COLUMNS = (
    ["draw_no", "draw_date", *MAIN, *BONUS, "ball_set", "sales_yen"]
    + [f"tier{t}_{kind}" for t in TIERS for kind in ("winners", "prize_yen")]
    + ["carryover_yen"]
)


class ParseError(ValueError):
    pass


# --- HTML parsing -----------------------------------------------------------

class _Rows(HTMLParser):
    """Collect every table row as a list of (cell text, first link in cell)."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows, self._in_cell = [], False

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.rows.append([])
            self._in_cell = False
        elif tag in ("td", "th") and self.rows:
            self.rows[-1].append(["", None])
            self._in_cell = True
        elif tag == "a" and self._in_cell and self.rows[-1][-1][1] is None:
            self.rows[-1][-1][1] = dict(attrs).get("href")

    def handle_endtag(self, tag):
        if tag in ("td", "th", "tr", "table"):
            self._in_cell = False

    def handle_data(self, data):
        if self._in_cell:
            self.rows[-1][-1][0] += data


def table_rows(html):
    parser = _Rows()
    parser.feed(html)
    parser.close()
    return [[(" ".join(text.split()), href) for text, href in row]
            for row in parser.rows]


def to_int(text):
    """'8,254口' -> 8254; None if the text is not a plain count or amount."""
    match = re.fullmatch(r"([\d,]+)\s*[口円]?", text)
    return int(match.group(1).replace(",", "")) if match else None


def draw_number(text):
    match = re.fullmatch(r"第(\d+)回", text)
    return int(match.group(1)) if match else None


def parse_list(html):
    """Return one dict per draw from the list page."""
    draws = []
    for row in table_rows(html):
        if not row or draw_number(row[0][0]) is None:
            continue
        cells = [text for text, _ in row]
        if len(cells) != 16:
            raise ParseError(f"{cells[0]}: expected 16 columns, got {len(cells)}")
        draws.append({
            "draw_no": draw_number(cells[0]),
            "main": [to_int(c) for c in cells[1:8]],
            "bonus": [to_int(c) for c in cells[8:10]],
            "ball_set": cells[10],
            "site_main_sum": to_int(cells[12]),
            "site_total_sum": to_int(cells[14]),
            "href": row[15][1],
        })
    if not draws:
        raise ParseError("no draws found; the list page layout may have changed")
    return draws


def parse_detail(html):
    """Return date, numbers, sales, prizes and carryover from a detail page."""
    rows = [[text for text, _ in row] for row in table_rows(html)]
    out = {}
    for i, row in enumerate(rows):
        if row == ["抽選回", "抽選日", "販売実績額", "セット球"] and i + 1 < len(rows):
            number, date, sales, ball_set = rows[i + 1]
            match = re.fullmatch(r"(\d+)年(\d+)月(\d+)日\((.)\)", date)
            if draw_number(number) is None or not match:
                raise ParseError(f"unreadable draw header: {rows[i + 1]}")
            out.update(
                draw_no=draw_number(number),
                draw_date=dt.date(*map(int, match.groups()[:3])),
                weekday=match.group(4),
                sales_yen=to_int(sales),
                ball_set=ball_set,
            )
        elif (len(row) == 10 and row[7] == "" and "main" not in out
              and all(c.isdigit() for c in row[:7] + row[8:])):
            out["main"] = [int(c) for c in row[:7]]
            out["bonus"] = [int(c) for c in row[8:]]
        elif len(row) >= 3 and re.fullmatch(r"[1-6]等", row[0]):
            tier = row[0][0]
            # 該当なし = no winner: zero winners, and no prize amount exists.
            out[f"tier{tier}_winners"] = 0 if row[1] == "該当なし" else to_int(row[1])
            out[f"tier{tier}_prize_yen"] = to_int(row[2])
        elif len(row) >= 2 and row[0] == "キャリーオーバー":
            carry = next((c for c in row[1:] if to_int(c) is not None), "")
            out["carryover_yen"] = to_int(carry)
    missing = {"draw_no", "main", "tier1_winners", "tier6_winners",
               "carryover_yen"} - out.keys()
    if missing:
        raise ParseError(f"detail page is missing {sorted(missing)}")
    return out


# --- Downloading ------------------------------------------------------------

def fetch(url, retries=3):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.read().decode("utf-8")
        except (OSError, urllib.error.URLError) as error:
            permanent = (isinstance(error, urllib.error.HTTPError)
                         and error.code < 500 and error.code != 429)
            if permanent or attempt == retries - 1:
                raise
            time.sleep(2 ** (attempt + 1))


def get_detail(draw, cache_dir, refresh, delay):
    """Return the parsed detail page, caching pages that parse completely."""
    number = draw["draw_no"]
    cache = cache_dir / f"draw_{number:04d}.html.gz"
    if cache.exists() and not refresh:
        return parse_detail(gzip.decompress(cache.read_bytes()).decode("utf-8"))
    html = fetch(urljoin(LIST_URL, draw["href"]))
    time.sleep(delay)
    detail = parse_detail(html)
    # The newest draw lives at index.html, whose contents change every week.
    if detail["draw_no"] != number:
        raise ParseError(f"page {draw['href']} shows draw {detail['draw_no']}")
    write_atomic(cache, gzip.compress(html.encode("utf-8"), mtime=0))
    return detail


def write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(data)
    temp.replace(path)


# --- Combining and checking -------------------------------------------------

def combine(draw, detail):
    row = {"draw_no": draw["draw_no"]}
    row.update(zip(MAIN, draw["main"]))
    row.update(zip(BONUS, draw["bonus"]))
    row["ball_set"] = draw["ball_set"]
    if detail:
        row.update({k: detail.get(k) for k in COLUMNS if k not in row})
        row["draw_date"] = detail["draw_date"].isoformat()
    return row


def check_draw(draw, detail):
    """Return a list of problems found in one draw."""
    problems = []
    numbers = draw["main"] + draw["bonus"]
    if any(n is None for n in numbers):
        return ["unreadable number"]
    if any(not 1 <= n <= 37 for n in numbers):
        problems.append("number outside 1-37")
    if len(set(numbers)) != 9:
        problems.append("repeated number")
    if draw["main"] != sorted(draw["main"]):
        problems.append("main numbers not ascending")
    if (sum(draw["main"]) != draw["site_main_sum"]
            or sum(numbers) != draw["site_total_sum"]):
        problems.append("numbers do not add up to the totals shown on the site")
    if detail is None:
        return problems + ["detail page unavailable"]
    for key in ("main", "bonus", "ball_set"):
        if draw[key] != detail[key]:
            problems.append(f"{key}: list page {draw[key]}, detail page {detail[key]}")
    if "月火水木金土日"[detail["draw_date"].weekday()] != detail["weekday"]:
        problems.append("weekday does not match date")
    return problems


def suspicious_values(rows, window=7):
    """Flag money and winner figures that look like typos on the site.

    Each prize tier is paid a steady share of sales, so a draw whose share
    differs from its neighbours has a wrong sales, winner or prize figure.
    Tiers 4-6 vary more because their small prizes are rounded.
    """
    found = []
    for row in rows:
        for t in TIERS:
            winners, prize = row.get(f"tier{t}_winners"), row.get(f"tier{t}_prize_yen")
            if winners is not None and (winners == 0) != (prize is None):
                found.append({"draw_no": row["draw_no"], "tier": t,
                              "reason": f"{winners} winners but prize is {prize}"})
    for t in range(2, 7):
        keys = (f"tier{t}_winners", f"tier{t}_prize_yen", "sales_yen")
        usable = [r for r in rows if all(r.get(k) for k in keys)]
        shares = [r[keys[0]] * r[keys[1]] / r[keys[2]] for r in usable]
        for i, (row, share) in enumerate(zip(usable, shares)):
            typical = statistics.median(shares[max(0, i - window):i + window + 1])
            ratio = share / typical
            if abs(ratio - 1) > (0.03 if t <= 3 else 0.12):
                found.append({
                    "draw_no": row["draw_no"], "tier": t,
                    "reason": f"winners x prize / sales is {ratio:.2f} times "
                              "that of neighbouring draws"})
    return sorted(found, key=lambda f: (f["draw_no"], f["tier"]))


def quality_report(draws, details, rows, errors):
    numbers = [d["draw_no"] for d in draws]
    dates = [(r["draw_no"], dt.date.fromisoformat(r["draw_date"]))
             for r in rows if r.get("draw_date")]
    steps = [(b[0], a[1], b[1]) for a, b in zip(dates, dates[1:])]
    checked = {d["draw_no"]: check_draw(d, details.get(d["draw_no"])) for d in draws}
    blanks = {c: sum(r.get(c) in (None, "") for r in rows) for c in COLUMNS}
    return {
        "source": LIST_URL,
        "scraped_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "draws": len(rows),
        "first_draw": rows[0]["draw_no"],
        "last_draw": rows[-1]["draw_no"],
        "first_date": dates[0][1].isoformat() if dates else None,
        "last_date": dates[-1][1].isoformat() if dates else None,
        "duplicate_draw_numbers": sorted({n for n in numbers if numbers.count(n) > 1}),
        "missing_draw_numbers": sorted(set(range(1, max(numbers) + 1)) - set(numbers)),
        "dates_out_of_order": [n for n, a, b in steps if b <= a],
        "gaps_other_than_7_days": [
            {"draw_no": n, "previous": a.isoformat(), "date": b.isoformat(),
             "days": (b - a).days} for n, a, b in steps if (b - a).days != 7],
        "problems": {str(n): p for n, p in checked.items() if p},
        "download_errors": errors,
        "suspicious_source_values": suspicious_values(rows),
        "empty_values": {c: n for c, n in blanks.items() if n},
    }


def has_problems(report):
    return any(report[key] for key in (
        "duplicate_draw_numbers", "missing_draw_numbers", "dates_out_of_order",
        "problems", "download_errors"))


def scrape(out_dir, refresh=False, workers=3, delay=0.3):
    draws = sorted(parse_list(fetch(LIST_URL)), key=lambda d: d["draw_no"])
    print(f"List page: {len(draws)} draws", flush=True)
    cache_dir = out_dir / "raw"

    def job(draw):
        try:
            return get_detail(draw, cache_dir, refresh, delay), None
        except (OSError, ValueError) as error:
            return None, f"{type(error).__name__}: {error}"

    details, errors = {}, {}
    with ThreadPoolExecutor(workers) as pool:
        for i, (draw, (detail, error)) in enumerate(zip(draws, pool.map(job, draws)), 1):
            if error:
                errors[str(draw["draw_no"])] = error
            else:
                details[draw["draw_no"]] = detail
            if i % 100 == 0 or i == len(draws):
                print(f"Detail pages: {i}/{len(draws)}", flush=True)

    rows = [combine(d, details.get(d["draw_no"])) for d in draws]
    report = quality_report(draws, details, rows, errors)

    csv_path = out_dir / "loto7_draws.csv"
    temp = csv_path.with_name(csv_path.name + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(csv_path)
    write_atomic(out_dir / "data_quality_report.json",
                 json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8"))
    print(f"Wrote {len(rows)} draws to {csv_path}")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build the LOTO7 dataset.")
    parser.add_argument("--out", type=Path, default=ROOT / "data")
    parser.add_argument("--refresh", action="store_true",
                        help="ignore cached pages and download everything again")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    report = scrape(args.out, refresh=args.refresh)
    if has_problems(report):
        print("Problems found: see data_quality_report.json", file=sys.stderr)
        return 1
    print("Draw numbers and dates passed all checks")
    suspicious = sorted({f["draw_no"] for f in report["suspicious_source_values"]})
    if suspicious:
        print("Sales or prize figures that look like typos on the site, kept as "
              f"published: draws {', '.join(map(str, suspicious))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
