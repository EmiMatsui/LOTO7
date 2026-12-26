"""Offline tests: python3 -m unittest discover tests   (pytest works too)"""
import copy
import datetime as dt
import unittest

from src.data.scrape import (ParseError, check_draw, combine, parse_detail,
                             parse_list, quality_report, suspicious_values,
                             to_int)


def tr(*cells):
    return "<tr>" + "".join(f"<td>\n{c}\n</td>" for c in cells) + "</tr>"


LIST = "<table>" + tr("抽選回", "本数字") + tr(
    "第1回", 7, 10, 12, 17, 23, 28, 34, 3, 15, "A", "3：4", 131, "5：4", 149,
    '<a href="/loto7/data/detail/index1.html">詳細表示</a>') + "</table>"

DETAIL = (
    "<table>" + tr("抽選回", "抽選日", "販売実績額", "セット球")
    + tr("第1回", "2013年4月5日(金)", "2,194,449,900円", "A") + "</table><table>"
    + tr(*["<img alt='07' />"] * 7, "&#160;", "<img />", "<img />")
    + tr("07", "10", "12", "17", "23", "28", "34", "&#160;", "03", "15")
    + "</table><table>" + tr("1等", "該当なし", "該当なし", "x")
    + "".join(tr(f"{t}等", f"{t},000口", "900円", "x") for t in range(2, 7))
    + tr("キャリーオーバー", "975,596,650円", "x") + "</table>")


class ScrapeTest(unittest.TestCase):
    def setUp(self):
        self.draw = parse_list(LIST)[0]
        self.detail = parse_detail(DETAIL)

    def test_list_row(self):
        self.assertEqual(self.draw["main"], [7, 10, 12, 17, 23, 28, 34])
        self.assertEqual(self.draw["bonus"], [3, 15])
        self.assertEqual(self.draw["href"], "/loto7/data/detail/index1.html")

    def test_detail_page(self):
        self.assertEqual(self.detail["draw_date"], dt.date(2013, 4, 5))
        self.assertEqual(self.detail["sales_yen"], 2194449900)
        self.assertEqual(self.detail["main"], self.draw["main"])
        self.assertEqual(self.detail["tier2_winners"], 2000)
        self.assertEqual(self.detail["carryover_yen"], 975596650)

    def test_no_winner_is_zero_winners_and_empty_prize(self):
        self.assertEqual(self.detail["tier1_winners"], 0)
        self.assertIsNone(self.detail["tier1_prize_yen"])

    def test_changed_layout_is_an_error(self):
        for parse in (parse_list, parse_detail):
            with self.assertRaises(ParseError):
                parse("<table><tr><td>?</td></tr></table>")

    def test_unreadable_amount_is_none(self):
        self.assertIsNone(to_int("調査中"))

    def test_checks(self):
        self.assertEqual(check_draw(self.draw, self.detail), [])
        for position, value in ((0, 38), (0, 10), (0, 8), (0, None)):
            bad = copy.deepcopy(self.draw)
            bad["main"][position] = value
            self.assertTrue(check_draw(bad, self.detail), value)

    def test_report_finds_missing_draws(self):
        late = {**self.draw, "draw_no": 3}
        draws = [self.draw, late]
        details = {1: self.detail, 3: self.detail}
        rows = [combine(d, self.detail) for d in draws]
        report = quality_report(draws, details, rows, {})
        self.assertEqual(report["missing_draw_numbers"], [2])

    def test_prize_typo_is_flagged(self):
        rows = [{"draw_no": n, "sales_yen": 2 * 10**9, "tier2_winners": 10,
                 "tier2_prize_yen": 6 * 10**6} for n in range(1, 11)]
        self.assertEqual(suspicious_values(rows), [])
        rows[4]["tier2_prize_yen"] *= 10
        self.assertEqual([f["draw_no"] for f in suspicious_values(rows)], [5])
        rows[4].update(tier2_winners=0, tier2_prize_yen=9)
        self.assertEqual([f["draw_no"] for f in suspicious_values(rows)], [5])


if __name__ == "__main__":
    unittest.main()
