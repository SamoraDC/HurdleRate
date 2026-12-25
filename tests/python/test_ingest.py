import zipfile

import numpy as np
import pytest

from orpflow.config import Instrument, sample
from orpflow.data.ingest import convert_book, convert_trades, to_units

BTC = Instrument("BTCUSDT", 0.1, 0.001)
BOOK_HEADER = (
    "update_id,best_bid_price,best_bid_qty,best_ask_price,best_ask_qty,"
    "transaction_time,event_time\n"
)
TRADE_HEADER = (
    "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker\n"
)


def archive(tmp_path, text):
    path = tmp_path / "x.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("x.csv", text)
    return path


def test_book_is_sorted_by_update_id_and_deduplicated(tmp_path):
    rows = "1,100.0,1.0,100.1,2.0,10,15\n3,100.2,1.5,100.3,2.0,30,36\n"
    rows += "2,100.1,0.5,100.2,2.0,20,25\n2,100.1,0.5,100.2,2.0,20,25\n"
    table, q = convert_book(archive(tmp_path, BOOK_HEADER + rows), BTC)
    assert table["ts"].to_pylist() == [10, 20, 30]
    assert table["bid_px"].to_pylist() == [1000, 1001, 1002]
    assert table["bid_qty"].to_pylist() == [1000, 500, 1500]
    assert q["duplicates"] == 1
    assert q["out_of_order_frac"] > 0
    assert q["crossed"] == 0


def test_book_rejects_time_going_backwards(tmp_path):
    rows = "1,100.0,1.0,100.1,2.0,50,51\n2,100.0,1.0,100.1,2.0,40,41\n"
    with pytest.raises(ValueError, match="not monotonic"):
        convert_book(archive(tmp_path, BOOK_HEADER + rows), BTC)


def test_wrong_tick_size_fails_instead_of_rounding(tmp_path):
    rows = "".join(f"{i},100.05,1.0,100.10,2.0,{i},{i}\n" for i in range(50))
    with pytest.raises(ValueError, match="tick size"):
        convert_book(archive(tmp_path, BOOK_HEADER + rows), BTC)


def test_isolated_off_grid_quote_is_dropped_and_counted(tmp_path):
    rows = "".join(f"{i},100.0,1.0,100.1,2.0,{i},{i}\n" for i in range(5000))
    rows += "5000,100.07,0.001,100.1,2.0,5000,5001\n"
    table, q = convert_book(archive(tmp_path, BOOK_HEADER + rows), BTC)
    assert (q["off_grid_dropped"], table.num_rows) == (1, 5000)


def test_off_book_liquidation_prints_are_dropped_and_counted(tmp_path):
    good = "".join(f"{i},100.{i % 10},0.5,1,1,{i},true\n" for i in range(5000))
    table, q = convert_trades(
        archive(tmp_path, TRADE_HEADER + good + "9999,100.57,1,1,1,9999,false\n"), BTC
    )
    assert q["off_grid_dropped"] == 1
    assert table.num_rows == 5000
    assert set(table["side"].to_pylist()) == {-1}


def test_too_many_off_tick_prints_is_an_error(tmp_path):
    rows = "".join(f"{i},100.05,0.5,1,1,{i},true\n" for i in range(50))
    with pytest.raises(ValueError, match="tick size"):
        convert_trades(archive(tmp_path, TRADE_HEADER + rows), BTC)


def test_to_units_tolerates_float_noise_only():
    assert to_units(np.array([0.1 + 0.2, 0.7]), 0.1, "x").tolist() == [3, 7]
    with pytest.raises(OverflowError):
        to_units(np.array([1e12]), 0.1, "x")


def test_sample_split_is_chronological_and_disjoint():
    s = sample()
    assert max(s.dev) < min(s.holdout)
    assert len(set(s.days)) == len(s.dev) + len(s.holdout)
    assert {d.weekday() for d in s.dev} == set(range(7))
