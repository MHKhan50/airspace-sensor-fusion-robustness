from airfusion.data import FEATURES, make_data


def test_data():
    d = make_data(20, 1)
    assert len(d) == 20 and all(c in d for c in FEATURES + ["label"])
