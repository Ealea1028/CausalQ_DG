from tools.accept_v1224_final import compare


def test_transfer_selects_from_matched_reference_region():
    def view(full, overlap):
        scores = {k: {"full": {"ce": x}, "overlap": {"ce": y}}
                  for k, x, y in zip(("off", "00", "11"), full, overlap)}
        return {"layers": {"20": {"actions": scores}}}

    data = {"reference": view([1, 3, 2], [4, 2, 1]), "C": view([8, 7, 2], [4, 1, 3])}
    row = compare(data, "off", "C")
    assert row["switched"] and row["transfer_gain"] == 1 and row["oracle_gain"] == 3
