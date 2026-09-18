"""Both CSV encodings preserve labels and missing values and allow safe resume."""
import csv

import pytest

from src.evaluation import kappa, koder, zbior


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_all_coding_readers_accept_bom_without_changing_values(tmp_path, encoding):
    path = tmp_path / "coding.csv"
    row = dict.fromkeys(koder.ROW_COLUMNS, "")
    row.update(id_twierdzenia="synthetic-a", A="tak", domena="zdrowie_publiczne",
               B="tak", C1="?", C2="0", C3="0", C4="0", wynik="graniczne",
               uwaga="Łączność, cytat: \"żółć\"\nDruga linia.")
    with path.open("w", encoding=encoding, newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=koder.ROW_COLUMNS)
        writer.writeheader()
        writer.writerow(row)
    original = path.read_bytes()
    assert koder.read_done(path) == {"synthetic-a"}
    assert kappa.read_coding(path) == {"synthetic-a": row}
    assert zbior.read_coding([path]) == {"synthetic-a": row}
    assert path.read_bytes() == original
    assert kappa.read_coding(path)["synthetic-a"]["czas_sekundy"] == ""


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_coder_resumes_completed_file_without_rewriting_it(tmp_path, monkeypatch, encoding):
    claims, coded = tmp_path / "claims.csv", tmp_path / "coding.csv"
    claims.write_text("id_twierdzenia,tekst_twierdzenia\nsynthetic-a,Żółte światło.\n", encoding=encoding)
    coded.write_text("id_twierdzenia,A,czas_sekundy\nsynthetic-a,nie,\n", encoding=encoding)
    before = coded.read_bytes()
    monkeypatch.setattr("sys.argv", ["koder", str(claims), "--wyjscie", str(coded)])
    monkeypatch.setattr(koder, "load_domains", lambda: [])
    monkeypatch.setattr(koder, "code_one", lambda *args: pytest.fail("A completed ID must not be coded again"))
    assert koder.read_claims(claims) == [("synthetic-a", "Żółte światło.")]
    koder.main()
    assert coded.read_bytes() == before
