import os
import re
from pathlib import Path

import pytest

DATA = Path(os.environ.get("PPG2ECG_STRICT", Path(__file__).resolve().parents[1] / "data" / "strict_clean427"))
HAVE_DATA = any(DATA.glob("*.npz"))
NO_DATA = "strict cohort not found: build it with `ppg2ecg gather --out data/strict_clean427` or set PPG2ECG_STRICT"


def pytest_collection_modifyitems(config, items):
    """Without the VitalDB cohort, skip every test whose body (or fixtures) reads it; the rest still run."""
    if HAVE_DATA:
        return
    mark = pytest.mark.skip(reason=NO_DATA)
    for item in items:
        fn = getattr(item, "function", None)
        if fn is None:
            continue
        import inspect

        src = inspect.getsource(fn)
        fixtures = set(getattr(item, "fixturenames", ()))
        mod = item.module
        uses = bool(re.search(r"\bDATA\b|small_table", src))
        for name in fixtures:
            f = getattr(mod, name, None)
            f = getattr(f, "__wrapped__", f)
            try:
                if re.search(r"\bDATA\b", inspect.getsource(f)):
                    uses = True
            except (TypeError, OSError):
                pass
        if uses or "small_table" in fixtures:
            item.add_marker(mark)


@pytest.fixture(scope="session")
def small_table():
    if not HAVE_DATA:
        pytest.skip(NO_DATA)
    from ppg2ecg.dataset import build_table, load_cohort

    return build_table(load_cohort(DATA, limit=30))
