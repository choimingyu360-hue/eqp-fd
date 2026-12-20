import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="session")
def demo_db(tmp_path_factory):
    """데모 데이터를 한 번 만들어 여러 테스트가 같이 쓴다 (챔버 4개 × 1,200장)."""
    from fdc.demo import build
    path = str(tmp_path_factory.mktemp("demo") / "fdc.db")
    info = build(path, seed=11, total=1200, verbose=False)
    return path, info
