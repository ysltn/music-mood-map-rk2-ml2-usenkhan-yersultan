import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.bundle import build_bundle, save_bundle
from src.data import clean, make_fake_fma


@pytest.fixture(scope="session")
def fake_df():
    return clean(make_fake_fma(1500, seed=1))


@pytest.fixture(scope="session")
def bundle_path(tmp_path_factory, fake_df):
    path = tmp_path_factory.mktemp("m") / "bundle.joblib"
    save_bundle(build_bundle(fake_df, k=4), path)
    return str(path)
