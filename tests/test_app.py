from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


@pytest.mark.parametrize(
    "page",
    [
        "Home.py",
        "pages/1_Analytics.py",
        "pages/2_Early_Warning.py",
        "pages/3_Model_Evidence.py",
        "pages/4_Legacy_Grade_Explorer.py",
    ],
)
def test_app_pages(page):
    app = AppTest.from_file(str(Path(page).resolve()), default_timeout=30).run()
    assert not app.exception
