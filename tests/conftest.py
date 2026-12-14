import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
EXAMPLES = os.path.join(ROOT, "examples")


def example(name: str) -> str:
    with open(os.path.join(EXAMPLES, name)) as f:
        return f.read()


@pytest.fixture
def ex():
    return example
