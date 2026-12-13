import logging

import pytest

from fakes_resilience import KEY
from resilience import ResilientGemini, ResponseCache, WrapperConfig


@pytest.fixture
def r_sleeps():
    return []


@pytest.fixture
def r_make(tmp_path, r_sleeps):
    """r_make(FakeSdk(...), **config) -> ResilientGemini with a temp cache / log and recorded sleeps."""

    def make(sdk, cache=True, **cfg):
        config = WrapperConfig(api_key=KEY, cache_enabled=cache, cache_dir=str(tmp_path / "cache"),
                               log_path=str(tmp_path / "logs" / "app.log"), **cfg)
        return ResilientGemini(config, sdk_client=sdk, sleep=r_sleeps.append,
                               cache=ResponseCache(config.cache_dir, cache))

    yield make
    logger = logging.getLogger("resilience")
    for h in list(logger.handlers):
        if isinstance(h, logging.FileHandler):
            h.close()
            logger.removeHandler(h)
