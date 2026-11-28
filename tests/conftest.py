import os

import pytest

from opencode_client.server import OpencodeServer

# Model for integration tests, as "provider/model". The free opencode models are rate-limited.
TEST_MODEL = tuple(os.environ.get("OPENCODE_TEST_MODEL", "opencode/big-pickle").split("/", 1))


@pytest.fixture
async def server(tmp_path):
    srv = await OpencodeServer.start(directory=tmp_path, log_dir=tmp_path / "logs", model=TEST_MODEL)
    try:
        yield srv
    finally:
        await srv.close()
