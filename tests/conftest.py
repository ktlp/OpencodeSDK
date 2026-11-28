import os

import pytest

from opencode_client.server import OpencodeServer

# Models for integration tests, as "provider/model[#variant]" (ChatGPT login by default).
TEST_MODEL = os.environ.get("OPENCODE_TEST_MODEL", "openai/gpt-6.2-astra-fast")
REASONING_MODEL = os.environ.get("OPENCODE_REASONING_MODEL", "openai/gpt-6.2-sol#high")


@pytest.fixture
async def server(tmp_path):
    srv = await OpencodeServer.start(directory=tmp_path, log_dir=tmp_path / "logs", model=TEST_MODEL)
    try:
        yield srv
    finally:
        await srv.close()
