import os

import pytest

from opencode_client.server import OpencodeServer

# Models for integration tests, as "provider/model[#variant]". Free opencode models by default, so a
# test run never spends a paid plan; e.g. OPENCODE_TEST_MODEL=opencode-go/glm-5.4#low and
# OPENCODE_REASONING_MODEL=opencode-go/kimi-k3.1-pro#high use the OpenCode Go subscription instead.
TEST_MODEL = os.environ.get("OPENCODE_TEST_MODEL", "opencode/big-pickle")
REASONING_MODEL = os.environ.get("OPENCODE_REASONING_MODEL", "opencode/iceman-free")


@pytest.fixture
async def server(tmp_path):
    srv = await OpencodeServer.start(directory=tmp_path, log_dir=tmp_path / "logs", model=TEST_MODEL)
    try:
        yield srv
    finally:
        await srv.close()
