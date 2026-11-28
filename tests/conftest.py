import pytest

from opencode_client.server import OpencodeServer


@pytest.fixture
async def server(tmp_path):
    srv = await OpencodeServer.start(directory=tmp_path, log_dir=tmp_path / "logs")
    try:
        yield srv
    finally:
        await srv.close()
