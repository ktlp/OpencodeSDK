"""Minimal example of driving opencode from Python.

Start the server first (in this or any project folder):
    opencode serve --port 4096

Note: opencode-ai 0.1.0a36's `session.chat()` sends the old request shape
(flat providerID/modelID), which crashes opencode 1.19+. So the message call
below goes through the client's raw `post` with the current shape.
"""
from typing import Any, Dict

from opencode_ai import Opencode

client = Opencode(base_url="http://127.0.0.1:4096", timeout=300)

session = client.session.create()

reply = client.post(
    f"/session/{session.id}/message",
    body={
        "model": {"providerID": "opencode", "modelID": "big-pickle"},  # free; see `opencode models`
        "parts": [{"type": "text", "text": "Say hello in one short sentence."}],
    },
    cast_to=Dict[str, Any],
)

print("".join(p["text"] for p in reply["parts"] if p["type"] == "text"))
