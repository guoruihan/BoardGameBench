"""Standalone course workspace SDK. All actual game and model work stays on the referee."""

import json
import os
import uuid

from pilot_client import PilotClient, PilotError, _UnixConnection


def play(policy):
    """Play one game. policy(view, actions) returns the index of a displayed action."""
    game = PilotClient()
    if game.status()['status'] != 'active':
        game.new_game()
    return game.run(policy)


def ask(prompt, max_output_tokens=1024, request_id=None):
    """Consult the fixed model. Reuse request_id for the same logical request."""
    body = dict(prompt=prompt, max_output_tokens=max_output_tokens)
    connection = _UnixConnection(os.environ['PILOT_MODEL_SOCKET'], 125)
    try:
        connection.request('POST', '/v1/course/ask', json.dumps(body), headers={
            'Authorization': 'Bearer ' + os.environ['PILOT_MODEL_TOKEN'],
            'Content-Type': 'application/json', 'Idempotency-Key': request_id or uuid.uuid4().hex})
        reply = connection.getresponse()
        value = json.loads(reply.read())
    except (OSError, ValueError) as exc:
        raise PilotError(dict(error='consultation_transport_failure')) from exc
    finally:
        connection.close()
    if reply.status != 200:
        raise PilotError(value)
    return value['text']


def note_fallback(reason):
    """Record a switch to the submitted local fallback before choosing the action."""
    return PilotClient().request('note_fallback', reason=reason)
