"""Anthropic Messages wire adapter for the metered pilot gateway."""

import json
import math
import time
from urllib.error import HTTPError

from .pilot_gateway import Gateway, GatewayError, _json


class MessagesGateway(Gateway):
    wire = 'messages'

    def open_upstream(self, body):
        delays = self.config.get('generation_429_backoff_seconds', ())
        if (not isinstance(delays, (list, tuple)) or len(delays) > 4
                or any(type(delay) not in (float, int) or not math.isfinite(delay)
                       or not 0 < delay <= 60 for delay in delays)):
            raise GatewayError('invalid_generation_backoff', 500)
        for attempt in range(len(delays) + 1):
            try:
                return super().open_upstream(body)
            except HTTPError as exc:
                # Only an explicit HTTP rejection can be retried within this
                # request's existing reservation. Never replay a broken stream.
                if exc.code != 429 or attempt == len(delays):
                    raise
                delay = delays[attempt]
                retry_after = exc.headers.get('Retry-After', '') if exc.headers else ''
                if retry_after.isdecimal():
                    delay = max(delay, int(retry_after))
                deadline = getattr(self.diagnostic_context, 'deadline', None)
                if delay > 60 or (deadline and delay >= deadline.remaining()):
                    raise
                trace = getattr(self.diagnostic_context, 'trace_id', None)
                if trace:
                    self._diagnostic(trace, f'generate_rate_limit_attempt_{attempt + 1}.json',
                                     dict(status=429, retry_after_seconds=delay))
                time.sleep(delay)

    def _body(self, body):
        if not isinstance(body, dict) or not isinstance(body.get('messages'), list):
            raise GatewayError('invalid_messages')
        if body.get('stream') not in (None, True, False):
            raise GatewayError('invalid_stream')
        fields = ('messages', 'system', 'tools', 'tool_choice', 'stop_sequences', 'stream')
        body = {key: json.loads(_json(body[key])) for key in (*fields, 'max_tokens', 'max_output_tokens')
                if key in body}
        tools = body.get('tools', [])
        if not isinstance(tools, list) or any(
                not isinstance(tool, dict) or tool.get('type', 'custom') != 'custom'
                or not isinstance(tool.get('input_schema'), dict) for tool in tools):
            raise GatewayError('remote_tools_forbidden')

        def check(value):
            if isinstance(value, dict):
                if value.get('type') in ('image', 'document', 'file', 'container_upload',
                                         'server_tool_use', 'web_search_tool_result', 'mcp_tool_use'):
                    raise GatewayError('unmetered_input_reference_forbidden')
                for child in value.values():
                    check(child)
            elif isinstance(value, list):
                for child in value:
                    check(child)

        check(body['messages'])
        check(body.get('system'))
        if 'max_tokens' in body:
            body['max_output_tokens'] = body.pop('max_tokens')
        return dict(body, model=self.config['model'], thinking={'type': 'adaptive'},
                    output_config={'effort': self.config['reasoning_effort']})

    @staticmethod
    def canonical_count_payload(body):
        return dict(model=body['model'], messages=[dict(role='user', content=_json(body))])

    def _transport(self, body, operation):
        base = self.config['base_url'].rstrip('/')
        endpoint = base + ('/messages' if base.endswith('/v1') else '/v1/messages')
        payload = dict(body)
        if operation == 'input_tokens':
            endpoint += '/count_tokens'
        else:
            payload['max_tokens'] = payload.pop('max_output_tokens')
        headers = {'Authorization': 'Bearer ' + self.config['api_key'],
                   'x-api-key': self.config['api_key'], 'anthropic-version': '2023-06-01',
                   'Content-Type': 'application/json',
                   'Accept': 'text/event-stream' if payload.get('stream') else 'application/json'}
        return endpoint, payload, headers

    @staticmethod
    def response_usage(payload):
        reported = payload.get('usage')
        if not isinstance(reported, dict):
            return None
        fields = ('input_tokens', 'output_tokens', 'cache_creation_input_tokens', 'cache_read_input_tokens')
        if any(type(reported.get(key, 0)) is not int or reported.get(key, 0) < 0 for key in fields):
            return None
        if 'input_tokens' not in reported or 'output_tokens' not in reported:
            return None
        return dict(reported, input_tokens=reported['input_tokens']
                    + reported.get('cache_creation_input_tokens', 0)
                    + reported.get('cache_read_input_tokens', 0))

    def event_usage(self, event, current):
        kind = event.get('type')
        if kind == 'message_start':
            current = event.get('message', {}).get('usage')
        elif kind == 'message_delta' and isinstance(event.get('usage'), dict):
            current = {**(current or {}), **event['usage']}
        if kind == 'message_stop':
            return self.response_usage({'usage': current}), True
        if kind == 'error':
            return None, True
        return current, False

    def consultation_body(self, prompt, max_output_tokens):
        return dict(messages=[dict(role='user', content=prompt)],
                    max_output_tokens=max_output_tokens, stream=False)

    @staticmethod
    def consultation_text(result):
        return '\n'.join(part['text'] for part in result.get('content', [])
                         if part.get('type') == 'text' and isinstance(part.get('text'), str))
