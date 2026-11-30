"""Anthropic Messages wire adapter for the metered pilot gateway."""

import json

from .pilot_gateway import Gateway, GatewayError, _json


class MessagesGateway(Gateway):
    wire = 'messages'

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
