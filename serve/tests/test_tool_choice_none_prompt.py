"""tool_choice "none" over HTTP: a dialect whose replies the engine can keep from calling leaves the tools in the prompt, so
the conversation's cached prefix survives the request; any other dialect drops them, as before."""
from __future__ import annotations

import http.client
import json
import unittest

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.tests.test_grammar import ROOT
from serve.tests.test_session_date_pin import ROUTES, SCHEMA, Tok, glimmer_service

NONE = {"chat": "none", "responses": "none", "messages": {"type": "none"}}
NO_CALLS = {"kind": "text", "calls": False}
FORMAT = {"type": "json_schema", "json_schema": {"name": "s", "schema": SCHEMA}}
GBNF = 'root ::= "yes" | "no"'


class Server:
    grammar = True

    def setUp(self):
        self.svc = self.service()
        self.svc.grammar = self.grammar
        self.httpd = serve(self.svc, port=0)

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, path, body):
        conn = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=30)
        try:
            conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json", "x-session-id": "s"})
            r = conn.getresponse()
            out = json.loads(r.read())
            self.assertEqual(r.status, 200, out)
            return out
        finally:
            conn.close()

    def sent(self, path, body):
        """(prompt ids, grammar) the engine got for one request."""
        self.post(path, body)
        ids, sampling = self.svc.engine.requests[-1][:2]
        return list(ids.ids() if hasattr(ids, "ids") else ids), sampling.get("_grammar")

    def routes(self):
        return [(api, path, {**body, "tools": tools["tools"]}) for api, (path, body, tools) in ROUTES.items()]


class Glimmer(Server, unittest.TestCase):
    service = staticmethod(glimmer_service)

    def test_the_prompt_is_the_one_with_the_tools_and_the_reply_may_not_call(self):
        for api, path, body in self.routes():
            with self.subTest(api=api):
                auto, _ = self.sent(path, body)
                none, grammar = self.sent(path, {**body, "tool_choice": NONE[api]})
                self.assertEqual(none, auto)
                self.assertEqual(grammar, NO_CALLS)

    def test_a_json_answer_says_so_too(self):
        path, body, tools = ROUTES["chat"]
        body = {**body, "tools": tools["tools"], "response_format": FORMAT}
        auto, _ = self.sent(path, body)
        none, grammar = self.sent(path, {**body, "tool_choice": "none"})
        self.assertEqual(none, auto)
        self.assertEqual(grammar, {"kind": "json_schema", "schema": SCHEMA, "calls": False})

    def test_no_reply_is_read_as_a_call(self):
        call = (' to=get_weather<|message|><atem:function_calls>\n<atem:invoke name="get_weather">\n</atem:invoke>\n'
                '</atem:function_calls><|eot|>')
        self.svc.engine.scripts = [self.svc.tok.encode(call, parse_special=True)]
        path, body, tools = ROUTES["chat"]
        out = self.post(path, {**body, "tools": tools["tools"], "tool_choice": "none"})["choices"][0]
        self.assertFalse(out["message"].get("tool_calls"))
        self.assertEqual(out["finish_reason"], "stop")

    def test_the_previews_render_the_same_prompt(self):
        path, body, tools = ROUTES["chat"]
        body = {**body, "tools": tools["tools"]}
        self.assertEqual(self.post("/apply-template", {**body, "tool_choice": "none"}), self.post("/apply-template", body))
        _, body, tools = ROUTES["messages"]
        body = {**body, "tools": tools["tools"]}
        self.assertEqual(self.post("/v1/messages/count_tokens", {**body, "tool_choice": {"type": "none"}}),
                         self.post("/v1/messages/count_tokens", body))

    def test_without_tools_nothing_is_asked_of_the_engine(self):
        for api, path, body in self.routes():
            with self.subTest(api=api):
                body.pop("tools")
                self.assertIsNone(self.sent(path, {**body, "tool_choice": NONE[api]})[1])

    def test_a_grammar_of_its_own_drops_the_tools(self):
        self.svc.gbnf_grammar = True
        path, body, tools = ROUTES["chat"]
        plain, _ = self.sent(path, {**body, "grammar": GBNF})
        none, grammar = self.sent(path, {**body, "tools": tools["tools"], "tool_choice": "none", "grammar": GBNF})
        self.assertEqual((none, grammar["kind"]), (plain, "gbnf"))


class DropsTheTools(Server):
    def test_the_prompt_has_no_tools(self):
        for api, path, body in self.routes():
            with self.subTest(api=api):
                tools = body.pop("tools")
                plain, _ = self.sent(path, body)
                self.assertEqual(self.sent(path, {**body, "tools": tools, "tool_choice": NONE[api]}), (plain, None))


class GlimmerWithoutGrammar(DropsTheTools, unittest.TestCase):
    service, grammar = staticmethod(glimmer_service), False


class GlimmerOnAnEngineWithoutGrammar(DropsTheTools, unittest.TestCase):
    @staticmethod
    def service():
        svc = glimmer_service()
        svc.grammar_engine = False
        return svc


class AnotherDialect(DropsTheTools, unittest.TestCase):
    @staticmethod
    def service():
        tok = Tok()
        return Service(MockEngine(tok, "</think>\n\nhi", max_context=4096), tok,
                       ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))


if __name__ == "__main__":
    unittest.main()
