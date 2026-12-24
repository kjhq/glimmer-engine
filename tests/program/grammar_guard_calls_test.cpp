// tests/program/grammar_guard_calls_test.cpp - grammar_guard_test cases: a form with call_start (Muse Glimmer), whose calls are
// held from their message's start whatever slip the opening tag would take, and whose messages all name their recipient. A framing token is never text there, while the
// same characters spelled out in ordinary tokens are (CPU only).
#include "grammar_guard_fixture.hpp"

#include <initializer_list>

namespace grammar_guard_test {
namespace {

using Text = std::vector<std::string>;   // a reply as its tokens' texts

const Text kPieces = {" to=",     "fact",  "ping", "user", "self",   "<|message|>", "<|eom|>", "<|start|>", "<|eot|>", "assistant", "<",
                      "atem",     ":",     "function", "_calls", ">", "\n",         "invoke",  " name",     "=\"",     "\">",       "parameter",
                      "text",     "</",    "|",    "message", "plan", "atempo",      " ",       "q",         "7",         " constrain=",
                      "json",     "\xC2\xA0", "\xC3\xA9", "to="};

int32_t id(const std::string& p) { return (int32_t) (std::find(kPieces.begin(), kPieces.end(), p) - kPieces.begin()); }

std::vector<int32_t> ids(const Text& t) {
    std::vector<int32_t> out;
    for (const std::string& p : t) out.push_back(id(p));
    return out;
}

Text cat(std::initializer_list<Text> parts) {
    Text out;
    for (const Text& p : parts) out.insert(out.end(), p.begin(), p.end());
    return out;
}

// kPieces as a pack's tokenizer files: ids 5 to 8 are control tokens, 8 ends the reply.
bool load_pieces(PackVocab& pv, std::string& err) {
    std::string vocab = "{", types = "[";
    for (size_t i = 0; i < kPieces.size(); ++i) {
        const bool control = i >= 5 && i <= 8;
        std::string key;
        for (char c : kPieces[i]) key += c == ' ' ? "\xC4\xA0" : c == '\n' ? "\xC4\x8A" : c == '"' ? "\\\"" : std::string(1, c);
        vocab += (i ? ", \"" : "\"") + key + "\": " + std::to_string(i);
        types += std::string(i ? ", " : "") + (control ? "3" : "1");
    }
    return vocab_from_pack(vocab + "}", types + "]", kPieces.size(), {8}, pv, err);
}

ToolForm atem_form() {
    ToolForm f;
    f.call_open = "<atem:function_calls>\n";
    f.call_close = "</atem:function_calls>";
    f.fn_open = "<atem:invoke name=\"";
    f.fn_mid = "\">\n";
    f.fn_close = "</atem:invoke>\n";
    f.param_open = "<atem:parameter name=\"";
    f.param_mid_text = f.param_mid_value = "\">";
    f.param_close = "</atem:parameter>\n";
    f.text_end = "</atem:parameter>";
    f.text_never = {"</atemp", "</atemi", "</atemf"};
    f.trigger = "<atem:function_calls>";
    f.call_head = " to=";
    f.call_join = "<|eom|><|start|>assistant to=";
    f.call_join_end = "<|message|>";
    f.call_start = "<atem";
    f.call_note = " constrain=";
    f.text_to = {"self", "user"};
    return f;
}

const Text kOpen = {"<", "atem", ":", "function", "_calls", ">", "\n"}, kName = {"<", "atem", ":", "invoke", " name", "=\""},
           kParam = {"\">", "\n", "<", "atem", ":", "parameter", " name", "=\"", "text", "\">"},
           kDone = {"</", "atem", ":", "parameter", ">", "\n", "</", "atem", ":", "invoke", ">", "\n", "</", "atem", ":", "function", "_calls", ">"},
           kMsg = {"<|message|>"}, kFact = {" to=", "fact", "<|message|>"}, kUser = {" to=", "user", "<|message|>"},
           kSelf = {" to=", "self", "<|message|>"}, kOther = {" to=", "q", "<|message|>"},   // kOther: no tool of the request
           kNext = {"<|eom|>", "<|start|>", "assistant"}, kEnd = {"<|eot|>"},
           kQuoted = {"<", "|", "message", "|", ">"};   // the framing token's characters in ordinary tokens

}  // namespace

void guard_calls_cases() {
    const ToolForm saved = tool_form();
    ToolForm form = atem_form();
    set_tool_form(form);
    std::string err;
    PackVocab pv;
    CHECK(load_pieces(pv, err));
    CHECK(pv.header_end == 5 && pv.framing.size() == 3);
    const std::string req =
        R"({"kind":"tools","tools":[{"name":"fact","parameters":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}},)"
        R"({"name":"ping","parameters":{"type":"object","properties":{}}}],"tool_choice":"auto"})";
    const int64_t prompt[] = {7, 9};   // <|start|>assistant
    const auto guard = [&] {
        Guard g(pv);
        CHECK(g.begin(req, prompt, 2, err) && g.on());
        return g;
    };
    const auto refused = [&](const Text& t) {   // the first token the guard refuses, or -1
        Guard g = guard();
        const auto v = ids(t);
        return g.scan(v.data(), (int) v.size(), 0);
    };
    const Text call = cat({kOpen, kName, {"fact"}, kParam, {"plan"}, kDone});
    const Text value = cat({kFact, kOpen, kName, {"fact"}, kParam, {"plan"}});   // in a parameter's value

    // a message names its recipient: the reply's first one and every later one
    CHECK(refused(kMsg) == 0 && refused(cat({{"plan"}, kMsg})) == 1);
    CHECK(refused(cat({kUser, {"plan"}, kNext, kMsg})) == 7);
    CHECK(refused(cat({kUser, {"plan"}, kMsg, {"plan"}, kNext, kUser, {"plan"}, kEnd})) == -1);
    {
        Guard g = guard();
        const auto v = ids(kMsg);
        CHECK(g.scan(v.data(), 1, 0) == 0);
        Draws d{{id(" to=")}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == id(" to="));
        CHECK(!d.allows(id("<|message|>")) && d.allows(id(" to=")) && d.allows(id("plan")));
    }

    // the recipient is what the server's parser reads: the header's text after to=, without the blanks around it and up to a note
    const Text kNote = {" constrain=", "json"};
    for (const Text& nobody : {Text{" to="}, Text{" to=", " "}, Text{" to=", "\xC2\xA0", "\n"}, cat({{" to="}, kNote}), cat({{" to=", " "}, kNote})}) {
        CHECK(refused(cat({nobody, kMsg})) == (int) nobody.size());
        CHECK(refused(cat({kUser, {"plan"}, kNext, nobody, kMsg})) == (int) (nobody.size() + 7));
        CHECK(refused(cat({nobody, {" to=", "user"}, kMsg, {"plan"}, kEnd})) == -1);
        Guard g = guard();
        const auto v = ids(cat({nobody, kMsg}));
        CHECK(g.scan(v.data(), (int) v.size(), 0) == (int) nobody.size());
        Draws d{{id("fact")}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == id("fact"));
        CHECK(!d.allows(id("<|message|>")) && d.allows(id("fact")) && d.allows(id("user")) && d.allows(id(" ")));
    }
    for (const Text& tool : {Text{" to=", "fact", " "}, Text{" to=", " ", "fact"}, Text{" ", " to=", "fact", "\n", " "}, Text{"to=", "fact"},
                             Text{" to=", "fact", "\xC2\xA0"}, cat({{" to=", "fact"}, kNote}), cat({{" to=", "fact", " "}, kNote})}) {
        CHECK(refused(cat({tool, kMsg, {"plan"}})) == (int) tool.size() + 1);
        CHECK(refused(cat({kUser, {"plan"}, kNext, tool, kMsg, {"plan"}})) == (int) tool.size() + 8);
        CHECK(refused(cat({tool, kMsg, call, kEnd})) == -1);
        Guard g = guard();
        const auto v = ids(cat({tool, kMsg, {"plan"}}));
        CHECK(g.scan(v.data(), (int) v.size(), 0) == (int) tool.size() + 1);
        Draws d{{id("plan"), id("<")}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == id("<"));
        CHECK(!d.allows(id("plan")) && d.allows(id("<")));
    }
    CHECK(refused(cat({{" to=", "fact", "ping"}, kMsg, {"plan"}, kEnd})) == -1);   // no tool of the request: a text
    CHECK(refused(cat({{" to=", "user", " "}, kMsg, {"plan"}, kEnd})) == -1);
    // in the middle of a text a blank after the name makes it text there too, and so does a word before it
    CHECK(refused(cat({kUser, {"plan", " to=", "fact"}, kNote, kMsg, {"plan"}})) == 9);
    CHECK(refused(cat({kUser, {"plan", "\xC3\xA9", "to=", "fact"}, kMsg, {"plan"}})) == 8);
    CHECK(refused(cat({kUser, {"plan", " to=", "fact", " "}, kMsg, {"plan"}, kEnd})) == -1);
    CHECK(refused(cat({kUser, {"plan", " to=", "fact"}, kNote, {" "}, kMsg, {"plan"}, kEnd})) == -1);
    CHECK(refused(cat({kUser, {"plan", "to=", "fact"}, kMsg, {"plan"}, kEnd})) == -1);

    // whole calls: in the tool's message, in another one, after text, and a second one in a message of its own
    CHECK(refused(cat({kFact, call, kEnd})) == -1);
    CHECK(refused(cat({kUser, call, kEnd})) == -1);
    CHECK(refused(cat({kUser, {"\n"}, call, kEnd})) == -1);
    CHECK(refused(cat({kUser, {"plan"}, kMsg, call, kEnd})) == -1);
    CHECK(refused(cat({kUser, {"plan"}, call, kEnd})) == -1);
    CHECK(refused(cat({kFact, call, kNext, kFact, call, kEnd})) == -1);
    CHECK(refused(cat({kUser, {"plan"}, kFact, call, kEnd})) == -1);   // a header with no <|eom|><|start|> before it

    // a tag that breaks off: the framing token or the next word right after `<atem`
    CHECK(refused(cat({kOther, {"<", "atem"}, kMsg})) == 5);
    CHECK(refused(cat({kOther, {"<", "atem", "function"}})) == 5);
    CHECK(refused(cat({kOther, {"<", "atem", ":", "invoke"}})) == 6);     // the block's own tag comes first
    CHECK(refused(cat({kOther, {"plan", "<", "atem"}, kMsg})) == 6);      // in the middle of a text
    CHECK(refused(cat({kOther, {"<", "atempo"}})) == 4);

    // the thinking and the answer are text whatever they start with: a tag there starts no call, the next message's does
    for (const Text& to : {kSelf, kUser, Text{" to=", "self", " ", "<|message|>"}}) {
        for (const Text& body : {Text{"<", "atem", "function"}, Text{"<", "atempo"}, cat({kOpen, {"plan"}}), cat({{"\n"}, kOpen, {"plan"}}),
                                 cat({kOpen, kName, {"q"}}), cat({kQuoted, kOpen, {"plan"}}), cat({{"plan"}, kQuoted, kOpen, {"plan"}})}) {
            CHECK(refused(cat({to, body, kEnd})) == -1);
            CHECK(refused(cat({to, body, kNext, kFact, {"plan"}})) == (int) (to.size() + body.size() + kNext.size() + kFact.size()));
            CHECK(refused(cat({to, body, kNext, kFact, call, kEnd})) == -1);
            CHECK(refused(cat({to, body, kFact, {"plan"}})) == (int) (to.size() + body.size() + kFact.size()));   // a bare header
        }
        CHECK(refused(cat({{"plan"}, to, kOpen, {"plan"}, kEnd})) == -1);
        Guard g = guard();
        const auto v = ids(cat({to, {"<", "atem"}}));
        CHECK(g.scan(v.data(), (int) v.size(), 0) == -1);
        int32_t out[8];
        CHECK(g.propose_drafts(8, out) == 0);
    }

    // a message to a tool is that tool's call
    CHECK(refused(cat({kFact, {"plan"}})) == 3);
    CHECK(refused(cat({{" to=", "ping"}, kMsg, kEnd})) == 3);   // an empty message to a tool without parameters: its call is written
    CHECK(refused(cat({kFact, {"<", "atem", ":", "parameter"}})) == 6);
    CHECK(refused(cat({kFact, kOpen, kName, {"ping"}})) == (int) (kFact.size() + kOpen.size() + kName.size()));
    CHECK(refused(cat({kOther, kOpen, kName, {"ping"}})) == -1);

    // no framing token inside a value; its characters spelled out are text there, and so are other tags
    for (const char* t : {"<|message|>", "<|eom|>", "<|start|>", "<|eot|>"}) CHECK(refused(cat({value, {t}})) == (int) value.size());
    CHECK(refused(cat({value, kQuoted, {"<", "atem", ":", "invoke", ">"}, kDone, kEnd})) == -1);

    // a closing tag that would lose its colon in a value: only the tag as it should be goes on, or text that is no tag
    const int in_value = (int) value.size();
    CHECK(refused(cat({value, {"</", "atem", "parameter", ">"}})) == in_value + 2);
    CHECK(refused(cat({value, {"</", "atem", "invoke", ">"}})) == in_value + 2);
    CHECK(refused(cat({value, {"</", "atem", "function"}})) == in_value + 2);
    CHECK(refused(cat({value, {"</", "atem", "</", "atem", "parameter"}})) == in_value + 4);
    CHECK(refused(cat({value, {"</", "atem", " ", "q", "<", "atem", "parameter", ">", "</", "atem", ":", "invoke", ">"}, kDone, kEnd})) == -1);
    {
        Guard g = guard();
        const auto v = ids(cat({value, {"</", "atem", "parameter"}}));
        CHECK(g.scan(v.data(), (int) v.size(), 0) == in_value + 2);
        Draws d{{id("parameter"), id(":")}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == id(":"));
    }

    // text is free: an answer, a thought, quoted tags and headers
    CHECK(refused(cat({kUser, {"plan", " ", "<", "atem", " ", "q"}, kEnd})) == -1);
    CHECK(refused(cat({kUser, {"plan", "<", "atem"}, kQuoted, {"plan"}, kEnd})) == -1);
    CHECK(refused(cat({kUser, {"plan", " to=", "fact"}, kQuoted, {"plan"}, kEnd})) == -1);
    CHECK(refused(cat({{" to=", "self"}, kMsg, {"plan"}, kNext, kUser, {"plan"}, kEnd})) == -1);
    CHECK(refused(cat({kUser, {"plan"}, kEnd})) == -1);

    // the draw after a refused framing token takes the tag's next characters; in a text only that token is ruled out
    for (const Text& lead : {cat({kOther, {"<", "atem"}}), cat({kOther, {"plan", "<", "atem"}})}) {
        Guard g = guard();
        const auto v = ids(cat({lead, kMsg}));
        CHECK(g.scan(v.data(), (int) v.size(), 0) == (int) v.size() - 1);
        Draws d{{id(":")}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == id(":"));
        CHECK(!d.allows(id("<|message|>")) && d.allows(id(":")) && d.allows(id("plan")) == (lead.size() == 6));
        const auto rest = ids({"function", "_calls", ">", "\n"});
        CHECK(g.scan(rest.data(), (int) rest.size(), 0) == -1);
    }
    {   // a message's first characters: only the token that would leave the tag is ruled out
        Guard g = guard();
        const auto v = ids({" to=", "q", "<|message|>", "<", "atempo"});
        CHECK(g.scan(v.data(), 5, 0) == 4);
        Draws d{{id("plan")}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == id("plan"));
        CHECK(!d.allows(id("atempo")) && d.allows(id("atem")) && d.allows(id("plan")) && d.allows(id("<|message|>")));
    }
    {   // a value: the framing tokens are ruled out, its closing tag and any text are not
        Guard g = guard();
        const auto v = ids(cat({value, {"<|eom|>"}}));
        CHECK(g.scan(v.data(), (int) v.size(), 0) == (int) v.size() - 1);
        Draws d{{id("</")}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == id("</"));
        CHECK(!d.allows(5) && !d.allows(6) && !d.allows(7) && !d.allows(8) && d.allows(id("</")) && d.allows(id("q")));
    }
    {   // the opening of an addressed call is the grammar's own: its tokens are proposed as drafts
        Guard g = guard();
        const auto v = ids(kFact);
        CHECK(g.scan(v.data(), (int) v.size(), 0) == -1);
        int32_t out[32];
        const auto want = ids(cat({kOpen, kName, {"fact"}, kParam}));
        const int n = g.propose_drafts(32, out);
        CHECK(n == (int) want.size() && std::equal(want.begin(), want.end(), out));
    }

    // a JSON answer beside the tools starts at the answer's header, after a real one or a bare one in the thinking
    {
        ReplyForm reply = reply_form();
        const ReplyForm saved_reply = reply;
        reply.answer_header = " to=user<|message|>";
        set_reply_form(reply);
        const std::string json = R"({"kind":"json_schema","schema":{"const":7},"tools":[{"name":"ping","parameters":{"type":"object","properties":{}}}]})";
        for (const Text& lead : {Text{}, cat({kSelf, kOpen, {"plan"}, kNext}), cat({kSelf, kOpen, {"plan"}})}) {
            Guard g(pv);
            CHECK(g.begin(json, prompt, 2, err) && g.on());
            const auto v = ids(cat({lead, kUser, {"plan"}}));
            CHECK(g.scan(v.data(), (int) v.size(), 0) == (int) v.size() - 1);
            const auto rest = ids({"7", "<|eot|>"});
            CHECK(g.scan(rest.data(), 2, 0) == -1);
        }
        set_reply_form(saved_reply);
    }

    // "calls": false (tool_choice "none" with the tools still in the prompt): a header names self or user, with a JSON answer too
    {
        ReplyForm reply = reply_form();
        const ReplyForm saved_reply = reply;
        reply.answer_header = " to=user<|message|>";
        set_reply_form(reply);
        for (const std::string& spec : {std::string(R"({"kind":"text","calls":false})"), std::string(R"({"kind":"text","calls":false,"think":false})"),
                                        std::string(R"({"kind":"json_schema","schema":{"const":7},"calls":false})")}) {
            const bool json = spec.find("json") != std::string::npos;
            const Text answer = json ? Text{"7"} : Text{"plan"};
            const auto none = [&](const Text& t) {
                Guard g(pv);
                CHECK(g.begin(spec, prompt, 2, err) && g.on());
                const auto v = ids(t);
                return g.scan(v.data(), (int) v.size(), 0);
            };
            CHECK(none(cat({kUser, answer, kEnd})) == -1);
            CHECK(none(cat({kSelf, {"plan"}, kOpen, kNext, kUser, answer, kEnd})) == -1);
            CHECK(none(cat({kSelf, {"plan"}, kUser, answer, kEnd})) == -1);   // a bare header
            CHECK(none(cat({kSelf, {"plan", " to=", "fact", "plan"}, kNext, kUser, answer, kEnd})) == -1);   // the words are free in a text
            for (const char* t : {"fact", "ping", "q", " ", "<|message|>", "<|eot|>", "<|eom|>", "<|start|>"}) {
                CHECK(none({" to=", t}) == 1);
                CHECK(none(cat({kSelf, {"plan"}, kNext, {" to=", t}})) == 8);
            }
            for (const char* t : {"fact", "plan", "to=", " constrain=", "<|message|>", "<|eot|>"}) CHECK(none({t}) == 0);
            CHECK(none({" to=", "user", " "}) == 2 && none({" to=", "user", "<|eot|>"}) == 2);
            CHECK(none(cat({kSelf, {"plan", " to=", "fact"}, kMsg})) == 6);   // a bare header to a tool
            CHECK(none(cat({kSelf, {"plan"}, {"<|eom|>", "<|start|>", "q"}})) == 6);
            // it thinks once, answers once and ends
            CHECK(none(cat({kSelf, {"plan"}, kNext, kSelf})) == 8 && none(cat({kSelf, {"plan"}, kSelf})) == 6);
            if (!json) CHECK(none(cat({kSelf, {"plan"}, kNext, kUser, answer, {"<|eom|>"}, kEnd})) == -1);
            if (!json) CHECK(none(cat({kUser, answer, kNext})) == 5 && none(cat({kUser, answer, {"<|eom|>", "plan"}})) == 5);
            if (!json) CHECK(none(cat({kUser, {"plan"}, kUser})) == 6);
            // and the answer says something
            CHECK(none(cat({kSelf, {"plan"}, kEnd})) == 4 && none(cat({kUser, kEnd})) == 3);
            if (!json) CHECK(none(cat({kUser, {"\n"}, kEnd})) == 4);
            CHECK(none(cat({kSelf, {"plan"}, {"<|eom|>"}, kEnd})) == 5 && none(cat({kUser, {"<|eom|>"}})) == 3);
            if (!json) {   // the prompt has begun the answer
                const auto begun = ids({"<|start|>", "assistant", " to=", "user", "<|message|>"});
                const std::vector<int64_t> head(begun.begin(), begun.end());
                Guard h(pv);
                CHECK(h.begin(spec, head.data(), head.size(), err) && h.on());
                const auto v = ids({"plan", "<|eom|>", "<|start|>"});
                CHECK(h.scan(v.data(), 3, 0) == 2);
            }

            Guard g(pv);
            CHECK(g.begin(spec, prompt, 2, err));
            const auto v = ids(kFact);
            CHECK(g.scan(v.data(), 3, 0) == 1);
            Draws d{{id("self")}, {}, {}};
            int32_t tok = -1;
            CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == id("self"));
            for (size_t i = 0; i < kPieces.size(); ++i) CHECK(d.allows((int32_t) i) == (kPieces[i] == "self" || kPieces[i] == "user"));
            const auto rest = ids({"<|message|>", "plan", " to=", "fact", "<|message|>"});
            CHECK(g.scan(rest.data(), 5, 0) == 4);
            Draws e{{id("plan")}, {}, {}};
            CHECK(g.redraw({}, e.draw(), e.read(), tok) == Redraw::drawn && tok == id("plan"));
            CHECK(!e.allows(id("<|message|>")) && e.allows(id("<|eom|>")) && e.allows(id("fact")));
        }
        set_reply_form(saved_reply);
    }

    form.call_start.clear();   // a form without it: held from the whole trigger on
    set_tool_form(form);
    CHECK(refused(cat({kMsg, {"<", "atem"}, kMsg, call, kEnd})) == -1);
    CHECK(refused(cat({kFact, {"plan"}})) == -1);
    CHECK(refused(cat({value, {"<|eom|>"}})) == -1);
    set_tool_form(saved);
}

}  // namespace grammar_guard_test
