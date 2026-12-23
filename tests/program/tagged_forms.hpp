// tests/program/tagged_forms.hpp - a tool-call form in tags, `<tool_call><function=...>`, whose parameters are raw text: the
// grammar tests' second form beside the model's own.
#pragma once

#include "basalt/program/grammar/tool_form.hpp"

namespace basalt::program {

/// `<tool_call>\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n</function>\n</tool_call>`
inline grammar::ToolForm tagged_tool_form() {
    grammar::ToolForm f;
    f.call_open = "<tool_call>\n";
    f.call_close = "\n</tool_call>";
    f.fn_open = "<function=";
    f.fn_mid = ">\n";
    f.fn_close = "</function>";
    f.param_open = "<parameter=";
    f.param_mid_text = f.param_mid_value = ">\n";
    f.param_close = "\n</parameter>\n";
    f.text_end = "</parameter>";
    // a call starts at its opening and function tag, as the model writes one: a <tool_call> that prose quotes
    // leaves the text free
    f.trigger = f.call_open + f.fn_open;
    return f;
}

}  // namespace basalt::program
