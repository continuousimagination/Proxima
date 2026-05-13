/**
 * Proxima — Tool Call Bridge
 * Translates between OpenAI's native tool_calls protocol and a text-based
 * convention for use with web UI providers that don't support function calling.
 *
 * Inbound:  Converts tools[] definitions into system prompt instructions
 * Outbound: Parses <tool_call> XML from response text into tool_calls objects
 * Results:  Converts role:"tool" messages into readable text for the provider
 */

// ─── Constants ───────────────────────────────────────────

const TOOL_CALL_INSTRUCTION = `
## Tool Calling

You have access to tools. When you need to use a tool, you MUST follow this EXACT protocol:

1. First, write any reasoning or explanation as normal text
2. Then, on its own line, write exactly: EXECUTING:
3. Immediately after, emit one or more tool call blocks in this format:

EXECUTING:
<tool_call>
{"name": "tool_name", "arguments": {"param1": "value1", "param2": "value2"}}
</tool_call>

Rules:
- The word EXECUTING: must appear on its own line immediately before the first <tool_call> block
- Each <tool_call> block must contain valid JSON with "name" and "arguments" fields
- You may emit multiple <tool_call> blocks consecutively after EXECUTING:
- NOTHING may appear after the last </tool_call> — no text, no explanation, no summary
- If you want to explain what you're doing, put that text BEFORE the EXECUTING: line
- Do NOT put anything else inside the <tool_call> tags except the JSON object
- The "arguments" field must match the parameter schema for that tool
- If you don't need to call a tool, just respond normally without EXECUTING: or <tool_call> blocks
- When discussing tools hypothetically or showing examples, do NOT use the EXECUTING: prefix

Available tools:
`;

// ─── Inbound: Inject tool instructions into messages ─────

/**
 * Transform a request body that contains tools[] into one suitable for
 * a text-based provider. Modifies the messages array to include tool
 * definitions in the system prompt.
 *
 * @param {object} body - The original request body with tools[]
 * @returns {object} - Modified body with tools converted to prompt text
 */
function injectToolInstructions(body) {
    if (!body.tools || !Array.isArray(body.tools) || body.tools.length === 0) {
        return body;
    }

    // Format tool definitions as text
    const toolDefs = body.tools
        .filter(t => t.type === 'function' && t.function)
        .map(t => {
            const fn = t.function;
            let def = `### ${fn.name}\n`;
            if (fn.description) {
                def += `${fn.description}\n`;
            }
            if (fn.parameters) {
                def += `Parameters: ${JSON.stringify(fn.parameters, null, 2)}\n`;
            }
            return def;
        })
        .join('\n');

    const toolSystemContent = TOOL_CALL_INSTRUCTION + toolDefs;

    // Clone messages and inject tool instructions
    const messages = [...(body.messages || [])];

    // Find existing system message and append, or create one
    const systemIdx = messages.findIndex(m => m.role === 'system');
    if (systemIdx >= 0) {
        messages[systemIdx] = {
            ...messages[systemIdx],
            content: messages[systemIdx].content + '\n\n' + toolSystemContent
        };
    } else {
        messages.unshift({ role: 'system', content: toolSystemContent.trim() });
    }

    // Convert any tool result messages into user messages
    const converted = messages.map(m => {
        if (m.role === 'tool') {
            return {
                role: 'user',
                content: `[Tool Result: ${m.tool_call_id || 'unknown'}]\n${m.content}`
            };
        }
        // Convert assistant messages with tool_calls into text representation
        if (m.role === 'assistant' && m.tool_calls && Array.isArray(m.tool_calls)) {
            let content = m.content || '';
            content += '\nEXECUTING:';
            for (const tc of m.tool_calls) {
                if (tc.function) {
                    content += `\n<tool_call>\n{"name": "${tc.function.name}", "arguments": ${tc.function.arguments}}\n</tool_call>`;
                }
            }
            return { role: 'assistant', content: content.trim() };
        }
        return m;
    });

    return { ...body, messages: converted, tools: undefined, tool_choice: undefined };
}

// ─── Outbound: Parse tool calls from response text ───────

/**
 * Parse <tool_call> blocks from response text.
 * Only extracts tool calls if:
 *   1. They are preceded by "EXECUTING:" on its own line
 *   2. Nothing meaningful appears after the last </tool_call>
 *
 * Returns { text, toolCalls } where text is the response with tool_call
 * blocks removed, and toolCalls is an array of parsed tool call objects.
 *
 * @param {string} responseText - Raw response from the provider
 * @returns {{ text: string, toolCalls: Array|null }}
 */
function parseToolCalls(responseText) {
    if (!responseText || typeof responseText !== 'string') {
        return { text: responseText || '', toolCalls: null };
    }

    // Check for EXECUTING: preamble followed by tool_call blocks at the end
    // The pattern: EXECUTING:\n<tool_call>...</tool_call>(\n<tool_call>...</tool_call>)*\s*$
    const executingIdx = responseText.lastIndexOf('EXECUTING:');
    if (executingIdx === -1) {
        // No EXECUTING: preamble — treat entire response as plain text
        return { text: responseText, toolCalls: null };
    }

    // Everything after EXECUTING: should be only tool_call blocks and whitespace
    const afterExecuting = responseText.substring(executingIdx + 'EXECUTING:'.length);

    // Check that nothing meaningful comes after the last </tool_call>
    const lastCloseTag = afterExecuting.lastIndexOf('</tool_call>');
    if (lastCloseTag === -1) {
        // EXECUTING: present but no tool_call blocks — treat as plain text
        return { text: responseText, toolCalls: null };
    }

    const afterLastToolCall = afterExecuting.substring(lastCloseTag + '</tool_call>'.length).trim();
    if (afterLastToolCall.length > 0) {
        // Text after the last tool call — model is discussing, not invoking
        console.log('[ToolBridge] Ignoring tool calls: text found after last </tool_call>');
        return { text: responseText, toolCalls: null };
    }

    // Parse the tool call blocks
    const toolCallRegex = /<tool_call>\s*([\s\S]*?)\s*<\/tool_call>/g;
    const toolCalls = [];
    let match;

    while ((match = toolCallRegex.exec(afterExecuting)) !== null) {
        const jsonStr = match[1].trim();
        try {
            const parsed = JSON.parse(jsonStr);
            if (parsed.name) {
                toolCalls.push({
                    id: `call_${Date.now()}_${Math.random().toString(36).substring(2, 9)}`,
                    type: 'function',
                    function: {
                        name: parsed.name,
                        arguments: typeof parsed.arguments === 'string'
                            ? parsed.arguments
                            : JSON.stringify(parsed.arguments || {})
                    }
                });
            }
        } catch (e) {
            // Malformed JSON in tool_call block — skip it
            console.warn('[ToolBridge] Failed to parse tool_call JSON:', jsonStr.substring(0, 100));
        }
    }

    if (toolCalls.length === 0) {
        return { text: responseText, toolCalls: null };
    }

    // The visible text is everything before EXECUTING:
    const cleanText = responseText.substring(0, executingIdx).trim();

    return {
        text: cleanText,
        toolCalls: toolCalls
    };
}

// ─── Response Formatting ─────────────────────────────────

/**
 * Format a response that may contain tool calls into an OpenAI-compatible
 * chat completion response object.
 *
 * @param {string} responseText - Raw response text from provider
 * @param {string} model - Model/provider name
 * @param {number} responseTimeMs - Response time in ms
 * @returns {object} - OpenAI-compatible response object
 */
function formatToolResponse(responseText, model, responseTimeMs) {
    const { text, toolCalls } = parseToolCalls(responseText);

    const message = { role: 'assistant', content: text || null };

    if (toolCalls) {
        message.tool_calls = toolCalls;
    }

    return {
        id: `proxima-${Date.now()}`,
        object: 'chat.completion',
        created: Math.floor(Date.now() / 1000),
        model: model,
        choices: [{
            index: 0,
            message: message,
            finish_reason: toolCalls ? 'tool_calls' : 'stop'
        }],
        usage: {
            prompt_tokens: 0,
            completion_tokens: 0,
            total_tokens: 0
        },
        proxima: {
            provider: model,
            responseTimeMs: responseTimeMs,
            toolBridge: true
        }
    };
}

/**
 * Check if a request body contains tools that need bridging.
 */
function hasTools(body) {
    return body.tools && Array.isArray(body.tools) && body.tools.length > 0;
}

// ─── Exports ─────────────────────────────────────────────

module.exports = {
    injectToolInstructions,
    parseToolCalls,
    formatToolResponse,
    hasTools
};
