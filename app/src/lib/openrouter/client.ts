import type {
  BedrockMessage,
  BedrockStreamOptions,
  StreamChunk,
} from '../bedrock/client';

interface OpenRouterConfig {
  apiKey?: string;
  baseUrl?: string;
  model?: string;
}

export class OpenRouterService {
  private readonly apiKey: string;
  private readonly baseUrl: string;
  private readonly model: string;

  constructor(config: OpenRouterConfig = {}) {
    this.apiKey = config.apiKey || process.env.OPENROUTER_API_KEY || '';
    this.baseUrl = (
      config.baseUrl ||
      process.env.OPENROUTER_BASE_URL ||
      'https://openrouter.ai/api/v1'
    ).replace(/\/+$/, '');
    this.model = config.model || process.env.OPENROUTER_MODEL || '';

    if (!this.apiKey) {
      throw new Error('OPENROUTER_API_KEY is required');
    }

    if (!this.model) {
      throw new Error('OPENROUTER_MODEL is required');
    }
  }

  async *streamInvoke(
    options: BedrockStreamOptions,
    _userId?: string,
    _role?: string,
    _conversationId?: string
  ): AsyncGenerator<StreamChunk> {
    const messages: any[] = [
      { role: 'system', content: options.systemPrompt },
      ...options.messages.map((message: any) => this.normalizeMessage(message)),
    ];

    const tools = options.tools?.map((tool) => ({
      type: 'function',
      function: {
        name: tool.name,
        description: tool.description,
        parameters: tool.input_schema,
      },
    }));

    const response = await fetch(`${this.baseUrl}/chat/completions`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${this.apiKey}`,
        'Content-Type': 'application/json',
        'HTTP-Referer': process.env.OPENROUTER_SITE_URL || 'http://localhost:3000',
        'X-Title': process.env.OPENROUTER_APP_NAME || 'Hotel MCP Chat',
      },
      body: JSON.stringify({
        model: this.model,
        messages,
        stream: true,
        max_tokens: options.maxTokens || 4096,
        temperature: options.temperature ?? 0.7,
        ...(tools?.length ? { tools, tool_choice: 'auto' } : {}),
      }),
    });

    if (!response.ok) {
      const errorBody = await response.text();
      yield {
        type: 'error',
        error: `OpenRouter API error (${response.status}): ${errorBody}`,
      };
      return;
    }

    if (!response.body) {
      yield { type: 'error', error: 'OpenRouter returned an empty response stream' };
      return;
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    const toolCalls = new Map<
      number,
      {
        id: string;
        name: string;
        arguments: string;
      }
    >();

    yield {
      type: 'message_start',
      message: { model: this.model },
    };

    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() || '';

        for (const rawLine of lines) {
          const line = rawLine.trim();
          if (!line.startsWith('data:')) continue;

          const payload = line.slice(5).trim();
          if (!payload || payload === '[DONE]') continue;

          let parsed: any;
          try {
            parsed = JSON.parse(payload);
          } catch {
            continue;
          }

          const delta = parsed.choices?.[0]?.delta;
          if (!delta) continue;

          if (typeof delta.content === 'string' && delta.content.length > 0) {
            yield {
              type: 'content_block_delta',
              index: 0,
              delta: { type: 'text_delta', text: delta.content },
            };
          }

          for (const call of delta.tool_calls || []) {
            const index = call.index ?? 0;
            let current = toolCalls.get(index);

            if (!current) {
              current = {
                id: call.id || `openrouter-tool-${index}-${Date.now()}`,
                name: call.function?.name || '',
                arguments: '',
              };
              toolCalls.set(index, current);

              yield {
                type: 'content_block_start',
                index: index + 1,
                content_block: {
                  type: 'tool_use',
                  id: current.id,
                  name: current.name,
                  input: {},
                },
              };
            }

            if (call.id) current.id = call.id;
            if (call.function?.name)
              current.name +=
                current.name && call.function.name.startsWith(current.name)
                  ? call.function.name.slice(current.name.length)
                  : current.name
                    ? ''
                    : call.function.name;

            if (typeof call.function?.arguments === 'string') {
              current.arguments += call.function.arguments;

              yield {
                type: 'content_block_delta',
                index: index + 1,
                delta: {
                  type: 'input_json_delta',
                  partial_json: call.function.arguments,
                },
              };
            }
          }
        }
      }

      for (const [index] of Array.from(toolCalls)) {
        yield { type: 'content_block_stop', index: index + 1 };
      }

      yield { type: 'message_stop' };
    } catch (error) {
      yield {
        type: 'error',
        error: error instanceof Error ? error.message : 'OpenRouter streaming failed',
      };
    } finally {
      reader.releaseLock();
    }
  }

  private normalizeMessage(message: any): any {
    if (typeof message.content === 'string' || message.content == null) {
      return {
        role: message.role,
        content: message.content ?? '',
      };
    }

    if (Array.isArray(message.content)) {
      const text = message.content
        .filter((item: any) => item.type === 'text')
        .map((item: any) => item.text)
        .join('\n');

      return {
        role: message.role,
        content: text || JSON.stringify(message.content),
      };
    }

    return {
      role: message.role,
      content: JSON.stringify(message.content),
    };
  }
}