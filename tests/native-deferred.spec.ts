import { describe, expect, it } from 'vitest'
import { Context } from '@deepseek-ai/cordis'
import AgentRegistry from '@deepseek-ai/dsh-agent'
import type { Agent } from '@deepseek-ai/dsh-agent'
import LlmRuntime, { ToolCallId as CallId, LlmAdapter } from '@deepseek-ai/dsh-llm'
import type { GenerateOptions, StreamChunk, ToolSchema } from '@deepseek-ai/dsh-llm'
import { createScope } from '@deepseek-ai/dsh-scope'
import type { Scope } from '@deepseek-ai/dsh-scope'
import { Session, SessionId } from '@deepseek-ai/dsh-session'
import SystemPrompt from '@deepseek-ai/dsh-system-prompt'
import ToolRuntime, { defineTool } from '@deepseek-ai/dsh-tools'
import { Config, DESCRIBE_TOOLS_NAME, INVOKE_TOOL_NAME, SEARCH_TOOLS_NAME, apply, inject, name } from '../src/index.ts'
import { installNativeDeferredBridge } from '../src/native-deferred.ts'

interface CapturedContext {
  tools?: Array<{ name: string; description: string; parameters: Record<string, unknown> }>
  messages: Array<Record<string, unknown>>
}

class FixtureAdapter extends LlmAdapter {
  captured: CapturedContext | undefined
  readonly model: Record<string, unknown>
  readonly models = {
    streamSimple: (_model: unknown, context: CapturedContext): AsyncIterable<StreamChunk> => {
      this.captured = context
      return (async function* () {
        yield { type: 'finish', reason: { kind: 'stop' } } as StreamChunk
      })()
    },
  }

  constructor(supportsToolSearch: boolean) {
    super()
    this.model = {
      api: 'openai-responses',
      provider: 'fixture',
      id: 'fixture-model',
      compat: { supportsToolSearch },
    }
  }

  current() {
    return { models: this.models }
  }

  stream(options: GenerateOptions): AsyncIterable<StreamChunk> {
    const callNames = new Map<string, string>()
    const messages: Array<Record<string, unknown>> = []
    for (const message of options.messages) {
      if (message.role === 'assistant') {
        for (const block of message.content) {
          if (block.type === 'tool-call') callNames.set(String(block.id), block.name)
        }
        continue
      }
      if (message.role === 'tool') {
        messages.push({
          role: 'toolResult',
          toolCallId: String(message.source.callId),
          toolName: callNames.get(String(message.source.callId)) ?? 'unknown',
        })
      }
    }
    return this.models.streamSimple(this.model, {
      messages,
      ...options.tools === undefined ? {} : { tools: options.tools.map(tool => ({ ...tool })) },
    })
  }
}

const discoveryTools = [
  { name: SEARCH_TOOLS_NAME, description: 'search', parameters: {} },
  { name: DESCRIBE_TOOLS_NAME, description: 'describe', parameters: {} },
  { name: INVOKE_TOOL_NAME, description: 'invoke', parameters: {} },
]

const businessTool: ToolSchema = {
  name: 'pwsh',
  description: 'Run PowerShell.',
  parameters: { type: 'object', properties: { command: { type: 'string' } } },
}

function request(tools = discoveryTools, disclosed = businessTool, callId = 'describe-call'): GenerateOptions {
  return {
    provider: 'fixture',
    model: 'fixture-model',
    sessionId: 'fixture-session' as never,
    tools,
    messages: [
      {
        id: 'assistant' as never,
        role: 'assistant',
        source: { kind: 'model', provider: 'fixture', model: 'fixture-model' },
        content: [{
          type: 'tool-call',
          id: CallId(callId),
          name: DESCRIBE_TOOLS_NAME,
          arguments: '{"names":["pwsh"]}',
        }],
      },
      {
        id: 'result' as never,
        role: 'tool',
        toolCallId: CallId(callId),
        source: { kind: 'tool', callId: CallId(callId) },
        content: [{
          type: 'text',
          text: JSON.stringify({
            tools: [{ ...disclosed, output: { type: 'string' } }],
          }),
        }],
      },
    ],
  }
}

async function consume(iterable: AsyncIterable<StreamChunk>): Promise<void> {
  for await (const _chunk of iterable) { /* consume the lazy adapter path */ }
}

async function setup(
  supportsToolSearch: boolean,
  currentTools: (options: GenerateOptions) => readonly ToolSchema[] | undefined =
    options => options.sessionId === 'fixture-session' ? [businessTool] : undefined,
) {
  const ctx = new Context()
  await ctx.plugin(LlmRuntime)
  const adapter = new FixtureAdapter(supportsToolSearch)
  ctx.llm.registerAdapter(['fixture'], adapter)
  installNativeDeferredBridge(ctx, {
    describe: DESCRIBE_TOOLS_NAME,
    invoke: INVOKE_TOOL_NAME,
    progressive: new Set([SEARCH_TOOLS_NAME, DESCRIBE_TOOLS_NAME, INVOKE_TOOL_NAME]),
  }, currentTools)
  return { ctx, adapter }
}

describe('native deferred bridge', () => {
  it('loads disclosed schemas at the describe result and removes invoke_tool for capable models', async () => {
    const { ctx, adapter } = await setup(true)
    await consume(ctx.llm.stream(request()))

    expect(adapter.captured?.tools?.map(tool => tool.name)).toEqual([
      SEARCH_TOOLS_NAME,
      DESCRIBE_TOOLS_NAME,
      'pwsh',
    ])
    expect(adapter.captured?.messages[0]?.['addedToolNames']).toEqual(['pwsh'])
    await ctx.fiber.dispose()
  })

  it('keeps only the stable invoke_tool fallback for models without native loading', async () => {
    const { ctx, adapter } = await setup(false)
    await consume(ctx.llm.stream(request()))

    expect(adapter.captured?.tools?.map(tool => tool.name)).toEqual([
      SEARCH_TOOLS_NAME,
      DESCRIBE_TOOLS_NAME,
      INVOKE_TOOL_NAME,
    ])
    expect(adapter.captured?.messages[0]?.['addedToolNames']).toBeUndefined()
    await ctx.fiber.dispose()
  })

  it('does not inject native tools into a Code-only request', async () => {
    const { ctx, adapter } = await setup(true)
    await consume(ctx.llm.stream(request([{
      name: 'run_code',
      description: 'run code',
      parameters: {},
    }])))

    expect(adapter.captured?.tools?.map(tool => tool.name)).toEqual(['run_code'])
    expect(adapter.captured?.messages[0]?.['addedToolNames']).toBeUndefined()
    await ctx.fiber.dispose()
  })

  it('preserves the fallback when the exact request scope cannot be resolved', async () => {
    const { ctx, adapter } = await setup(true)
    const options = request()
    delete options.sessionId
    await consume(ctx.llm.stream(options))

    expect(adapter.captured?.tools?.map(tool => tool.name)).toEqual(discoveryTools.map(tool => tool.name))
    expect(adapter.captured?.messages[0]?.['addedToolNames']).toBeUndefined()
    await ctx.fiber.dispose()
  })

  it('does not redeclare a tool removed from the current scope', async () => {
    const { ctx, adapter } = await setup(true, () => [])
    await consume(ctx.llm.stream(request()))

    expect(adapter.captured?.tools?.map(tool => tool.name)).toEqual([SEARCH_TOOLS_NAME, DESCRIBE_TOOLS_NAME])
    expect(adapter.captured?.messages[0]?.['addedToolNames']).toBeUndefined()
    await ctx.fiber.dispose()
  })

  it('does not replace a stale disclosure with a changed current schema at its old position', async () => {
    const changed = { ...businessTool, parameters: { type: 'object', required: ['script'], properties: { script: { type: 'string' } } } }
    const { ctx, adapter } = await setup(true, () => [changed])
    await consume(ctx.llm.stream(request()))

    expect(adapter.captured?.tools?.some(tool => tool.name === businessTool.name)).toBe(false)
    expect(adapter.captured?.messages[0]?.['addedToolNames']).toBeUndefined()
    await ctx.fiber.dispose()
  })

  it('rechecks the scope at lazy provider dispatch, not just when a stream is created', async () => {
    let available = [businessTool]
    const { ctx, adapter } = await setup(true, () => available)
    const stream = ctx.llm.stream(request())
    available = []
    await consume(stream)

    expect(adapter.captured?.tools?.some(tool => tool.name === businessTool.name)).toBe(false)
    await ctx.fiber.dispose()
  })

  it('accepts equivalent object key order and clones only the current canonical declaration', async () => {
    const current = {
      ...businessTool,
      parameters: { properties: { command: { type: 'string' } }, type: 'object' },
    }
    const { ctx, adapter } = await setup(true, () => [current])
    const options = request()
    const before = structuredClone(options)
    await consume(ctx.llm.stream(options))

    const disclosed = adapter.captured?.tools?.find(tool => tool.name === businessTool.name)
    expect(disclosed).toEqual(current)
    expect(disclosed?.parameters).not.toBe(current.parameters)
    expect(options).toEqual(before)
    await ctx.fiber.dispose()
  })

  it('invalidates changed descriptions as well as changed input parameters', async () => {
    const { ctx, adapter } = await setup(true, () => [{ ...businessTool, description: 'Changed behavior.' }])
    await consume(ctx.llm.stream(request()))

    expect(adapter.captured?.tools?.some(tool => tool.name === businessTool.name)).toBe(false)
    await ctx.fiber.dispose()
  })

  it('loads a refreshed schema only at the new successful describe result', async () => {
    const changed = { ...businessTool, parameters: { type: 'object', required: ['script'], properties: { script: { type: 'string' } } } }
    const { ctx, adapter } = await setup(true, () => [changed])
    const options = request()
    options.messages.push(...request(discoveryTools, changed, 'fresh-describe-call').messages)
    await consume(ctx.llm.stream(options))

    expect(adapter.captured?.tools?.find(tool => tool.name === businessTool.name)).toEqual(changed)
    expect(adapter.captured?.messages[0]?.['addedToolNames']).toBeUndefined()
    expect(adapter.captured?.messages[1]?.['addedToolNames']).toEqual([businessTool.name])
    await ctx.fiber.dispose()
  })

  it('recovers after compaction by re-description without carrying cached tools between requests', async () => {
    const { ctx, adapter } = await setup(true)
    await consume(ctx.llm.stream(request()))
    expect(adapter.captured?.tools?.some(tool => tool.name === businessTool.name)).toBe(true)

    const compacted = request()
    compacted.messages = []
    await consume(ctx.llm.stream(compacted))
    expect(adapter.captured?.tools?.map(tool => tool.name)).toEqual([SEARCH_TOOLS_NAME, DESCRIBE_TOOLS_NAME])

    await consume(ctx.llm.stream(request(discoveryTools, businessTool, 'after-compaction')))
    expect(adapter.captured?.messages[0]?.['addedToolNames']).toEqual([businessTool.name])
    await ctx.fiber.dispose()
  })

  it.each(['malformed', 'spilled', 'error', 'missing-call', 'unrequested-tool', 'untrusted-schema'])(
    'does not load a %s disclosure and can recover with a valid re-description', async (kind) => {
      const { ctx, adapter } = await setup(true)
      const options = request()
      const result = options.messages[1]
      const call = options.messages[0]?.content[0]
      if (result?.role !== 'tool' || call?.type !== 'tool-call') throw new Error('invalid fixture')
      if (kind === 'malformed') options.messages[1] = { ...result, content: [{ type: 'text', text: '{"tools":' }] }
      if (kind === 'spilled') options.messages[1] = { ...result, content: [{ type: 'text', text: 'Result spilled to /tmp/describe.json; read the file for its contents.' }] }
      if (kind === 'error') options.messages[1] = { ...result, isError: true }
      if (kind === 'missing-call') options.messages.shift()
      if (kind === 'unrequested-tool') call.arguments = '{"names":["different_tool"]}'
      if (kind === 'untrusted-schema') {
        options.messages[1] = { ...result, content: [{ type: 'text', text: JSON.stringify({ tools: [{ ...businessTool, parameters: {} }] }) }] }
      }
      await consume(ctx.llm.stream(options))

      expect(adapter.captured?.tools?.some(tool => tool.name === businessTool.name)).toBe(false)
      expect(adapter.captured?.messages[0]?.['addedToolNames']).toBeUndefined()
      await consume(ctx.llm.stream(request(discoveryTools, businessTool, 'recovery-call')))
      expect(adapter.captured?.messages[0]?.['addedToolNames']).toEqual([businessTool.name])
      await ctx.fiber.dispose()
    },
  )

  it('does not reuse a disclosure from a different request scope', async () => {
    const { ctx, adapter } = await setup(true)
    await consume(ctx.llm.stream(request()))
    const second = request()
    second.sessionId = 'different-session' as never
    await consume(ctx.llm.stream(second))

    expect(adapter.captured?.tools?.map(tool => tool.name)).toEqual(discoveryTools.map(tool => tool.name))
    expect(adapter.captured?.messages[0]?.['addedToolNames']).toBeUndefined()
    await ctx.fiber.dispose()
  })

  it('resolves the real plugin request through the live AgentRegistry and scoped ToolRuntime', async () => {
    const ctx = new Context()
    await ctx.plugin(LlmRuntime)
    await ctx.plugin(AgentRegistry)
    await ctx.plugin(SystemPrompt, {})
    await ctx.plugin(ToolRuntime, { mode: 'native' })
    const adapter = new FixtureAdapter(true)
    ctx.llm.registerAdapter(['fixture'], adapter)
    const agent = { id: SessionId('fixture-session'), session: Session.create(SessionId('fixture-session')) } as Agent
    const other = { id: SessionId('other-session'), session: Session.create(SessionId('other-session')) } as Agent
    let scoped!: Scope
    await ctx.plugin(Object.assign((inner: Context) => { scoped = createScope(inner, agent) }, { inject: ['tools'] }))
    scoped.ctx.tools.register(defineTool({
      name: businessTool.name,
      description: businessTool.description,
      parameters: { command: { type: 'string', required: true } },
      output: { schema: { type: 'string' }, render: (_args, value) => [{ type: 'text', text: value }] },
      execute: args => Promise.resolve(args.command),
    }))
    const detach = ctx.agents.enter(agent, undefined)
    const detachOther = ctx.agents.enter(other, undefined)
    await ctx.plugin({ name, inject: [...inject], Config, apply }, {})
    const assembly = await ctx.systemPrompt.assemble({ scope: agent })
    const canonical = ctx.tools.schemas(agent).find(tool => tool.name === businessTool.name)
    if (canonical === undefined) throw new Error('missing scoped fixture tool')
    const options = request(assembly.tools, canonical)
    await consume(ctx.llm.stream(options))
    expect(adapter.captured?.tools?.find(tool => tool.name === businessTool.name)).toEqual(canonical)
    expect(assembly.tools.find(tool => tool.name === DESCRIBE_TOOLS_NAME)?.description).toMatch(/compaction|spilled/)

    options.sessionId = other.id
    await consume(ctx.llm.stream(options))
    expect(adapter.captured?.tools?.some(tool => tool.name === businessTool.name)).toBe(false)

    detachOther()
    detach()
    options.sessionId = agent.id
    await consume(ctx.llm.stream(options))
    expect(adapter.captured?.tools?.map(tool => tool.name)).toEqual(assembly.tools.map(tool => tool.name))
    await scoped.dispose()
    await ctx.fiber.dispose()
  })
})
