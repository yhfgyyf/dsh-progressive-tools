/**
 * Direct-first progressive discovery across Native, Code, and Both: stable
 * model surfaces, lightweight search, exact describe, ordinary native calls, unchanged Code
 * dispatch, strict bounds, and effect-owned cleanup.
 */

import { describe, expect, it } from 'vitest'
import { Context } from '@deepseek-ai/cordis'
import LlmRuntime, { ToolCallId as CallId } from '@deepseek-ai/dsh-llm'
import { createScope } from '@deepseek-ai/dsh-scope'
import type { Scope } from '@deepseek-ai/dsh-scope'
import SystemPrompt from '@deepseek-ai/dsh-system-prompt'
import type { PromptAssembly } from '@deepseek-ai/dsh-system-prompt'
import { PtcRuntime } from '@deepseek-ai/dsh-ptc-runtime'
import type { PtcRunRequest, PtcRunResult } from '@deepseek-ai/dsh-ptc-runtime'
import ToolRuntime, { RUN_CODE_NAME, defineTool } from '@deepseek-ai/dsh-tools'
import type { Agent } from '@deepseek-ai/dsh-agent'
import { Session, SessionId } from '@deepseek-ai/dsh-session'
import {
  Config,
  DESCRIBE_TOOLS_NAME,
  INVOKE_TOOL_NAME,
  SEARCH_TOOLS_NAME,
  apply,
  inject,
  name,
} from '../src/index.ts'

const signal = new AbortController().signal

/** Scriptable runtime whose bridge functions are real ToolRuntime bindings. */
class FakeRuntime extends PtcRuntime {
  resolve(request: PtcRunRequest): import('@deepseek-ai/dsh-ptc-runtime').PtcRunSpec {
    return { ...request, cwd: request.cwd ?? process.cwd(), timeoutMs: request.timeoutMs ?? 120_000 }
  }

  readonly language: string
  readonly isolation = 'fake'
  behavior: (request: PtcRunRequest) => Promise<PtcRunResult> = () => Promise.resolve({ logs: [] })

  constructor(ctx: Context, config: { language?: string } = {}) {
    super(ctx)
    this.language = config.language ?? 'typescript'
  }

  run(request: PtcRunRequest): Promise<PtcRunResult> {
    return this.behavior(request)
  }
}

interface Mounted {
  ctx: Context
  scope: Scope
  agent: Agent
  row: ReturnType<Context['plugin']>
  runtime: FakeRuntime | undefined
}

/** Build one host catalog and mount the plugin inside an agent scope. */
async function mount(config: Config = {}, options: { language?: string; mode?: 'native' | 'ptc' | 'both'; runtime?: boolean } = {}): Promise<Mounted> {
  const ctx = new Context()
  await ctx.plugin(LlmRuntime)
  await ctx.plugin(SystemPrompt, {})
  await ctx.plugin(ToolRuntime, { mode: options.mode ?? 'native' })
  if (options.runtime !== false) {
    await ctx.plugin(FakeRuntime, options.language === undefined ? {} : { language: options.language })
  }
  for (const definition of [
    defineTool({
      name: 'read_file',
      description: 'Read one UTF-8 file from disk.',
      parameters: { path: { type: 'string', required: true, description: 'File path.' } },
      output: {
        schema: { type: 'object', additionalProperties: false, properties: { text: { type: 'string', required: true } } },
        render: (_args, value) => [{ type: 'text', text: value.text }],
      },
      execute: args => Promise.resolve({ text: 'read:' + args.path }),
    }),
    defineTool({
      name: 'web_search',
      description: 'Search current web information with an intentionally long summary.',
      parameters: { query: { type: 'string', required: true, description: 'Search phrase.' } },
      output: { schema: { type: 'array', items: { type: 'string' } }, render: (_args, value) => [{ type: 'text', text: value.join('\n') }] },
      execute: args => Promise.resolve([args.query]),
    }),
    defineTool({
      name: 'write_file',
      description: 'Write one file.',
      parameters: { path: { type: 'string', required: true }, text: { type: 'string', required: true } },
      output: { schema: { type: 'boolean' }, render: (_args, value) => [{ type: 'text', text: String(value) }] },
      execute: () => Promise.resolve(true),
    }),
  ]) ctx.tools.register(definition)

  const session = Session.create(SessionId('discovery-agent'))
  const agent = { id: session.id, session } as Agent
  let scope!: Scope
  await ctx.plugin(Object.assign((inner: Context) => { scope = createScope(inner, agent) },
    { inject: ['tools', 'systemPrompt'] }))
  scope.ctx.tools.presentAs(options.mode ?? 'ptc')
  const row = scope.ctx.plugin({ name, inject: [...inject], Config, apply }, config)
  await row.await()
  return { ctx, scope, agent, row, runtime: ctx.get('ptcRuntime') as FakeRuntime | undefined }
}

/** Execute one discovery tool as a nested Code Mode call. */
async function nested(mounted: Mounted, toolName: string, args: unknown) {
  if (mounted.runtime === undefined) throw new Error('nested Code Mode test requires a runtime')
  mounted.runtime.behavior = async (request) => {
    const tools = request.bindings.find(binding => binding.global === 'tools')
    if (tools === undefined) throw new Error('missing tools binding')
    return { logs: [], value: await tools.functions[toolName]!(args) }
  }
  return mounted.ctx.tools.execute({
    callId: CallId('outer'),
    name: RUN_CODE_NAME,
    arguments: { code: 'return null', description: 'test discovery' },
    agent: mounted.agent,
    signal,
  })
}

function valueOf(result: Awaited<ReturnType<typeof nested>>) {
  expect(result.isError).toBe(false)
  if (result.isError) throw new Error(result.error.message)
  const outer = result.value as { result?: unknown }
  return outer.result
}

/** Execute one ordinary model tool call without the Code transport. */
async function direct(mounted: Mounted, toolName: string, args: unknown) {
  return mounted.ctx.tools.execute({
    callId: CallId('direct-' + toolName),
    name: toolName,
    arguments: args,
    agent: mounted.agent,
    signal,
  })
}

function directValue(result: Awaited<ReturnType<typeof direct>>) {
  expect(result.isError).toBe(false)
  if (result.isError) throw new Error(result.error.message)
  return result.value
}

describe('dsh-progressive-tools', () => {
  it('declares its exact dependencies, validates config, and mounts globally', async () => {
    expect(inject).toEqual(['tools', 'systemPrompt', 'llm'])
    const ctx = new Context()
    await ctx.plugin(LlmRuntime)
    await ctx.plugin(SystemPrompt, {})
    await ctx.plugin(ToolRuntime, { mode: 'ptc' })
    await ctx.plugin(FakeRuntime)
    expect(() => { apply(ctx, { maxSearchResults: Number.NaN }) }).toThrow(/positive safe integer/)
    expect(() => { apply(ctx, { maxDescribeTools: 1.5 }) }).toThrow(/positive safe integer/)

    const row = ctx.plugin({ name, inject: [...inject], Config, apply }, {})
    await row.await()
    const plainAfter = await ctx.systemPrompt.assemble()
    expect(plainAfter.tools.map(tool => tool.name)).toEqual([RUN_CODE_NAME])
    expect(plainAfter.sections.find(section => section.name === 'tools:progressive-disclosure'))
      .toBeUndefined()

    const session = Session.create(SessionId('global-mount'))
    const agent = { id: session.id, session } as unknown as Agent
    let scope!: Scope
    await ctx.plugin(Object.assign((inner: Context) => { scope = createScope(inner, agent) },
      { inject: ['tools', 'systemPrompt'] }))
    scope.ctx.tools.presentAs('native')
    const assembly = await ctx.systemPrompt.assemble({ scope: agent })
    expect(assembly.tools.map(tool => tool.name).sort())
      .toEqual([DESCRIBE_TOOLS_NAME, INVOKE_TOOL_NAME, SEARCH_TOOLS_NAME].sort())
    await ctx.fiber.dispose()
  })

  it('stabilizes Native wire tools and supports direct-first standard calls without code runtime', async () => {
    const mounted = await mount({}, { mode: 'native', runtime: false })
    const assembly = await mounted.ctx.systemPrompt.assemble({ scope: mounted.agent })
    expect(assembly.tools.map(tool => tool.name).sort()).toEqual([DESCRIBE_TOOLS_NAME, INVOKE_TOOL_NAME, SEARCH_TOOLS_NAME].sort())
    expect(assembly.sections.find(section => section.name === 'tools:progressive-disclosure')?.text)
      .toContain('ordinary tool call')
    expect(mounted.ctx.get('ptcRuntime')).toBeUndefined()

    const search = directValue(await direct(mounted, SEARCH_TOOLS_NAME, { query: 'web' })) as {
      matches: { name: string; description: string }[]
    }
    expect(search.matches).toEqual([{
      name: 'web_search',
      description: 'Search current web information with an intentionally long summary.',
    }])
    expect(directValue(await direct(mounted, 'web_search', { query: 'native' }))).toEqual(['native'])

    const missing = await direct(mounted, 'not_a_real_tool', {})
    expect(missing).toMatchObject({ isError: true, error: { info: { code: 'UNKNOWN_TOOL' } } })
    const described = directValue(await direct(mounted, DESCRIBE_TOOLS_NAME, { names: ['web_search'] })) as Record<string, unknown>
    expect(described).not.toHaveProperty('sdk')
    expect(described).not.toHaveProperty('language')
    expect(directValue(await direct(mounted, INVOKE_TOOL_NAME, {
      name: 'web_search',
      arguments: { query: 'fallback' },
    }))).toEqual(['fallback'])
  })

  it('declares invoke arguments as an open object and preserves nested JSON types without coercion', async () => {
    const mounted = await mount({}, { mode: 'native', runtime: false })
    let executions = 0
    mounted.ctx.tools.register(defineTool({
      name: 'structured_probe',
      description: 'Echo structured parameters without side effects.',
      parameters: {
        queries: { type: 'array', items: { type: 'string' }, required: true },
        limit: { type: 'integer', required: true },
        options: { type: 'object', additionalProperties: true, required: true },
        files: { type: 'array', items: { type: 'object', additionalProperties: true }, required: true },
      },
      output: { schema: { type: 'json' }, render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }] },
      execute: args => { executions += 1; return Promise.resolve(args) },
    }))
    try {
      const assembly = await mounted.ctx.systemPrompt.assemble({ scope: mounted.agent })
      const invoke = assembly.tools.find(tool => tool.name === INVOKE_TOOL_NAME)
      expect(invoke?.parameters).toMatchObject({
        type: 'object',
        properties: { arguments: { type: 'object', additionalProperties: true } },
        required: ['name', 'arguments'],
      })
      const args = {
        queries: ['border', 'horizontal alignment', 'cell style'],
        limit: 10,
        options: { enabled: true, optional: null, literal: '["keep this a string"]' },
        files: [{ path: 'D:\\yhfgy\\OneDrive\\桌面\\小学生成绩表.xlsx' }],
      }
      expect(directValue(await direct(mounted, INVOKE_TOOL_NAME, { name: 'structured_probe', arguments: args })))
        .toEqual(args)
      expect(executions).toBe(1)

      for (const invalid of [JSON.stringify(args), [], null, true, 10]) {
        const result = await direct(mounted, INVOKE_TOOL_NAME, { name: 'structured_probe', arguments: invalid })
        expect(result.isError).toBe(true)
        if (!result.isError) throw new Error('invoke arguments must be an object')
        expect(result.error.message).toContain('"arguments" must be an object')
      }
      expect(executions).toBe(1)
    } finally {
      await mounted.ctx.fiber.dispose()
    }
  })

  it('stabilizes Both wire tools while keeping direct and Code invocation available', async () => {
    const mounted = await mount({}, { mode: 'both' })
    const assembly = await mounted.ctx.systemPrompt.assemble({ scope: mounted.agent })
    expect(assembly.tools.map(tool => tool.name).sort()).toEqual([
      RUN_CODE_NAME, SEARCH_TOOLS_NAME, DESCRIBE_TOOLS_NAME,
    ].sort())
    const sdk = assembly.sections.find(section => section.name === 'tools:sdk')?.text ?? ''
    expect(sdk).toContain('ordinary tool call')
    expect(sdk).toContain(SEARCH_TOOLS_NAME)
    expect(sdk).not.toContain('web_search')
    const search = directValue(await direct(mounted, SEARCH_TOOLS_NAME, { query: 'web' })) as { matches: { name: string }[] }
    expect(search.matches.map(match => match.name)).toEqual(['web_search'])
    expect(directValue(await direct(mounted, 'web_search', { query: 'both' }))).toEqual(['both'])
  })

  it('keeps the Native request prefix byte-stable across hidden catalog changes', async () => {
    const mounted = await mount({}, { mode: 'native', runtime: false })
    const before = await mounted.ctx.systemPrompt.assemble({ scope: mounted.agent })
    const prefix = JSON.stringify({ sections: before.sections, tools: before.tools })
    const initial = directValue(await direct(mounted, SEARCH_TOOLS_NAME, { query: 'probe' })) as {
      total: number
      matches: { name: string }[]
    }
    expect(initial.total).toBe(0)
    expect(initial.matches).toEqual([])

    const dispose = mounted.ctx.tools.register(defineTool({
      name: 'win_terminal_probe',
      description: 'Probe one terminal capability.',
      parameters: { target: { type: 'string', required: true } },
      output: { schema: { type: 'string' }, render: (_args, value) => [{ type: 'text', text: value }] },
      execute: args => Promise.resolve('probe:' + args.target),
    }))
    const added = await mounted.ctx.systemPrompt.assemble({ scope: mounted.agent })
    expect(JSON.stringify({ sections: added.sections, tools: added.tools })).toBe(prefix)
    const found = directValue(await direct(mounted, SEARCH_TOOLS_NAME, { query: 'probe' })) as {
      matches: { name: string; description: string }[]
    }
    expect(found.matches).toEqual([{
      name: 'win_terminal_probe',
      description: 'Probe one terminal capability.',
    }])
    expect(directValue(await direct(mounted, 'win_terminal_probe', { target: 'pwsh' }))).toBe('probe:pwsh')

    dispose()
    const removed = await mounted.ctx.systemPrompt.assemble({ scope: mounted.agent })
    expect(JSON.stringify({ sections: removed.sections, tools: removed.tools })).toBe(prefix)
    const unavailable = await direct(mounted, 'win_terminal_probe', { target: 'pwsh' })
    expect(unavailable).toMatchObject({ isError: true, error: { info: { code: 'UNKNOWN_TOOL' } } })
  })
  it('keeps Code and Both request prefixes stable across hidden catalog changes', async () => {
    for (const mode of ['ptc', 'both'] as const) {
      const mounted = await mount({}, { mode })
      const before = await mounted.ctx.systemPrompt.assemble({ scope: mounted.agent })
      const prefix = JSON.stringify({ sections: before.sections, tools: before.tools })
      const dispose = mounted.ctx.tools.register(defineTool({
        name: 'dynamic_' + mode,
        description: 'One dynamic hidden tool.',
        parameters: {},
        output: { schema: { type: 'boolean' }, render: (_args, value) => [{ type: 'text', text: String(value) }] },
        execute: () => Promise.resolve(true),
      }))
      const after = await mounted.ctx.systemPrompt.assemble({ scope: mounted.agent })
      expect(JSON.stringify({ sections: after.sections, tools: after.tools })).toBe(prefix)
      dispose()
    }
  })
  it('replaces only the scoped Code Mode SDK and keeps eager tools', async () => {
    const mounted = await mount({ eagerTools: ['read_file'] })
    const eagerSearch = valueOf(await nested(mounted, SEARCH_TOOLS_NAME, { query: '*' })) as { matches: { name: string }[] }
    expect(eagerSearch.matches.map(match => match.name)).not.toContain('read_file')
    const compact: PromptAssembly = await mounted.ctx.systemPrompt.assemble({ scope: mounted.agent })
    const sdk = compact.sections.find(section => section.name === 'tools:sdk')?.text ?? ''
    const firstPrompt = JSON.stringify(compact.sections)
    const assembledAgain: PromptAssembly = await mounted.ctx.systemPrompt.assemble({ scope: mounted.agent })
    const secondPrompt = JSON.stringify(assembledAgain.sections)

    expect(secondPrompt).toBe(firstPrompt)
    expect(compact.tools.map(tool => tool.name)).toEqual([RUN_CODE_NAME])
    expect(sdk).toContain(SEARCH_TOOLS_NAME)
    expect(sdk).toContain(DESCRIBE_TOOLS_NAME)
    expect(sdk).toContain('read_file')
    expect(sdk).not.toContain('web_search')
    expect(sdk).not.toContain('write_file')

    const plain = await mounted.ctx.systemPrompt.assemble()
    expect(plain.sections.find(section => section.name === 'tools:sdk')).toBeUndefined()
    expect(plain.tools.map(tool => tool.name)).toEqual(['read_file', 'web_search', 'write_file'])
  })

  it('requires ptcRuntime only when a Code surface is actually assembled', async () => {
    const native = await mount({}, { mode: 'native', runtime: false })
    await expect(native.ctx.systemPrompt.assemble({ scope: native.agent })).resolves.toBeDefined()
    const code = await mount({}, { mode: 'ptc', runtime: false })
    await expect(code.ctx.systemPrompt.assemble({ scope: code.agent })).rejects.toThrow(/requires (?:ctx\.ptcRuntime|a PTC runtime)/)
  })

  it('renders the compact SDK in the active runtime language', async () => {
    const mounted = await mount({}, { language: 'python' })
    const sdk = (await mounted.ctx.systemPrompt.assemble({ scope: mounted.agent }))
      .sections.find(section => section.name === 'tools:sdk')?.text ?? ''
    expect(sdk).toContain('class Tools(Protocol)')
    expect(sdk).toContain('async def search_tools')
    expect(sdk).not.toContain('interface ToolArgsMap')
  })

  it('searches the current scoped catalog deterministically with complete-result bounds', async () => {
    const mounted = await mount({ maxSearchResults: 1, maxSummaryChars: 12 })
    const result = valueOf(await nested(mounted, SEARCH_TOOLS_NAME, { query: '*', limit: 99 })) as {
      total: number
      truncated: boolean
      matches: { name: string; description: string }[]
    }
    expect(result).toMatchObject({
      total: 3,
      truncated: true,
      matches: [{ name: 'read_file', description: 'Read one UTF…' }],
    })

    const exact = valueOf(await nested(mounted, SEARCH_TOOLS_NAME, { query: 'web current' })) as {
      matches: { name: string }[]
    }
    expect(exact.matches.map(match => match.name)).toEqual(['web_search'])
  })

  it('bounds default catalog listings and returns no matches without dumping the catalog', async () => {
    const mounted = await mount({ maxSearchResults: 1 })
    mounted.ctx.tools.register(defineTool({
      name: 'pwsh',
      description: 'Run a PowerShell command in the current working directory and inspect filesystem folders.',
      parameters: { command: { type: 'string', required: true, description: 'PowerShell command such as pwd or listing directories.' } },
      output: { schema: { type: 'string' }, render: (_args, value) => [{ type: 'text', text: value }] },
      execute: () => Promise.resolve('ok'),
    }))

    const catalog = valueOf(await nested(mounted, SEARCH_TOOLS_NAME, {})) as {
      total: number
      truncated: boolean
      matches: { name: string; description: string }[]
    }
    expect(catalog.total).toBe(4)
    expect(catalog.truncated).toBe(true)
    expect(catalog.matches.map(match => match.name)).toEqual(['pwsh'])
    expect(catalog.matches.every(match => Object.keys(match).join(',') === 'name,description')).toBe(true)

    const verbose = valueOf(await nested(mounted, SEARCH_TOOLS_NAME, {
      query: 'pwd current working directory list directories count folders filesystem',
      limit: 10,
    })) as { matches: { name: string }[] }
    expect(verbose.matches.map(match => match.name)).toEqual(['pwsh'])

    const fallback = valueOf(await nested(mounted, SEARCH_TOOLS_NAME, {
      query: 'quantum-entanglement capability that does not exist',
    })) as { total: number; instructions: string; matches: { name: string }[] }
    expect(fallback.total).toBe(0)
    expect(fallback.matches).toEqual([])
    expect(fallback.instructions).toContain('No tools matched')
    expect(fallback.instructions).toContain('*')
  })

  it.each(['*', '', 'file'])('pages %s results without duplicates and caps every page', async (query) => {
    const mounted = await mount({ maxSearchResults: 1 }, { mode: 'native', runtime: false })
    const names: string[] = []
    let cursor: string | undefined
    do {
      const page = directValue(await direct(mounted, SEARCH_TOOLS_NAME, { query, limit: 99, ...cursor === undefined ? {} : { cursor } })) as {
        total: number; truncated: boolean; next_cursor?: string; matches: { name: string }[]
      }
      expect(page.matches).toHaveLength(1)
      expect(page.truncated).toBe(page.next_cursor !== undefined)
      names.push(...page.matches.map(match => match.name))
      cursor = page.next_cursor
      if (names.length > 3) throw new Error('pagination did not terminate')
    } while (cursor !== undefined)
    expect([...names].sort()).toEqual(query === 'file' ? ['read_file', 'write_file'] : ['read_file', 'web_search', 'write_file'])
    expect(new Set(names).size).toBe(names.length)
  })

  it('rejects malformed, query-mismatched, and schema-stale search cursors', async () => {
    const mounted = await mount({ maxSearchResults: 1 }, { mode: 'native', runtime: false })
    const page = directValue(await direct(mounted, SEARCH_TOOLS_NAME, { query: '*' })) as { next_cursor: string }
    expect(page.next_cursor).toEqual(expect.any(String))
    for (const args of [
      { query: '*', cursor: 'not-a-cursor' },
      { query: '*', cursor: page.next_cursor + 'x' },
      { query: 'file', cursor: page.next_cursor },
    ]) {
      const result = await direct(mounted, SEARCH_TOOLS_NAME, args)
      expect(result.isError).toBe(true)
      if (!result.isError) throw new Error('invalid cursor must be rejected')
      expect(result.error.message).toMatch(/cursor/i)
      expect(result.error.message).toMatch(/restart|new search/i)
    }
    // A schema-only update must invalidate the cursor even though the search names are unchanged.
    mounted.ctx.tools.get('read_file')!.parameters['description'] = 'Updated schema generation'
    const stale = await direct(mounted, SEARCH_TOOLS_NAME, { query: '*', cursor: page.next_cursor })
    expect(stale.isError).toBe(true)
    if (!stale.isError) throw new Error('stale cursor must be rejected')
    expect(stale.error.message).toMatch(/cursor/i)
    expect(stale.error.message).toMatch(/restart|new search/i)
  })

  it('invalidates cursors when visible catalog membership or the calling scope changes', async () => {
    const mounted = await mount({}, { mode: 'native', runtime: false })
    await mounted.row.dispose()
    const global = mounted.ctx.plugin({ name, inject: [...inject], Config, apply }, { maxSearchResults: 1 })
    await global.await()
    const page = directValue(await direct(mounted, SEARCH_TOOLS_NAME, { query: '*' })) as { next_cursor: string }
    const session = Session.create(SessionId('other-discovery-agent'))
    const otherAgent = { id: session.id, session } as Agent
    await mounted.ctx.plugin(Object.assign((inner: Context) => { createScope(inner, otherAgent).ctx.tools.presentAs('native') }, { inject: ['tools', 'systemPrompt'] }))
    const differentScope = await direct({ ...mounted, agent: otherAgent }, SEARCH_TOOLS_NAME, { query: '*', cursor: page.next_cursor })
    expect(differentScope.isError).toBe(true)
    if (!differentScope.isError) throw new Error('cursor must not transfer between scopes')
    expect(differentScope.error.message).toMatch(/cursor/i)
    const nextPage = directValue(await direct(mounted, SEARCH_TOOLS_NAME, { query: '*', cursor: page.next_cursor })) as { matches: { name: string }[] }
    expect(nextPage.matches.map(match => match.name)).toEqual(['web_search'])
    const dispose = mounted.ctx.tools.register(defineTool({
      name: 'new_catalog_member', description: 'A newly visible tool.', parameters: {},
      output: { schema: { type: 'boolean' }, render: (_args, value) => [{ type: 'text', text: String(value) }] },
      execute: () => Promise.resolve(true),
    }))
    const changed = await direct(mounted, SEARCH_TOOLS_NAME, { query: '*', cursor: page.next_cursor })
    expect(changed.isError).toBe(true)
    if (!changed.isError) throw new Error('cursor must be rejected after catalog changes')
    expect(changed.error.message).toMatch(/cursor/i)
    const fresh = directValue(await direct(mounted, SEARCH_TOOLS_NAME, { query: '*' })) as { next_cursor: string }
    dispose()
    expect((await direct(mounted, SEARCH_TOOLS_NAME, { query: '*', cursor: fresh.next_cursor })).isError).toBe(true)
  })

  it('fits complete rendered search pages into the byte budget and explains impossible budgets', async () => {
    const reference = await mount({ maxSearchResults: 1 }, { mode: 'native', runtime: false })
    reference.ctx.tools.get('read_file')!.description = '读取 UTF-8 文件 🌍 文本'
    const first = directValue(await direct(reference, SEARCH_TOOLS_NAME, { query: '*' }))
    const maxResultBytes = Buffer.byteLength(JSON.stringify(first, null, 2), 'utf8')
    const mounted = await mount({ maxSearchResults: 3, maxResultBytes }, { mode: 'native', runtime: false })
    mounted.ctx.tools.get('read_file')!.description = '读取 UTF-8 文件 🌍 文本'
    const result = await direct(mounted, SEARCH_TOOLS_NAME, { query: '*' })
    const page = directValue(result) as { matches: { name: string }[]; next_cursor?: string }
    expect(page.matches).toHaveLength(1)
    expect(page.next_cursor).toEqual(expect.any(String))
    expect(Buffer.byteLength(JSON.stringify(page, null, 2), 'utf8')).toBeLessThanOrEqual(maxResultBytes)
    const tooSmall = await mount({ maxResultBytes: 10 }, { mode: 'native', runtime: false })
    for (const query of ['*', 'impossibleunknowncapability']) {
      const impossible = await direct(tooSmall, SEARCH_TOOLS_NAME, { query })
      expect(impossible.isError).toBe(true)
      if (!impossible.isError) throw new Error('impossible byte budget must be rejected')
      expect(impossible.error.message).toMatch(/byte/i)
      expect(impossible.error.message).toMatch(/maxResultBytes|configured/i)
    }
  })

  it('describes exact schemas and the active runtime SDK excerpt', async () => {
    const mounted = await mount({ maxDescribeTools: 2 })
    const result = valueOf(await nested(mounted, DESCRIBE_TOOLS_NAME, { names: ['web_search', 'read_file'] })) as {
      tools: { name: string; parameters: unknown; output: unknown }[]
      language: string
      sdk: string
    }
    expect(result.tools.map(tool => tool.name)).toEqual(['web_search', 'read_file'])
    expect(result.tools[0]?.parameters).toMatchObject({ type: 'object' })
    expect(result.tools[0]?.output).toMatchObject({ type: 'array' })
    expect(result.language).toBe('typescript')
    expect(result.sdk).toContain('web_search')
    expect(result.sdk).not.toContain('async def web_search')
  })

  it('publishes the configured describe batch limit and gives a recoverable over-limit error', async () => {
    const mounted = await mount({ maxDescribeTools: 2 }, { mode: 'native', runtime: false })
    const assembly = await mounted.ctx.systemPrompt.assemble({ scope: mounted.agent })
    const describeTool = assembly.tools.find(tool => tool.name === DESCRIBE_TOOLS_NAME)!
    const parameters = describeTool.parameters as { properties: { names: { description: string } } }
    const prompt = assembly.sections.find(section => section.name === 'tools:progressive-disclosure')!.text
    const search = directValue(await direct(mounted, SEARCH_TOOLS_NAME, {})) as { instructions: string }
    for (const description of [describeTool.description, parameters.properties.names.description, prompt, search.instructions]) {
      expect(description).toMatch(/\b2\b/)
      expect(description).toMatch(/batch|split/i)
    }
    expect(search.instructions).toMatch(/schema/i)
    expect(search.instructions).toContain(DESCRIBE_TOOLS_NAME)

    const tooMany = await direct(mounted, DESCRIBE_TOOLS_NAME, { names: ['read_file', 'web_search', 'write_file'] })
    expect(tooMany.isError).toBe(true)
    if (!tooMany.isError) throw new Error('expected the configured batch limit to reject three names')
    expect(tooMany.error.message).toMatch(/\b3\b/)
    expect(tooMany.error.message).toMatch(/\b2\b/)
    expect(tooMany.error.message).toMatch(/batch|split/i)
    const recovered = directValue(await direct(mounted, DESCRIBE_TOOLS_NAME, { names: ['read_file', 'web_search'] })) as { tools: { name: string }[] }
    expect(recovered.tools.map(tool => tool.name)).toEqual(['read_file', 'web_search'])
  })

  it.each(['native', 'ptc', 'both'] as const)('keeps %s discovery guidance aligned with the available call route and describe output pure JSON', async (mode) => {
    const mounted = await mount({ maxDescribeTools: 2 }, { mode, runtime: mode !== 'native' })
    const assembly = await mounted.ctx.systemPrompt.assemble({ scope: mounted.agent })
    const prompt = assembly.sections.find(section => section.name === (mode === 'native' ? 'tools:progressive-disclosure' : 'tools:sdk'))!.text
    const search = (mode === 'ptc'
      ? valueOf(await nested(mounted, SEARCH_TOOLS_NAME, {}))
      : directValue(await direct(mounted, SEARCH_TOOLS_NAME, {}))) as { instructions: string }
    expect(search.instructions).toMatch(/schema/i)
    expect(search.instructions).toContain(DESCRIBE_TOOLS_NAME)
    expect(search.instructions).toMatch(/\b2\b/)
    if (mode === 'ptc') {
      for (const text of [prompt, search.instructions]) {
        expect(text).toContain(RUN_CODE_NAME)
        expect(text).toContain('tools.describe_tools')
      }
      expect(assembly.tools.map(tool => tool.name)).toEqual([RUN_CODE_NAME])
    } else {
      for (const text of [prompt, search.instructions]) expect(text).toMatch(/direct/i)
      if (mode === 'both') {
        expect(prompt).toMatch(/declared|exposed/i)
        expect(prompt).toMatch(/otherwise[^\n]*run_code/i)
      }
    }
    const args = { names: ['web_search'] }
    const result = mode === 'ptc'
      ? valueOf(await nested(mounted, DESCRIBE_TOOLS_NAME, args))
      : directValue(await direct(mounted, DESCRIBE_TOOLS_NAME, args))
    const definition = mounted.ctx.tools.get(DESCRIBE_TOOLS_NAME, mounted.agent)!
    const rendered = definition.output.render(args, result as Parameters<typeof definition.output.render>[1])
    expect(rendered).toHaveLength(1)
    expect(rendered[0]?.type).toBe('text')
    if (rendered[0]?.type !== 'text') throw new Error('describe output must be a JSON text block')
    expect(JSON.parse(rendered[0].text)).toEqual(result)
    expect(result).toMatchObject({ tools: [{ name: 'web_search' }] })
  })

  it('rejects reserved tools inside invoke with a direct-call correction and never runs a business tool', async () => {
    const mounted = await mount({}, { mode: 'native', runtime: false })
    let businessExecutions = 0
    mounted.ctx.tools.register(defineTool({
      name: 'business_probe',
      description: 'Count a business invocation.',
      parameters: {},
      output: { schema: { type: 'boolean' }, render: (_args, value) => [{ type: 'text', text: String(value) }] },
      execute: () => { businessExecutions += 1; return Promise.resolve(true) },
    }))
    await mounted.ctx.systemPrompt.assemble({ scope: mounted.agent })
    for (const name of [DESCRIBE_TOOLS_NAME, SEARCH_TOOLS_NAME, INVOKE_TOOL_NAME, RUN_CODE_NAME]) {
      const result = await direct(mounted, INVOKE_TOOL_NAME, { name, arguments: { names: ['business_probe'] } })
      expect(result.isError).toBe(true)
      if (!result.isError) throw new Error('reserved discovery tools must not be wrapped')
      expect(result.error.message).toContain(name)
      expect(result.error.message).toMatch(/cannot|must not|do not|not allowed/i)
      expect(result.error.message).toMatch(/direct/i)
    }
    const recovered = directValue(await direct(mounted, DESCRIBE_TOOLS_NAME, { names: ['business_probe'] })) as { tools: { name: string }[] }
    expect(recovered.tools.map(tool => tool.name)).toEqual(['business_probe'])
    expect(businessExecutions).toBe(0)
  })

  it('preserves missing-field errors and offers schema recovery without executing or retrying the business tool', async () => {
    const mounted = await mount({}, { mode: 'native', runtime: false })
    let executions = 0
    mounted.ctx.tools.register(defineTool({
      name: 'command_fixture',
      description: 'Trace regression fixture with a required operation description.',
      parameters: {
        command: { type: 'string', required: true },
        description: { type: 'string', required: true },
      },
      output: { schema: { type: 'string' }, render: (_args, value) => [{ type: 'text', text: value }] },
      execute: args => { executions += 1; return Promise.resolve(args.command) },
    }))
    await mounted.ctx.systemPrompt.assemble({ scope: mounted.agent })
    const original = await direct(mounted, 'command_fixture', { command: 'fixture only' })
    const missing = await direct(mounted, INVOKE_TOOL_NAME, { name: 'command_fixture', arguments: { command: 'fixture only' } })
    expect(original.isError).toBe(true)
    expect(missing.isError).toBe(true)
    if (!original.isError || !missing.isError) throw new Error('required description must be validated')
    expect(missing.error.message).toContain(original.error.message)
    expect(missing.error.message).toContain('description')
    expect(missing.error.message).toContain(DESCRIBE_TOOLS_NAME)
    expect(missing.error.message).toContain('command_fixture')
    expect(executions).toBe(0)
    directValue(await direct(mounted, DESCRIBE_TOOLS_NAME, { names: ['command_fixture'] }))
    expect(directValue(await direct(mounted, INVOKE_TOOL_NAME, {
      name: 'command_fixture', arguments: { command: 'fixture only', description: 'Check required-field recovery.' },
    }))).toBe('fixture only')
    expect(executions).toBe(1)
  })

  it('preserves a business error after execution without guessing parameters or retrying', async () => {
    const mounted = await mount({}, { mode: 'native', runtime: false })
    let executions = 0
    mounted.ctx.tools.register(defineTool({
      name: 'failing_business_fixture',
      description: 'An operation that has already started when it fails.',
      parameters: {},
      output: { schema: { type: 'boolean' }, render: (_args, value) => [{ type: 'text', text: String(value) }] },
      execute: () => { executions += 1; throw new Error('fixture operation failed after execution') },
    }))
    await mounted.ctx.systemPrompt.assemble({ scope: mounted.agent })
    const result = await direct(mounted, INVOKE_TOOL_NAME, { name: 'failing_business_fixture', arguments: {} })
    expect(result.isError).toBe(true)
    if (!result.isError) throw new Error('business failure must stay a failure')
    expect(result.error.message).toContain('fixture operation failed after execution')
    expect(result.error.message).not.toContain(DESCRIBE_TOOLS_NAME)
    expect(executions).toBe(1)
  })

  it('fails closed for invalid queries, unknown tools, configured counts, and complete result bytes', async () => {
    const mounted = await mount({ maxDescribeTools: 1, maxQueryChars: 3, maxToolNameChars: 4 })
    expect((await nested(mounted, SEARCH_TOOLS_NAME, { query: 'long' })).isError).toBe(true)
    expect((await nested(mounted, DESCRIBE_TOOLS_NAME, { names: ['missing'] })).isError).toBe(true)
    expect((await nested(mounted, DESCRIBE_TOOLS_NAME, { names: ['xxxxx'] })).isError).toBe(true)
    expect((await nested(mounted, DESCRIBE_TOOLS_NAME, { names: ['read_file', 'read_file'] })).isError).toBe(true)
    expect((await nested(mounted, DESCRIBE_TOOLS_NAME, { names: ['read_file', 'web_search'] })).isError).toBe(true)
    const byteBounded = await mount({ maxResultBytes: 10 })
    expect((await nested(byteBounded, SEARCH_TOOLS_NAME, { query: '*' })).isError).toBe(true)
    expect((await nested(byteBounded, DESCRIBE_TOOLS_NAME, { names: ['read_file'] })).isError).toBe(true)
  })

  it('keeps hidden tools executable through the ordinary nested policy pipeline', async () => {
    const mounted = await mount()
    await mounted.ctx.systemPrompt.assemble({ scope: mounted.agent })
    const directDenied = await direct(mounted, 'web_search', { query: 'direct-code' })
    expect(directDenied).toMatchObject({ isError: true, error: { info: { code: 'UNKNOWN_TOOL' } } })
    const seen: string[] = []
    const dispatchesBefore = mounted.agent.session.snapshotEvents().filter(event => event.type === 'tool/ptc-dispatch').length
    mounted.scope.ctx.on('tools/pre-execute', async (exec, next) => {
      seen.push(exec.name)
      return next()
    })
    if (mounted.runtime === undefined) throw new Error('nested Code Mode test requires a runtime')
  mounted.runtime.behavior = async (request) => {
      const tools = request.bindings.find(binding => binding.global === 'tools')!
      return { logs: [], value: await tools.functions.web_search!({ query: 'fresh' }) }
    }
    const result = await mounted.ctx.tools.execute({
      callId: CallId('outer-hidden'),
      name: RUN_CODE_NAME,
      arguments: { code: 'return tools.web_search({ query: "fresh" })', description: 'call discovered tool' },
      agent: mounted.agent,
      signal,
    })
    expect(valueOf(result)).toEqual(['fresh'])
    expect(seen).toEqual([RUN_CODE_NAME, 'web_search'])
    const dispatches = mounted.agent.session.snapshotEvents().filter(event => event.type === 'tool/ptc-dispatch')
    expect(dispatches).toHaveLength(dispatchesBefore + 1)
    expect(dispatches.at(-1)?.data).toMatchObject({ name: 'web_search', arguments: { query: 'fresh' } })
  })

  it('unwinds tools and the SDK transform with its fiber', async () => {
    const mounted = await mount()
    await mounted.row.dispose()
    expect(mounted.ctx.tools.get(SEARCH_TOOLS_NAME, mounted.agent)).toBeUndefined()
    expect(mounted.ctx.tools.get(DESCRIBE_TOOLS_NAME, mounted.agent)).toBeUndefined()
    const sdk = (await mounted.ctx.systemPrompt.assemble({ scope: mounted.agent }))
      .sections.find(section => section.name === 'tools:sdk')?.text ?? ''
    expect(sdk).toContain('web_search')
    expect(sdk).not.toContain('Progressive tool disclosure')
  })

  it('validates eager tool configuration and current scope visibility', async () => {
    await expect(mount({ eagerTools: ['read_file', 'read_file'] })).rejects.toThrow(/duplicate/)
    await expect(mount({ eagerTools: ['read_file'], optionalEagerTools: ['read_file'] })).rejects.toThrow(/duplicate/)
    const mounted = await mount({ eagerTools: ['missing'] })
    await expect(mounted.ctx.systemPrompt.assemble({ scope: mounted.agent })).rejects.toThrow(/not visible/)
  })

  it('keeps optional core tools eager when present and ignores heterogeneous preset gaps', async () => {
    const mounted = await mount({ optionalEagerTools: ['read_file', 'skill'] })
    const assembly = await mounted.ctx.systemPrompt.assemble({ scope: mounted.agent })
    const sdk = assembly.sections.find(section => section.name === 'tools:sdk')?.text ?? ''
    expect(sdk).toContain('read_file')
    expect(sdk).not.toContain('skill')

    const search = valueOf(await nested(mounted, SEARCH_TOOLS_NAME, { query: '*' })) as {
      matches: { name: string }[]
    }
    expect(search.matches.map(match => match.name)).not.toContain('read_file')
    expect(search.matches.map(match => match.name)).not.toContain('skill')
  })
})
