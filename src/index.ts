/**
 * Direct-first progressive tool disclosure for Native, Code, and Both modes:
 * keep the model-visible prefix stable while scoped ToolRuntime stays live.
 * @module dsh-progressive-tools
 */

import { createHash, randomUUID } from 'node:crypto'
import type { Context } from '@deepseek-ai/cordis'
import z from '@deepseek-ai/schemastery'
import type {} from '@deepseek-ai/dsh-ptc-runtime'
import type { ScopeKey } from '@deepseek-ai/dsh-scope'
import type { PromptAssembly } from '@deepseek-ai/dsh-system-prompt'
import {
  RUN_CODE_NAME,
  defineTool,
  renderToolsSdk,
  renderToolsSdkPy,
} from '@deepseek-ai/dsh-tools'
import type { JsonSchemaNode, ToolDefinition } from '@deepseek-ai/dsh-tools'
import type { JsonValue } from '@deepseek-ai/dsh-util-values'
import type { ToolSchema } from '@deepseek-ai/dsh-llm'
import { installNativeDeferredBridge } from './native-deferred.ts'
import { createInvokeResultForwarder } from './invoke-result.ts'

/** Stable model-facing name of the catalog search tool. */
export const SEARCH_TOOLS_NAME = 'search_tools'
/** Stable model-facing name of the exact-schema lookup tool. */
export const DESCRIBE_TOOLS_NAME = 'describe_tools'
/** Stable fallback transport declared only to non-deferred provider APIs. */
export const INVOKE_TOOL_NAME = 'invoke_tool'

const DISCOVERY_NAMES = new Set([RUN_CODE_NAME, SEARCH_TOOLS_NAME, DESCRIBE_TOOLS_NAME, INVOKE_TOOL_NAME])

/** Plugin config: every catalog bound and eager declaration is deployment-owned. */
export interface Config {
  /** Stable non-discovery tools declared eagerly on the projected model surface. */
  eagerTools?: string[]
  /** Eager tools declared only in scopes where they already exist at assembly time. */
  optionalEagerTools?: string[]
  /** Maximum catalog entries or ranked matches in any search page. */
  maxSearchResults?: number
  /** Maximum exact tool definitions one describe call may return. */
  maxDescribeTools?: number
  /** Maximum characters copied from one tool description into search results. */
  maxSummaryChars?: number
  /** Maximum characters accepted in one search query. */
  maxQueryChars?: number
  /** Maximum characters accepted in one exact tool name. */
  maxToolNameChars?: number
  /** Maximum UTF-8 bytes in one complete search or exact-schema describe result. */
  maxResultBytes?: number
}

const DEFAULTS = {
  eagerTools: [] as string[],
  optionalEagerTools: [] as string[],
  maxSearchResults: 10,
  maxDescribeTools: 5,
  maxSummaryChars: 240,
  maxQueryChars: 500,
  maxToolNameChars: 200,
  maxResultBytes: 1_048_576,
} as const

/** Validated Loader schema for Config. */
export const Config: z<Config> = z.object({
  eagerTools: z.array(z.string()).default([]),
  optionalEagerTools: z.array(z.string()).default([]),
  maxSearchResults: z.number().step(1).min(1).max(Number.MAX_SAFE_INTEGER).default(DEFAULTS.maxSearchResults),
  maxDescribeTools: z.number().step(1).min(1).max(Number.MAX_SAFE_INTEGER).default(DEFAULTS.maxDescribeTools),
  maxSummaryChars: z.number().step(1).min(1).max(Number.MAX_SAFE_INTEGER).default(DEFAULTS.maxSummaryChars),
  maxQueryChars: z.number().step(1).min(1).max(Number.MAX_SAFE_INTEGER).default(DEFAULTS.maxQueryChars),
  maxToolNameChars: z.number().step(1).min(1).max(Number.MAX_SAFE_INTEGER).default(DEFAULTS.maxToolNameChars),
  maxResultBytes: z.number().step(1).min(1).max(Number.MAX_SAFE_INTEGER).default(DEFAULTS.maxResultBytes),
})

/** Cordis plugin name. */
export const name = 'agent-progressive-tools'
/** Always-required services; Code runtime is resolved only for Code/Both assembly. */
export const inject = ['tools', 'systemPrompt', 'llm']

interface ResolvedConfig {
  eagerTools: string[]
  optionalEagerTools: string[]
  maxSearchResults: number
  maxDescribeTools: number
  maxSummaryChars: number
  maxQueryChars: number
  maxToolNameChars: number
  maxResultBytes: number
}

interface CatalogTool extends ToolSchema {
  parameters: Record<string, unknown>
  output: JsonSchemaNode
}

type PresentationMode = 'native' | 'code' | 'both'

interface SearchMatch {
  name: string
  description: string
  score: number
}

/** Resolve defaults for direct programmatic callers as well as the Loader. */
function resolveConfig(config: Config): ResolvedConfig {
  const resolved: ResolvedConfig = {
    eagerTools: [...config.eagerTools ?? DEFAULTS.eagerTools],
    optionalEagerTools: [...config.optionalEagerTools ?? DEFAULTS.optionalEagerTools],
    maxSearchResults: config.maxSearchResults ?? DEFAULTS.maxSearchResults,
    maxDescribeTools: config.maxDescribeTools ?? DEFAULTS.maxDescribeTools,
    maxSummaryChars: config.maxSummaryChars ?? DEFAULTS.maxSummaryChars,
    maxQueryChars: config.maxQueryChars ?? DEFAULTS.maxQueryChars,
    maxToolNameChars: config.maxToolNameChars ?? DEFAULTS.maxToolNameChars,
    maxResultBytes: config.maxResultBytes ?? DEFAULTS.maxResultBytes,
  }
  for (const [key, value] of Object.entries(resolved)) {
    if (key === 'eagerTools' || key === 'optionalEagerTools') continue
    if (!Number.isSafeInteger(value) || (value as number) < 1) {
      throw new Error(`dsh-progressive-tools: ${key} must be a positive safe integer`)
    }
  }
  const configuredEager = [...resolved.eagerTools, ...resolved.optionalEagerTools]
  const duplicate = configuredEager.find((tool, index) => configuredEager.indexOf(tool) !== index)
  if (duplicate !== undefined) {
    throw new Error('dsh-progressive-tools: eager tool configuration contains duplicate ' + JSON.stringify(duplicate))
  }
  for (const eager of configuredEager) {
    if (eager.length === 0) throw new Error('dsh-progressive-tools: eager tool configuration cannot contain an empty name')
    if (DISCOVERY_NAMES.has(eager)) {
      throw new Error('dsh-progressive-tools: eagerTools cannot name reserved disclosure infrastructure ' + JSON.stringify(eager))
    }
  }
  return resolved
}

/** One scope's executable catalog, projected from ToolRuntime's authoritative view. */
function catalog(ctx: Context, scope: ScopeKey | undefined, omitted: ReadonlySet<string>): CatalogTool[] {
  const result: CatalogTool[] = []
  for (const schema of ctx.tools.schemas(scope)) {
    if (omitted.has(schema.name)) continue
    const definition = ctx.tools.get(schema.name, scope)
    if (definition === undefined) continue
    result.push({
      name: schema.name,
      description: schema.description,
      parameters: structuredClone(schema.parameters),
      output: structuredClone(definition.output.schema),
    })
  }
  return result.sort((left, right) => left.name.localeCompare(right.name, 'en'))
}

/** Character-safe summary bound for model-facing search results. */
function graphemes(text: string): string[] {
  return Array.from(
    new Intl.Segmenter('en', { granularity: 'grapheme' }).segment(text),
    part => part.segment,
  )
}

/** Grapheme-safe summary bound for model-facing search results. */
function summarize(text: string, maxChars: number): string {
  const characters = graphemes(text)
  return characters.length <= maxChars ? text : characters.slice(0, maxChars).join('') + '…'
}

/** Normalize prose and identifiers into one deterministic lexical surface. */
function searchableText(text: string): string {
  return text
    .normalize('NFKC')
    .replace(/([\p{Ll}\d])(\p{Lu})/gu, '$1 $2')
    .toLocaleLowerCase('en-US')
}

/** Extract useful query/index terms without making stop words hard requirements. */
function lexicalTerms(text: string): string[] {
  return [...new Set(searchableText(text).split(/[^\p{L}\p{N}]+/u).filter(term => term.length > 1))]
}

/** Small deterministic English inflection expansion, not a semantic synonym table. */
function termForms(term: string): string[] {
  const forms = new Set([term])
  if (/^[a-z]+$/u.test(term)) {
    if (term.length > 4 && term.endsWith('ies')) forms.add(term.slice(0, -3) + 'y')
    if (term.length > 3 && term.endsWith('es')) forms.add(term.slice(0, -2))
    if (term.length > 3 && term.endsWith('s')) forms.add(term.slice(0, -1))
  }
  return [...forms]
}

/** Deterministic relaxed lexical relevance; any useful term may produce a candidate. */
function relevance(tool: CatalogTool, query: string): number {
  if (query === '*') return 1
  const terms = lexicalTerms(query)
  if (terms.length === 0) return 0
  const name = searchableText(tool.name)
  const description = searchableText(tool.description)
  const schema = searchableText(JSON.stringify(tool.parameters))
  const nameTerms = new Set(lexicalTerms(name))
  const descriptionTerms = new Set(lexicalTerms(description))
  const schemaTerms = new Set(lexicalTerms(schema))
  let score = name === query ? 1_000 : name.startsWith(query) ? 500 : name.includes(query) ? 250 : 0
  let matchedTerms = 0
  for (const term of terms) {
    const forms = termForms(term)
    const exactName = forms.some(form => nameTerms.has(form))
    const partialName = !exactName && forms.some(form => form.length > 2 && name.includes(form))
    const exactDescription = forms.some(form => descriptionTerms.has(form))
    const partialDescription = !exactDescription && forms.some(form => form.length > 2 && description.includes(form))
    const exactSchema = forms.some(form => schemaTerms.has(form))
    const partialSchema = !exactSchema && forms.some(form => form.length > 2 && schema.includes(form))
    if (exactName) score += 100
    else if (partialName) score += 60
    if (exactDescription) score += 30
    else if (partialDescription) score += 15
    if (exactSchema) score += 8
    else if (partialSchema) score += 3
    if (exactName || partialName || exactDescription || partialDescription || exactSchema || partialSchema) {
      matchedTerms += 1
    }
  }
  return matchedTerms === 0 ? 0 : score + Math.round(100 * matchedTerms / terms.length)
}

/** Enforce the configured complete rendered-result byte bound. */
function boundedResult<T>(value: T, maxBytes: number, toolName: string): T {
  const bytes = Buffer.byteLength(JSON.stringify(value, null, 2), 'utf8')
  if (bytes > maxBytes) {
    throw new Error(`${toolName} result is ${String(bytes)} UTF-8 bytes, exceeding the configured ${String(maxBytes)}-byte limit; request fewer or narrower tools`)
  }
  return value
}

/** Validate and normalize one model-written search query; blank means catalog listing. */
function queryText(query: string | undefined, maxChars: number): string {
  const normalized = query?.trim() ?? ''
  if (graphemes(normalized).length > maxChars) {
    throw new Error(`search_tools query exceeds the configured ${String(maxChars)}-character limit`)
  }
  return normalized.length === 0 ? '*' : searchableText(normalized)
}

/** SDK schema shape consumed by both first-party renderers. */
function sdkSchema(definition: ToolDefinition): CatalogTool {
  return {
    name: definition.name,
    description: definition.description,
    parameters: definition.parameters,
    output: definition.output.schema,
  }
}

/** Render the runtime's language while retaining the registry-owned SDK contract. */
function renderSdk(ctx: Context, schemas: CatalogTool[]): { language: string; sdk: string } {
  const runtime = ctx.get('ptcRuntime')
  if (runtime === undefined) {
    throw new Error('dsh-progressive-tools: Code or Both presentation requires ctx.ptcRuntime')
  }
  switch (runtime.language) {
    case 'typescript': return { language: runtime.language, sdk: renderToolsSdk(schemas) }
    case 'python': return { language: runtime.language, sdk: renderToolsSdkPy(schemas) }
    default: {
      throw new Error('dsh-progressive-tools: unsupported code runtime language '
        + JSON.stringify(runtime.language))
    }
  }
}

const DISCOVERY_SECTION = 'tools:progressive-disclosure'
const SCHEMA_RECOVERY = 'After context compaction, a missing disclosure result, or a schema/scope change, describe the needed tool again if its current native declaration is missing.'

function discoveryRoute(mode: PresentationMode): string {
  return mode === 'code'
    ? 'Use tools.search_tools and tools.describe_tools inside run_code; print or return their results before using the schema in a later run_code.'
    : mode === 'native'
      ? 'Call search_tools and describe_tools directly, never through invoke_tool.'
      : 'Call search_tools and describe_tools directly or through the tools SDK inside run_code.'
}

function describeGuidance(mode: PresentationMode, maxDescribeTools: number): string {
  return `Search results are names and summaries, not input schemas. If the exact schema is missing from the current context, describe 1 to ${String(maxDescribeTools)} exact tool names per call; split larger requests into separate batches. ${discoveryRoute(mode)} ${SCHEMA_RECOVERY}`
}

function discoveryInstructions(mode: PresentationMode, maxDescribeTools: number): string {
  const invocation = mode === 'code'
    ? 'In a later run_code call the returned exact name as tools[exactName](arguments) using the returned SDK.'
    : mode === 'native'
      ? 'Use an ordinary tool call for a business tool only when its native schema is declared; otherwise use the declared invoke_tool with the exact business name and arguments.'
      : 'Use an ordinary tool call for a business tool only when its native schema is declared; otherwise use run_code and the returned SDK.'
  return [
    '## Progressive tool disclosure',
    '',
    'Search when the relevant exact tool names are unknown. Use search_tools({}) or search_tools({ query: "*" }) to browse the lightweight catalog in bounded pages. Pass next_cursor as cursor with the same query to continue. A text query ranks matching tools and returns an empty result when nothing matches; try other words or browse with *.',
    describeGuidance(mode, maxDescribeTools),
    'Request only the tools needed for the next action. Reuse complete schemas already in context; tools whose schemas are already declared do not need discovery. Refresh discovery when the tool scope changes or a name becomes unavailable.',
    'describe_tools returns exact input and output schemas; in Code or Both mode it also returns the active-runtime SDK excerpt.',
    invocation,
    'invoke_tool forwards business tools only. Never wrap search_tools, describe_tools, invoke_tool, or run_code with invoke_tool.',
    '',
    'Do not invent tool names or arguments. Follow all required fields in the returned schema, including descriptive fields. An unavailable, restricted, or removed tool remains subject to the current ToolRuntime checks.',
    'Discovery changes presentation only: permission, approval, guards, scheduling, and auditing remain authoritative at execution time.',
  ].join('\n')
}

/** Stabilize the model-visible wire surface for Native, Code, and Both modes. */
function compactAssembly(
  ctx: Context,
  assembly: PromptAssembly,
  scope: ScopeKey | undefined,
  eagerTools: readonly string[],
  optionalEagerTools: readonly string[],
  discoveryDefinitions: readonly ToolDefinition[],
  invokeDefinition: ToolDefinition,
  maxDescribeTools: number,
  recordMode: (scope: ScopeKey | undefined, mode: PresentationMode) => void,
): PromptAssembly {
  const sdkIndex = assembly.sections.findIndex(section => section.name === 'tools:sdk' && section.text.trim().length > 0)
  const hasSdk = sdkIndex !== -1
  const hasRunCode = assembly.tools.some(tool => tool.name === RUN_CODE_NAME)
  const mode: PresentationMode = hasSdk
    ? assembly.tools.some(tool => tool.name !== RUN_CODE_NAME) ? 'both' : 'code'
    : 'native'
  if (mode !== 'native' && !hasRunCode) {
    throw new Error('dsh-progressive-tools: Code presentation SDK exists without the run_code wire transport')
  }
  recordMode(scope, mode)

  const known = ctx.tools.schemas(scope).map(tool => tool.name)
  const schemas = discoveryDefinitions.map((expected) => {
    const current = ctx.tools.get(expected.name, scope)
    if (current !== expected) {
      throw new Error(`dsh-progressive-tools: ${expected.name} is unavailable or shadowed in this scope`)
    }
    return sdkSchema(current)
  })
  if (mode === 'native') {
    const currentInvoke = ctx.tools.get(invokeDefinition.name, scope)
    if (currentInvoke !== invokeDefinition) {
      throw new Error(`dsh-progressive-tools: ${invokeDefinition.name} is unavailable or shadowed in this scope`)
    }
  }
  const presentEagerTools = [
    ...eagerTools,
    ...optionalEagerTools.filter(name => ctx.tools.get(name, scope) !== undefined),
  ]
  for (const eagerName of eagerTools) {
    const definition = ctx.tools.get(eagerName, scope)
    if (definition === undefined || eagerName === RUN_CODE_NAME) {
      throw new Error('dsh-progressive-tools: eager tool ' + JSON.stringify(eagerName)
        + ' is not visible in this scope; visible tools: ' + (known.sort().join(', ') || '(none)'))
    }
  }
  for (const eagerName of presentEagerTools) {
    const definition = ctx.tools.get(eagerName, scope)
    if (definition !== undefined) schemas.push(sdkSchema(definition))
  }

  const directNames = new Set<string>()
  if (mode !== 'code') {
    for (const definition of discoveryDefinitions) directNames.add(definition.name)
    for (const eagerName of presentEagerTools) directNames.add(eagerName)
  }
  if (mode === 'native') directNames.add(INVOKE_TOOL_NAME)
  if (mode !== 'native') directNames.add(RUN_CODE_NAME)
  const tools = assembly.tools.filter(tool => directNames.has(tool.name))

  const instructions = discoveryInstructions(mode, maxDescribeTools)
  let sections = assembly.sections.filter(section => section.name !== DISCOVERY_SECTION)
  if (mode === 'native') {
    const discoverySection = { name: DISCOVERY_SECTION, order: ctx.systemPrompt.getSectionOrder('TOOLS_SDK'), text: instructions }
    sections = [...sections, discoverySection]
  } else {
    const rendered = renderSdk(ctx, schemas)
    sections = sections.map((section, sectionIndex) => sectionIndex === sdkIndex
      ? { ...section, text: instructions + '\n\n' + rendered.sdk }
      : section)
  }
  return { ...assembly, sections, tools }
}

/** Register discovery tools and the all-mode stable presentation projection. */
export function apply(ctx: Context, config: Config): void {
  const resolved = resolveConfig(config)
  const omitted = new Set([...DISCOVERY_NAMES, ...resolved.eagerTools, ...resolved.optionalEagerTools])
  const presentationModes = new WeakMap<object, PresentationMode>()
  const modeFor = (agent: object | undefined, nested: boolean): PresentationMode =>
    agent === undefined ? nested ? 'code' : 'native' : presentationModes.get(agent) ?? (nested ? 'code' : 'native')

  // Cursors are bound to this plugin instance, scope, query, and exact catalog generation.
  // They are pagination hints only; ToolRuntime remains the authorization boundary.
  const cursorSalt = randomUUID()
  const searchScopes = new WeakMap<object, number>()
  let nextSearchScope = 1
  const searchFingerprint = (scope: object | undefined, query: string, tools: CatalogTool[]): string => {
    let scopeId = scope === undefined ? 0 : searchScopes.get(scope)
    if (scopeId === undefined && scope !== undefined) {
      scopeId = nextSearchScope++
      searchScopes.set(scope, scopeId)
    }
    return createHash('sha256').update(JSON.stringify([cursorSalt, scopeId, query, tools])).digest('hex')
  }

  const searchTool = defineTool({
    name: SEARCH_TOOLS_NAME,
    description: 'Find available deferred business tools by name and summary. Results are not input schemas: use describe_tools when the exact schema is missing from the current context, rather than guessing arguments.',
    parameters: {
      query: { type: 'string', description: 'Optional capability words ranked independently (OR), not all required; omit or use * to browse the lightweight catalog in bounded pages. Reuse the same query with a cursor.' },
      limit: { type: 'integer', description: 'Optional page size; every page is capped by plugin count and byte limits.' },
      cursor: { type: 'string', description: 'Opaque next_cursor from the preceding page with the same query. If stale or invalid, restart without a cursor.' },
    },
    output: {
      schema: {
        type: 'object',
        additionalProperties: false,
        properties: {
          total: { type: 'integer', required: true },
          truncated: { type: 'boolean', required: true },
          next_cursor: { type: 'string' },
          instructions: { type: 'string', required: true },
          matches: {
            type: 'array',
            required: true,
            items: {
              type: 'object',
              additionalProperties: false,
              properties: {
                name: { type: 'string', required: true },
                description: { type: 'string', required: true },
              },
            },
          },
        },
      },
      render: (_args, value) => [{ type: 'text', text: JSON.stringify(value, null, 2) }],
    },
    isConcurrencySafe: () => true,
    execute(args, exec) {
      const query = queryText(args.query, resolved.maxQueryChars)
      if (args.limit !== undefined && (!Number.isSafeInteger(args.limit) || args.limit < 1)) {
        throw new Error('search_tools limit must be a positive safe integer')
      }
      const tools = catalog(ctx, exec.agent, omitted)
      const matches: SearchMatch[] = tools
        .map(tool => ({
          name: tool.name,
          description: summarize(tool.description, resolved.maxSummaryChars),
          score: relevance(tool, query),
        }))
        .filter(match => match.score > 0)
        .sort((left, right) => right.score - left.score || left.name.localeCompare(right.name, 'en'))
      const fingerprint = searchFingerprint(exec.agent, query, tools)
      let offset = 0
      if (args.cursor !== undefined) {
        const parsed = args.cursor.length <= 96 ? /^1\.([0-9a-z]+)\.([a-f0-9]{64})$/u.exec(args.cursor) : null
        offset = parsed === null ? Number.NaN : Number.parseInt(parsed[1]!, 36)
        if (parsed === null || parsed[2] !== fingerprint || !Number.isSafeInteger(offset)
          || offset < 1 || offset >= matches.length || offset.toString(36) !== parsed[1]) {
          throw new Error('search_tools cursor is invalid or stale for this query and current tool scope; restart the search without cursor')
        }
      }
      const limit = Math.min(args.limit ?? resolved.maxSearchResults, resolved.maxSearchResults, matches.length - offset)
      const instructions = [
        ...matches.length === 0 ? ['No tools matched. Try other capability words or use query "*" to browse the catalog.'] : [],
        'Pass next_cursor as cursor with the same query for the next page; restart without cursor if the catalog changes.',
        describeGuidance(modeFor(exec.agent, exec.parent !== undefined), resolved.maxDescribeTools),
      ].join(' ')
      // Try complete prefixes, including cursor/instructions overhead. Never emit an
      // empty continuing page or truncate an individual name/schema to fit a budget.
      for (let count = limit; count >= (matches.length === 0 ? 0 : 1); count -= 1) {
        const end = offset + count
        const result = {
          total: matches.length,
          truncated: end < matches.length,
          ...end < matches.length ? { next_cursor: `1.${end.toString(36)}.${fingerprint}` } : {},
          instructions,
          matches: matches.slice(offset, end).map(({ score: _score, ...match }) => match),
        }
        if (Buffer.byteLength(JSON.stringify(result, null, 2), 'utf8') <= resolved.maxResultBytes) {
          return Promise.resolve(result)
        }
      }
      throw new Error(`search_tools cannot fit ${matches.length === 0 ? 'the empty result' : 'one tool entry with pagination guidance'} within the configured ${String(resolved.maxResultBytes)}-byte limit; increase maxResultBytes or reduce maxSummaryChars`)
    },
    presentCall: args => ({ card: 'generic', title: 'Search tools', kind: 'read', rawInput: summarize(args.query?.trim() || '*', 100) }),
  })

  const describeTool = defineTool({
    name: DESCRIBE_TOOLS_NAME,
    description: `Return exact input/output schemas for 1 to ${String(resolved.maxDescribeTools)} deferred business-tool names per call; split larger requests into batches. Code/Both also returns the active-runtime SDK. Do not request discovery/control tools or tools whose schema is already declared. ${SCHEMA_RECOVERY}`,
    parameters: {
      names: { type: 'array', required: true, items: { type: 'string' }, description: `Between 1 and ${String(resolved.maxDescribeTools)} exact names from the search_tools catalog; split larger requests into separate calls.` },
    },
    output: {
      schema: {
        type: 'object',
        additionalProperties: false,
        properties: {
          tools: {
            type: 'array',
            required: true,
            items: {
              type: 'object',
              additionalProperties: false,
              properties: {
                name: { type: 'string', required: true },
                description: { type: 'string', required: true },
                parameters: { type: 'json', required: true },
                output: { type: 'json', required: true },
              },
            },
          },
          language: { type: 'string' },
          sdk: { type: 'string' },
        },
      },
      render: (_args, value) => [{ type: 'text', text: JSON.stringify(value, null, 2) }],
    },
    isConcurrencySafe: () => true,
    execute(args, exec) {
      if (args.names.length === 0) throw new Error('describe_tools names must not be empty')
      if (args.names.length > resolved.maxDescribeTools) {
        throw new Error(`describe_tools accepts at most ${String(resolved.maxDescribeTools)} names per call; received ${String(args.names.length)}. Split the names into separate batches of at most ${String(resolved.maxDescribeTools)}.`)
      }
      for (const toolName of args.names) {
        if (toolName.length === 0) throw new Error('describe_tools names cannot contain an empty name')
        if (graphemes(toolName).length > resolved.maxToolNameChars) {
          throw new Error(`describe_tools tool names cannot exceed ${String(resolved.maxToolNameChars)} characters`)
        }
      }
      const names = [...new Set(args.names)]
      const tools = catalog(ctx, exec.agent, omitted)
      const byName = new Map(tools.map(tool => [tool.name, tool]))
      const unknown = names.filter(toolName => !byName.has(toolName))
      if (unknown.length > 0) {
        throw new Error('describe_tools received unknown or unavailable tool'
          + (unknown.length === 1 ? '' : 's'))
      }
      const selected = names.map(toolName => byName.get(toolName) as CatalogTool)
      const result = {
        tools: selected.map(tool => ({
          name: tool.name,
          description: tool.description,
          parameters: structuredClone(tool.parameters) as unknown as JsonValue,
          output: structuredClone(tool.output) as unknown as JsonValue,
        })),
      }
      if (modeFor(exec.agent, exec.parent !== undefined) === 'native') {
        return Promise.resolve(boundedResult(result, resolved.maxResultBytes, DESCRIBE_TOOLS_NAME))
      }
      const rendered = renderSdk(ctx, selected)
      return Promise.resolve(boundedResult({
        ...result,
        language: rendered.language,
        sdk: rendered.sdk,
      }, resolved.maxResultBytes, DESCRIBE_TOOLS_NAME))
    },
    presentCall: args => ({
      card: 'generic',
      title: `Describe ${String(args.names.length)} tool${args.names.length === 1 ? '' : 's'}`,
      kind: 'read',
      rawInput: String(args.names.length) + ' requested name(s)',
    }),
  })

  const invokeResults = createInvokeResultForwarder()
  const invokeTool = defineTool({
    name: INVOKE_TOOL_NAME,
    description: 'Execute one deferred business tool using its exact name and complete input schema when its native schema is not declared. Never wrap search_tools, describe_tools, invoke_tool, or run_code. If the schema is missing from context, obtain it with describe_tools first.',
    parameters: {
      name: { type: 'string', required: true, description: 'Exact deferred business-tool name; discovery/control tools cannot be forwarded.' },
      arguments: { type: 'object', additionalProperties: true, required: true, description: 'Arguments matching the target tool\'s exact input schema, including every required field. Do not infer parameter names from a search summary.' },
    },
    output: {
      schema: { type: 'json' },
      render: invokeResults.render,
    },
    finalizeContent: invokeResults.finalizeContent,
    async execute(args, exec) {
      if (args.name.length === 0) throw new Error('invoke_tool name must not be empty')
      if (graphemes(args.name).length > resolved.maxToolNameChars) {
        throw new Error(`invoke_tool name exceeds the configured ${String(resolved.maxToolNameChars)}-character limit`)
      }
      if (DISCOVERY_NAMES.has(args.name)) {
        throw new Error(`invoke_tool cannot wrap reserved tool ${JSON.stringify(args.name)}. Call it directly through its declared interface. ${discoveryRoute(modeFor(exec.agent, exec.parent !== undefined))}`)
      }
      const available = new Set(catalog(ctx, exec.agent, omitted).map(tool => tool.name))
      if (!available.has(args.name)) {
        throw new Error(`invoke_tool received unknown or unavailable tool ${JSON.stringify(args.name)}`)
      }
      const result = await ctx.tools.execute({
        callId: `${String(exec.callId)}:invoke` as typeof exec.callId,
        rootCallId: exec.rootCallId,
        name: args.name,
        arguments: args.arguments,
        ...exec.agent === undefined ? {} : { agent: exec.agent },
        parent: exec.token,
        signal: exec.signal,
      })
      for (const context of result.additionalContexts ?? []) exec.deferContext(context)
      if (result.isError) {
        const recovery = result.error.info?.code === 'INVALID_ARGS'
          ? ` If the exact input schema is missing from context, request describe_tools for ${JSON.stringify(args.name)} and correct the arguments using all required fields. ${discoveryRoute(modeFor(exec.agent, exec.parent !== undefined))}`
          : ''
        throw new Error(result.error.message + recovery)
      }
      if (result.concludesTurn === true) exec.concludeTurn()
      return invokeResults.capture(exec, result)
    },
    presentCall: args => ({ card: 'generic', title: `Invoke ${args.name}`, kind: 'execute', rawInput: args.name }),
  })

  ctx.tools.register(searchTool)
  ctx.tools.register(describeTool)
  ctx.tools.register(invokeTool)
  const definitions = [searchTool, describeTool]
  installNativeDeferredBridge(ctx, {
    describe: DESCRIBE_TOOLS_NAME,
    invoke: INVOKE_TOOL_NAME,
    progressive: new Set([SEARCH_TOOLS_NAME, DESCRIBE_TOOLS_NAME, INVOKE_TOOL_NAME]),
  }, (options) => {
    // An explicit request identity is required; never substitute the host catalog.
    if (options.sessionId === undefined) return undefined
    const agent = ctx.get('agents')?.get(options.sessionId)
    return agent === undefined ? undefined : ctx.tools.schemas(agent)
  })
  // Prepend makes this listener the outer wrapper for listeners already present;
  // transforming after next() preserves every cooperative inner rewrite.
  ctx.on('system-prompt/assemble', async (_assembly, context, next) => {
    const assembly = await next()
    // A host-plane bundle mount sees agentless administrative assemblies too.
    // They have no presentation mode or execution scope to project.
    if (context.scope === undefined) return assembly
    return compactAssembly(ctx, assembly, context.scope, resolved.eagerTools, resolved.optionalEagerTools, definitions, invokeTool, resolved.maxDescribeTools, (scope, mode) => {
      if (scope !== undefined) presentationModes.set(scope, mode)
    })
  }, { prepend: true })
}
