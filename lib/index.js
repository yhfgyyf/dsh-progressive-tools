import z from "@deepseek-ai/schemastery";
import { RUN_CODE_NAME, defineTool, renderToolsSdk, renderToolsSdkPy } from "@deepseek-ai/dsh-tools";
import { CallId } from "@deepseek-ai/dsh-llm";
import { AsyncLocalStorage } from "node:async_hooks";
//#region src/native-deferred.ts
/**
* Plugin-owned bridge from durable describe_tools results to pi-ai's native
* transcript-position deferred-tool protocol.
*
* DSH intentionally freezes `llm/stream` requests, so this module does not
* rewrite them. It wraps the resolved pi-ai Models instance at its public
* `streamSimple(model, context, options)` boundary and uses AsyncLocalStorage
* to carry the read-only request's disclosures into that call.
*/
/** Exact native gates used by the pi-ai release DSH currently composes. */
function supportsDeferredTools(model) {
	if (model.api === "openai-responses" || model.api === "azure-openai-responses" || model.api === "openai-codex-responses") return model.compat?.["supportsToolSearch"] === true;
	if (model.api !== "anthropic-messages") return false;
	const explicit = model.compat?.["supportsToolReferences"];
	if (typeof explicit === "boolean") return explicit;
	if (model.provider !== "anthropic" || model.id?.includes("haiku") === true) return false;
	const version = model.id?.match(/^claude-(?:opus|sonnet|fable)-(\d+)(?:-(\d+))?(?:-|$)/u);
	if (version === void 0 || version === null) return false;
	const major = Number(version[1]);
	const minorText = version[2];
	const minor = minorText !== void 0 && minorText.length < 8 ? Number(minorText) : 0;
	return major > 4 || major === 4 && minor >= 5;
}
/** Flatten only textual presentation from one tool result. */
function resultText(content) {
	return content.map((block) => block.type === "text" ? block.text : block.type === "tool-result" ? resultText(block.content) : "").join("");
}
function isToolSchema(value) {
	if (typeof value !== "object" || value === null) return false;
	const record = value;
	return typeof record["name"] === "string" && record["name"].length > 0 && typeof record["description"] === "string" && typeof record["parameters"] === "object" && record["parameters"] !== null && !Array.isArray(record["parameters"]);
}
/** Recover exact disclosures from the durable describe_tools call/result pairs. */
function disclosureFrame(options, describeToolName, progressiveNames) {
	const callNames = /* @__PURE__ */ new Map();
	const loads = /* @__PURE__ */ new Map();
	for (const message of options.messages) {
		if (message.role === "assistant") {
			for (const block of message.content) if (block.type === "tool-call") callNames.set(String(block.id), block.name);
			continue;
		}
		for (const block of message.content) {
			if (block.type !== "tool-result" || block.isError === true) continue;
			const callId = String(block.toolCallId);
			if (callNames.get(callId) !== describeToolName) continue;
			try {
				const parsed = JSON.parse(resultText(block.content));
				if (typeof parsed !== "object" || parsed === null) continue;
				const tools = parsed["tools"];
				if (!Array.isArray(tools) || !tools.every(isToolSchema)) continue;
				loads.set(callId, tools.map((tool) => ({
					name: tool.name,
					description: tool.description,
					parameters: structuredClone(tool.parameters)
				})));
			} catch {}
		}
	}
	return {
		loads,
		progressiveSurface: options.tools?.some((tool) => progressiveNames.has(tool.name)) ?? false
	};
}
/** Add schemas at their result positions without mutating DSH or pi-ai input. */
function augmentContext(context, frame, invokeToolName) {
	const tools = /* @__PURE__ */ new Map();
	for (const tool of context.tools ?? []) if (tool.name !== invokeToolName) tools.set(tool.name, tool);
	for (const disclosed of frame.loads.values()) for (const tool of disclosed) tools.set(tool.name, tool);
	const messages = context.messages.map((message) => {
		if (message["role"] !== "toolResult" || typeof message["toolCallId"] !== "string") return message;
		const disclosed = frame.loads.get(message["toolCallId"]);
		return disclosed === void 0 ? message : {
			...message,
			addedToolNames: disclosed.map((tool) => tool.name)
		};
	});
	const { tools: _originalTools, ...rest } = context;
	return tools.size > 0 ? {
		...rest,
		messages,
		tools: [...tools.values()]
	} : {
		...rest,
		messages
	};
}
/** Keep AsyncLocalStorage active across lazy AsyncIterable consumption. */
function withinFrame(storage, frame, source, beforeNext) {
	return { [Symbol.asyncIterator]() {
		const iterator = storage.run(frame, () => source()[Symbol.asyncIterator]());
		return {
			next: (value) => storage.run(frame, () => {
				beforeNext();
				return iterator.next(value);
			}),
			return: (value) => storage.run(frame, () => iterator.return?.(value) ?? Promise.resolve({
				done: true,
				value
			})),
			throw: (error) => storage.run(frame, () => iterator.throw?.(error) ?? Promise.reject(error))
		};
	} };
}
/** Install the reversible pi-ai bridge through DSH's read-only stream hook. */
function installNativeDeferredBridge(ctx, names) {
	const storage = new AsyncLocalStorage();
	const patched = /* @__PURE__ */ new Set();
	const seen = /* @__PURE__ */ new WeakSet();
	const patchProvider = (provider) => {
		const adapter = ctx.llm.adapters?.get(provider)?.adapter;
		if (typeof adapter?.current !== "function") return false;
		let models;
		try {
			models = adapter.current().models;
		} catch {
			return false;
		}
		if (models === void 0 || typeof models.streamSimple !== "function") return false;
		if (seen.has(models)) return true;
		const original = models.streamSimple;
		const hadOwn = Object.hasOwn(models, "streamSimple");
		const wrapper = function(model, context, options) {
			const frame = storage.getStore();
			return original.call(this, model, frame?.progressiveSurface === true && supportsDeferredTools(model) ? augmentContext(context, frame, names.invoke) : context, options);
		};
		try {
			models.streamSimple = wrapper;
		} catch {
			return false;
		}
		seen.add(models);
		patched.add({
			models,
			original,
			wrapper,
			hadOwn
		});
		return true;
	};
	ctx.on("llm/stream", (options, next) => {
		const frame = disclosureFrame(options, names.describe, names.progressive);
		if (!frame.progressiveSurface || !patchProvider(options.provider)) return next();
		return withinFrame(storage, frame, next, () => {
			patchProvider(options.provider);
		});
	});
	ctx.effect(function* () {
		yield () => {
			for (const entry of patched) {
				if (entry.models.streamSimple !== entry.wrapper) continue;
				if (entry.hadOwn) entry.models.streamSimple = entry.original;
				else delete entry.models.streamSimple;
			}
			storage.disable();
		};
	}, "dsh-progressive-tools native deferred bridge");
}
//#endregion
//#region src/index.ts
/** Stable model-facing name of the catalog search tool. */
const SEARCH_TOOLS_NAME = "search_tools";
/** Stable model-facing name of the exact-schema lookup tool. */
const DESCRIBE_TOOLS_NAME = "describe_tools";
/** Stable fallback transport declared only to non-deferred provider APIs. */
const INVOKE_TOOL_NAME = "invoke_tool";
const DISCOVERY_NAMES = /* @__PURE__ */ new Set([
	RUN_CODE_NAME,
	SEARCH_TOOLS_NAME,
	DESCRIBE_TOOLS_NAME,
	INVOKE_TOOL_NAME
]);
const DEFAULTS = {
	eagerTools: [],
	optionalEagerTools: [],
	maxSearchResults: 10,
	maxDescribeTools: 5,
	maxSummaryChars: 240,
	maxQueryChars: 500,
	maxToolNameChars: 200,
	maxResultBytes: 1048576
};
/** Validated Loader schema for Config. */
const Config = z.object({
	eagerTools: z.array(z.string()).default([]),
	optionalEagerTools: z.array(z.string()).default([]),
	maxSearchResults: z.number().step(1).min(1).max(Number.MAX_SAFE_INTEGER).default(DEFAULTS.maxSearchResults),
	maxDescribeTools: z.number().step(1).min(1).max(Number.MAX_SAFE_INTEGER).default(DEFAULTS.maxDescribeTools),
	maxSummaryChars: z.number().step(1).min(1).max(Number.MAX_SAFE_INTEGER).default(DEFAULTS.maxSummaryChars),
	maxQueryChars: z.number().step(1).min(1).max(Number.MAX_SAFE_INTEGER).default(DEFAULTS.maxQueryChars),
	maxToolNameChars: z.number().step(1).min(1).max(Number.MAX_SAFE_INTEGER).default(DEFAULTS.maxToolNameChars),
	maxResultBytes: z.number().step(1).min(1).max(Number.MAX_SAFE_INTEGER).default(DEFAULTS.maxResultBytes)
});
/** Cordis plugin name. */
const name = "agent-progressive-tools";
/** Always-required services; Code runtime is resolved only for Code/Both assembly. */
const inject = [
	"tools",
	"systemPrompt",
	"llm"
];
/** Resolve defaults for direct programmatic callers as well as the Loader. */
function resolveConfig(config) {
	const resolved = {
		eagerTools: [...config.eagerTools ?? DEFAULTS.eagerTools],
		optionalEagerTools: [...config.optionalEagerTools ?? DEFAULTS.optionalEagerTools],
		maxSearchResults: config.maxSearchResults ?? DEFAULTS.maxSearchResults,
		maxDescribeTools: config.maxDescribeTools ?? DEFAULTS.maxDescribeTools,
		maxSummaryChars: config.maxSummaryChars ?? DEFAULTS.maxSummaryChars,
		maxQueryChars: config.maxQueryChars ?? DEFAULTS.maxQueryChars,
		maxToolNameChars: config.maxToolNameChars ?? DEFAULTS.maxToolNameChars,
		maxResultBytes: config.maxResultBytes ?? DEFAULTS.maxResultBytes
	};
	for (const [key, value] of Object.entries(resolved)) {
		if (key === "eagerTools" || key === "optionalEagerTools") continue;
		if (!Number.isSafeInteger(value) || value < 1) throw new Error(`dsh-progressive-tools: ${key} must be a positive safe integer`);
	}
	const configuredEager = [...resolved.eagerTools, ...resolved.optionalEagerTools];
	const duplicate = configuredEager.find((tool, index) => configuredEager.indexOf(tool) !== index);
	if (duplicate !== void 0) throw new Error("dsh-progressive-tools: eager tool configuration contains duplicate " + JSON.stringify(duplicate));
	for (const eager of configuredEager) {
		if (eager.length === 0) throw new Error("dsh-progressive-tools: eager tool configuration cannot contain an empty name");
		if (DISCOVERY_NAMES.has(eager)) throw new Error("dsh-progressive-tools: eagerTools cannot name reserved disclosure infrastructure " + JSON.stringify(eager));
	}
	return resolved;
}
/** One scope's executable catalog, projected from ToolRuntime's authoritative view. */
function catalog(ctx, scope, omitted) {
	const result = [];
	for (const schema of ctx.tools.schemas(scope)) {
		if (omitted.has(schema.name)) continue;
		const definition = ctx.tools.get(schema.name, scope);
		if (definition === void 0) continue;
		result.push({
			name: schema.name,
			description: schema.description,
			parameters: structuredClone(schema.parameters),
			output: structuredClone(definition.output.schema)
		});
	}
	return result.sort((left, right) => left.name.localeCompare(right.name, "en"));
}
/** Character-safe summary bound for model-facing search results. */
function graphemes(text) {
	return Array.from(new Intl.Segmenter("en", { granularity: "grapheme" }).segment(text), (part) => part.segment);
}
/** Grapheme-safe summary bound for model-facing search results. */
function summarize(text, maxChars) {
	const characters = graphemes(text);
	return characters.length <= maxChars ? text : characters.slice(0, maxChars).join("") + "…";
}
/** Normalize prose and identifiers into one deterministic lexical surface. */
function searchableText(text) {
	return text.normalize("NFKC").replace(/([\p{Ll}\d])(\p{Lu})/gu, "$1 $2").toLocaleLowerCase("en-US");
}
/** Extract useful query/index terms without making stop words hard requirements. */
function lexicalTerms(text) {
	return [...new Set(searchableText(text).split(/[^\p{L}\p{N}]+/u).filter((term) => term.length > 1))];
}
/** Small deterministic English inflection expansion, not a semantic synonym table. */
function termForms(term) {
	const forms = /* @__PURE__ */ new Set([term]);
	if (/^[a-z]+$/u.test(term)) {
		if (term.length > 4 && term.endsWith("ies")) forms.add(term.slice(0, -3) + "y");
		if (term.length > 3 && term.endsWith("es")) forms.add(term.slice(0, -2));
		if (term.length > 3 && term.endsWith("s")) forms.add(term.slice(0, -1));
	}
	return [...forms];
}
/** Deterministic relaxed lexical relevance; any useful term may produce a candidate. */
function relevance(tool, query) {
	if (query === "*") return 1;
	const terms = lexicalTerms(query);
	if (terms.length === 0) return 0;
	const name = searchableText(tool.name);
	const description = searchableText(tool.description);
	const schema = searchableText(JSON.stringify(tool.parameters));
	const nameTerms = new Set(lexicalTerms(name));
	const descriptionTerms = new Set(lexicalTerms(description));
	const schemaTerms = new Set(lexicalTerms(schema));
	let score = name === query ? 1e3 : name.startsWith(query) ? 500 : name.includes(query) ? 250 : 0;
	let matchedTerms = 0;
	for (const term of terms) {
		const forms = termForms(term);
		const exactName = forms.some((form) => nameTerms.has(form));
		const partialName = !exactName && forms.some((form) => form.length > 2 && name.includes(form));
		const exactDescription = forms.some((form) => descriptionTerms.has(form));
		const partialDescription = !exactDescription && forms.some((form) => form.length > 2 && description.includes(form));
		const exactSchema = forms.some((form) => schemaTerms.has(form));
		const partialSchema = !exactSchema && forms.some((form) => form.length > 2 && schema.includes(form));
		if (exactName) score += 100;
		else if (partialName) score += 60;
		if (exactDescription) score += 30;
		else if (partialDescription) score += 15;
		if (exactSchema) score += 8;
		else if (partialSchema) score += 3;
		if (exactName || partialName || exactDescription || partialDescription || exactSchema || partialSchema) matchedTerms += 1;
	}
	return matchedTerms === 0 ? 0 : score + Math.round(100 * matchedTerms / terms.length);
}
/** Enforce the configured complete rendered-result byte bound. */
function boundedResult(value, maxBytes, toolName) {
	const bytes = Buffer.byteLength(JSON.stringify(value, null, 2), "utf8");
	if (bytes > maxBytes) throw new Error(`${toolName} result is ${String(bytes)} UTF-8 bytes, exceeding the configured ${String(maxBytes)}-byte limit; request fewer or narrower tools`);
	return value;
}
/** Validate and normalize one model-written search query; blank means catalog listing. */
function queryText(query, maxChars) {
	const normalized = query?.trim() ?? "";
	if (graphemes(normalized).length > maxChars) throw new Error(`search_tools query exceeds the configured ${String(maxChars)}-character limit`);
	return normalized.length === 0 ? "*" : searchableText(normalized);
}
/** SDK schema shape consumed by both first-party renderers. */
function sdkSchema(definition) {
	return {
		name: definition.name,
		description: definition.description,
		parameters: definition.parameters,
		output: definition.output.schema
	};
}
/** Render the runtime's language while retaining the registry-owned SDK contract. */
function renderSdk(ctx, schemas) {
	const runtime = ctx.get("codeRuntime");
	if (runtime === void 0) throw new Error("dsh-progressive-tools: Code or Both presentation requires ctx.codeRuntime");
	switch (runtime.language) {
		case "typescript": return {
			language: runtime.language,
			sdk: renderToolsSdk(schemas)
		};
		case "python": return {
			language: runtime.language,
			sdk: renderToolsSdkPy(schemas)
		};
		default: throw new Error("dsh-progressive-tools: unsupported code runtime language " + JSON.stringify(runtime.language));
	}
}
const DISCOVERY_SECTION = "tools:progressive-disclosure";
function discoveryInstructions(mode) {
	return [
		"## Progressive tool disclosure",
		"",
		"Start with search_tools({}) or search_tools({ query: \"*\" }) when you need the complete lightweight catalog of all available names and summaries. A text query is only an optional ranking filter and falls back to that catalog when nothing matches.",
		"Call describe_tools with only the exact names you intend to use.",
		"describe_tools returns the exact input and output schemas; in Code Mode it also returns the active-runtime SDK excerpt.",
		mode === "code" ? "In a later run_code call the returned exact name as tools[exactName](arguments)." : mode === "native" ? "On a later model step, issue an ordinary tool call using the returned exact name and arguments. If this interface declares invoke_tool instead, call invoke_tool with that exact name and arguments." : "On a later model step, either issue an ordinary tool call using the returned exact name and arguments or call it from run_code as tools[exactName](arguments).",
		"",
		"Do not invent tool names or arguments. A standard call to an unavailable, restricted, or removed tool is expected to fail with the current ToolRuntime reason.",
		"Discovery changes presentation only: permission, approval, guards, scheduling, and auditing remain authoritative at execution time."
	].join("\n");
}
/** Stabilize the model-visible wire surface for Native, Code, and Both modes. */
function compactAssembly(ctx, assembly, scope, eagerTools, optionalEagerTools, discoveryDefinitions, invokeDefinition, recordMode) {
	const sdkIndex = assembly.sections.findIndex((section) => section.name === "tools:sdk" && section.text.trim().length > 0);
	const hasSdk = sdkIndex !== -1;
	const hasRunCode = assembly.tools.some((tool) => tool.name === RUN_CODE_NAME);
	const mode = hasSdk ? assembly.tools.some((tool) => tool.name !== RUN_CODE_NAME) ? "both" : "code" : "native";
	if (mode !== "native" && !hasRunCode) throw new Error("dsh-progressive-tools: Code presentation SDK exists without the run_code wire transport");
	recordMode(scope, mode);
	const known = ctx.tools.schemas(scope).map((tool) => tool.name);
	const schemas = discoveryDefinitions.map((expected) => {
		const current = ctx.tools.get(expected.name, scope);
		if (current !== expected) throw new Error(`dsh-progressive-tools: ${expected.name} is unavailable or shadowed in this scope`);
		return sdkSchema(current);
	});
	if (mode === "native") {
		if (ctx.tools.get(invokeDefinition.name, scope) !== invokeDefinition) throw new Error(`dsh-progressive-tools: ${invokeDefinition.name} is unavailable or shadowed in this scope`);
	}
	const presentEagerTools = [...eagerTools, ...optionalEagerTools.filter((name) => ctx.tools.get(name, scope) !== void 0)];
	for (const eagerName of eagerTools) if (ctx.tools.get(eagerName, scope) === void 0 || eagerName === RUN_CODE_NAME) throw new Error("dsh-progressive-tools: eager tool " + JSON.stringify(eagerName) + " is not visible in this scope; visible tools: " + (known.sort().join(", ") || "(none)"));
	for (const eagerName of presentEagerTools) {
		const definition = ctx.tools.get(eagerName, scope);
		if (definition !== void 0) schemas.push(sdkSchema(definition));
	}
	const directNames = /* @__PURE__ */ new Set();
	if (mode !== "code") {
		for (const definition of discoveryDefinitions) directNames.add(definition.name);
		for (const eagerName of presentEagerTools) directNames.add(eagerName);
	}
	if (mode === "native") directNames.add(INVOKE_TOOL_NAME);
	if (mode !== "native") directNames.add(RUN_CODE_NAME);
	const tools = assembly.tools.filter((tool) => directNames.has(tool.name));
	const instructions = discoveryInstructions(mode);
	let sections = assembly.sections.filter((section) => section.name !== DISCOVERY_SECTION);
	if (mode === "native") sections = [...sections, {
		name: DISCOVERY_SECTION,
		text: instructions
	}];
	else {
		const rendered = renderSdk(ctx, schemas);
		sections = sections.map((section, sectionIndex) => sectionIndex === sdkIndex ? {
			...section,
			text: instructions + "\n\n" + rendered.sdk
		} : section);
	}
	return {
		...assembly,
		sections,
		tools
	};
}
/** Register discovery tools and the all-mode stable presentation projection. */
function apply(ctx, config) {
	const resolved = resolveConfig(config);
	const omitted = /* @__PURE__ */ new Set([
		...DISCOVERY_NAMES,
		...resolved.eagerTools,
		...resolved.optionalEagerTools
	]);
	const presentationModes = /* @__PURE__ */ new WeakMap();
	const modeFor = (agent, nested) => agent === void 0 ? nested ? "code" : "native" : presentationModes.get(agent) ?? (nested ? "code" : "native");
	const searchTool = defineTool({
		name: SEARCH_TOOLS_NAME,
		description: "List or loosely search all available tools by lightweight name and description; schemas remain hidden until describe_tools.",
		parameters: {
			query: {
				type: "string",
				description: "Optional capability words ranked independently (OR), not all required; omit or use * for the complete lightweight catalog."
			},
			limit: {
				type: "integer",
				description: "Optional page size; explicit values are capped by plugin configuration."
			}
		},
		output: {
			schema: {
				type: "object",
				additionalProperties: false,
				properties: {
					total: {
						type: "integer",
						required: true
					},
					truncated: {
						type: "boolean",
						required: true
					},
					matches: {
						type: "array",
						required: true,
						items: {
							type: "object",
							additionalProperties: false,
							properties: {
								name: {
									type: "string",
									required: true
								},
								description: {
									type: "string",
									required: true
								}
							}
						}
					}
				}
			},
			render: (_args, value) => [{
				type: "text",
				text: JSON.stringify(value, null, 2)
			}]
		},
		isConcurrencySafe: () => true,
		execute(args, exec) {
			const query = queryText(args.query, resolved.maxQueryChars);
			if (args.limit !== void 0 && (!Number.isSafeInteger(args.limit) || args.limit < 1)) throw new Error("search_tools limit must be a positive safe integer");
			const tools = catalog(ctx, exec.agent, omitted);
			const catalogMatches = tools.map((tool) => ({
				name: tool.name,
				description: summarize(tool.description, resolved.maxSummaryChars),
				score: 1
			}));
			const ranked = query === "*" ? [] : tools.map((tool) => ({
				name: tool.name,
				description: summarize(tool.description, resolved.maxSummaryChars),
				score: relevance(tool, query)
			})).filter((match) => match.score > 0).sort((left, right) => right.score - left.score || left.name.localeCompare(right.name, "en"));
			const matches = ranked.length > 0 ? ranked : catalogMatches;
			const limit = args.limit === void 0 ? ranked.length > 0 ? resolved.maxSearchResults : matches.length : Math.min(args.limit, resolved.maxSearchResults);
			return Promise.resolve({
				total: matches.length,
				truncated: matches.length > limit,
				matches: matches.slice(0, limit).map(({ score: _score, ...match }) => match)
			});
		},
		presentCall: (args) => ({
			card: "generic",
			title: "Search tools",
			kind: "read",
			rawInput: summarize(args.query?.trim() || "*", 100)
		})
	});
	const describeTool = defineTool({
		name: DESCRIBE_TOOLS_NAME,
		description: "Return exact schemas for named tools and, in Code or Both mode, the active-runtime SDK excerpt.",
		parameters: { names: {
			type: "array",
			required: true,
			items: { type: "string" },
			description: "Exact tool names returned by the search_tools catalog or ranking."
		} },
		output: {
			schema: {
				type: "object",
				additionalProperties: false,
				properties: {
					tools: {
						type: "array",
						required: true,
						items: {
							type: "object",
							additionalProperties: false,
							properties: {
								name: {
									type: "string",
									required: true
								},
								description: {
									type: "string",
									required: true
								},
								parameters: {
									type: "json",
									required: true
								},
								output: {
									type: "json",
									required: true
								}
							}
						}
					},
					language: { type: "string" },
					sdk: { type: "string" }
				}
			},
			render: (_args, value) => [{
				type: "text",
				text: JSON.stringify(value, null, 2)
			}]
		},
		isConcurrencySafe: () => true,
		execute(args, exec) {
			if (args.names.length === 0) throw new Error("describe_tools names must not be empty");
			if (args.names.length > resolved.maxDescribeTools) throw new Error(`describe_tools accepts at most ${String(resolved.maxDescribeTools)} names per call`);
			for (const toolName of args.names) {
				if (toolName.length === 0) throw new Error("describe_tools names cannot contain an empty name");
				if (graphemes(toolName).length > resolved.maxToolNameChars) throw new Error(`describe_tools tool names cannot exceed ${String(resolved.maxToolNameChars)} characters`);
			}
			const names = [...new Set(args.names)];
			const tools = catalog(ctx, exec.agent, omitted);
			const byName = new Map(tools.map((tool) => [tool.name, tool]));
			const unknown = names.filter((toolName) => !byName.has(toolName));
			if (unknown.length > 0) throw new Error("describe_tools received unknown or unavailable tool" + (unknown.length === 1 ? "" : "s"));
			const selected = names.map((toolName) => byName.get(toolName));
			const result = { tools: selected.map((tool) => ({
				name: tool.name,
				description: tool.description,
				parameters: structuredClone(tool.parameters),
				output: structuredClone(tool.output)
			})) };
			if (modeFor(exec.agent, exec.parent !== void 0) === "native") return Promise.resolve(boundedResult(result, resolved.maxResultBytes, DESCRIBE_TOOLS_NAME));
			const rendered = renderSdk(ctx, selected);
			return Promise.resolve(boundedResult({
				...result,
				language: rendered.language,
				sdk: rendered.sdk
			}, resolved.maxResultBytes, DESCRIBE_TOOLS_NAME));
		},
		presentCall: (args) => ({
			card: "generic",
			title: `Describe ${String(args.names.length)} tool${args.names.length === 1 ? "" : "s"}`,
			kind: "read",
			rawInput: String(args.names.length) + " requested name(s)"
		})
	});
	const invokeTool = defineTool({
		name: INVOKE_TOOL_NAME,
		description: "Invoke one exact tool returned by describe_tools when the provider cannot load its schema as a standard tool call.",
		parameters: {
			name: {
				type: "string",
				required: true,
				description: "Exact tool name returned by describe_tools."
			},
			arguments: {
				type: "json",
				required: true,
				description: "Arguments matching that tool's exact input schema."
			}
		},
		output: {
			schema: { type: "json" },
			render: (_args, value) => [{
				type: "text",
				text: JSON.stringify(value, null, 2)
			}]
		},
		async execute(args, exec) {
			if (args.name.length === 0) throw new Error("invoke_tool name must not be empty");
			if (graphemes(args.name).length > resolved.maxToolNameChars) throw new Error(`invoke_tool name exceeds the configured ${String(resolved.maxToolNameChars)}-character limit`);
			if (!new Set(catalog(ctx, exec.agent, omitted).map((tool) => tool.name)).has(args.name)) throw new Error(`invoke_tool received unknown or unavailable tool ${JSON.stringify(args.name)}`);
			const result = await ctx.tools.execute({
				callId: CallId(`${String(exec.callId)}:invoke`),
				rootCallId: exec.rootCallId,
				name: args.name,
				arguments: args.arguments,
				...exec.agent === void 0 ? {} : { agent: exec.agent },
				parent: exec.token,
				signal: exec.signal
			});
			for (const context of result.additionalContexts ?? []) exec.deferContext(context);
			if (result.isError) throw new Error(result.error.message);
			if (result.concludesTurn === true) exec.concludeTurn();
			return result.value;
		},
		presentCall: (args) => ({
			card: "generic",
			title: `Invoke ${args.name}`,
			kind: "execute",
			rawInput: args.name
		})
	});
	ctx.tools.register(searchTool);
	ctx.tools.register(describeTool);
	ctx.tools.register(invokeTool);
	const definitions = [searchTool, describeTool];
	installNativeDeferredBridge(ctx, {
		describe: DESCRIBE_TOOLS_NAME,
		invoke: INVOKE_TOOL_NAME,
		progressive: /* @__PURE__ */ new Set([
			SEARCH_TOOLS_NAME,
			DESCRIBE_TOOLS_NAME,
			INVOKE_TOOL_NAME
		])
	});
	ctx.on("system-prompt/assemble", async (_assembly, context, next) => {
		const assembly = await next();
		if (context.scope === void 0) return assembly;
		return compactAssembly(ctx, assembly, context.scope, resolved.eagerTools, resolved.optionalEagerTools, definitions, invokeTool, (scope, mode) => {
			if (scope !== void 0) presentationModes.set(scope, mode);
		});
	}, { prepend: true });
}
//#endregion
export { Config, DESCRIBE_TOOLS_NAME, INVOKE_TOOL_NAME, SEARCH_TOOLS_NAME, apply, inject, name };
