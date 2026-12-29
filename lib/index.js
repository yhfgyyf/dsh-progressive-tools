import { createHash, randomUUID } from "node:crypto";
import z from "@deepseek-ai/schemastery";
import { RUN_CODE_NAME, defineTool, projectToolSchema } from "@deepseek-ai/dsh-tools";
import { renderToolsSdk } from "@deepseek-ai/dsh-tool-registry-ptc";
import { ToolExecutionPipeline } from "@deepseek-ai/dsh-tools/pipeline";
import { AsyncLocalStorage } from "node:async_hooks";
import { isDeepStrictEqual } from "node:util";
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
/** JSON object order is irrelevant; array order remains part of a schema. */
function canonicalJson(value) {
	if (Array.isArray(value)) return value.map(canonicalJson);
	if (typeof value !== "object" || value === null) return value;
	return Object.fromEntries(Object.entries(value).sort(([left], [right]) => left.localeCompare(right, "en")).map(([key, item]) => [key, canonicalJson(item)]));
}
function schemaFingerprint(tool) {
	return createHash("sha256").update(JSON.stringify(canonicalJson({
		name: tool.name,
		description: tool.description,
		parameters: tool.parameters
	}))).digest("hex");
}
function requestedNames(argumentsText) {
	try {
		const parsed = JSON.parse(argumentsText);
		if (typeof parsed !== "object" || parsed === null) return void 0;
		const names = parsed["names"];
		return Array.isArray(names) && names.every((name) => typeof name === "string") ? new Set(names) : void 0;
	} catch {
		return;
	}
}
/** Recover candidate disclosures; history alone never authorizes a definition. */
function disclosureFrame(options, describeToolName, progressiveNames, currentTools) {
	const describeCalls = /* @__PURE__ */ new Map();
	const loads = /* @__PURE__ */ new Map();
	for (const message of options.messages) {
		if (message.role === "assistant") {
			for (const block of message.content) if (block.type === "tool-call" && block.name === describeToolName) describeCalls.set(String(block.id), requestedNames(block.arguments));
			continue;
		}
		for (const block of message.content) {
			if (block.type !== "tool-result" || block.isError === true) continue;
			const callId = String(block.toolCallId);
			const requested = describeCalls.get(callId);
			if (requested === void 0) continue;
			try {
				const parsed = JSON.parse(resultText(block.content));
				if (typeof parsed !== "object" || parsed === null) continue;
				const tools = parsed["tools"];
				if (!Array.isArray(tools) || !tools.every(isToolSchema) || !tools.every((tool) => requested.has(tool.name))) continue;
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
		describeCalls: new Set(describeCalls.keys()),
		progressiveSurface: options.tools?.some((tool) => progressiveNames.has(tool.name)) ?? false,
		currentTools
	};
}
/** Add schemas at their result positions without mutating DSH or pi-ai input. */
function augmentContext(context, frame, invokeToolName) {
	const current = frame.currentTools();
	if (current === void 0) return context;
	const canonical = new Map(current.map((tool) => [tool.name, tool]));
	const loads = /* @__PURE__ */ new Map();
	for (const [callId, disclosed] of frame.loads) {
		const valid = [];
		for (const historical of disclosed) {
			const tool = canonical.get(historical.name);
			if (tool === void 0 || schemaFingerprint(tool) !== schemaFingerprint(historical)) continue;
			valid.push({
				name: tool.name,
				description: tool.description,
				parameters: structuredClone(tool.parameters)
			});
		}
		if (valid.length > 0) loads.set(callId, valid);
	}
	const tools = /* @__PURE__ */ new Map();
	for (const tool of context.tools ?? []) if (tool.name !== invokeToolName) tools.set(tool.name, tool);
	for (const disclosed of loads.values()) for (const tool of disclosed) tools.set(tool.name, tool);
	const messages = context.messages.map((message) => {
		if (message["role"] !== "toolResult" || typeof message["toolCallId"] !== "string") return message;
		if (!frame.describeCalls.has(message["toolCallId"])) return message;
		const disclosed = loads.get(message["toolCallId"]);
		const { addedToolNames: _oldDisclosure, ...rest } = message;
		return disclosed === void 0 ? rest : {
			...rest,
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
function installNativeDeferredBridge(ctx, names, currentTools) {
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
		const frame = disclosureFrame(options, names.describe, names.progressive, () => currentTools(options));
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
//#region src/invoke-result.ts
/** Preserve a forwarded tool's model projection without changing its programmatic value. */
/**
* Keep the two result channels separate: MCP's lossless value may contain raw
* image bytes, while ToolRuntime has already admitted and rendered its content.
* The registry passes the same immutable arguments to execute and render, then
* invokes finalizeContent once for every outcome. A weak key also releases a
* projection if an execution is abandoned before finalization.
*/
function createInvokeResultForwarder() {
	const projections = /* @__PURE__ */ new WeakMap();
	return {
		capture(exec, result) {
			if (typeof exec.arguments === "object" && exec.arguments !== null) projections.set(exec.arguments, {
				value: result.value,
				content: result.content
			});
			return result.value;
		},
		render(args, value) {
			const projection = typeof args === "object" && args !== null ? projections.get(args) : void 0;
			if (projection !== void 0 && isDeepStrictEqual(value, projection.value)) return projection.content;
			return [{
				type: "text",
				text: JSON.stringify(value, null, 2)
			}];
		},
		finalizeContent(exec, _result) {
			if (typeof exec.arguments === "object" && exec.arguments !== null) projections.delete(exec.arguments);
		}
	};
}
//#endregion
//#region src/index.ts
/**
* Direct-first progressive tool disclosure for Native, Code, and Both modes:
* keep the model-visible prefix stable while scoped ToolRuntime stays live.
* @module dsh-progressive-tools
*/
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
function toolSchemas(ctx, scope, step) {
	return ctx.tools.discoveryDefinitions(scope, step).map(definition => projectToolSchema(definition, false));
}
function executable(ctx, name, scope, step) {
	return ctx.tools.discoveryDefinitions(scope, step).find(definition => definition.name === name);
}
function catalog(ctx, scope, omitted, toolStep) {
	const result = [];
	for (const schema of toolSchemas(ctx, scope, toolStep)) {
		if (omitted.has(schema.name)) continue;
		const definition = executable(ctx, schema.name, scope, toolStep);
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
	const runtime = ctx.get("ptcRuntime");
	if (runtime === void 0) throw new Error("dsh-progressive-tools: Code or Both presentation requires ctx.ptcRuntime");
	switch (runtime.language) {
		case "typescript": return {
			language: runtime.language,
			sdk: renderToolsSdk(schemas, runtime.programFormat)
		};
		default: throw new Error("dsh-progressive-tools: unsupported code runtime language " + JSON.stringify(runtime.language));
	}
}
const DISCOVERY_SECTION = "tools:progressive-disclosure";
const SCHEMA_RECOVERY = "After context compaction, a missing disclosure result, or a schema/scope change, describe the needed tool again if its current native declaration is missing.";
function discoveryRoute(mode) {
	return mode === "code" ? "Use tools.search_tools and tools.describe_tools inside run_code; print or return their results before using the schema in a later run_code." : mode === "native" ? "Call search_tools and describe_tools directly, never through invoke_tool." : "Call search_tools and describe_tools directly or through the tools SDK inside run_code.";
}
function describeGuidance(mode, maxDescribeTools) {
	return `Search results are names and summaries, not input schemas. If the exact schema is missing from the current context, describe 1 to ${String(maxDescribeTools)} exact tool names per call; split larger requests into separate batches. ${discoveryRoute(mode)} ${SCHEMA_RECOVERY}`;
}
function discoveryInstructions(mode, maxDescribeTools) {
	const invocation = mode === "code" ? "In a later run_code call the returned exact name as tools[exactName](arguments) using the returned SDK." : mode === "native" ? "Use an ordinary tool call for a business tool only when its native schema is declared; otherwise use the declared invoke_tool with the exact business name and arguments." : "Use an ordinary tool call for a business tool only when its native schema is declared; otherwise use run_code and the returned SDK.";
	return [
		"## Progressive tool disclosure",
		"",
		"Search when the relevant exact tool names are unknown. Use search_tools({}) or search_tools({ query: \"*\" }) to browse the lightweight catalog in bounded pages. Pass next_cursor as cursor with the same query to continue. A text query ranks matching tools and returns an empty result when nothing matches; try other words or browse with *.",
		describeGuidance(mode, maxDescribeTools),
		"Request only the tools needed for the next action. Reuse complete schemas already in context; tools whose schemas are already declared do not need discovery. Refresh discovery when the tool scope changes or a name becomes unavailable.",
		"describe_tools returns exact input and output schemas; in Code or Both mode it also returns the active-runtime SDK excerpt.",
		invocation,
		"invoke_tool forwards business tools only. Never wrap search_tools, describe_tools, invoke_tool, or run_code with invoke_tool.",
		"",
		"Do not invent tool names or arguments. Follow all required fields in the returned schema, including descriptive fields. An unavailable, restricted, or removed tool remains subject to the current ToolRuntime checks.",
		"Discovery changes presentation only: permission, approval, guards, scheduling, and auditing remain authoritative at execution time."
	].join("\n");
}
/** Stabilize the model-visible wire surface for Native, Code, and Both modes. */
function compactAssembly(ctx, assembly, scope, eagerTools, optionalEagerTools, discoveryDefinitions, invokeDefinition, maxDescribeTools, recordMode, toolStep) {
	const sdkIndex = assembly.sections.findIndex((section) => section.name === "tools:sdk" && section.text.trim().length > 0);
	const hasSdk = sdkIndex !== -1;
	const hasRunCode = assembly.tools.some((tool) => tool.name === RUN_CODE_NAME);
	const mode = hasSdk ? assembly.tools.some((tool) => tool.name !== RUN_CODE_NAME) ? "both" : "code" : "native";
	if (mode !== "native" && !hasRunCode) throw new Error("dsh-progressive-tools: Code presentation SDK exists without the run_code wire transport");
	recordMode(scope, mode);
	const known = toolSchemas(ctx, scope, toolStep).map((tool) => tool.name);
	const schemas = discoveryDefinitions.map((expected) => {
		const current = executable(ctx, expected.name, scope, toolStep);
		if (current !== expected) throw new Error(`dsh-progressive-tools: ${expected.name} is unavailable or shadowed in this scope`);
		return sdkSchema(current);
	});
	if (mode === "native") {
		if (executable(ctx, invokeDefinition.name, scope, toolStep) !== invokeDefinition) throw new Error(`dsh-progressive-tools: ${invokeDefinition.name} is unavailable or shadowed in this scope`);
	}
	const presentEagerTools = [...eagerTools, ...optionalEagerTools.filter((name) => executable(ctx, name, scope, toolStep) !== void 0)];
	for (const eagerName of eagerTools) if (executable(ctx, eagerName, scope, toolStep) === void 0 || eagerName === RUN_CODE_NAME) throw new Error("dsh-progressive-tools: eager tool " + JSON.stringify(eagerName) + " is not visible in this scope; visible tools: " + (known.sort().join(", ") || "(none)"));
	for (const eagerName of presentEagerTools) {
		const definition = executable(ctx, eagerName, scope, toolStep);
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
	const instructions = discoveryInstructions(mode, maxDescribeTools);
	let sections = assembly.sections.filter((section) => section.name !== DISCOVERY_SECTION);
	if (mode === "native") sections = [...sections, {
		name: DISCOVERY_SECTION,
		order: ctx.systemPrompt.getSectionOrder("TOOLS_SDK"),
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
	const cursorSalt = randomUUID();
	const searchScopes = /* @__PURE__ */ new WeakMap();
	let nextSearchScope = 1;
	const searchFingerprint = (scope, query, tools) => {
		let scopeId = scope === void 0 ? 0 : searchScopes.get(scope);
		if (scopeId === void 0 && scope !== void 0) {
			scopeId = nextSearchScope++;
			searchScopes.set(scope, scopeId);
		}
		return createHash("sha256").update(JSON.stringify([
			cursorSalt,
			scopeId,
			query,
			tools
		])).digest("hex");
	};
	const searchTool = defineTool({
		name: SEARCH_TOOLS_NAME,
		description: "Find available deferred business tools by name and summary. Results are not input schemas: use describe_tools when the exact schema is missing from the current context, rather than guessing arguments.",
		parameters: {
			query: {
				type: "string",
				description: "Optional capability words ranked independently (OR), not all required; omit or use * to browse the lightweight catalog in bounded pages. Reuse the same query with a cursor."
			},
			limit: {
				type: "integer",
				description: "Optional page size; every page is capped by plugin count and byte limits."
			},
			cursor: {
				type: "string",
				description: "Opaque next_cursor from the preceding page with the same query. If stale or invalid, restart without a cursor."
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
					next_cursor: { type: "string" },
					instructions: {
						type: "string",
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
			const tools = catalog(ctx, exec.agent, omitted, exec.toolStep);
			const matches = tools.map((tool) => ({
				name: tool.name,
				description: summarize(tool.description, resolved.maxSummaryChars),
				score: relevance(tool, query)
			})).filter((match) => match.score > 0).sort((left, right) => right.score - left.score || left.name.localeCompare(right.name, "en"));
			const fingerprint = searchFingerprint(exec.agent, query, tools);
			let offset = 0;
			if (args.cursor !== void 0) {
				const parsed = args.cursor.length <= 96 ? /^1\.([0-9a-z]+)\.([a-f0-9]{64})$/u.exec(args.cursor) : null;
				offset = parsed === null ? NaN : Number.parseInt(parsed[1], 36);
				if (parsed === null || parsed[2] !== fingerprint || !Number.isSafeInteger(offset) || offset < 1 || offset >= matches.length || offset.toString(36) !== parsed[1]) throw new Error("search_tools cursor is invalid or stale for this query and current tool scope; restart the search without cursor");
			}
			const limit = Math.min(args.limit ?? resolved.maxSearchResults, resolved.maxSearchResults, matches.length - offset);
			const instructions = [
				...matches.length === 0 ? ["No tools matched. Try other capability words or use query \"*\" to browse the catalog."] : [],
				"Pass next_cursor as cursor with the same query for the next page; restart without cursor if the catalog changes.",
				describeGuidance(modeFor(exec.agent, exec.parent !== void 0), resolved.maxDescribeTools)
			].join(" ");
			for (let count = limit; count >= (matches.length === 0 ? 0 : 1); count -= 1) {
				const end = offset + count;
				const result = {
					total: matches.length,
					truncated: end < matches.length,
					...end < matches.length ? { next_cursor: `1.${end.toString(36)}.${fingerprint}` } : {},
					instructions,
					matches: matches.slice(offset, end).map(({ score: _score, ...match }) => match)
				};
				if (Buffer.byteLength(JSON.stringify(result, null, 2), "utf8") <= resolved.maxResultBytes) return Promise.resolve(result);
			}
			throw new Error(`search_tools cannot fit ${matches.length === 0 ? "the empty result" : "one tool entry with pagination guidance"} within the configured ${String(resolved.maxResultBytes)}-byte limit; increase maxResultBytes or reduce maxSummaryChars`);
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
		description: `Return exact input/output schemas for 1 to ${String(resolved.maxDescribeTools)} deferred business-tool names per call; split larger requests into batches. Code/Both also returns the active-runtime SDK. Do not request discovery/control tools or tools whose schema is already declared. ${SCHEMA_RECOVERY}`,
		parameters: { names: {
			type: "array",
			required: true,
			items: { type: "string" },
			description: `Between 1 and ${String(resolved.maxDescribeTools)} exact names from the search_tools catalog; split larger requests into separate calls.`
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
			if (args.names.length > resolved.maxDescribeTools) throw new Error(`describe_tools accepts at most ${String(resolved.maxDescribeTools)} names per call; received ${String(args.names.length)}. Split the names into separate batches of at most ${String(resolved.maxDescribeTools)}.`);
			for (const toolName of args.names) {
				if (toolName.length === 0) throw new Error("describe_tools names cannot contain an empty name");
				if (graphemes(toolName).length > resolved.maxToolNameChars) throw new Error(`describe_tools tool names cannot exceed ${String(resolved.maxToolNameChars)} characters`);
			}
			const names = [...new Set(args.names)];
			const tools = catalog(ctx, exec.agent, omitted, exec.toolStep);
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
	const nestedPipeline = new ToolExecutionPipeline(ctx, {
		get(name, scope, step) {
			const definition = ctx.tools.get(name, scope);
			return definition && (!step || step.agent === scope && step.declares(definition)) ? definition : undefined;
		}
	});
	const invokeResults = createInvokeResultForwarder();
	const invokeTool = defineTool({
		name: INVOKE_TOOL_NAME,
		description: "Execute one deferred business tool using its exact name and complete input schema when its native schema is not declared. Never wrap search_tools, describe_tools, invoke_tool, or run_code. If the schema is missing from context, obtain it with describe_tools first.",
		parameters: {
			name: {
				type: "string",
				required: true,
				description: "Exact deferred business-tool name; discovery/control tools cannot be forwarded."
			},
			arguments: {
				type: "object",
				additionalProperties: true,
				required: true,
				description: "Arguments matching the target tool's exact input schema, including every required field. Do not infer parameter names from a search summary."
			}
		},
		output: {
			schema: { type: "json" },
			render: invokeResults.render
		},
		finalizeContent: invokeResults.finalizeContent,
		async execute(args, exec) {
			if (args.name.length === 0) throw new Error("invoke_tool name must not be empty");
			if (graphemes(args.name).length > resolved.maxToolNameChars) throw new Error(`invoke_tool name exceeds the configured ${String(resolved.maxToolNameChars)}-character limit`);
			if (DISCOVERY_NAMES.has(args.name)) throw new Error(`invoke_tool cannot wrap reserved tool ${JSON.stringify(args.name)}. Call it directly through its declared interface. ${discoveryRoute(modeFor(exec.agent, exec.parent !== void 0))}`);
			if (!new Set(catalog(ctx, exec.agent, omitted, exec.toolStep).map((tool) => tool.name)).has(args.name)) throw new Error(`invoke_tool received unknown or unavailable tool ${JSON.stringify(args.name)}`);
			const prepared = await nestedPipeline.prepare({
				callId: `${String(exec.callId)}:invoke`,
				rootCallId: exec.rootCallId,
				name: args.name,
				arguments: args.arguments,
				...exec.agent === void 0 ? {} : { agent: exec.agent },
				parent: exec.token,
				toolStep: exec.toolStep,
				signal: exec.signal
			});
			const outcome = prepared.kind === "dispatch" ? await nestedPipeline.dispatch(prepared.exec) : prepared;
			const result = await nestedPipeline.complete(prepared.exec, outcome);
			for (const context of result.additionalContexts ?? []) exec.deferContext(context);
			if (result.isError) {
				const recovery = result.error.info?.code === "INVALID_ARGS" ? ` If the exact input schema is missing from context, request describe_tools for ${JSON.stringify(args.name)} and correct the arguments using all required fields. ${discoveryRoute(modeFor(exec.agent, exec.parent !== void 0))}` : "";
				throw new Error(result.error.message + recovery);
			}
			if (result.concludesTurn === true) exec.concludeTurn();
			return invokeResults.capture(exec, result);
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
	}, (options) => {
		if (options.sessionId === void 0) return void 0;
		const agent = ctx.get("agents")?.get(options.sessionId);
		return agent === void 0 ? void 0 : toolSchemas(ctx, agent);
	});
	const descriptions = new WeakMap();
	ctx.provide("progressiveToolPresentation", {
		describe(input, context) {
			if (context.scope === void 0) return input;
			descriptions.set(context.toolStep ?? context.scope, input.schemas);
			const code = input.schemas.some((schema) => schema.name === RUN_CODE_NAME);
			const direct = new Set(code ? [RUN_CODE_NAME] : [SEARCH_TOOLS_NAME, DESCRIBE_TOOLS_NAME, INVOKE_TOOL_NAME]);
			if (!code) for (const name of [...resolved.eagerTools, ...resolved.optionalEagerTools]) direct.add(name);
			return { ...input, schemas: input.schemas.filter((schema) => direct.has(schema.name)), knownNames: input.knownNames ?? input.schemas.map((schema) => schema.name) };
		}
	});
	ctx.on("system-prompt/assemble", async (_assembly, context, next) => {
		const assembly = await next();
		if (context.scope === void 0) return assembly;
		const tools = descriptions.get(context.toolStep ?? context.scope);
		if (tools === void 0) throw new Error("dsh-progressive-tools: the Desktop tool presentation adapter is missing");
		return compactAssembly(ctx, { ...assembly, tools }, context.scope, resolved.eagerTools, resolved.optionalEagerTools, definitions, invokeTool, resolved.maxDescribeTools, (scope, mode) => {
			if (scope !== void 0) presentationModes.set(scope, mode);
		}, context.toolStep);
	}, { prepend: true });
}
//#endregion
export { Config, DESCRIBE_TOOLS_NAME, INVOKE_TOOL_NAME, SEARCH_TOOLS_NAME, apply, inject, name };
