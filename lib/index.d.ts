import z from "@deepseek-ai/schemastery";
import { Context } from "@deepseek-ai/cordis";
//#region src/index.d.ts
/** Stable model-facing name of the catalog search tool. */
declare const SEARCH_TOOLS_NAME = "search_tools";
/** Stable model-facing name of the exact-schema lookup tool. */
declare const DESCRIBE_TOOLS_NAME = "describe_tools";
/** Stable fallback transport declared only to non-deferred provider APIs. */
declare const INVOKE_TOOL_NAME = "invoke_tool";
/** Plugin config: every catalog bound and eager declaration is deployment-owned. */
interface Config {
  /** Stable non-discovery tools declared eagerly on the projected model surface. */
  eagerTools?: string[];
  /** Eager tools declared only in scopes where they already exist at assembly time. */
  optionalEagerTools?: string[];
  /** Maximum catalog entries or ranked matches in any search page. */
  maxSearchResults?: number;
  /** Maximum exact tool definitions one describe call may return. */
  maxDescribeTools?: number;
  /** Maximum characters copied from one tool description into search results. */
  maxSummaryChars?: number;
  /** Maximum characters accepted in one search query. */
  maxQueryChars?: number;
  /** Maximum characters accepted in one exact tool name. */
  maxToolNameChars?: number;
  /** Maximum UTF-8 bytes in one complete search or exact-schema describe result. */
  maxResultBytes?: number;
}
/** Validated Loader schema for Config. */
declare const Config: z<Schemastery.ObjectS<{
  eagerTools: z<string[], string[]>;
  optionalEagerTools: z<string[], string[]>;
  maxSearchResults: z<number, number>;
  maxDescribeTools: z<number, number>;
  maxSummaryChars: z<number, number>;
  maxQueryChars: z<number, number>;
  maxToolNameChars: z<number, number>;
  maxResultBytes: z<number, number>;
}>, Schemastery.ObjectT<{
  eagerTools: z<string[], string[]>;
  optionalEagerTools: z<string[], string[]>;
  maxSearchResults: z<number, number>;
  maxDescribeTools: z<number, number>;
  maxSummaryChars: z<number, number>;
  maxQueryChars: z<number, number>;
  maxToolNameChars: z<number, number>;
  maxResultBytes: z<number, number>;
}>>;
/** Cordis plugin name. */
declare const name = "agent-progressive-tools";
/** Always-required services; Code runtime is resolved only for Code/Both assembly. */
declare const inject: string[];
/** Register discovery tools and the all-mode stable presentation projection. */
declare function apply(ctx: Context, config: Config): void;
//#endregion
export { Config, DESCRIBE_TOOLS_NAME, INVOKE_TOOL_NAME, SEARCH_TOOLS_NAME, apply, inject, name };