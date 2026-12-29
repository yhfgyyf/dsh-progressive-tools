/** Preserve a forwarded tool's model projection without changing its programmatic value. */

import { isDeepStrictEqual } from 'node:util'
import type { ContentBlock } from '@deepseek-ai/dsh-llm'
import type { ToolExecution, ToolExecutionResult, ToolExecutionSuccess } from '@deepseek-ai/dsh-tools'
import type { JsonValue } from '@deepseek-ai/dsh-util-values'

interface Projection {
  value: JsonValue
  content: ContentBlock[]
}

/**
 * Keep the two result channels separate: MCP's lossless value may contain raw
 * image bytes, while ToolRuntime has already admitted and rendered its content.
 * The registry passes the same immutable arguments to execute and render, then
 * invokes finalizeContent once for every outcome. A weak key also releases a
 * projection if an execution is abandoned before finalization.
 */
export function createInvokeResultForwarder() {
  const projections = new WeakMap<object, Projection>()

  return {
    capture(exec: Readonly<ToolExecution>, result: Readonly<ToolExecutionSuccess>): JsonValue {
      if (typeof exec.arguments === 'object' && exec.arguments !== null) {
        projections.set(exec.arguments, { value: result.value, content: result.content })
      }
      return result.value
    },

    render(args: unknown, value: JsonValue): ContentBlock[] {
      const projection = typeof args === 'object' && args !== null ? projections.get(args) : undefined
      // A post-execute policy may replace the value and request a fresh render.
      // Never restore the original projection over that authoritative change.
      if (projection !== undefined && isDeepStrictEqual(value, projection.value)) {
        return projection.content
      }
      return [{ type: 'text', text: JSON.stringify(value, null, 2) }]
    },

    finalizeContent(exec: Readonly<ToolExecution>, _result: Readonly<ToolExecutionResult>): undefined {
      if (typeof exec.arguments === 'object' && exec.arguments !== null) projections.delete(exec.arguments)
      // Cleanup only: preserve errors, cancellation, spill decisions and every
      // content replacement made by the normal outer execution pipeline.
      return undefined
    },
  }
}
