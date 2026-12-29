# Installation runbook

This branch tracks the **DSH Desktop 0.1.70** build of 0.3.2. Its entry point targets Harness `0.4.0-alpha.1` with the Desktop tool presentation adapter. Desktop already includes it. For an older standalone host, use a matching release.

## Building this Desktop revision

Use Node 24, pnpm 11 and Git. Run `pnpm install --frozen-lockfile` followed by `npm run check`. The unit and loader suites use the pinned standalone 0.2.0-rc.1 development runtime. Both `npm run check` and `npm run build` finish by applying `scripts/desktop-0.4.patch` and checking the resulting JavaScript against the Desktop 0.1.70 entry point. Review the patch and hashes when changing the source or compiler.

## Standalone usage for compatible releases

This is a standalone DeepSeek Harness bundle. Installing it into a profile activates progressive tool disclosure for every Agent preset in that profile. It does not patch the Harness checkout or create, copy, edit, or select an Agent preset.

## 1. Install the bundle into a profile

For the published package and default Web profile:

```sh
dsh plugin --profile web add dsh-progressive-tools
```

For a local checkout:

```sh
cd E:/source/ai/dsh/progressive-tools
pnpm install
npm run check
dsh plugin --profile web add link:E:/source/ai/dsh/progressive-tools
```

The package's `cordis.patch.yml` inserts one host-plane `progressive-tools` row. Scoped ToolRuntime and SystemPrompt views apply that row to Native, Code, and Both agents regardless of which preset they use. Removing the package removes the row.

## 2. Optional configuration

Defaults require no profile edits. To override them, target the bundle-owned row from the profile's `cordis.patch.yml`:

```yaml
- id: progressive-tools
  config:
    eagerTools: []
    optionalEagerTools: [skill, audit_capability, read, read_image, write, edit, glob, grep, bash, pwsh, get_goal, create_goal, update_goal, ask_user_question, todo_write]
    maxSearchResults: 10
    maxDescribeTools: 5
    maxSummaryChars: 240
    maxQueryChars: 500
    maxToolNameChars: 200
    maxResultBytes: 1048576
```

`eagerTools` names exact tools that must remain declared directly on every affected model surface; unknown names fail prompt assembly. `optionalEagerTools` keeps a tool direct only in scopes where it already exists, which lets Web/TUI profiles share one configuration across heterogeneous presets. Keep hot-plugged long-tail tools out of both lists.

## 3. Verify

Start a new session with any Agent preset. Native always exposes `search_tools` and `describe_tools`; APIs without native deferred loading also expose `invoke_tool`, while capable pi-ai Responses/Anthropic models receive disclosed schemas at the describe-result position. Code keeps only `run_code` on the wire and exposes discovery bindings in its compact SDK; Both exposes the stable transports for both paths and does not need `invoke_tool`.

To uninstall:

```sh
dsh plugin --profile web remove dsh-progressive-tools
```
