import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

// Desktop 0.1.70 applies its Harness 0.4 adapter after the standalone build.
const root = fileURLToPath(new URL('..', import.meta.url))
const entry = new URL('../lib/index.js', import.meta.url)
const digest = () => createHash('sha256').update(readFileSync(entry)).digest('hex')
const baseline = '748ef5cf572b6ec8fbea104a85c3c65d84a634dc3abf04da555bb413a7a848dc'
const desktop = '09c8b61c5dcab12e8ebbfb1bb49c6ec37c668549cfa2a6c5fa52b2105fe912f3'

if (digest() === baseline) {
  execFileSync('git', ['apply', '--unidiff-zero', 'scripts/desktop-0.4.patch'], { cwd: root })
}
if (digest() !== desktop) {
  throw new Error('Unexpected progressive tools output. Review the build and Desktop 0.4 adapter before packaging.')
}
