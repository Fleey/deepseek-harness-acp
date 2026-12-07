import { spawn } from 'node:child_process'
import { writeFileSync } from 'node:fs'
import process from 'node:process'

// Simulates an `npx`-style launcher that spawns a grandchild process in the same process
// group (including one ignoring stdin EOF so it would survive if only the wrapper were killed).
const sleeper = spawn(process.execPath, ['-e', 'setInterval(() => {}, 60_000)'], { stdio: 'ignore' })
if (process.env.MOCK_GRANDCHILD_PID_FILE && sleeper.pid !== undefined)
  writeFileSync(process.env.MOCK_GRANDCHILD_PID_FILE, String(sleeper.pid))

const agent = spawn(process.execPath, process.argv.slice(2), { stdio: 'inherit' })
agent.on('exit', (code, signal) => {
  if (signal !== null)
    process.kill(process.pid, signal)
  process.exit(code ?? 0)
})
