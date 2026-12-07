import { appendFileSync } from 'node:fs'
import { Readable, Writable } from 'node:stream'
import process from 'node:process'
import * as acp from '@agentclientprotocol/sdk'

if (process.env.MOCK_PID_FILE)
  appendFileSync(process.env.MOCK_PID_FILE, `${process.pid}\n`)

const MODELS = [
  { value: 'mock-fast', name: 'Mock Fast' },
  { value: 'mock-smart', name: 'Mock Smart' },
]

/** Context windows advertised in the legacy `models` list, as CodeBuddy does. */
const WINDOWS = { 'mock-fast': 300_000, 'mock-smart': 400_000 }

const sessions = new Map()
const requireAuth = process.env.MOCK_REQUIRE_AUTH === '1'
// CodeBuddy states each model's window in `models[]._meta` and starts new sessions on the
// model last picked in this process.
const likeCodeBuddy = process.env.MOCK_LIKE_CODEBUDDY === '1'
// CodeBuddy's ACP stdio host allows only one active session per connection; a second
// `session/new` breaks or replaces the connection.
const singleSession = process.env.MOCK_SINGLE_SESSION === '1'
const initDelayMs = Number(process.env.MOCK_INIT_DELAY_MS ?? '0')
let lastModel = 'mock-fast'
let authenticated = false
let counter = 0

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms))

const EFFORTS = [
  { value: 'low', name: 'Low' },
  { value: 'medium', name: 'Medium' },
  { value: 'high', name: 'High', description: 'Think longer' },
]

/** The smart model offers one more level, so an effort can be valid for one model only. */
function effortsOf(model) {
  return model === 'mock-smart' ? [...EFFORTS, { value: 'max', name: 'Max' }] : EFFORTS
}

function configOptions(session) {
  return [
    { id: 'model', name: 'Model', category: 'model', type: 'select', currentValue: session.model, options: MODELS },
    { id: 'effort', name: 'Thinking', category: 'thought_level', type: 'select', currentValue: session.effort, options: effortsOf(session.model) },
  ]
}

async function prompt(params, client) {
  const session = sessions.get(params.sessionId)
  if (session === undefined)
    throw new Error(`unknown session ${params.sessionId}`)
  session.turn += 1
  session.cancelled = false
  const text = params.prompt.filter(block => block.type === 'text').map(block => block.text).join('|')
  const images = params.prompt.filter(block => block.type === 'image')
  const update = update => client.notify(acp.methods.client.session.update, { sessionId: params.sessionId, update })
  session.usage.inputTokens += text.length
  session.usage.outputTokens += 10
  session.usage.totalTokens = session.usage.inputTokens + session.usage.outputTokens

  if (text.includes('slow')) {
    while (!session.cancelled) {
      await update({ sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: '.' } })
      await sleep(30)
    }
    return { stopReason: 'cancelled' }
  }

  if (text.includes('inspect')) {
    if (text.includes('inspect-wait'))
      await sleep(120)
    const info = {
      pid: process.pid,
      sessionId: params.sessionId,
      turn: session.turn,
      model: session.model,
      args: process.argv.slice(2),
      serverPort: process.env.SERVER__PORT ?? null,
      serverHost: process.env.SERVER__HOST ?? null,
      text,
    }
    await update({ sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: JSON.stringify(info) } })
    return { stopReason: 'end_turn', usage: { ...session.usage } }
  }

  if (text.includes('edit')) {
    await update({ sessionUpdate: 'tool_call', toolCallId: 'edit-1', title: 'Edit config.json', kind: 'edit', status: 'pending' })
    const answer = await client.request(acp.methods.client.session.requestPermission, {
      sessionId: params.sessionId,
      toolCall: { toolCallId: 'edit-1', title: 'Edit config.json', kind: 'edit' },
      options: [
        { optionId: 'yes', name: 'Allow', kind: 'allow_once' },
        { optionId: 'no', name: 'Reject', kind: 'reject_once' },
      ],
    })
    const picked = answer.outcome.outcome === 'selected' ? answer.outcome.optionId : 'cancelled'
    await update({ sessionUpdate: 'tool_call_update', toolCallId: 'edit-1', status: picked === 'yes' ? 'completed' : 'failed' })
    await update({ sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: `permission:${picked}` } })
    return { stopReason: 'end_turn', usage: { ...session.usage } }
  }

  // CodeBuddy announces a tool call twice, asks about it by id alone, reports usage per model
  // call in `usage_update._meta` only, and ends a refused turn as cancelled.
  if (text.includes('shell')) {
    const meta = { usage: { prompt_tokens: 100, completion_tokens: 10, total_tokens: 110, prompt_tokens_details: { cached_tokens: 40 }, prompt_cache_hit_tokens: 40, cache_read_input_tokens: 0 } }
    await update({ sessionUpdate: 'usage_update', used: 100, size: 200000, _meta: meta })
    await update({ sessionUpdate: 'tool_call', toolCallId: 'sh-1', title: 'Bash', kind: 'other', status: 'in_progress', rawInput: {} })
    await update({ sessionUpdate: 'tool_call', toolCallId: 'sh-1', title: '`echo hi`', kind: 'execute', status: 'pending', rawInput: { command: 'echo hi' } })
    const answer = await client.request(acp.methods.client.session.requestPermission, {
      sessionId: params.sessionId,
      toolCall: { toolCallId: 'sh-1', rawInput: { command: 'echo hi' } },
      options: [
        { optionId: 'allow', name: 'Allow', kind: 'allow_once' },
        { optionId: 'reject', name: 'Reject', kind: 'reject_once' },
      ],
    })
    if (answer.outcome.outcome !== 'selected' || answer.outcome.optionId !== 'allow') {
      session.refused = true
      return { stopReason: 'cancelled' }
    }
    await update({ sessionUpdate: 'tool_call_update', toolCallId: 'sh-1', status: 'completed' })
    await update({ sessionUpdate: 'usage_update', used: 120, size: 200000, _meta: { usage: { prompt_tokens: 120, completion_tokens: 5, total_tokens: 125, prompt_tokens_details: { cached_tokens: 100 }, completion_tokens_details: { reasoning_tokens: 3 } } } })
    await update({ sessionUpdate: 'usage_update', used: 120, size: 200000 })
    await update({ sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'shell:done' } })
    return { stopReason: 'end_turn' }
  }

  if (session.refused) {
    session.refused = false
    await update({ sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'answered after refusal' } })
    return { stopReason: 'cancelled' }
  }

  if (text.includes('silent'))
    return { stopReason: 'end_turn' }

  if (text.includes('probe')) {
    await update({ sessionUpdate: 'usage_update', used: 42, size: 123456 })
    const seen = images.map(image => `${image.mimeType}:${image.data}`).join(',')
    await update({ sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: `effort:${session.effort}|images:${seen}|${text}` } })
    return { stopReason: 'end_turn', usage: { ...session.usage } }
  }

  await update({ sessionUpdate: 'agent_thought_chunk', content: { type: 'text', text: 'thinking' } })
  await update({ sessionUpdate: 'tool_call', toolCallId: `read-${session.turn}`, title: 'Read README.md', kind: 'read', status: 'in_progress' })
  await update({ sessionUpdate: 'tool_call_update', toolCallId: `read-${session.turn}`, status: 'completed' })
  await update({ sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: `echo[${session.model}|turn ${session.turn}|cwd ${session.cwd}]: ` } })
  await update({ sessionUpdate: 'agent_message_chunk', content: { type: 'text', text } })
  return { stopReason: 'end_turn', usage: { ...session.usage } }
}

acp.agent({ name: 'mock-agent' })
  .onRequest('initialize', async () => {
    if (initDelayMs > 0)
      await sleep(initDelayMs)
    return {
      protocolVersion: acp.PROTOCOL_VERSION,
      agentCapabilities: { loadSession: false, promptCapabilities: { image: process.env.MOCK_NO_IMAGES !== '1' } },
      agentInfo: { name: 'mock-agent', version: '1.0.0' },
      authMethods: requireAuth ? [{ id: 'token', name: 'Token' }] : [],
    }
  })
  .onRequest('authenticate', ({ params }) => {
    if (params.methodId !== 'token')
      throw new acp.RequestError(-32602, `unknown auth method ${params.methodId}`)
    authenticated = true
    return {}
  })
  .onRequest('session/new', ({ params }) => {
    if (requireAuth && !authenticated)
      throw acp.RequestError.authRequired()
    if (singleSession && counter >= 1)
      throw new acp.RequestError(-32603, 'Internal error')
    const sessionId = `s${++counter}`
    sessions.set(sessionId, {
      model: likeCodeBuddy ? lastModel : 'mock-fast',
      effort: 'medium',
      cwd: params.cwd,
      turn: 0,
      cancelled: false,
      usage: { inputTokens: 0, outputTokens: 0, totalTokens: 0 },
    })
    process.stderr.write(`new-session ${sessionId}\n`)
    const session = sessions.get(sessionId)
    if (!likeCodeBuddy)
      return { sessionId, configOptions: configOptions(session) }
    const availableModels = MODELS.map(model => ({ modelId: model.value, name: model.name, _meta: { maxInputTokens: WINDOWS[model.value] } }))
    return { sessionId, configOptions: configOptions(session), models: { currentModelId: session.model, availableModels } }
  })
  .onRequest('session/set_config_option', ({ params }) => {
    const session = sessions.get(params.sessionId)
    if (params.configId === 'effort') {
      if (!effortsOf(session.model).some(level => level.value === params.value))
        throw new Error(`unknown effort ${params.value}`)
      session.effort = params.value
      return { configOptions: configOptions(session) }
    }
    if (!MODELS.some(model => model.value === params.value))
      throw new Error(`unknown model ${params.value}`)
    session.model = params.value
    lastModel = params.value
    if (!effortsOf(session.model).some(level => level.value === session.effort))
      session.effort = 'medium'
    return { configOptions: configOptions(session) }
  })
  .onRequest('session/prompt', ({ params, client }) => prompt(params, client))
  .onNotification('session/cancel', ({ params }) => {
    const session = sessions.get(params.sessionId)
    if (session !== undefined)
      session.cancelled = true
  })
  .connect(acp.ndJsonStream(Writable.toWeb(process.stdout), Readable.toWeb(process.stdin)))
