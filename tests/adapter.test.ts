import type { GenerateOptions, StreamChunk } from '@deepseek-ai/dsh-llm'
import type { AcpAgentProfile, PermissionPolicy } from '../src/shared/types.ts'
import type { AdapterHost, ApprovalOutcome } from '../src/host/types/index.ts'
import { mkdtempSync, readFileSync, realpathSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import process from 'node:process'
import { BlockAssembler } from '@deepseek-ai/dsh-llm'
import { afterEach, describe, expect, it } from 'vitest'
import { agentsOf, Config } from '../src/host/config/schema.ts'
import { AcpAdapter } from '../src/host/service/acp-adapter.ts'
import { stripPortArgs, stripServerEnv } from '../src/host/service/acp-agent.ts'
import { ContextWindows, inferContextWindow } from '../src/host/service/context-windows.ts'
import { PromptCapabilitiesCache } from '../src/host/service/prompt-capabilities.ts'

const ROUTE = 'mock-acp'
const MOCK = join(import.meta.dirname, 'fixtures', 'mock-agent.mjs')
const WRAPPER = join(import.meta.dirname, 'fixtures', 'wrapper-agent.mjs')
const WORKSPACE = realpathSync(mkdtempSync(join(tmpdir(), 'dsh-acp-')))

const silentLogger = { info: () => {}, warn: () => {}, error: () => {} }

function profile(overrides: Partial<AcpAgentProfile> = {}): AcpAgentProfile {
  return agentsOf(Config({ agents: { [ROUTE]: { command: process.execPath, args: [MOCK], displayName: 'Mock ACP', ...overrides } } } as any))[ROUTE]!
}

function host(approve?: (toolName: string) => ApprovalOutcome, withAgent = true, readImage?: AdapterHost['readImage']): AdapterHost {
  return {
    logger: silentLogger,
    agentOf: () => withAgent ? { session: { header: { cwd: WORKSPACE } } } : undefined,
    approve: approve === undefined ? undefined : async request => approve(request.toolName),
    readImage,
  }
}

let counter = 0
function user(text: string): any {
  return { id: `m${++counter}`, role: 'user', content: [{ type: 'text', text }], source: { kind: 'user' } }
}
function assistant(text: string, provider = ROUTE): any {
  return { id: `m${++counter}`, role: 'assistant', content: [{ type: 'text', text }], source: { kind: 'model', provider, model: 'x' } }
}

function request(messages: any[], extra: Partial<GenerateOptions> = {}): GenerateOptions {
  return { provider: ROUTE, model: 'mock-smart', messages, sessionId: 'dsh-1' as any, ...extra }
}

async function run(adapter: AcpAdapter, options: GenerateOptions) {
  const chunks: StreamChunk[] = []
  const assembler = new BlockAssembler()
  for await (const chunk of adapter.stream(options)) {
    chunks.push(chunk)
    assembler.push(chunk)
  }
  const blocks = assembler.blocks()
  const text = blocks.filter(block => block.type === 'text').map(block => (block as { text: string }).text).join('')
  const reasoning = blocks.filter(block => block.type === 'reasoning').map(block => (block as { text: string }).text).join('')
  const finish = chunks.at(-1)
  return { chunks, text, reasoning, finish }
}

const adapters: AcpAdapter[] = []
function create(p: AcpAgentProfile = profile(), h: AdapterHost = host(), capabilities?: PromptCapabilitiesCache): AcpAdapter {
  const adapter = new AcpAdapter(h, () => new Map([[ROUTE, p]]), new ContextWindows(), capabilities)
  adapters.push(adapter)
  return adapter
}

const readsImages: AdapterHost['readImage'] = async () => ({ data: new Uint8Array([104, 105]), mediaType: 'image/png', width: 8, height: 8 })

function imageHost(): AdapterHost {
  return host(undefined, true, readsImages)
}

afterEach(() => {
  for (const adapter of adapters.splice(0))
    adapter.dispose()
})

describe('acp adapter', () => {
  it('discovers models advertised by the ACP agent', async () => {
    const models = await create().listModels(ROUTE)
    expect(models.map(model => model.id)).toEqual(['default', 'mock-fast', 'mock-smart'])
    expect(models[2]!.name).toBe('Mock Smart')
  })

  it('prefers configured models over discovery', async () => {
    const models = await create(profile({ models: [{ id: 'mock-fast', name: 'Fast' }] })).listModels(ROUTE)
    expect(models).toEqual([{ provider: ROUTE, id: 'mock-fast', name: 'Fast', inputModalities: ['text'] }])
  })

  it('reports the agent-advertised models for settings even when models are declared', async () => {
    const adapter = create(profile({ models: [{ id: 'mock-fast', name: 'Fast' }], discoverModels: false }))
    const found = await adapter.advertisedModels(ROUTE)
    expect(found.map(model => model.id)).toEqual(['mock-fast', 'mock-smart'])
    await expect(adapter.advertisedModels('missing')).rejects.toMatchObject({ code: 'PROVIDER_NOT_FOUND' })
  })

  it('streams text, reasoning, usage and finish in contract order', async () => {
    const adapter = create()
    const first = user('hello')
    const result = await run(adapter, request([first]))
    expect(result.text).toBe(`echo[mock-smart|turn 1|cwd ${WORKSPACE}]: hello`)
    expect(result.reasoning).toContain('thinking')
    expect(result.reasoning).toContain('▸ [read] Read README.md')
    expect(result.reasoning).toContain('Read README.md: completed')
    const types = result.chunks.map(chunk => chunk.type)
    expect(types.indexOf('usage')).toBe(types.length - 2)
    expect(result.finish).toEqual({ type: 'finish', reason: { kind: 'stop' } })
    expect(result.chunks.find(chunk => chunk.type === 'usage')).toMatchObject({ usage: { inputTokens: 5, outputTokens: 10 } })
  })

  it('reuses the ACP session and sends only new user input', async () => {
    const adapter = create()
    const first = user('hello')
    await run(adapter, request([first]))
    const second = await run(adapter, request([first, assistant('reply'), user('again')]))
    expect(second.text).toBe(`echo[mock-smart|turn 2|cwd ${WORKSPACE}]: again`)
    expect(second.chunks.find(chunk => chunk.type === 'usage')).toMatchObject({ usage: { inputTokens: 5, outputTokens: 10 } })
  })

  it('rebuilds a fresh session with flattened history when history diverges', async () => {
    const adapter = create()
    await run(adapter, request([user('hello')]))
    const result = await run(adapter, request([user('earlier'), assistant('from deepseek', 'deepseek-official'), user('now')]))
    expect(result.text).toContain('turn 1')
    expect(result.text).toContain('<conversation_history>')
    expect(result.text).toContain('User: earlier')
    expect(result.text).toContain('Assistant: from deepseek')
    expect(result.text.endsWith('|now')).toBe(true)
  })

  it('forwards the system prompt only when configured', async () => {
    const system = { id: 'sys', role: 'system', content: [{ type: 'text', text: 'be terse' }], source: { kind: 'system-prompt' } } as any
    const dropped = await run(create(), request([system, user('hi')]))
    expect(dropped.text).not.toContain('be terse')
    const forwarded = await run(create(profile({ systemPrompt: 'forward' })), request([system, user('hi')]))
    expect(forwarded.text).toContain('<system_instructions>\nbe terse\n</system_instructions>')
  })

  it.each<[PermissionPolicy, string]>([
    ['allow', 'permission:yes'],
    ['reject', 'permission:no'],
    ['read-only', 'permission:no'],
  ])('answers permission requests with policy %s', async (permission, expected) => {
    const result = await run(create(profile({ permission })), request([user('please edit')]))
    expect(result.text).toBe(expected)
  })

  it('routes ask policy through the dsh approval service', async () => {
    const asked: string[] = []
    const approving = create(profile({ permission: 'ask' }), host((toolName) => {
      asked.push(toolName)
      return 'allowed-once'
    }))
    expect((await run(approving, request([user('please edit')]))).text).toBe('permission:yes')
    expect(asked).toEqual([`${ROUTE} · edit`])
    const denying = create(profile({ permission: 'ask' }), host(() => 'rejected'))
    expect((await run(denying, request([user('please edit')]))).text).toBe('permission:no')
  })

  it('describes a tool call the agent asks about by id alone', async () => {
    const asked: Array<{ toolName: string, reason?: string }> = []
    const adapter = create(profile({ permission: 'ask' }), {
      ...host(),
      approve: async ({ toolName, reason }) => {
        asked.push({ toolName, reason })
        return 'allowed-once'
      },
    })
    const result = await run(adapter, request([user('run shell')]))
    expect(result.text).toBe('shell:done')
    expect(asked).toEqual([{ toolName: `${ROUTE} · execute`, reason: '`echo hi`' }])
  })

  it('reads per-call usage from usage_update metadata when the prompt response has none', async () => {
    const result = await run(create(profile({ permission: 'allow' })), request([user('run shell')]))
    const types = result.chunks.map(chunk => chunk.type)
    expect(types.indexOf('usage')).toBe(types.length - 2)
    expect(result.chunks.find(chunk => chunk.type === 'usage')).toEqual({
      type: 'usage',
      usage: { inputTokens: 80, outputTokens: 15, totalTokens: 235, cacheReadTokens: 140, reasoningTokens: 3 },
    })
  })

  it('allows tool calls without asking under dsh full access', async () => {
    let asked = 0
    const adapter = create(profile({ permission: 'ask' }), {
      ...host(() => {
        asked += 1
        return 'rejected'
      }),
      fullAccess: () => true,
    })
    expect((await run(adapter, request([user('run shell')]))).text).toBe('shell:done')
    expect(asked).toBe(0)
  })

  it('explains a turn the agent ends over a refused tool call, and keeps the next answer', async () => {
    const adapter = create(profile({ permission: 'ask' }), host(() => 'rejected'))
    const first = user('run shell')
    const refused = await run(adapter, request([first]))
    expect(refused.finish).toMatchObject({ type: 'finish', reason: { kind: 'error', failure: { code: 'PERMISSION_DENIED' } } })
    expect((refused.finish as any).reason.failure.message).toContain('`echo hi`')
    expect(refused.chunks.find(chunk => chunk.type === 'usage')).toMatchObject({ usage: { inputTokens: 60, outputTokens: 10 } })
    const next = await run(adapter, request([first, user('again')]))
    expect(next.text).toBe('answered after refusal')
    expect(next.finish).toEqual({ type: 'finish', reason: { kind: 'stop' } })
  })

  it('falls back to read-only when no approval answerer exists', async () => {
    const result = await run(create(profile({ permission: 'ask' }), host(undefined, false)), request([user('please edit')]))
    expect(result.text).toBe('permission:no')
  })

  it('cancels the ACP turn when the request aborts', async () => {
    const controller = new AbortController()
    setTimeout(() => controller.abort(), 150)
    const result = await run(create(), request([user('slow please')], { signal: controller.signal }))
    expect(result.finish).toMatchObject({ type: 'finish', reason: { kind: 'aborted' } })
    expect(result.text.length).toBeGreaterThan(0)
  })

  it('reports an empty turn as a retryable EMPTY_RESPONSE', async () => {
    const result = await run(create(), request([user('silent')]))
    expect(result.finish).toMatchObject({ type: 'finish', reason: { kind: 'error', failure: { code: 'EMPTY_RESPONSE' } } })
  })

  it('surfaces an unknown model as MODEL_NOT_FOUND', async () => {
    expect((await run(create(), request([user('hi')], { model: 'nope' }))).finish).toMatchObject({ reason: { kind: 'error', failure: { code: 'MODEL_NOT_FOUND' } } })
  })

  it('surfaces a broken command as an in-band TRANSPORT failure', async () => {
    const broken = create(profile({ command: '/definitely/not/here' }))
    expect((await run(broken, request([user('hi')]))).finish).toMatchObject({ reason: { kind: 'error', failure: { code: 'TRANSPORT' } } })
  })

  it('uses fresh ephemeral sessions for auxiliary calls', async () => {
    const adapter = create()
    const first = user('hello')
    await run(adapter, request([first]))
    const title = await run(adapter, request([user('name this')], { purpose: 'session-title' } as Partial<GenerateOptions>))
    expect(title.text).toContain('turn 1')
    const next = await run(adapter, request([first, assistant('r'), user('more')]))
    expect(next.text).toContain('turn 2')
  })

  it('explains missing authentication and lists the agent auth methods', async () => {
    const adapter = create(profile({ env: { MOCK_REQUIRE_AUTH: '1' } }))
    expect((await run(adapter, request([user('hi')]))).finish).toMatchObject({
      reason: { kind: 'error', failure: { code: 'MISSING_CREDENTIAL', message: expect.stringContaining('one of: token') } },
    })
  })

  it('authenticates with the configured authMethod', async () => {
    const adapter = create(profile({ env: { MOCK_REQUIRE_AUTH: '1' }, authMethod: 'token' }))
    expect((await run(adapter, request([user('hi')]))).text).toContain(']: hi')
    const wrong = create(profile({ env: { MOCK_REQUIRE_AUTH: '1' }, authMethod: 'bogus' }))
    expect((await run(wrong, request([user('hi')]))).finish).toMatchObject({
      reason: { kind: 'error', failure: { code: 'MISSING_CREDENTIAL', message: expect.stringContaining('available: token') } },
    })
  })

  it('restarts the agent process when its spawn facts change', async () => {
    let current = profile()
    const adapter = new AcpAdapter(host(), () => new Map([[ROUTE, current]]))
    adapters.push(adapter)
    const first = user('hello')
    await run(adapter, request([first]))
    current = profile({ env: { CHANGED: '1' } })
    adapter.sync()
    const next = await run(adapter, request([first, assistant('r'), user('more')]))
    expect(next.text).toContain('turn 1')
  })

  it('exposes the agent thought levels and image input as model metadata', async () => {
    const textOnly = await create().resolveModel(ROUTE, 'mock-fast')
    expect(textOnly.inputModalities).toEqual(['text'])
    expect(textOnly.context).toEqual({ contextWindow: 200_000 })
    expect(textOnly.reasoning).toEqual({ efforts: [
      { id: 'low', name: 'Low' },
      { id: 'medium', name: 'Medium' },
      { id: 'high', name: 'High', description: 'Think longer' },
    ], defaultEffort: 'medium' })
    const withImages = create(profile(), host(undefined, true, async () => ({ data: new Uint8Array([1]), mediaType: 'image/png', width: 1, height: 1 })))
    expect((await withImages.listModels(ROUTE)).map(model => model.inputModalities)).toEqual([['text', 'image'], ['text', 'image'], ['text', 'image']])
    expect((await withImages.resolveModel(ROUTE, 'mock-smart')).inputModalities).toEqual(['text', 'image'])
  })

  it('reports the thought levels the agent offers for each model', async () => {
    const adapter = create()
    const [smart, fast, fallback] = await Promise.all(['mock-smart', 'mock-fast', 'default'].map(model => adapter.resolveModel(ROUTE, model)))
    expect(smart!.reasoning).toMatchObject({ defaultEffort: 'medium' })
    expect(smart!.reasoning!.efforts.map(level => level.id)).toEqual(['low', 'medium', 'high', 'max'])
    expect(fast!.reasoning!.efforts.map(level => level.id)).toEqual(['low', 'medium', 'high'])
    expect(fallback!.reasoning!.efforts.map(level => level.id)).toEqual(['low', 'medium', 'high'])
    const result = await run(adapter, request([user('probe')], { model: 'mock-smart', reasoningEffort: 'max' as any }))
    expect(result.text).toBe('effort:max|images:|probe')
  })

  it('keeps "default" on the model the agent starts on after other models ran', async () => {
    const adapter = create(profile({ env: { MOCK_LIKE_CODEBUDDY: '1' } }))
    expect((await run(adapter, request([user('hi')], { model: 'mock-smart' }))).text).toContain('echo[mock-smart|')
    // The agent now opens new sessions on mock-smart; "default" still means its own default.
    expect((await run(adapter, request([user('hi')], { model: 'default', sessionId: 'dsh-2' as any }))).text).toContain('echo[mock-fast|')
    expect((await adapter.resolveModel(ROUTE, 'default')).reasoning!.efforts.map(level => level.id)).toEqual(['low', 'medium', 'high'])
  })

  it('applies the selected reasoning effort and restores the agent default', async () => {
    const adapter = create()
    const history: any[] = [user('probe one')]
    const first = await run(adapter, request(history, { model: 'mock-fast', reasoningEffort: 'high' as any }))
    expect(first.text).toBe('effort:high|images:|probe one')
    history.push(assistant(first.text), user('probe two'))
    const second = await run(adapter, request(history, { model: 'mock-fast' }))
    expect(second.text).toBe('effort:medium|images:|probe two')
    history.push(assistant(second.text), user('probe three'))
    const unknown = await run(adapter, request(history, { model: 'mock-fast', reasoningEffort: 'max' as any }))
    expect(unknown.text).toBe('effort:medium|images:|probe three')
    expect(unknown.finish).toEqual({ type: 'finish', reason: { kind: 'stop' } })
  })

  it('learns the context window the agent reports', async () => {
    const adapter = create()
    await run(adapter, request([user('probe')], { model: 'mock-smart' }))
    expect((await adapter.resolveModel(ROUTE, 'mock-smart')).context).toEqual({ contextWindow: 123_456 })
    expect((await adapter.resolveModel(ROUTE, 'mock-fast')).context).toEqual({ contextWindow: 200_000 })
    const declared = create(profile({ models: [{ id: 'mock-smart', contextWindow: 64_000 }] }))
    await run(declared, request([user('probe')], { model: 'mock-smart' }))
    expect((await declared.resolveModel(ROUTE, 'mock-smart')).context).toEqual({ contextWindow: 64_000 })
  })

  it('reads the context window each model advertises, "default" included', async () => {
    const adapter = create(profile({ env: { MOCK_LIKE_CODEBUDDY: '1' } }))
    const [fast, smart, fallback] = await Promise.all(['mock-fast', 'mock-smart', 'default'].map(model => adapter.resolveModel(ROUTE, model)))
    expect(fast!.context).toEqual({ contextWindow: 300_000 })
    expect(smart!.context).toEqual({ contextWindow: 400_000 })
    expect(fallback!.context).toEqual({ contextWindow: 300_000 })
    // A window reported during a turn is the agent's own word for what it runs, so it wins.
    await run(adapter, request([user('probe')], { model: 'mock-smart' }))
    expect((await adapter.resolveModel(ROUTE, 'mock-smart')).context).toEqual({ contextWindow: 123_456 })
  })

  it('remembers learned context windows across restarts', async () => {
    const file = join(mkdtempSync(join(tmpdir(), 'dsh-acp-cw-')), 'nested', 'context-windows.json')
    const windows = new ContextWindows(file, silentLogger)
    const adapter = new AcpAdapter(host(), () => new Map([[ROUTE, profile()]]), windows)
    adapters.push(adapter)
    await run(adapter, request([user('probe')], { model: 'mock-smart' }))
    await windows.flush()
    expect(JSON.parse(readFileSync(file, 'utf8'))).toEqual({ [ROUTE]: { 'mock-smart': 123_456 } })
    const restarted = new AcpAdapter(host(), () => new Map([[ROUTE, profile()]]), new ContextWindows(file, silentLogger))
    adapters.push(restarted)
    expect((await restarted.resolveModel(ROUTE, 'mock-smart')).context).toEqual({ contextWindow: 123_456 })
  })

  it('infers a 1M window from a "1m" token before the agent reports one', async () => {
    const adapter = create(profile({ models: [{ id: 'mock-smart', description: 'Smart (1M context)' }] }))
    expect((await adapter.resolveModel(ROUTE, 'mock-smart')).context).toEqual({ contextWindow: 1_000_000 })
    expect((await adapter.resolveModel(ROUTE, 'mock-fast[1m]')).context).toEqual({ contextWindow: 1_000_000 })
    expect((await adapter.resolveModel(ROUTE, 'mock-fast')).context).toEqual({ contextWindow: 200_000 })
    expect(inferContextWindow('gpt-10m', 'Model 1M2')).toBeUndefined()
  })

  it('sends image attachments as ACP image blocks when the agent accepts them', async () => {
    const attachment = { attachmentId: 'sha256:0123456789abcdef', mediaType: 'image/png', width: 8, height: 8, bytes: 4 }
    const message = { id: `m${++counter}`, role: 'user', content: [{ type: 'text', text: 'probe pic' }, { type: 'image', attachment }], source: { kind: 'user' } }
    const reads: unknown[] = []
    const reader: AdapterHost['readImage'] = async (ref) => {
      reads.push(ref)
      return { data: new Uint8Array([104, 105]), mediaType: 'image/png', width: 8, height: 8 }
    }
    const withImages = await run(create(profile(), host(undefined, true, reader)), request([message]))
    expect(reads).toEqual([attachment])
    expect(withImages.text).toMatch(/^effort:medium\|images:image\/png:aGk=\|probe pic\|Image .+request preview 8x8px/)

    const textOnly = await run(create(), request([{ ...message, id: `m${++counter}` }]))
    expect(textOnly.text).toMatch(/^effort:medium\|images:\|probe pic\|\[image omitted because this model accepts text only/)
  })

  it('asks the agent over ACP which content it accepts', async () => {
    const declared = profile({ models: [{ id: 'mock-smart' }], discoverModels: false })
    // Nothing has spoken to the agent yet: unknown is not the same as text-only, so dsh is
    // told nothing rather than being told images are unsupported.
    const adapter = create(declared, imageHost())
    expect((await adapter.listModels(ROUTE))[0]!.inputModalities).toBeUndefined()
    // Resolving one exact model performs the ACP handshake and reads its promptCapabilities.
    expect((await adapter.resolveModel(ROUTE, 'mock-smart')).inputModalities).toEqual(['text', 'image'])
    expect((await adapter.listModels(ROUTE))[0]!.inputModalities).toEqual(['text', 'image'])

    const noImages = create(profile({ env: { MOCK_NO_IMAGES: '1' }, models: [{ id: 'mock-smart' }], discoverModels: false }), imageHost())
    expect((await noImages.resolveModel(ROUTE, 'mock-smart')).inputModalities).toEqual(['text'])
  })

  it('remembers the handshake answer across restarts, per spawn command', async () => {
    const file = join(mkdtempSync(join(tmpdir(), 'dsh-acp-pc-')), 'nested', 'prompt-capabilities.json')
    const learning = new PromptCapabilitiesCache(file, silentLogger)
    await create(profile(), imageHost(), learning).resolveModel(ROUTE, 'mock-smart')
    await learning.flush()
    expect(JSON.parse(readFileSync(file, 'utf8'))[ROUTE]).toMatchObject({ image: true, audio: false, embeddedContext: false })

    // A restart reports image input before anything starts the agent again.
    const restarted = create(profile({ models: [{ id: 'mock-smart' }], discoverModels: false }), imageHost(), new PromptCapabilitiesCache(file, silentLogger))
    expect((await restarted.listModels(ROUTE))[0]!.inputModalities).toEqual(['text', 'image'])

    // Pointing the route at another command makes the stored answer another agent's.
    const repointed = create(profile({ env: { CHANGED: '1' }, models: [{ id: 'mock-smart' }], discoverModels: false }), imageHost(), new PromptCapabilitiesCache(file, silentLogger))
    expect((await repointed.listModels(ROUTE))[0]!.inputModalities).toBeUndefined()
  })

  it('lets imageInput override what the agent declares', async () => {
    const forced = create(profile({ imageInput: 'force', models: [{ id: 'mock-smart' }], discoverModels: false }), imageHost())
    expect((await forced.resolveModel(ROUTE, 'mock-smart')).inputModalities).toEqual(['text', 'image'])
    const off = create(profile({ imageInput: 'off', models: [{ id: 'mock-smart' }], discoverModels: false }), imageHost())
    expect((await off.resolveModel(ROUTE, 'mock-smart')).inputModalities).toEqual(['text'])
    // Forcing it on cannot conjure bytes dsh has no attachment store to read.
    const unreadable = create(profile({ imageInput: 'force', models: [{ id: 'mock-smart' }], discoverModels: false }))
    expect((await unreadable.resolveModel(ROUTE, 'mock-smart')).inputModalities).toEqual(['text'])
  })

  it('replays images from the history when it rebuilds a session', async () => {
    const attachment = { attachmentId: 'sha256:fedcba9876543210', mediaType: 'image/png', width: 8, height: 8, bytes: 4 }
    const pictured = { id: `m${++counter}`, role: 'user', content: [{ type: 'text', text: 'look at this' }, { type: 'image', attachment }], source: { kind: 'user' } }
    const adapter = create(profile(), imageHost())
    await run(adapter, request([user('hello')]))
    // Divergent history forces a fresh session built from the whole transcript.
    const result = await run(adapter, request([pictured, assistant('from deepseek', 'deepseek-official'), user('probe now')]))
    expect(result.text).toContain('images:image/png:aGk=')
    expect(result.text).toContain('<conversation_history>')
    expect(result.text).toContain('User: look at this')
    expect(result.text.endsWith('|probe now')).toBe(true)
  })

  it('fails in shared mode when an agent allows only one session per connection', async () => {
    const adapter = create(profile({ env: { MOCK_SINGLE_SESSION: '1' } }))
    const first = await run(adapter, request([user('hello')]))
    expect(first.finish).toEqual({ type: 'finish', reason: { kind: 'stop' } })
    const title = await run(adapter, request([user('name this')], { purpose: 'session-title' } as Partial<GenerateOptions>))
    expect(title.finish).toMatchObject({ type: 'finish', reason: { kind: 'error', failure: { code: 'TRANSPORT', message: expect.stringContaining('Internal error') } } })
  })

  it('isolates chats, ephemeral turns, and probes in per-session mode without leaking processes', async () => {
    interface InspectInfo {
      pid: number
      sessionId: string
      turn: number
      model: string
      args: string[]
      serverPort: string | null
      serverHost: string | null
      text: string
    }
    const isAlive = (pid: number): boolean => {
      try {
        process.kill(pid, 0)
        return true
      }
      catch (error) {
        return (error as NodeJS.ErrnoException).code !== 'ESRCH'
      }
    }
    const waitForExit = async (pid: number, timeoutMs = 4_000): Promise<void> => {
      const deadline = Date.now() + timeoutMs
      while (Date.now() < deadline) {
        if (!isAlive(pid))
          return
        await new Promise(resolve => setTimeout(resolve, 25))
      }
      expect(isAlive(pid)).toBe(false)
    }

    const adapter = create(profile({
      processMode: 'per-session',
      env: { MOCK_SINGLE_SESSION: '1', MOCK_LIKE_CODEBUDDY: '1' },
    }))

    // Metadata probing across multiple models shares one probe process (only one session/new).
    const models = await adapter.listModels(ROUTE)
    expect(models.map(model => model.id)).toEqual(['default', 'mock-fast', 'mock-smart'])
    const [fast, smart, fallback] = await Promise.all(['mock-fast', 'mock-smart', 'default'].map(model => adapter.resolveModel(ROUTE, model)))
    expect(fast!.context).toEqual({ contextWindow: 300_000 })
    expect(smart!.context).toEqual({ contextWindow: 400_000 })
    expect(fallback!.context).toEqual({ contextWindow: 300_000 })
    expect(smart!.reasoning!.efforts.map(level => level.id)).toEqual(['low', 'medium', 'high', 'max'])

    // Main chat, a second chat, and an ephemeral title generation overlap concurrently.
    const firstMsg = user('inspect-wait main')
    const [chat1, chat2, title] = await Promise.all([
      run(adapter, request([firstMsg], { sessionId: 'dsh-1' as any, model: 'mock-smart' })),
      run(adapter, request([user('inspect-wait second')], { sessionId: 'dsh-2' as any, model: 'mock-fast' })),
      run(adapter, request([user('inspect-wait title')], { sessionId: 'dsh-1' as any, model: 'mock-fast', purpose: 'session-title' } as Partial<GenerateOptions>)),
    ])
    expect(chat1.finish).toEqual({ type: 'finish', reason: { kind: 'stop' } })
    expect(chat2.finish).toEqual({ type: 'finish', reason: { kind: 'stop' } })
    expect(title.finish).toEqual({ type: 'finish', reason: { kind: 'stop' } })

    const info1 = JSON.parse(chat1.text) as InspectInfo
    const info2 = JSON.parse(chat2.text) as InspectInfo
    const titleInfo = JSON.parse(title.text) as InspectInfo
    expect(new Set([info1.pid, info2.pid, titleInfo.pid]).size).toBe(3)
    expect(info1).toMatchObject({ turn: 1, model: 'mock-smart' })
    expect(info2).toMatchObject({ turn: 1, model: 'mock-fast' })
    expect(titleInfo).toMatchObject({ turn: 1, model: 'mock-fast' })

    // Ephemeral process is disposed immediately after its turn ends.
    await waitForExit(titleInfo.pid)

    // Subsequent turn on dsh-1 reuses its isolated process and ACP session binding.
    const chat1Next = await run(adapter, request([firstMsg, assistant(chat1.text), user('inspect follow-up')], { sessionId: 'dsh-1' as any, model: 'mock-smart' }))
    expect(chat1Next.finish).toEqual({ type: 'finish', reason: { kind: 'stop' } })
    const info1Next = JSON.parse(chat1Next.text) as InspectInfo
    expect(info1Next.pid).toBe(info1.pid)
    expect(info1Next.turn).toBe(2)

    // Rebuilding dsh-1's binding (switching model to default) replaces the process so a
    // single-session agent never sees a second session/new on the same connection.
    const switched = await run(adapter, request([firstMsg, assistant(chat1.text), user('inspect switched')], { sessionId: 'dsh-1' as any, model: 'default' }))
    expect(switched.finish).toEqual({ type: 'finish', reason: { kind: 'stop' } })
    const switchedInfo = JSON.parse(switched.text) as InspectInfo
    expect(switchedInfo.pid).not.toBe(info1.pid)
    expect(switchedInfo).toMatchObject({ turn: 1, model: 'mock-fast' })
    await waitForExit(info1.pid)

    adapter.dispose()
    await Promise.all([waitForExit(switchedInfo.pid), waitForExit(info2.pid)])
  })

  it('routes concurrent permission asks per process when isolated sessions share ACP session ids', async () => {
    const agent1 = { session: { header: { cwd: WORKSPACE } } }
    const agent2 = { session: { header: { cwd: WORKSPACE } } }
    const seen: unknown[] = []
    let release!: () => void
    const bothArrived = new Promise<void>((resolve) => {
      release = resolve
    })
    const perSessionHost: AdapterHost = {
      logger: silentLogger,
      agentOf: id => id === 'dsh-1' ? agent1 : id === 'dsh-2' ? agent2 : undefined,
      approve: async ({ agent }) => {
        seen.push(agent)
        if (seen.length === 2)
          release()
        await bothArrived
        return agent === agent1 ? 'allowed-once' : 'rejected'
      },
      readImage: undefined,
    }
    const adapter = create(profile({ processMode: 'per-session', permission: 'ask', env: { MOCK_SINGLE_SESSION: '1' } }), perSessionHost)
    const [r1, r2] = await Promise.all([
      run(adapter, request([user('please edit')], { sessionId: 'dsh-1' as any })),
      run(adapter, request([user('please edit')], { sessionId: 'dsh-2' as any })),
    ])
    expect(r1.text).toBe('permission:yes')
    expect(r2.text).toBe('permission:no')
  })

  it('disposes a pending per-session ephemeral process if aborted during startup', async () => {
    const pidFile = join(mkdtempSync(join(tmpdir(), 'dsh-acp-abort-')), 'pids.txt')
    const adapter = create(profile({
      processMode: 'per-session',
      env: { MOCK_INIT_DELAY_MS: '5000', MOCK_PID_FILE: pidFile },
    }))
    const controller = new AbortController()
    const pending = run(adapter, request([user('hello')], { purpose: 'session-title', signal: controller.signal } as Partial<GenerateOptions>))

    // Wait until the child actually spawned and recorded its PID before aborting.
    let pid = 0
    const deadline = Date.now() + 4_000
    while (Date.now() < deadline) {
      try {
        const text = readFileSync(pidFile, 'utf8').trim()
        if (text.length > 0) {
          pid = Number(text.split('\n')[0])
          break
        }
      }
      catch {}
      await new Promise(resolve => setTimeout(resolve, 20))
    }
    expect(pid).toBeGreaterThan(0)
    controller.abort()
    const result = await pending
    expect(result.finish).toMatchObject({ type: 'finish', reason: { kind: 'aborted' } })

    const killDeadline = Date.now() + 4_000
    let alive = true
    while (Date.now() < killDeadline) {
      try {
        process.kill(pid, 0)
        await new Promise(resolve => setTimeout(resolve, 25))
      }
      catch (error) {
        if ((error as NodeJS.ErrnoException).code === 'ESRCH') {
          alive = false
          break
        }
      }
    }
    expect(alive).toBe(false)
  })

  it('disposes per-session processes when processMode changes during sync', async () => {
    let current = profile({ processMode: 'per-session', env: { MOCK_SINGLE_SESSION: '1' } })
    const adapter = new AcpAdapter(host(), () => new Map([[ROUTE, current]]))
    adapters.push(adapter)
    const first = await run(adapter, request([user('inspect one')], { sessionId: 'dsh-1' as any }))
    const pid1 = (JSON.parse(first.text) as { pid: number }).pid
    current = profile({ processMode: 'shared' })
    adapter.sync()
    const deadline = Date.now() + 4_000
    let alive = true
    while (Date.now() < deadline) {
      try {
        process.kill(pid1, 0)
        await new Promise(resolve => setTimeout(resolve, 25))
      }
      catch (error) {
        if ((error as NodeJS.ErrnoException).code === 'ESRCH') {
          alive = false
          break
        }
      }
    }
    expect(alive).toBe(false)
    const second = await run(adapter, request([user('inspect two')], { sessionId: 'dsh-1' as any }))
    expect((JSON.parse(second.text) as { pid: number }).pid).not.toBe(pid1)
  })

  it('strips fixed port flags and server env vars in per-session mode', async () => {
    expect(stripPortArgs(['--acp', '--port', '3000', '--verbose'])).toEqual(['--acp', '--verbose'])
    expect(stripPortArgs(['--port=4096', '--acp'])).toEqual(['--acp'])
    expect(stripPortArgs(['--port', '--acp'])).toEqual(['--acp'])
    expect(stripServerEnv({ PATH: '/bin', SERVER__PORT: '3000', SERVER__HOST: '127.0.0.1', KEEP: '1' })).toEqual({ PATH: '/bin', KEEP: '1' })

    const isolated = create(profile({
      processMode: 'per-session',
      args: [MOCK, '--port', '4096', '--port=4097', '--keep'],
      env: { SERVER__PORT: '4096', SERVER__HOST: '127.0.0.1' },
    }))
    const isoInfo = JSON.parse((await run(isolated, request([user('inspect')]))).text) as { args: string[], serverPort: string | null, serverHost: string | null }
    expect(isoInfo.args).toEqual(['--keep'])
    expect(isoInfo.serverPort).toBeNull()
    expect(isoInfo.serverHost).toBeNull()

    const shared = create(profile({
      processMode: 'shared',
      args: [MOCK, '--port', '4096'],
      env: { SERVER__PORT: '4096', SERVER__HOST: '127.0.0.1' },
    }))
    const sharedInfo = JSON.parse((await run(shared, request([user('inspect')]))).text) as { args: string[], serverPort: string | null, serverHost: string | null }
    expect(sharedInfo.args).toEqual(['--port', '4096'])
    expect(sharedInfo.serverPort).toBe('4096')
    expect(sharedInfo.serverHost).toBe('127.0.0.1')
  })

  it('reaps grandchild processes spawned by wrapper commands on teardown', async () => {
    const pidFile = join(mkdtempSync(join(tmpdir(), 'dsh-acp-tree-')), 'grandchild.pid')
    const adapter = create(profile({
      processMode: 'per-session',
      args: [WRAPPER, MOCK],
      env: { MOCK_GRANDCHILD_PID_FILE: pidFile },
    }))
    const result = await run(adapter, request([user('hello')], { purpose: 'session-title' } as Partial<GenerateOptions>))
    expect(result.finish).toEqual({ type: 'finish', reason: { kind: 'stop' } })
    const grandchildPid = Number(readFileSync(pidFile, 'utf8').trim())
    expect(grandchildPid).toBeGreaterThan(0)

    const deadline = Date.now() + 4_000
    let alive = true
    while (Date.now() < deadline) {
      try {
        process.kill(grandchildPid, 0)
        await new Promise(resolve => setTimeout(resolve, 25))
      }
      catch (error) {
        if ((error as NodeJS.ErrnoException).code === 'ESRCH') {
          alive = false
          break
        }
      }
    }
    expect(alive).toBe(false)
  })
})

