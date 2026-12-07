import type {
  ContentBlock as AcpContentBlock,
  ClientConnection,
  InitializeResponse,
  NewSessionResponse,
  PromptResponse,
  SessionConfigOption,
  RequestPermissionRequest,
  RequestPermissionResponse,
  SessionUpdate,
} from '@agentclientprotocol/sdk'
import type { ChildProcess } from 'node:child_process'
import type { AcpAgentProfile } from '../../shared/types.ts'
import type { HostLogger } from '../types/index.ts'
import type { AcpPromptCapabilities } from './prompt-capabilities.ts'
import { spawn } from 'node:child_process'
import { homedir } from 'node:os'
import process from 'node:process'
import { Readable, Writable } from 'node:stream'
import { client as createClientApp, methods, ndJsonStream, PROTOCOL_VERSION } from '@agentclientprotocol/sdk'
import { LlmError } from '@deepseek-ai/dsh-llm'
import { PLUGIN_ID } from '../../shared/constants.ts'
import { DEFAULT_MODEL_ID } from '../config/constants.ts'
import { promptCapabilitiesOf } from './prompt-capabilities.ts'

export interface AcpAdvertisedModel {
  id: string
  name: string
  description?: string
  /** The model's context window, when the agent states it ahead of any turn. */
  contextWindow?: number
}

export interface AcpSessionModels {
  configId?: string
  legacy: boolean
  current?: string
  available: AcpAdvertisedModel[]
}

/** The agent's `thought_level` config option, mapped onto dsh reasoning efforts. */
export interface AcpSessionEfforts {
  configId: string
  current?: string
  /** The level the session started with: what dsh's "Default" effort restores. */
  initial?: string
  available: AcpAdvertisedModel[]
}

export interface AcpSession {
  sessionId: string
  generation: number
  models: AcpSessionModels
  efforts?: AcpSessionEfforts
}

export type AcpPermissionHandler = (sessionId: string, request: RequestPermissionRequest) => Promise<RequestPermissionResponse>

export interface AcpAgentOptions {
  route: string
  profile: () => AcpAgentProfile
  onPermission: AcpPermissionHandler
  logger: HostLogger
  /** Every completed handshake, so the caller can remember what this agent accepts. */
  onCapabilities?: (capabilities: AcpPromptCapabilities) => void
}

interface LiveAgent {
  child: ChildProcess
  connection: ClientConnection
  init: InitializeResponse
  generation: number
}

interface PendingAgent {
  child: ChildProcess
  connection: ClientConnection
  generation: number
}

interface LegacyModels {
  currentModelId?: string
  availableModels?: Array<{ modelId: string, name?: string, description?: string | null, _meta?: Record<string, unknown> | null }>
}

/** What the agent knows about its default model and levels, read from a process's first session. */
interface AgentDefaults {
  generation: number
  model?: string
  efforts?: AcpSessionEfforts
  /** Whether switching models answers with the new model's config options. */
  configurable: boolean
}

const AUTH_REQUIRED_CODE = -32000

const STDERR_TAIL_BYTES = 4096

const KILL_GRACE_MS = 3_000

const STRIPPED_ENV_KEYS = new Set(['SERVER__PORT', 'SERVER__HOST'])

/**
 * Drop fixed-port flags (`--port <n>` / `--port=<n>`) when running multiple stdio processes
 * for one route in `per-session` mode so concurrent agents do not collide with `EADDRINUSE`.
 */
export function stripPortArgs(args: readonly string[]): string[] {
  const result: string[] = []
  for (let i = 0; i < args.length; i++) {
    const arg = args[i]!
    if (arg === '--port') {
      const next = args[i + 1]
      if (next !== undefined && !next.startsWith('-'))
        i += 1
      continue
    }
    if (arg.startsWith('--port='))
      continue
    result.push(arg)
  }
  return result
}

/** Drop fixed listener env vars (`SERVER__PORT` / `SERVER__HOST`) for `per-session` stdio spawns. */
export function stripServerEnv(env: NodeJS.ProcessEnv): NodeJS.ProcessEnv {
  const result: NodeJS.ProcessEnv = {}
  for (const [key, value] of Object.entries(env)) {
    if (STRIPPED_ENV_KEYS.has(key.toUpperCase()))
      continue
    result[key] = value
  }
  return result
}

/** Signal the spawned process group (POSIX) or process tree (Windows) so wrappers like `npx` leave no orphans. */
function signalTree(child: ChildProcess, signal: NodeJS.Signals): void {
  const pid = child.pid
  if (pid === undefined)
    return
  if (process.platform === 'win32') {
    if (child.exitCode === null && child.signalCode === null) {
      const killer = spawn('taskkill', ['/pid', String(pid), '/t', '/f'], { stdio: 'ignore', windowsHide: true })
      killer.once('error', () => {
        try {
          child.kill(signal)
        }
        catch {}
      })
    }
    return
  }
  try {
    process.kill(-pid, signal)
  }
  catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'ESRCH' && child.exitCode === null && child.signalCode === null) {
      try {
        child.kill(signal)
      }
      catch {}
    }
  }
}

function terminateTree(child: ChildProcess, force = false): void {
  if (child.pid === undefined)
    return
  if (force) {
    signalTree(child, 'SIGKILL')
    return
  }
  signalTree(child, 'SIGTERM')
  if (process.platform === 'win32' || child.exitCode !== null || child.signalCode !== null)
    return
  const timer = setTimeout(() => {
    if (child.exitCode === null && child.signalCode === null)
      signalTree(child, 'SIGKILL')
  }, KILL_GRACE_MS)
  timer.unref()
  child.once('exit', () => clearTimeout(timer))
}

function selectOption(options: readonly SessionConfigOption[] | null | undefined, category: string): { id: string, current: string, available: AcpAdvertisedModel[] } | undefined {
  const option = options?.find(item => item.category === category && item.type === 'select')
  if (option === undefined || option.type !== 'select')
    return undefined
  const available = option.options.flatMap(entry => 'group' in entry ? entry.options : [entry])
    .map(entry => ({ id: entry.value, name: entry.name, ...entry.description ? { description: entry.description } : {} }))
  return { id: option.id, current: option.currentValue, available }
}

/** Read the `thought_level` select the agent offers, if any. */
export function sessionEfforts(options: readonly SessionConfigOption[] | null | undefined): AcpSessionEfforts | undefined {
  const option = selectOption(options, 'thought_level')
  return option === undefined || option.available.length === 0 ? undefined : { configId: option.id, current: option.current, initial: option.current, available: option.available }
}

/** A copy that stays at the level the session started on, whatever later turns pick. */
function snapshotEfforts(efforts: AcpSessionEfforts): AcpSessionEfforts {
  return { ...efforts, current: efforts.initial, available: [...efforts.available] }
}

/** Fold a fresh `configOptions` list (set_config_option answer or config_option_update) into a session. */
export function applyConfigOptions(session: AcpSession, options: readonly SessionConfigOption[] | null | undefined): void {
  const model = selectOption(options, 'model')
  if (model !== undefined && session.models.configId === model.id)
    session.models.current = model.current
  const efforts = sessionEfforts(options)
  if (efforts !== undefined)
    session.efforts = { ...efforts, initial: session.efforts?.initial ?? efforts.initial }
  else if (options?.some(item => item.id === session.efforts?.configId) === false)
    delete session.efforts
}

/**
 * Context window an agent states for one model in its legacy `models` list. CodeBuddy puts
 * it in `_meta.maxInputTokens` there and nowhere else before a turn runs.
 */
function advertisedWindow(meta: Record<string, unknown> | null | undefined): number | undefined {
  const size = meta?.maxInputTokens
  return typeof size === 'number' && Number.isFinite(size) && size > 0 ? size : undefined
}

export function sessionModels(response: NewSessionResponse): AcpSessionModels {
  const legacy = Reflect.get(response, 'models') as LegacyModels | null | undefined
  const windows = new Map<string, number>()
  for (const entry of legacy?.availableModels ?? []) {
    const size = advertisedWindow(entry._meta)
    if (size !== undefined)
      windows.set(entry.modelId, size)
  }
  // Agents that send both lists keep the per-model facts in the legacy one only.
  const withWindow = (model: AcpAdvertisedModel): AcpAdvertisedModel => {
    const size = windows.get(model.id)
    return size === undefined ? model : { ...model, contextWindow: size }
  }
  const option = selectOption(response.configOptions, 'model')
  if (option !== undefined)
    return { configId: option.id, legacy: false, current: option.current, available: option.available.map(withWindow) }
  if (legacy?.availableModels !== undefined) {
    return {
      legacy: true,
      ...legacy.currentModelId === undefined ? {} : { current: legacy.currentModelId },
      available: legacy.availableModels.map(entry => withWindow({
        id: entry.modelId,
        name: entry.name ?? entry.modelId,
        ...entry.description ? { description: entry.description } : {},
      })),
    }
  }
  return { legacy: false, available: [] }
}

function describeError(error: unknown): string {
  if (error instanceof Error)
    return error.message
  if (typeof error === 'object' && error !== null && typeof Reflect.get(error, 'message') === 'string')
    return Reflect.get(error, 'message') as string
  return String(error)
}

function errorCode(error: unknown): unknown {
  return typeof error === 'object' && error !== null ? Reflect.get(error, 'code') : undefined
}

function abortError(): LlmError {
  return new LlmError('ACP request was aborted', 'ABORTED')
}

export class AcpAgentProcess {
  private live: LiveAgent | undefined
  private pending: PendingAgent | undefined
  private starting: Promise<LiveAgent> | undefined
  private generationCounter = 0
  private disposed = false
  private stderrTail = ''
  private readonly listeners = new Map<string, (update: SessionUpdate) => void>()
  private advertised: AcpAdvertisedModel[] | undefined
  private defaults: AgentDefaults | undefined
  /** Thought levels per agent model, as offered right after switching to it; null when it offers none. */
  private readonly modelEfforts = new Map<string, AcpSessionEfforts | null>()
  private probe: Promise<AcpSession> | undefined
  private probing: Promise<unknown> = Promise.resolve()

  constructor(private readonly options: AcpAgentOptions) {}

  get generation(): number {
    return this.live?.generation ?? -1
  }

  /** What the running agent said it accepts in a prompt; undefined until it has spoken. */
  get promptCapabilities(): AcpPromptCapabilities | undefined {
    const live = this.live
    return live === undefined ? undefined : promptCapabilitiesOf(live.init.agentCapabilities?.promptCapabilities)
  }

  get supportsImages(): boolean {
    return this.promptCapabilities?.image === true
  }

  /**
   * Ask the agent itself what prompt content it accepts. ACP answers that in `initialize`,
   * so the handshake alone is enough — no session and no turn.
   */
  async probeCapabilities(signal?: AbortSignal): Promise<AcpPromptCapabilities> {
    const live = await this.ensure(signal)
    return promptCapabilitiesOf(live.init.agentCapabilities?.promptCapabilities)
  }

  get advertisedModels(): readonly AcpAdvertisedModel[] | undefined {
    return this.advertised
  }

  /** The model the agent starts a fresh process on, which is what dsh's "default" model means. */
  get defaultModel(): string | undefined {
    return this.defaults?.model
  }

  /**
   * The thought levels the agent offers for one model, if it offers any. Levels differ per
   * model; one not switched to yet reads as the default model's.
   */
  effortsFor(model: string): AcpSessionEfforts | undefined {
    const id = this.agentModel(model)
    const known = id === undefined ? undefined : this.modelEfforts.get(id)
    return known === undefined ? this.defaults?.efforts : known ?? undefined
  }

  /**
   * Learn the thought levels the agent offers for one model. An agent lists only the current
   * model's levels, so this switches a shared probe session to the model once.
   */
  async learnEfforts(model: string, cwd: string, signal?: AbortSignal): Promise<void> {
    if (this.knowsEfforts(model))
      return
    await this.withAbort(this.serial(async () => {
      const session = await this.probeSession(cwd)
      if (!this.knowsEfforts(model))
        await this.selectModel(session, model)
    }), signal)
  }

  async newSession(cwd: string, signal?: AbortSignal): Promise<AcpSession> {
    const live = await this.ensure(signal)
    let response: NewSessionResponse
    try {
      response = await this.withAbort(live.connection.agent.request(methods.agent.session.new, { cwd, mcpServers: [] }), signal)
    }
    catch (error) {
      if (error instanceof LlmError)
        throw error
      if (errorCode(error) === AUTH_REQUIRED_CODE) {
        const available = (live.init.authMethods ?? []).map(method => method.id).join(', ')
        throw new LlmError(
          `${PLUGIN_ID}: ACP agent "${this.options.route}" requires authentication; sign in with the agent's own CLI or set authMethod${available.length > 0 ? ` (one of: ${available})` : ''} — ${describeError(error)}`,
          'MISSING_CREDENTIAL',
          { cause: error },
        )
      }
      throw this.transportError('session/new', error)
    }
    const models = sessionModels(response)
    if (models.available.length > 0)
      this.advertised = models.available
    const efforts = sessionEfforts(response.configOptions)
    // Agents may carry the last picked model into new sessions (CodeBuddy does), so only a
    // process's first session shows which model the agent itself starts on.
    if (this.defaults?.generation !== live.generation) {
      this.defaults = {
        generation: live.generation,
        ...models.current === undefined ? {} : { model: models.current },
        ...efforts === undefined ? {} : { efforts: snapshotEfforts(efforts) },
        configurable: models.configId !== undefined,
      }
    }
    if (models.current !== undefined)
      this.recordEfforts(models.current, efforts)
    return { sessionId: response.sessionId, generation: live.generation, models, ...efforts === undefined ? {} : { efforts } }
  }

  /** Switch a session to a model; "default" switches back to the model the agent starts on. */
  async selectModel(session: AcpSession, model: string, signal?: AbortSignal): Promise<void> {
    const target = this.agentModel(model)
    if (target === undefined || target === session.models.current)
      return
    const live = this.requireLive(session.generation)
    const { configId, legacy } = session.models
    try {
      if (configId !== undefined) {
        const response = await this.withAbort(live.connection.agent.request(methods.agent.session.setConfigOption, {
          sessionId: session.sessionId,
          configId,
          value: target,
        }), signal)
        // The levels on offer, and the one the session now sits on, belong to the new model.
        if (response.configOptions != null) {
          delete session.efforts
          applyConfigOptions(session, response.configOptions)
          this.recordEfforts(target, session.efforts)
        }
      }
      else if (legacy) {
        await this.withAbort(live.connection.agent.request('session/set_model', { sessionId: session.sessionId, modelId: target }), signal)
      }
      else {
        throw new LlmError(
          `${PLUGIN_ID}: ACP agent "${this.options.route}" does not expose model selection; use model "${DEFAULT_MODEL_ID}"`,
          'MODEL_NOT_FOUND',
        )
      }
    }
    catch (error) {
      if (error instanceof LlmError)
        throw error
      throw new LlmError(
        `${PLUGIN_ID}: ACP agent "${this.options.route}" rejected model "${target}": ${describeError(error)}`,
        'MODEL_NOT_FOUND',
        { cause: error },
      )
    }
    session.models.current = target
  }

  /**
   * Apply a dsh reasoning effort through the agent's `thought_level` option. Unknown efforts
   * (the model changed the offered levels) keep the agent's current level.
   */
  async selectEffort(session: AcpSession, effort: string, signal?: AbortSignal): Promise<void> {
    const efforts = session.efforts
    if (efforts === undefined || efforts.current === effort)
      return
    if (!efforts.available.some(level => level.id === effort)) {
      this.options.logger.warn(`${PLUGIN_ID}: ACP agent "${this.options.route}" does not offer reasoning effort "${effort}"; keeping "${efforts.current ?? 'default'}"`)
      return
    }
    const live = this.requireLive(session.generation)
    try {
      const response = await this.withAbort(live.connection.agent.request(methods.agent.session.setConfigOption, {
        sessionId: session.sessionId,
        configId: efforts.configId,
        value: effort,
      }), signal)
      efforts.current = effort
      applyConfigOptions(session, response.configOptions)
    }
    catch (error) {
      if (error instanceof LlmError)
        throw error
      throw new LlmError(`${PLUGIN_ID}: ACP agent "${this.options.route}" rejected reasoning effort "${effort}": ${describeError(error)}`, 'INVALID_REQUEST', { cause: error })
    }
  }

  async prompt(session: AcpSession, prompt: AcpContentBlock[], onUpdate: (update: SessionUpdate) => void): Promise<PromptResponse> {
    const live = this.requireLive(session.generation)
    this.listeners.set(session.sessionId, onUpdate)
    try {
      return await live.connection.agent.request(methods.agent.session.prompt, { sessionId: session.sessionId, prompt })
    }
    catch (error) {
      throw this.transportError('session/prompt', error)
    }
    finally {
      if (this.listeners.get(session.sessionId) === onUpdate)
        this.listeners.delete(session.sessionId)
    }
  }

  cancel(session: AcpSession): void {
    const live = this.live
    if (live === undefined || live.generation !== session.generation)
      return
    void live.connection.agent.notify(methods.agent.session.cancel, { sessionId: session.sessionId }).catch(() => {})
  }

  closeSession(session: AcpSession): void {
    const live = this.live
    if (live === undefined || live.generation !== session.generation)
      return
    if (!Reflect.get(live.init.agentCapabilities?.sessionCapabilities ?? {}, 'close'))
      return
    void live.connection.agent.request(methods.agent.session.close, { sessionId: session.sessionId }).catch(() => {})
  }

  async discoverModels(cwd: string, signal?: AbortSignal): Promise<readonly AcpAdvertisedModel[]> {
    if (this.advertised !== undefined)
      return this.advertised
    // Catalog reads resolve every model at once; they share one probe session.
    return this.withAbort(this.serial(async () => {
      const session = await this.probeSession(cwd)
      this.advertised ??= session.models.available
      return this.advertised
    }), signal)
  }

  restart(): void {
    this.advertised = undefined
    this.defaults = undefined
    this.modelEfforts.clear()
    this.probe = undefined
    this.teardown()
  }

  dispose(): void {
    this.disposed = true
    this.teardown()
  }

  private teardown(): void {
    const live = this.live
    const pending = this.pending
    this.live = undefined
    this.pending = undefined
    this.starting = undefined
    this.listeners.clear()
    if (pending !== undefined) {
      pending.connection.close()
      pending.child.stdin?.end()
      terminateTree(pending.child, true)
    }
    if (live !== undefined) {
      live.connection.close()
      live.child.stdin?.end()
      terminateTree(live.child)
    }
  }

  private agentModel(model: string): string | undefined {
    return model === DEFAULT_MODEL_ID ? this.defaults?.model : model
  }

  private knowsEfforts(model: string): boolean {
    // Without config options on a switch there is nothing more to learn than the default's.
    if (this.defaults?.generation === this.generation && !this.defaults.configurable)
      return true
    const id = this.agentModel(model)
    return id !== undefined && this.modelEfforts.has(id)
  }

  private recordEfforts(model: string, efforts: AcpSessionEfforts | undefined): void {
    this.modelEfforts.set(model, efforts === undefined ? null : snapshotEfforts(efforts))
  }

  /** Probes share one idle session per agent process, so reading metadata never piles up sessions. */
  private async probeSession(cwd: string): Promise<AcpSession> {
    const existing = await this.probe?.catch(() => undefined)
    if (existing !== undefined && existing.generation === this.generation)
      return existing
    this.probe = this.newSession(cwd)
    return this.probe
  }

  /** Run probe work one task at a time, since every task may switch the probe session's model. */
  private serial<T>(task: () => Promise<T>): Promise<T> {
    const run = this.probing.then(task)
    this.probing = run.catch(() => {})
    return run
  }

  private requireLive(generation: number): LiveAgent {
    const live = this.live
    if (live === undefined || live.generation !== generation)
      throw new LlmError(`${PLUGIN_ID}: ACP agent "${this.options.route}" restarted during the request`, 'TRANSPORT')
    return live
  }

  private ensure(signal?: AbortSignal): Promise<LiveAgent> {
    if (this.disposed)
      return Promise.reject(new LlmError(`${PLUGIN_ID}: ACP agent "${this.options.route}" was disposed`, 'TRANSPORT'))
    if (signal?.aborted)
      return Promise.reject(abortError())
    if (this.live !== undefined)
      return Promise.resolve(this.live)
    const starting = this.starting ??= this.start().finally(() => {
      if (this.starting === starting)
        this.starting = undefined
    })
    return this.withAbort(starting, signal)
  }

  private async start(): Promise<LiveAgent> {
    const profile = this.options.profile()
    const generation = ++this.generationCounter
    this.stderrTail = ''
    const perSession = profile.processMode === 'per-session'
    const args = perSession ? stripPortArgs(profile.args) : profile.args
    const mergedEnv: NodeJS.ProcessEnv = { ...process.env, ...profile.env }
    const env = perSession ? stripServerEnv(mergedEnv) : mergedEnv
    const child = spawn(profile.command, args, {
      cwd: profile.cwd ?? homedir(),
      env,
      stdio: ['pipe', 'pipe', 'pipe'],
      windowsHide: true,
      shell: process.platform === 'win32',
      detached: process.platform !== 'win32',
    })
    child.stderr?.setEncoding('utf8')
    child.stderr?.on('data', (chunk: string) => {
      this.stderrTail = (this.stderrTail + chunk).slice(-STDERR_TAIL_BYTES)
    })
    const exited = new Promise<never>((_, reject) => {
      child.once('error', error => reject(this.startError(`failed to spawn "${profile.command}": ${error.message}`, error)))
      child.once('exit', (code, sig) => reject(this.startError(`agent exited during startup (code ${code ?? 'null'}, signal ${sig ?? 'null'})`)))
    })
    exited.catch(() => {})

    const app = createClientApp({ name: PLUGIN_ID })
      .onNotification(methods.client.session.update, ({ params }) => {
        this.listeners.get(params.sessionId)?.(params.update)
        return Promise.resolve()
      })
      .onRequest(methods.client.session.requestPermission, ({ params }) => this.options.onPermission(params.sessionId, params))
    const connection = app.connect(ndJsonStream(
      Writable.toWeb(child.stdin!) as WritableStream<Uint8Array>,
      Readable.toWeb(child.stdout!) as ReadableStream<Uint8Array>,
    ))
    const pending: PendingAgent = { child, connection, generation }
    this.pending = pending

    let timer: NodeJS.Timeout | undefined
    const timeout = new Promise<never>((_, reject) => {
      timer = setTimeout(() => reject(this.startError(`initialize timed out after ${profile.startupTimeoutMs}ms`)), profile.startupTimeoutMs)
    })
    let init: InitializeResponse
    try {
      init = await Promise.race([
        connection.agent.request(methods.agent.initialize, {
          protocolVersion: PROTOCOL_VERSION,
          clientCapabilities: {},
          clientInfo: { name: PLUGIN_ID, version: '0.2.3' },
        }),
        exited,
        timeout,
      ])
    }
    catch (error) {
      if (this.pending === pending)
        this.pending = undefined
      connection.close()
      terminateTree(child, true)
      throw error instanceof LlmError ? error : this.startError(`initialize failed: ${describeError(error)}`, error)
    }
    finally {
      clearTimeout(timer)
    }

    if (this.disposed || this.pending !== pending) {
      connection.close()
      terminateTree(child, true)
      throw new LlmError(`${PLUGIN_ID}: ACP agent "${this.options.route}" was disposed`, 'TRANSPORT')
    }

    if (profile.authMethod !== undefined) {
      try {
        await Promise.race([connection.agent.request(methods.agent.authenticate, { methodId: profile.authMethod }), exited])
      }
      catch (error) {
        const cancelled = this.disposed || this.pending !== pending
        if (this.pending === pending)
          this.pending = undefined
        connection.close()
        terminateTree(child, true)
        if (cancelled)
          throw new LlmError(`${PLUGIN_ID}: ACP agent "${this.options.route}" was disposed`, 'TRANSPORT')
        const available = (init.authMethods ?? []).map(method => method.id).join(', ')
        throw new LlmError(
          `${PLUGIN_ID}: ACP agent "${this.options.route}" rejected authMethod "${profile.authMethod}"${available.length > 0 ? ` (available: ${available})` : ''}: ${describeError(error)}${this.stderrSuffix()}`,
          'MISSING_CREDENTIAL',
          { cause: error },
        )
      }
    }

    if (this.disposed || this.pending !== pending) {
      connection.close()
      terminateTree(child, true)
      throw new LlmError(`${PLUGIN_ID}: ACP agent "${this.options.route}" was disposed`, 'TRANSPORT')
    }
    this.pending = undefined

    const live: LiveAgent = { child, connection, init, generation }
    child.removeAllListeners('exit')
    child.once('exit', (code, sig) => {
      if (this.live === live) {
        this.options.logger.warn(`${PLUGIN_ID}: ACP agent "${this.options.route}" exited (code ${code ?? 'null'}, signal ${sig ?? 'null'})${this.stderrSuffix()}`)
        this.live = undefined
        this.listeners.clear()
        connection.close()
        signalTree(child, 'SIGTERM')
      }
    })
    this.live = live
    this.options.onCapabilities?.(promptCapabilitiesOf(init.agentCapabilities?.promptCapabilities))
    return live
  }

  private stderrSuffix(): string {
    const tail = this.stderrTail.trim()
    return tail.length === 0 ? '' : `\n${tail}`
  }

  private startError(message: string, cause?: unknown): LlmError {
    return new LlmError(
      `${PLUGIN_ID}: ACP agent "${this.options.route}" ${message}${this.stderrSuffix()}`,
      'TRANSPORT',
      cause === undefined ? undefined : { cause },
    )
  }

  private transportError(stage: string, error: unknown): LlmError {
    if (error instanceof LlmError)
      return error
    return new LlmError(
      `${PLUGIN_ID}: ACP agent "${this.options.route}" ${stage} failed: ${describeError(error)}${this.stderrSuffix()}`,
      'TRANSPORT',
      { cause: error },
    )
  }

  private withAbort<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
    if (signal === undefined)
      return promise
    if (signal.aborted)
      return Promise.reject(abortError())
    return new Promise<T>((resolve, reject) => {
      const onAbort = (): void => reject(abortError())
      signal.addEventListener('abort', onAbort, { once: true })
      promise.then(resolve, reject).finally(() => signal.removeEventListener('abort', onAbort))
    })
  }
}
