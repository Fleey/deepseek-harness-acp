import type { ContentBlock as AcpContentBlock, PromptResponse, Usage } from '@agentclientprotocol/sdk'
import type {
  GenerateOptions,
  LlmModelInfo,
  LlmProviderInfo,
  LlmResolvedModelInfo,
  ModelModality,
  ReasoningEffortId,
  ResolvedRetryPolicy,
  StreamChunk,
  TokenUsage,
} from '@deepseek-ai/dsh-llm'
import type { AcpAgentProfile, ProcessMode } from '../../shared/types.ts'
import type { AdapterHost } from '../types/index.ts'
import type { AcpAdvertisedModel, AcpSession } from './acp-agent.ts'
import type { AcpPromptCapabilities } from './prompt-capabilities.ts'
import type { PromptImage, PromptImages } from './transcript.ts'
import type { PermissionTurn } from './permission.ts'
import { homedir } from 'node:os'
import { LlmAdapter, LlmError, resolveRetryPolicy } from '@deepseek-ai/dsh-llm'
import { PLUGIN_ID } from '../../shared/constants.ts'
import { DEFAULT_CONTEXT_WINDOW, DEFAULT_MODEL_ID } from '../config/constants.ts'
import { AcpAgentProcess, applyConfigOptions } from './acp-agent.ts'
import { addUsage, ChunkTranslator, metaUsage, usageDelta } from './chunk-translator.ts'
import { ContextWindows, inferContextWindow } from './context-windows.ts'
import { decidePermission, noteToolCall } from './permission.ts'
import { PromptCapabilitiesCache } from './prompt-capabilities.ts'
import { consumedIds, conversationOf, fullPrompt, incrementalPrompt, systemText } from './transcript.ts'

interface Binding {
  session: AcpSession
  cwd: string
  model: string
  consumed: string[]
  usage: Usage | undefined
}

interface RoutePool {
  mode: ProcessMode
  facts: string
  /** Shared process in `shared` mode; dedicated metadata-probe process in `per-session` mode. */
  primary: AcpAgentProcess | undefined
  /** `per-session` mode only: one isolated process per dsh chat session (`chat:<sessionId>`). */
  sessions: Map<string, AcpAgentProcess>
  /** `per-session` mode only: in-flight ephemeral processes, disposed right after their turn. */
  ephemeral: Set<AcpAgentProcess>
}

const TEXT_ONLY: readonly ModelModality[] = ['text']

const TEXT_AND_IMAGE: readonly ModelModality[] = ['text', 'image']

/** What a turn learned beside its stream, for {@link AcpAdapter.finish}. */
interface TurnFacts {
  permissions: PermissionTurn
  /** Usage the agent reported per model call; prompt-response usage wins over it. */
  usage: TokenUsage | undefined
  /** Whether this side asked the agent to cancel the turn. */
  cancelRequested: boolean
}

type Outcome =
  | { kind: 'response', response: PromptResponse }
  | { kind: 'error', error: unknown }
  | { kind: 'aborted' }
  | { kind: 'timeout' }

const NO_RETRY = { mode: 'normal', maxRetries: 0 } as const

const CANCEL_GRACE_MS = 5_000

const DENIED_TITLE_CHARS = 160

function spawnFacts(profile: AcpAgentProfile): string {
  return JSON.stringify([profile.command, profile.args, profile.env, profile.cwd ?? null, profile.authMethod ?? null])
}

function failure(code: string, message: string): { code: string, message: string } {
  return { code, message }
}

function failureOf(error: unknown): { code: string, message: string } {
  const known = typeof error === 'object' && error !== null ? Reflect.get(error, 'failure') as { code?: unknown, message?: unknown } | undefined : undefined
  if (typeof known?.code === 'string' && typeof known.message === 'string')
    return failure(known.code, known.message)
  return failure('TRANSPORT', error instanceof Error ? error.message : String(error))
}

export class AcpAdapter extends LlmAdapter {
  private readonly routes = new Map<string, RoutePool>()
  private readonly bindings = new Map<string, Binding>()
  private readonly turns = new WeakMap<AcpAgentProcess, Map<string, PermissionTurn>>()
  private readonly retryPolicy: ResolvedRetryPolicy = resolveRetryPolicy(NO_RETRY, `${PLUGIN_ID}: retryPolicy`)

  constructor(
    private readonly host: AdapterHost,
    private readonly profiles: () => ReadonlyMap<string, AcpAgentProfile>,
    private readonly contextWindows: ContextWindows = new ContextWindows(),
    private readonly capabilities: PromptCapabilitiesCache = new PromptCapabilitiesCache(),
  ) {
    super()
  }

  sync(): void {
    const profiles = this.profiles()
    for (const [route, pool] of this.routes) {
      const profile = profiles.get(route)
      if (profile !== undefined && pool.mode === profile.processMode && pool.facts === spawnFacts(profile))
        continue
      this.disposePool(pool)
      this.routes.delete(route)
      this.dropBindings(route)
    }
  }

  dispose(): void {
    for (const pool of this.routes.values())
      this.disposePool(pool)
    this.routes.clear()
    this.bindings.clear()
  }

  override providerInfo(provider: string): LlmProviderInfo {
    return { id: provider, name: this.profiles().get(provider)?.displayName ?? provider }
  }

  override providerRetryPolicy(): ResolvedRetryPolicy {
    return this.retryPolicy
  }

  override async listModels(provider: string): Promise<readonly LlmModelInfo[]> {
    const profile = this.profiles().get(provider)
    if (profile === undefined)
      return []
    const fallback = (): LlmModelInfo => ({ provider, id: DEFAULT_MODEL_ID, name: `${profile.displayName ?? provider} (default)`, ...this.modalities(provider) })
    if (profile.models.length > 0) {
      return profile.models.map(model => ({
        provider,
        id: model.id,
        name: model.name ?? model.id,
        ...model.description === undefined ? {} : { description: model.description },
        ...this.modalities(provider),
      }))
    }
    if (!profile.discoverModels)
      return [fallback()]
    try {
      const found = await this.advertisedModels(provider)
      if (found.length === 0)
        return [fallback()]
      return [fallback(), ...found.map(model => ({
        provider,
        id: model.id,
        name: model.name,
        ...model.description === undefined ? {} : { description: model.description },
        ...this.modalities(provider),
      }))]
    }
    catch (error) {
      this.host.logger.warn(`${PLUGIN_ID}: model discovery for ACP agent "${provider}" failed`, error)
      return [fallback()]
    }
  }

  /**
   * Ask the agent behind one configured route which models it advertises, regardless of
   * the profile's declared `models` and `discoverModels` switch. Settings surfaces use this
   * to offer the agent's own list for adoption.
   */
  async advertisedModels(provider: string, signal?: AbortSignal): Promise<readonly AcpAdvertisedModel[]> {
    const profile = this.profiles().get(provider)
    if (profile === undefined)
      throw new LlmError(`${PLUGIN_ID}: no ACP agent is configured for provider "${provider}"`, 'PROVIDER_NOT_FOUND')
    return this.primaryProcess(provider, profile).discoverModels(profile.cwd ?? homedir(), signal)
  }

  /**
   * Exact-model metadata. Capabilities come from the agent itself: accepted input from the
   * `promptCapabilities` of its ACP handshake (learned here, remembered across restarts),
   * reasoning efforts from the `thought_level` option it offers for this very model, and the
   * context window it last reported through `usage_update`, else the one its model list
   * states, else one a "1m" token in the model's id, name or description implies.
   */
  override async resolveModel(provider: string, model: string, signal?: AbortSignal): Promise<LlmResolvedModelInfo> {
    const profile = this.profiles().get(provider)
    await this.learnCapabilities(provider, signal)
    if (profile?.discoverModels === true)
      await this.learnModel(provider, profile, model, signal)
    const process = this.metadataProcess(provider)
    const configured = profile?.models.find(entry => entry.id === model)
    const advertised = process?.advertisedModels?.find(entry => entry.id === model)
    // "default" runs on whichever model the agent itself starts on.
    const agentModel = model === DEFAULT_MODEL_ID ? process?.defaultModel : model
    const advertisedWindow = process?.advertisedModels?.find(entry => entry.id === agentModel)?.contextWindow
    const efforts = process?.effortsFor(model)
    return {
      provider,
      id: model,
      name: configured?.name ?? advertised?.name ?? model,
      ...this.modalities(provider),
      context: {
        contextWindow: configured?.contextWindow
          ?? this.contextWindows.get(provider, model)
          ?? advertisedWindow
          ?? inferContextWindow(model, configured?.name, configured?.description, advertised?.name, advertised?.description)
          ?? profile?.contextWindow
          ?? DEFAULT_CONTEXT_WINDOW,
      },
      ...efforts === undefined
        ? {}
        : {
            reasoning: {
              efforts: efforts.available.map(level => ({
                id: level.id as ReasoningEffortId,
                name: level.name,
                ...level.description === undefined ? {} : { description: level.description },
              })),
              // The level a fresh session starts with. Without it the picker adds its own
              // "Default" entry, which duplicates agents that already offer one.
              ...efforts.available.some(level => level.id === efforts.initial) ? { defaultEffort: efforts.initial as ReasoningEffortId } : {},
            },
          },
    }
  }

  /**
   * Ask the agent about one model before dsh uses it: the models it advertises (with any
   * context windows they state) and the thought levels it offers for that model.
   */
  private async learnModel(provider: string, profile: AcpAgentProfile, model: string, signal?: AbortSignal): Promise<void> {
    try {
      if (this.routes.get(provider)?.primary?.advertisedModels === undefined)
        await this.advertisedModels(provider, signal)
      await this.primaryProcess(provider, profile).learnEfforts(model, profile.cwd ?? homedir(), signal)
    }
    catch (error) {
      this.host.logger.warn(`${PLUGIN_ID}: probing ACP agent "${provider}" for model metadata failed`, error)
    }
  }

  /**
   * What the route accepts as input. dsh reads an omitted `inputModalities` as "unknown" and
   * sends images through untouched, while an explicit list without `image` is a negative it
   * acts on by replacing every attachment with text before the adapter is even called. So an
   * agent whose handshake nobody has heard yet must stay silent rather than claim text only.
   */
  private modalities(provider: string): { inputModalities?: readonly ModelModality[] } {
    const mode = this.profiles().get(provider)?.imageInput ?? 'auto'
    // Without an attachment store there are no image bytes to send, whatever the agent accepts.
    if (mode === 'off' || this.host.readImage === undefined)
      return { inputModalities: TEXT_ONLY }
    if (mode === 'force')
      return { inputModalities: TEXT_AND_IMAGE }
    const known = this.promptCapabilitiesOf(provider)
    if (known === undefined)
      return {}
    return { inputModalities: known.image ? TEXT_AND_IMAGE : TEXT_ONLY }
  }

  /** The running agent's handshake answer, else the one it gave for these spawn facts before. */
  private promptCapabilitiesOf(provider: string): AcpPromptCapabilities | undefined {
    const pool = this.routes.get(provider)
    const live = pool?.primary?.promptCapabilities
    if (live !== undefined)
      return live
    if (pool !== undefined) {
      for (const process of pool.sessions.values()) {
        if (process.promptCapabilities !== undefined)
          return process.promptCapabilities
      }
    }
    const profile = this.profiles().get(provider)
    return profile === undefined ? undefined : this.capabilities.get(provider, spawnFacts(profile))
  }

  /**
   * Make sure the ACP handshake has happened at least once, since that is where an agent
   * states the content types it accepts. The answer is cached per route, so this starts an
   * agent only the first time dsh asks about a route it has never heard from.
   */
  private async learnCapabilities(provider: string, signal?: AbortSignal): Promise<void> {
    const profile = this.profiles().get(provider)
    if (profile === undefined || (profile.imageInput ?? 'auto') !== 'auto' || this.host.readImage === undefined)
      return
    if (this.promptCapabilitiesOf(provider) !== undefined)
      return
    await this.primaryProcess(provider, profile).probeCapabilities(signal).catch((error: unknown) => {
      this.host.logger.warn(`${PLUGIN_ID}: asking ACP agent "${provider}" which content it accepts failed`, error)
    })
  }

  /** Read every image the prompt wants, as base64 request versions; unreadable ones stay text. */
  private async readImages(wanted: PromptImages['wanted'], signal: AbortSignal | undefined): Promise<Map<string, PromptImage>> {
    const read = new Map<string, PromptImage>()
    const readImage = this.host.readImage
    if (readImage === undefined)
      return read
    await Promise.all([...wanted].map(async ([id, ref]) => {
      try {
        const image = await readImage(ref, signal)
        read.set(id, { data: Buffer.from(image.data).toString('base64'), mimeType: image.mediaType, width: image.width, height: image.height })
      }
      catch (error) {
        this.host.logger.warn(`${PLUGIN_ID}: could not read image attachment ${id}; sending its text handle instead`, error)
      }
    }))
    return read
  }

  override async* stream(options: GenerateOptions): AsyncIterable<StreamChunk> {
    let finished = false
    try {
      for await (const chunk of this.run(options)) {
        finished ||= chunk.type === 'finish'
        yield chunk
      }
    }
    catch (error) {
      if (finished)
        throw error
      yield { type: 'finish', reason: options.signal?.aborted ? { kind: 'aborted', failure: failure('ABORTED', 'request aborted') } : { kind: 'error', failure: failureOf(error) } }
    }
  }

  private async* run(options: GenerateOptions): AsyncIterable<StreamChunk> {
    const route = options.provider
    const profile = this.profiles().get(route)
    if (profile === undefined)
      throw new LlmError(`${PLUGIN_ID}: no ACP agent is configured for provider "${route}"`, 'PROVIDER_NOT_FOUND')
    const signal = options.signal
    if (signal?.aborted) {
      yield { type: 'finish', reason: { kind: 'aborted', failure: failure('ABORTED', 'request aborted before start') } }
      return
    }
    const purpose = Reflect.get(options, 'purpose') as string | undefined
    const dshSessionId = options.sessionId as string | undefined
    const ephemeral = dshSessionId === undefined || purpose !== undefined
    const perSession = profile.processMode === 'per-session'
    const pool = this.pool(route, profile)
    const key = `${route}\u0000${dshSessionId ?? ''}`
    const cwd = this.cwdOf(dshSessionId, profile)
    const conversation = conversationOf(options)
    const system = profile.systemPrompt === 'forward' ? systemText(options) : undefined
    const effort = options.reasoningEffort as string | undefined

    let agent: AcpAgentProcess
    let createdFreshChat = false
    let committed = false
    let images: PromptImages = { read: new Map(), wanted: new Map() }
    let binding = ephemeral ? undefined : this.bindings.get(key)
    let reused = false
    let consumedBefore: string[] = []
    let prompt: AcpContentBlock[] | undefined

    if (perSession && ephemeral) {
      agent = this.createProcess(route, profile, pool.facts)
      pool.ephemeral.add(agent)
    }
    else if (perSession) {
      const existing = pool.sessions.get(dshSessionId!)
      if (existing !== undefined && binding !== undefined && binding.session.generation === existing.generation && binding.cwd === cwd && binding.model === options.model) {
        consumedBefore = binding.consumed
        prompt = incrementalPrompt(conversation, consumedBefore, route, images)
        reused = prompt !== undefined
      }
      if (reused) {
        agent = existing!
      }
      else {
        // Single-session agents replace or stall the current session on a second `session/new`,
        // so rebuilding a binding starts a fresh process instead of reusing the old connection.
        existing?.dispose()
        this.bindings.delete(key)
        binding = undefined
        agent = this.createProcess(route, profile, pool.facts)
        pool.sessions.set(dshSessionId!, agent)
        createdFreshChat = true
      }
    }
    else {
      agent = this.primaryProcess(route, profile)
      reused = binding !== undefined && binding.session.generation === agent.generation && binding.cwd === cwd && binding.model === options.model
      consumedBefore = reused ? binding!.consumed : []
      prompt = reused ? incrementalPrompt(conversation, consumedBefore, route, images) : undefined
      if (prompt === undefined)
        reused = false
    }

    try {
      if (!reused || binding === undefined || prompt === undefined) {
        reused = false
        if (!perSession && binding !== undefined)
          agent.closeSession(binding.session)
        const session = await agent.newSession(cwd, signal)
        await agent.selectModel(session, options.model, signal)
        binding = { session, cwd, model: options.model, consumed: [], usage: undefined }
        images = { read: new Map(), wanted: new Map() }
        prompt = fullPrompt(conversation, system, images)
      }
      const wantedEffort = effort ?? binding.session.efforts?.initial
      if (wantedEffort !== undefined)
        await agent.selectEffort(binding.session, wantedEffort, signal)
      if (images.wanted.size > 0 && agent.supportsImages) {
        images = { read: await this.readImages(images.wanted, signal), wanted: new Map() }
        prompt = reused ? incrementalPrompt(conversation, consumedBefore, route, images) ?? prompt : fullPrompt(conversation, system, images)
      }
      if (!ephemeral) {
        if (this.routes.get(route) !== pool || (perSession && pool.sessions.get(dshSessionId!) !== agent))
          throw new LlmError(`${PLUGIN_ID}: ACP agent "${route}" restarted during the request`, 'TRANSPORT')
        this.bindings.set(key, binding)
        committed = true
      }
      binding.consumed = consumedIds(conversation)

      const session = binding.session
      const processTurns = this.turns.get(agent)
      const translator = new ChunkTranslator(profile.showToolCalls)
      const queue: StreamChunk[] = []
      let outcome: Outcome | undefined
      let wake: (() => void) | undefined
      const notify = (): void => {
        wake?.()
        wake = undefined
      }
      const settle = (next: Outcome): void => {
        outcome ??= next
        notify()
      }

      const facts: TurnFacts = { permissions: { dshSessionId, signal, tools: new Map() }, usage: undefined, cancelRequested: false }

      let idleTimer: NodeJS.Timeout | undefined
      const armIdle = (): void => {
        if (profile.idleTimeoutMs <= 0)
          return
        clearTimeout(idleTimer)
        idleTimer = setTimeout(() => {
          facts.cancelRequested = true
          agent.cancel(session)
          settle({ kind: 'timeout' })
        }, profile.idleTimeoutMs)
      }
      let cancelTimer: NodeJS.Timeout | undefined
      const onAbort = (): void => {
        facts.cancelRequested = true
        agent.cancel(session)
        cancelTimer = setTimeout(() => settle({ kind: 'aborted' }), CANCEL_GRACE_MS)
      }

      processTurns?.set(session.sessionId, facts.permissions)
      signal?.addEventListener('abort', onAbort, { once: true })
      armIdle()
      const model = binding.model
      agent.prompt(session, prompt, (update) => {
        armIdle()
        noteToolCall(facts.permissions.tools, update)
        if (update.sessionUpdate === 'usage_update') {
          if (update.size > 0)
            this.contextWindows.set(route, model, update.size)
          const call = metaUsage(update._meta)
          if (call !== undefined)
            facts.usage = addUsage(facts.usage, call)
        }
        else if (update.sessionUpdate === 'config_option_update') {
          applyConfigOptions(session, update.configOptions)
        }
        queue.push(...translator.push(update))
        notify()
      }).then(
        response => settle({ kind: 'response', response }),
        error => settle({ kind: 'error', error }),
      )

      try {
        while (true) {
          while (queue.length > 0)
            yield queue.shift()!
          if (outcome !== undefined)
            break
          await new Promise<void>((resolve) => {
            wake = resolve
          })
        }
        yield* translator.close()
        yield* this.finish(outcome, translator, binding, ephemeral, signal, facts)
      }
      finally {
        clearTimeout(idleTimer)
        clearTimeout(cancelTimer)
        signal?.removeEventListener('abort', onAbort)
        if (processTurns?.get(session.sessionId) === facts.permissions)
          processTurns.delete(session.sessionId)
        if (outcome === undefined)
          agent.cancel(session)
        if (ephemeral && !perSession)
          agent.closeSession(session)
      }
    }
    finally {
      if (perSession && ephemeral) {
        pool.ephemeral.delete(agent)
        agent.dispose()
      }
      else if (createdFreshChat && !committed) {
        if (pool.sessions.get(dshSessionId!) === agent)
          pool.sessions.delete(dshSessionId!)
        agent.dispose()
      }
    }
  }

  private* finish(outcome: Outcome, translator: ChunkTranslator, binding: Binding, ephemeral: boolean, signal: AbortSignal | undefined, facts: TurnFacts): Iterable<StreamChunk> {
    if (outcome.kind === 'error') {
      if (signal?.aborted) {
        yield { type: 'finish', reason: { kind: 'aborted', failure: failure('ABORTED', 'request aborted') } }
        return
      }
      throw outcome.error
    }
    let usage = facts.usage
    if (outcome.kind === 'response' && outcome.response.usage != null) {
      usage = usageDelta(outcome.response.usage, ephemeral ? undefined : binding.usage)
      binding.usage = outcome.response.usage
    }
    if (usage !== undefined)
      yield { type: 'usage', usage }
    if (outcome.kind === 'timeout') {
      yield { type: 'finish', reason: { kind: 'error', failure: failure('TIMEOUT', `ACP agent was idle for longer than the configured idleTimeoutMs`) } }
      return
    }
    if (outcome.kind === 'aborted') {
      yield { type: 'finish', reason: { kind: 'aborted', failure: failure('ABORTED', 'request aborted') } }
      return
    }
    const { response } = outcome
    switch (response.stopReason) {
      case 'end_turn':
        yield translator.emittedBlocks === 0
          ? { type: 'finish', reason: { kind: 'error', failure: failure('EMPTY_RESPONSE', 'ACP agent ended the turn without any content') } }
          : { type: 'finish', reason: { kind: 'stop' } }
        return
      case 'max_tokens':
        yield { type: 'finish', reason: { kind: 'max-tokens' } }
        return
      case 'cancelled':
        yield this.cancelled(translator, facts)
        return
      case 'refusal':
        yield { type: 'finish', reason: { kind: 'error', failure: failure('REFUSAL', 'ACP agent refused the request') } }
        return
      default:
        yield { type: 'finish', reason: { kind: 'error', failure: failure('MAX_TURN_REQUESTS', `ACP agent stopped: ${response.stopReason}`) } }
    }
  }

  /**
   * A turn the agent reports as cancelled. Agents end a turn that way when a tool call is
   * refused, and CodeBuddy also reports the turn after such a refusal as cancelled although
   * it answered in full, so only a cancel this side asked for is an abort.
   */
  private cancelled(translator: ChunkTranslator, facts: TurnFacts): StreamChunk {
    const denied = facts.permissions.denied
    if (denied !== undefined) {
      const title = denied.length > DENIED_TITLE_CHARS ? `${denied.slice(0, DENIED_TITLE_CHARS)}…` : denied
      return { type: 'finish', reason: { kind: 'error', failure: failure('PERMISSION_DENIED', `ACP agent ended the turn because permission was denied for: ${title}`) } }
    }
    if (!facts.cancelRequested && translator.emittedBlocks > 0)
      return { type: 'finish', reason: { kind: 'stop' } }
    return { type: 'finish', reason: { kind: 'aborted', failure: failure('ABORTED', 'ACP agent cancelled the turn') } }
  }

  private pool(route: string, profile: AcpAgentProfile): RoutePool {
    const existing = this.routes.get(route)
    if (existing !== undefined)
      return existing
    const created: RoutePool = {
      mode: profile.processMode,
      facts: spawnFacts(profile),
      primary: undefined,
      sessions: new Map(),
      ephemeral: new Set(),
    }
    this.routes.set(route, created)
    return created
  }

  private primaryProcess(route: string, profile: AcpAgentProfile): AcpAgentProcess {
    const pool = this.pool(route, profile)
    pool.primary ??= this.createProcess(route, profile, pool.facts)
    return pool.primary
  }

  private metadataProcess(provider: string): AcpAgentProcess | undefined {
    const pool = this.routes.get(provider)
    if (pool === undefined)
      return undefined
    if (pool.primary !== undefined)
      return pool.primary
    for (const process of pool.sessions.values()) {
      if (process.advertisedModels !== undefined || process.defaultModel !== undefined)
        return process
    }
    return undefined
  }

  private createProcess(route: string, profile: AcpAgentProfile, facts: string): AcpAgentProcess {
    const turns = new Map<string, PermissionTurn>()
    const process = new AcpAgentProcess({
      route,
      profile: () => this.profiles().get(route) ?? profile,
      logger: this.host.logger,
      // Remember the handshake answer against the facts that produced it: a route repointed
      // at another command answers for another agent.
      onCapabilities: (capabilities) => {
        const current = this.profiles().get(route)
        if (current !== undefined && spawnFacts(current) === facts)
          this.capabilities.set(route, facts, capabilities)
      },
      onPermission: (sessionId, request) => decidePermission(
        this.host,
        route,
        (this.profiles().get(route) ?? profile).permission,
        turns.get(sessionId),
        request,
      ),
    })
    this.turns.set(process, turns)
    return process
  }

  private disposePool(pool: RoutePool): void {
    pool.primary?.dispose()
    pool.primary = undefined
    for (const process of pool.sessions.values())
      process.dispose()
    pool.sessions.clear()
    for (const process of pool.ephemeral)
      process.dispose()
    pool.ephemeral.clear()
  }

  private cwdOf(dshSessionId: string | undefined, profile: AcpAgentProfile): string {
    const sessionCwd = dshSessionId === undefined ? undefined : this.host.agentOf(dshSessionId)?.session.header.cwd
    return sessionCwd ?? profile.cwd ?? homedir()
  }

  private dropBindings(route: string): void {
    for (const key of this.bindings.keys()) {
      if (key.startsWith(`${route}\u0000`))
        this.bindings.delete(key)
    }
  }
}
