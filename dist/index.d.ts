import z from "@deepseek-ai/schemastery";
import { GenerateOptions, LlmAdapter, LlmModelInfo, LlmProviderInfo, LlmResolvedModelInfo, ResolvedRetryPolicy, StreamChunk } from "@deepseek-ai/dsh-llm";
import { Context } from "@deepseek-ai/cordis";
import { Volatile } from "@deepseek-ai/cosmokit";

//#region src/shared/types.d.ts
/** Profile shapes shared by the host schema and the client settings editor. */
type PermissionPolicy = 'ask' | 'allow' | 'read-only' | 'reject';
type SystemPromptMode = 'drop' | 'forward';
/**
 * Whether the route offers image input. `auto` follows the `promptCapabilities` the agent
 * declares in its ACP handshake; the other two override an agent that misreports them.
 */
type ImageInputMode = 'auto' | 'force' | 'off';
/**
 * How subprocesses are scoped for a route. `shared` keeps one process for every session on
 * the route; `per-session` isolates each dsh chat session, each ephemeral turn (disposed
 * right after it finishes), and metadata probing into separate processes, for agents whose
 * stdio host allows only one active ACP session per connection (such as CodeBuddy / WorkBuddy).
 */
type ProcessMode = 'shared' | 'per-session';
interface AcpModelProfile {
  id: string;
  name?: string;
  description?: string;
  contextWindow?: number;
}
interface AcpAgentProfile {
  displayName?: string;
  command: string;
  args: string[];
  env: Record<string, string>;
  cwd?: string;
  authMethod?: string;
  models: AcpModelProfile[];
  discoverModels: boolean;
  permission: PermissionPolicy;
  imageInput: ImageInputMode;
  processMode: ProcessMode;
  systemPrompt: SystemPromptMode;
  showToolCalls: boolean;
  contextWindow: number;
  startupTimeoutMs: number;
  idleTimeoutMs: number;
}
//#endregion
//#region src/host/config/schema.d.ts
type AgentProfiles = Record<string, AcpAgentProfile>;
interface Config {
  /**
   * Volatile so DSH 0.2 settings serve it as an editable form and commit edits in place
   * (`loader/volatile-update`) instead of restarting the plugin.
   */
  agents: Volatile<AgentProfiles>;
}
declare const AcpAgentProfile: z<AcpAgentProfile>;
declare const Config: z<{
  agents: AgentProfiles;
}, Config>;
//#endregion
//#region src/host/apply.d.ts
declare module '@deepseek-ai/cordis' {
  interface Events {
    /** 0.2 Loader: volatile config fields of this fiber were committed in place. */
    'loader/volatile-update': (paths: string[][]) => void;
  }
}
declare function apply(ctx: Context, config: Config): void;
//#endregion
//#region src/host/types/index.d.ts
interface HostLogger {
  info: (...args: unknown[]) => void;
  warn: (...args: unknown[]) => void;
  error: (...args: unknown[]) => void;
}
type ApprovalOutcome = 'allowed-once' | 'rejected' | 'cancelled' | 'unavailable';
interface HostAgent {
  readonly session: {
    readonly header: {
      readonly cwd?: string;
    };
  };
}
interface ApprovalRequest {
  agent: HostAgent;
  toolName: string;
  reason?: string;
  signal?: AbortSignal;
}
/** One image attachment re-encoded for a model request. */
interface HostImage {
  data: Uint8Array;
  mediaType: string;
  width: number;
  height: number;
}
interface AdapterHost {
  logger: HostLogger;
  agentOf: (sessionId: string) => HostAgent | undefined;
  approve: ((request: ApprovalRequest) => Promise<ApprovalOutcome>) | undefined;
  /** Whether the session runs under dsh's full access: no sandbox and no approval prompts. */
  fullAccess?: (agent: HostAgent) => boolean;
  /** Request-sized bytes of one image attachment; absent when no attachment store is mounted. */
  readImage: ((ref: unknown, signal?: AbortSignal) => Promise<HostImage>) | undefined;
}
//#endregion
//#region src/host/service/prompt-capabilities.d.ts
/**
 * The prompt content one ACP agent accepts, exactly as its `initialize` answer declares it.
 * ACP has no other place to ask: an agent states its accepted content types once, during
 * the handshake, so the answer is learned by starting the agent and kept afterwards.
 */
interface AcpPromptCapabilities {
  image: boolean;
  audio: boolean;
  embeddedContext: boolean;
}
/**
 * Prompt capabilities agents answered with during `initialize`, keyed by route. dsh asks a
 * route what input it accepts before the user can attach anything, which is earlier than the
 * first turn that would start the agent; with a `file` the last answer survives restarts, so
 * a route reports image input straight away instead of claiming text only until it is used.
 *
 * Each entry remembers the spawn facts it came from: a route pointed at a different command
 * answers for a different agent, so its stored answer is ignored until the new one speaks.
 */
declare class PromptCapabilitiesCache {
  private readonly file?;
  private readonly logger?;
  private readonly entries;
  private saving;
  constructor(file?: string | undefined, logger?: HostLogger | undefined);
  get(route: string, facts: string): AcpPromptCapabilities | undefined;
  set(route: string, facts: string, capabilities: AcpPromptCapabilities): void;
  /** Settles once every answer stored so far is on disk. */
  flush(): Promise<void>;
}
//#endregion
//#region src/host/service/acp-agent.d.ts
interface AcpAdvertisedModel {
  id: string;
  name: string;
  description?: string;
  /** The model's context window, when the agent states it ahead of any turn. */
  contextWindow?: number;
}
//#endregion
//#region src/host/service/context-windows.d.ts
/**
 * Context window sizes agents reported through `usage_update`, keyed by route and model.
 * dsh resolves a model's window before each request, so a size learned only in memory
 * leaves the first turn after every restart on the configured default; with a `file`
 * the sizes survive restarts.
 */
declare class ContextWindows {
  private readonly file?;
  private readonly logger?;
  private readonly sizes;
  private saving;
  constructor(file?: string | undefined, logger?: HostLogger | undefined);
  get(route: string, model: string): number | undefined;
  set(route: string, model: string, size: number): void;
  /** Settles once every size set so far is on disk. */
  flush(): Promise<void>;
}
//#endregion
//#region src/host/service/acp-adapter.d.ts
declare class AcpAdapter extends LlmAdapter {
  private readonly host;
  private readonly profiles;
  private readonly contextWindows;
  private readonly capabilities;
  private readonly routes;
  private readonly bindings;
  private readonly turns;
  private readonly retryPolicy;
  constructor(host: AdapterHost, profiles: () => ReadonlyMap<string, AcpAgentProfile>, contextWindows?: ContextWindows, capabilities?: PromptCapabilitiesCache);
  sync(): void;
  dispose(): void;
  providerInfo(provider: string): LlmProviderInfo;
  providerRetryPolicy(): ResolvedRetryPolicy;
  listModels(provider: string): Promise<readonly LlmModelInfo[]>;
  /**
   * Ask the agent behind one configured route which models it advertises, regardless of
   * the profile's declared `models` and `discoverModels` switch. Settings surfaces use this
   * to offer the agent's own list for adoption.
   */
  advertisedModels(provider: string, signal?: AbortSignal): Promise<readonly AcpAdvertisedModel[]>;
  /**
   * Exact-model metadata. Capabilities come from the agent itself: accepted input from the
   * `promptCapabilities` of its ACP handshake (learned here, remembered across restarts),
   * reasoning efforts from the `thought_level` option it offers for this very model, and the
   * context window it last reported through `usage_update`, else the one its model list
   * states, else one a "1m" token in the model's id, name or description implies.
   */
  resolveModel(provider: string, model: string, signal?: AbortSignal): Promise<LlmResolvedModelInfo>;
  /**
   * Ask the agent about one model before dsh uses it: the models it advertises (with any
   * context windows they state) and the thought levels it offers for that model.
   */
  private learnModel;
  /**
   * What the route accepts as input. dsh reads an omitted `inputModalities` as "unknown" and
   * sends images through untouched, while an explicit list without `image` is a negative it
   * acts on by replacing every attachment with text before the adapter is even called. So an
   * agent whose handshake nobody has heard yet must stay silent rather than claim text only.
   */
  private modalities;
  /** The running agent's handshake answer, else the one it gave for these spawn facts before. */
  private promptCapabilitiesOf;
  /**
   * Make sure the ACP handshake has happened at least once, since that is where an agent
   * states the content types it accepts. The answer is cached per route, so this starts an
   * agent only the first time dsh asks about a route it has never heard from.
   */
  private learnCapabilities;
  /** Read every image the prompt wants, as base64 request versions; unreadable ones stay text. */
  private readImages;
  stream(options: GenerateOptions): AsyncIterable<StreamChunk>;
  private run;
  private finish;
  /**
   * A turn the agent reports as cancelled. Agents end a turn that way when a tool call is
   * refused, and CodeBuddy also reports the turn after such a refusal as cancelled although
   * it answered in full, so only a cancel this side asked for is an abort.
   */
  private cancelled;
  private pool;
  private primaryProcess;
  private metadataProcess;
  private createProcess;
  private disposePool;
  private cwdOf;
  private dropBindings;
}
//#endregion
//#region src/index.d.ts
declare const name = "dsh-tauri-acp";
declare const inject: string[];
//#endregion
export { AcpAdapter, type AcpAgentProfile, type AcpModelProfile, Config, type ImageInputMode, type PermissionPolicy, type ProcessMode, type SystemPromptMode, apply, inject, name };