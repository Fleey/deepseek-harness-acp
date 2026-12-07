/** Profile shapes shared by the host schema and the client settings editor. */

export type PermissionPolicy = 'ask' | 'allow' | 'read-only' | 'reject'

export type SystemPromptMode = 'drop' | 'forward'

/**
 * Whether the route offers image input. `auto` follows the `promptCapabilities` the agent
 * declares in its ACP handshake; the other two override an agent that misreports them.
 */
export type ImageInputMode = 'auto' | 'force' | 'off'

/**
 * How subprocesses are scoped for a route. `shared` keeps one process for every session on
 * the route; `per-session` isolates each dsh chat session, each ephemeral turn (disposed
 * right after it finishes), and metadata probing into separate processes, for agents whose
 * stdio host allows only one active ACP session per connection (such as CodeBuddy / WorkBuddy).
 */
export type ProcessMode = 'shared' | 'per-session'

export interface AcpModelProfile {
  id: string
  name?: string
  description?: string
  contextWindow?: number
}

export interface AcpAgentProfile {
  displayName?: string
  command: string
  args: string[]
  env: Record<string, string>
  cwd?: string
  authMethod?: string
  models: AcpModelProfile[]
  discoverModels: boolean
  permission: PermissionPolicy
  imageInput: ImageInputMode
  processMode: ProcessMode
  systemPrompt: SystemPromptMode
  showToolCalls: boolean
  contextWindow: number
  startupTimeoutMs: number
  idleTimeoutMs: number
}
