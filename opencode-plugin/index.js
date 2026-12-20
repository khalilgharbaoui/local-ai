// opencode plugin for local-ai. Keeps one local model in memory at a time across llama.cpp,
// oMLX and Ollama (two big models at once run a 48 GB Mac's GPU out of memory), adds the
// models the servers report to the "local" and "ollama" providers, and gives the agent a
// local_ai_status tool.
// Load it from opencode.json: "plugin": ["file:///path/to/local-ai/opencode-plugin"]
// Works in opencode 1.x (server) and 2.x (setup).
import { execFile } from "node:child_process"
import { homedir } from "node:os"
import { join } from "node:path"
import { promisify } from "node:util"

const LLAMA_URL = process.env.LOCAL_AI_URL ?? "http://127.0.0.1:8090"
const OLLAMA_URL = process.env.OLLAMA_URL ?? "http://127.0.0.1:11434"
const MLX_URL = process.env.LOCAL_AI_MLX_URL ?? "http://127.0.0.1:8091"
const LLAMA_PROVIDER = process.env.LOCAL_AI_PROVIDER ?? "local"
const OLLAMA_PROVIDER = process.env.LOCAL_AI_OLLAMA_PROVIDER ?? "ollama"
const MLX_PROVIDER = process.env.LOCAL_AI_MLX_PROVIDER ?? "mlx"
const STATUS_TOOL = "local_ai_status"
const STATUS_DESCRIPTION =
  "Show which local models are loaded (llama.cpp router, oMLX and Ollama) and the latest local-ai-server events and errors. Use it when the user asks about the local model server, its state or its logs."

async function request(url, body) {
  try {
    const response = await fetch(url, {
      method: body ? "POST" : "GET",
      headers: body ? { "Content-Type": "application/json" } : undefined,
      body: body ? JSON.stringify(body) : undefined,
      signal: AbortSignal.timeout(body ? 30_000 : 2_000),
    })
    if (!response.ok) return null
    const text = await response.text()
    return text ? JSON.parse(text) : {}
  } catch {
    return null
  }
}

async function llamaModels() {
  return (await request(`${LLAMA_URL}/models`))?.data ?? []
}

async function ollamaModelNames() {
  const models = (await request(`${OLLAMA_URL}/api/tags`))?.models ?? []
  return models.map((model) => model.name).filter((name) => !isEmbedding(name))
}

async function ollamaLoaded() {
  return ((await request(`${OLLAMA_URL}/api/ps`))?.models ?? []).map((model) => model.name)
}

async function mlxLoaded() {
  const models = (await request(`${MLX_URL}/v1/models/status`))?.models ?? []
  return models.filter((model) => model.loaded || model.is_loading).map((model) => model.id)
}

const isLoaded = (model) => ["loaded", "loading"].includes(model.status?.value)
const isEmbedding = (name) => name.includes("embed")
const isLocalProvider = (providerID) => [LLAMA_PROVIDER, OLLAMA_PROVIDER, MLX_PROVIDER].includes(providerID)

// Unload every chat model on every engine except the one about to answer.
async function makeRoom(providerID, modelID) {
  const unloaded = []
  for (const model of (await llamaModels()).filter(isLoaded)) {
    if (providerID === LLAMA_PROVIDER && model.id === modelID) continue
    if (await request(`${LLAMA_URL}/models/unload`, { model: model.id })) unloaded.push(`llama.cpp ${model.id}`)
  }
  for (const name of await ollamaLoaded()) {
    if ((providerID === OLLAMA_PROVIDER && name === modelID) || isEmbedding(name)) continue
    if (await request(`${OLLAMA_URL}/api/generate`, { model: name, keep_alive: 0 })) unloaded.push(`Ollama ${name}`)
  }
  for (const id of await mlxLoaded()) {
    if (providerID === MLX_PROVIDER && id === modelID) continue
    if (await request(`${MLX_URL}/v1/models/${encodeURIComponent(id)}/unload`, {})) unloaded.push(`oMLX ${id}`)
  }
  // The engines unload in the background; wait until the memory is free before the next
  // model loads, so two never overlap.
  const gone = async () =>
    !(await llamaModels()).some((model) => isLoaded(model) && unloaded.includes(`llama.cpp ${model.id}`)) &&
    !(await ollamaLoaded()).some((name) => unloaded.includes(`Ollama ${name}`)) &&
    !(await mlxLoaded()).some((id) => unloaded.includes(`oMLX ${id}`))
  for (let waited = 0; unloaded.length && waited < 15_000 && !(await gone()); waited += 250) {
    await new Promise((resolve) => setTimeout(resolve, 250))
  }
  return unloaded
}

async function status() {
  const llama = await llamaModels()
  const lines = [
    `llama.cpp (${LLAMA_URL}): ${llama.length ? llama.map((model) => `${model.id} ${model.status?.value ?? "?"}`).join(", ") : "not reachable"}`,
    `Ollama (${OLLAMA_URL}) loaded: ${(await ollamaLoaded()).join(", ") || "none"}`,
    `oMLX (${MLX_URL}) loaded: ${(await mlxLoaded()).join(", ") || "none"}`,
  ]
  try {
    const { stdout } = await promisify(execFile)(join(homedir(), ".local/bin/local-ai-logs"), ["-e"])
    lines.push("", "Latest local-ai-server events and errors:", ...stdout.trimEnd().split("\n").slice(-40))
  } catch {
    lines.push("", "local-ai-logs found no logs")
  }
  return lines.join("\n")
}

// opencode 1.x: hooks returned by server().

const NEW_MODEL = { reasoning: true, tool_call: true, temperature: true, limit: { context: 131072, output: 8192 } }
const EFFORTS = { low: { reasoningEffort: "low" }, medium: { reasoningEffort: "medium" }, high: { reasoningEffort: "high" } }

async function addServerModels(config) {
  const llama = config.provider?.[LLAMA_PROVIDER]
  if (llama) {
    llama.models ??= {}
    for (const model of await llamaModels()) {
      llama.models[model.id] ??= { name: model.id, ...structuredClone(NEW_MODEL) }
    }
  }
  const ollama = config.provider?.[OLLAMA_PROVIDER]
  if (ollama) {
    ollama.models ??= {}
    for (const name of await ollamaModelNames()) {
      ollama.models[name] ??= { name, ...structuredClone(NEW_MODEL), variants: structuredClone(EFFORTS) }
    }
  }
}

async function server({ client }) {
  const log = async (message) => {
    try {
      await client.app.log({ body: { service: "local-ai", level: "info", message } })
    } catch {}
  }
  return {
    config: addServerModels,
    "chat.params": async (input) => {
      const providerID = input.model?.providerID ?? input.provider?.info?.id
      if (!isLocalProvider(providerID)) return
      const modelID = input.model?.id ?? input.model?.modelID
      const unloaded = await makeRoom(providerID, modelID)
      if (unloaded.length) await log(`unloaded ${unloaded.join(", ")} before ${providerID}/${modelID}`)
    },
    tool: {
      [STATUS_TOOL]: { description: STATUS_DESCRIPTION, args: {}, execute: status },
    },
  }
}

// opencode 2.x: setup(ctx) registers the same three features.

// opencode 2.x discovers Ollama's models itself, but has no integration for the llama.cpp
// router, and it merges the providers in opencode.json after plugin transforms run. So the
// plugin adds the router's provider and models, and your config is merged on top of them.
function llamaModelInfo(id) {
  return {
    id,
    modelID: id,
    providerID: LLAMA_PROVIDER,
    name: id,
    capabilities: { tools: true, input: ["text"], output: ["text"], temperature: true },
    variants: [],
    time: { released: 0 },
    cost: [],
    status: "active",
    enabled: true,
    limit: { context: 131072, output: 8192 },
  }
}

function addLlamaModels(editor, modelIDs) {
  if (!modelIDs.length) return
  const record = editor.get(LLAMA_PROVIDER)
  if (!record) {
    editor.add({
      info: {
        id: LLAMA_PROVIDER,
        name: "Local (llama.cpp)",
        activation: "enabled",
        package: "@opencode/ai/providers/openai-compatible",
        settings: { apiKey: "", baseURL: `${LLAMA_URL}/v1`, provider: LLAMA_PROVIDER },
      },
      models: modelIDs.map(llamaModelInfo),
    })
    return
  }
  const known = [...record.models.values()]
  const added = modelIDs.filter((id) => !known.some((model) => model.id === id)).map(llamaModelInfo)
  if (added.length) editor.models.set(LLAMA_PROVIDER, [...known, ...added])
}

async function setup(ctx) {
  // A transform runs synchronously, so read the router's models first, as 1.x did when
  // opencode loaded its config.
  const llamaIDs = (await llamaModels()).map((model) => model.id)
  const registrations = [
    await ctx.provider.transform((editor) => addLlamaModels(editor, llamaIDs)),
    await ctx.session.hook("model.request", async (event) => {
      if (isLocalProvider(event.model.providerID)) await makeRoom(event.model.providerID, event.model.id)
    }),
    await ctx.tool.transform((editor) => {
      editor.add({
        name: STATUS_TOOL,
        description: STATUS_DESCRIPTION,
        input: { type: "object", properties: {} },
        execute: async () => ({ content: await status() }),
      })
    }),
  ]
  return async () => {
    for (const registration of registrations) await registration.dispose()
  }
}

export default { id: "opencode-local-ai", server, setup }
