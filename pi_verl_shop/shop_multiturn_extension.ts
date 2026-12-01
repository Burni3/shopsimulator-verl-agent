import { appendFileSync } from "node:fs";
import { Type } from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const SHOP_ENV_URL = process.env.SHOP_ENV_URL || "http://127.0.0.1:5000/api/shop_agent";
const SHOPPER_URL = process.env.SHOPPER_URL || "http://127.0.0.1:5001/api/shopper";
const IF_PERSONA = process.env.SHOP_IF_PERSONA === "1" || process.env.SHOP_IF_PERSONA === "true";
const parsedKeepActResults = Number.parseInt(process.env.SHOP_CONTEXT_KEEP_ACT_RESULTS || "0", 10);
const parsedMaxObsChars = Number.parseInt(process.env.SHOP_MAX_OBS_CHARS || "0", 10);
const parsedMaxShopperTurns = Number.parseInt(process.env.SHOP_MAX_SHOPPER_TURNS || "10", 10);
const parsedTaskId = Number.parseInt(process.env.SHOP_TASK_ID || "", 10);
const rolloutSessionId = process.env.SHOP_ROLLOUT_SESSION_ID || "";
const contextTracePath = process.env.SHOP_CONTEXT_TRACE_PATH || "";

if (!rolloutSessionId) {
	throw new Error("SHOP_ROLLOUT_SESSION_ID must be a non-empty string");
}
if (!Number.isInteger(parsedTaskId) || parsedTaskId < 0) {
	throw new Error("SHOP_TASK_ID must be a non-negative integer");
}

const PRUNED_SHOP_ACT_RESULT = "[旧的 shop_act 工具结果已裁剪；done=false]";
const INFRASTRUCTURE_ERROR_PREFIX = "[shop_infrastructure]";
const AGENT_ERROR_PREFIX = "[shop_agent]";

type EnvResult = {
	env_idx?: number;
	done?: boolean;
	reward?: number;
	over?: boolean;
	instruction?: string;
	instruction_simple?: string;
	goal_options?: unknown;
	user_persona?: unknown;
	error?: string;
	reward_detail?: Record<string, unknown>;
	purchase?: Record<string, unknown>;
	goal?: Record<string, unknown>;
	[key: string]: unknown;
};

type ShopperResult = {
	reply?: string;
	turn?: number;
	error?: string;
	[key: string]: unknown;
};

async function postJson<T extends { error?: string }>(
	url: string,
	label: string,
	payload: Record<string, unknown>,
	signal?: AbortSignal,
): Promise<T> {
	try {
		const response = await fetch(url, {
			method: "POST",
			headers: { "content-type": "application/json" },
			body: JSON.stringify(payload),
			signal,
		});
		if (!response.ok) throw new Error(`${label} HTTP ${response.status}: ${await response.text()}`);
		const body = (await response.json()) as { result?: T; error?: string };
		if (body.error) throw new Error(`${label} error: ${body.error}`);
		if (!body.result || typeof body.result !== "object") throw new Error(`${label} response is missing result`);
		if (body.result.error) throw new Error(`${label} error: ${body.result.error}`);
		return body.result;
	} catch (error) {
		const message = error instanceof Error ? error.message : String(error);
		if (message.startsWith(INFRASTRUCTURE_ERROR_PREFIX)) throw error;
		throw new Error(`${INFRASTRUCTURE_ERROR_PREFIX} ${message}`);
	}
}

function stripLeakedInstruction(observation: string): string {
	// Mirror upstream ShopSimulator/multi_eval/agent.py:process_observation so the
	// ground-truth hidden goal in `Instruction: [SEP] ... [SEP]` is never leaked.
	const prefix = "Instruction: [SEP]";
	const sep = "[SEP]";
	const first = observation.indexOf(prefix);
	if (first === -1) return observation;
	const second = observation.indexOf(sep, first + prefix.length);
	if (second === -1) return observation;
	return sep + observation.slice(second + sep.length);
}

function clipObservation(text: string): string {
	if (parsedMaxObsChars > 0 && text.length > parsedMaxObsChars) {
		return `${text.slice(0, parsedMaxObsChars)}\n...[观察内容过长已截断]`;
	}
	return text;
}

function record(value: unknown): Record<string, unknown> | null {
	return value && typeof value === "object" && !Array.isArray(value)
		? (value as Record<string, unknown>)
		: null;
}

function envDetails(result: EnvResult) {
	return {
		env_idx: typeof result.env_idx === "number" ? result.env_idx : null,
		done: Boolean(result.done),
		reward: typeof result.reward === "number" ? result.reward : 0,
		over: Boolean(result.over),
		reward_detail: record(result.reward_detail),
		purchase_asin: record(result.purchase)?.asin ?? null,
		goal_asin: record(result.goal)?.asin ?? null,
	};
}

export default function (pi: ExtensionAPI) {
	let envIdx: number | undefined;
	let shopperReady = false;
	let shopperTurns = 0;
	let terminalResult: EnvResult | undefined;
	let contextTraceIndex = 0;

	pi.on("context", async (event) => {
		const shopActResultIndices = parsedKeepActResults > 0
			? event.messages
				.map((message, index) => message.role === "toolResult" && message.toolName === "shop_act" ? index : -1)
				.filter((index) => index >= 0)
			: [];
		const pruneBefore = parsedKeepActResults > 0 ? Math.max(0, shopActResultIndices.length - parsedKeepActResults) : 0;
		const prunedIndices = new Set(shopActResultIndices.slice(0, pruneBefore));
		let changed = false;
		const messages = event.messages.map((message, index) => {
			if (message.role === "assistant" && Array.isArray(message.content)) {
				const content = message.content.filter((part) => part.type !== "thinking");
				if (content.length !== message.content.length) {
					changed = true;
					return { ...message, content };
				}
			}
			if (prunedIndices.has(index) && message.role === "toolResult") {
				changed = true;
				return {
					...message,
					content: [{ type: "text", text: PRUNED_SHOP_ACT_RESULT }],
				};
			}
			return message;
		});
		if (contextTracePath) {
			appendFileSync(contextTracePath, `${JSON.stringify({
				schema_version: 1,
				request_index: contextTraceIndex++,
				compression_version: parsedKeepActResults > 0 ? `keep-last-${parsedKeepActResults}-shop-act-results-v1` : "no-prune-tito-v1",
				messages,
			})}\n`, { encoding: "utf8", mode: 0o600 });
		}
		return changed ? { messages } : undefined;
	});

	pi.registerTool({
		name: "shop_reset",
		label: "Start user-interactive shopping task",
		description: "Start the shopping task and get the shopper's initial vague request. Call exactly once first.",
		executionMode: "sequential",
		parameters: Type.Object({}, { additionalProperties: false }),
		async execute(_id, _params, signal) {
			if (envIdx !== undefined || terminalResult !== undefined) {
				throw new Error(`${AGENT_ERROR_PREFIX} shop_reset has already been called`);
			}
			const envResult = await postJson<EnvResult>(
				SHOP_ENV_URL,
				"ShopSimulator",
				{ action: "reset", idx: parsedTaskId, rollout_session_id: rolloutSessionId },
				signal,
			);
			if (typeof envResult.env_idx !== "number") {
				throw new Error(`${INFRASTRUCTURE_ERROR_PREFIX} ShopSimulator reset did not return env_idx`);
			}
			envIdx = envResult.env_idx;

			// Hidden full instruction goes ONLY to the ShopperSimulator, never directly to the Agent.
			const hiddenInstruction = IF_PERSONA && envResult.instruction_simple
				? String(envResult.instruction_simple)
				: String(envResult.instruction || "");
			const shopperInit = await postJson<ShopperResult>(
				SHOPPER_URL,
				"ShopperSimulator",
				{
					action: "init",
					rollout_session_id: rolloutSessionId,
					task_id: parsedTaskId,
					instruction: hiddenInstruction,
					goal_options: envResult.goal_options ?? [],
				},
				signal,
			);
			shopperReady = true;
			const parts: string[] = [];
			if (IF_PERSONA && envResult.user_persona) {
				parts.push(`用户个人文档: ${JSON.stringify(envResult.user_persona)}`);
			}
			parts.push(`Shopper: ${String(shopperInit.reply || "你好，我想买件商品。")}`);
			parts.push("搜索功能是否可用: True\n可点击的按钮: []");
			return {
				content: [{ type: "text", text: parts.join("\n\n") }],
				details: {
					...envDetails(envResult),
					shopper_initialized: true,
				},
			};
		},
	});

	pi.registerTool({
		name: "ask_shopper",
		label: "Ask shopper",
		description: "Ask the shopper a question to clarify requirements, budget, attributes, or confirm a product.",
		executionMode: "sequential",
		parameters: Type.Object({ message: Type.String({ minLength: 1 }) }, { additionalProperties: false }),
		async execute(_id, params, signal) {
			if (terminalResult !== undefined) {
				return {
					content: [{ type: "text", text: "[environment already terminal; shopper conversation closed]" }],
					details: { ...envDetails(terminalResult), terminal_noop: true },
				};
			}
			if (!shopperReady || envIdx === undefined) {
				throw new Error(`${AGENT_ERROR_PREFIX} Call shop_reset before ask_shopper`);
			}
			if (shopperTurns >= parsedMaxShopperTurns) {
				return {
					content: [{
						type: "text",
						text: "Shopper: 我已经把需求说得很清楚了，麻烦你直接帮我挑最合适的商品下单吧，不用再问了。",
					}],
					details: { shopper_turn: shopperTurns, shopper_capped: true },
				};
			}
			shopperTurns += 1;
			const reply = await postJson<ShopperResult>(
				SHOPPER_URL,
				"ShopperSimulator",
				{
					action: "step",
					rollout_session_id: rolloutSessionId,
					message: params.message,
				},
				signal,
			);
			return {
				content: [{ type: "text", text: `Shopper: ${String(reply.reply || "")}` }],
				details: { shopper_turn: shopperTurns },
			};
		},
	});

	pi.registerTool({
		name: "shop_act",
		label: "Act in shop",
		description: "Send one native ShopSimulator action, for example search[...] or click[...].",
		executionMode: "sequential",
		parameters: Type.Object({ action: Type.String({ minLength: 1 }) }, { additionalProperties: false }),
		async execute(_id, params, signal) {
			if (terminalResult !== undefined) {
				return {
					content: [{ type: "text", text: "[environment already terminal; action ignored]" }],
					details: { ...envDetails(terminalResult), terminal_noop: true },
				};
			}
			if (envIdx === undefined) throw new Error(`${AGENT_ERROR_PREFIX} Call shop_reset before shop_act`);
			const result = await postJson<EnvResult>(
				SHOP_ENV_URL,
				"ShopSimulator",
				{ action: "interact", env_idx: envIdx, response: params.action, rollout_session_id: rolloutSessionId },
				signal,
			);
			const resultDetails = envDetails(result);
			if (result.done || result.over) {
				terminalResult = result;
				envIdx = undefined;
				if (shopperReady) {
					shopperReady = false;
					void postJson(SHOPPER_URL, "ShopperSimulator", {
						action: "release_one",
						rollout_session_id: rolloutSessionId,
					}).catch(() => undefined);
				}
			}
			const rawObs = String(result.instruction || result.message || "");
			const cleanObs = result.done ? rawObs : stripLeakedInstruction(rawObs);
			return {
				content: [{ type: "text", text: clipObservation(cleanObs) }],
				details: resultDetails,
			};
		},
	});

	pi.on("session_shutdown", async () => {
		const allocated = envIdx;
		envIdx = undefined;
		if (allocated !== undefined) {
			try {
				await postJson(SHOP_ENV_URL, "ShopSimulator", {
					action: "release_one",
					env_idx: allocated,
					rollout_session_id: rolloutSessionId,
				});
			} catch (error) {
				console.error(`[shop_multiturn_extension] failed to release env ${allocated}:`, error);
			}
		}
		if (shopperReady) {
			shopperReady = false;
			try {
				await postJson(SHOPPER_URL, "ShopperSimulator", {
					action: "release_one",
					rollout_session_id: rolloutSessionId,
				});
			} catch (error) {
				console.error(`[shop_multiturn_extension] failed to release shopper ${rolloutSessionId}:`, error);
			}
		}
	});
}
