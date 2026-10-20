#!/usr/bin/env python
"""LLM-driven case-study run: Claude Sonnet 5.5 (Anthropic Messages API) drives the ChatSpatial MCP server over stdio.

One run = one fresh MCP server process + one conversation. The client is an ordinary MCP client: it starts
`python -m chatspatial server --transport stdio`, lists the tools and offers every tool with its published JSON schema
to the model (native tool use). API settings are those of the paper's DLPFC head-to-head ChatSpatial arm
(expBX_chatspatial_agent.py, Anthropic path): model claude-sonnet-5-5, provider defaults (no temperature, no thinking
or effort parameter, so the model's default adaptive thinking and effort), tool_choice not sent (auto), max_tokens
16000 per response, anthropic SDK client with max_retries 6 and timeout 600 s, the same system text (role paragraph +
server instructions), prompt-cache breakpoints on the last tool, the system text and the newest message, and the full
assistant content (thinking blocks included) appended unchanged. Tool results are returned as tool_result blocks with
the MCP content (text and images) and is_error.

Client rules for the multi-part requests (fixed before the runs; recorded in the setup record):
  * The user turns of the request file are sent one after another in the same conversation; within a user turn the
    model calls tools until it answers without a tool call.
  * Each user turn asks the model to end with the line DONE_MARK once the turn's work is finished. If the model stops
    without it, the client sends NUDGE (at most MAX_NUDGES times per user turn).
  * Limits: MAX_CALLS_PER_TURN model responses per user turn, MAX_WALL seconds per run, and a hard spending stop:
    before every request the USD cost of all requests of all runs sharing the ledger file is summed; at or above
    SPEND_STOP - SPEND_MARGIN no further request is sent (SPEND_MARGIN covers one maximal request).
  * After each successful analyze_cell_communication call the client exports that dataset
    (OUT/harness_export/ccc_seq<N>_<id>.h5ad), because a later call on the same dataset replaces the stored result;
    after the conversation it exports every dataset id seen in the conversation (OUT/harness_export/<id>.h5ad).
    These exports are recorded as harness calls and are not seen by the model.
The API key is read at run time from ~/.config/chatspatial/anthropic_key (as the benchmark harness) and is never
printed, logged or passed to the MCP server process.

Outputs (OUT): transcript.jsonl (setup, every request and response with usage and cost, every tool call with
arguments and full result text, nudges), tool_calls.jsonl (one record per tool call), result.json, server_stderr.log,
harness_export/*.h5ad.
Usage: casellm_sonnet.py --requests REQUESTS.json --out_dir OUT --ledger LEDGER.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import fcntl
import importlib.metadata as md
import json
import os
import platform
import socket
import sys
import time
import traceback
from pathlib import Path

import anthropic
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

MODEL = "claude-sonnet-5-5"
MAX_TOKENS = 16000
PRICE = {"input": 2.00, "output": 10.00, "cache_read": 0.20, "cache_write_5m": 2.50}  # USD per MTok
SYSTEM_PREFIX = (
    "You are an assistant for spatial transcriptomics analysis. You are connected to the "
    "ChatSpatial MCP server and can use its tools. Carry out the user's request with these tools "
    "and report the outcome to the user."
)
DONE_MARK = "STEP COMPLETE"
NUDGE = ("Please continue and carry out the remaining steps of my last message with the tools. "
         f"Do not ask me for confirmation. When everything in that message is done, end your reply with the line "
         f"{DONE_MARK}.")
MAX_NUDGES = 3
MAX_CALLS_PER_TURN = 200
MAX_WALL = 12 * 3600
SPEND_STOP, SPEND_MARGIN = 60.0, 1.5


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")


def jdump(path: Path, rec: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")
        f.flush()


def usage_cost(u: dict) -> float:
    return ((u.get("input_tokens") or 0) * PRICE["input"] + (u.get("cache_read_input_tokens") or 0) * PRICE["cache_read"]
            + (u.get("cache_creation_input_tokens") or 0) * PRICE["cache_write_5m"]
            + (u.get("output_tokens") or 0) * PRICE["output"]) / 1e6


def ledger_total(path: Path) -> float:
    if not path.exists():
        return 0.0
    with open(path) as f:
        fcntl.flock(f, fcntl.LOCK_SH)
        tot = sum(json.loads(x)["cost_usd"] for x in f if x.strip())
        fcntl.flock(f, fcntl.LOCK_UN)
    return tot


def ledger_add(path: Path, rec: dict) -> None:
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(rec) + "\n")
        f.flush()
        fcntl.flock(f, fcntl.LOCK_UN)


def api_key() -> str:
    k = os.environ.get("ANTHROPIC_API_KEY")
    if not k:
        with open(os.path.expanduser("~/.config/chatspatial/anthropic_key")) as f:
            k = f.read().strip()
    return k


def versions() -> dict:
    out = {}
    for p in ["chatspatial", "anthropic", "mcp", "scanpy", "squidpy", "anndata", "numpy", "infercnvpy", "flashdeconv",
              "rpy2"]:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    out["python"] = platform.python_version()
    return out


def ids_in(obj, acc: set) -> None:
    """Collect dataset ids from a tool result (keys id / data_id / *_data_id)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, str) and (k in ("id", "data_id") or k.endswith("_data_id")):
                acc.add(v)
            else:
                ids_in(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            ids_in(v, acc)


class Run:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.tlog = self.out / "transcript.jsonl"
        self.clog = self.out / "tool_calls.jsonl"
        self.ledger = Path(args.ledger)
        self.seq = 0
        self.server_messages: list = []
        self.data_ids: set = set()
        self.messages: list = []
        self.usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0,
                      "cache_creation_input_tokens": 0}
        self.cost = 0.0
        self.t0 = time.time()
        self.per_turn: list = []

    async def on_log(self, params) -> None:
        data = params.data
        try:
            json.dumps(data)
        except TypeError:
            data = str(data)
        self.server_messages.append({"level": str(params.level), "data": data})

    async def call_tool(self, session, name, targs, who="model", turn=None, api_turn=None):
        """-> (content blocks for the model, is_error, raw text)."""
        self.seq += 1
        self.server_messages = []
        t0, s0 = now(), time.time()
        structured, blocks, is_error = None, [], True
        try:
            res = await session.call_tool(name, targs)
            structured = getattr(res, "structured_content", None)
            if structured is None:
                structured = getattr(res, "structuredContent", None)
            for c in res.content or []:
                t = getattr(c, "type", None)
                if t == "text":
                    blocks.append({"type": "text", "text": c.text})
                elif t == "image":
                    blocks.append({"type": "image", "source": {"type": "base64", "media_type": getattr(
                        c, "mimeType", None) or getattr(c, "mime_type", "image/png"), "data": c.data}})
                else:
                    blocks.append({"type": "text", "text": str(c)})
            is_error = bool(getattr(res, "is_error", getattr(res, "isError", False)))
        except Exception as e:  # transport-level failure (not a tool error)
            blocks = [{"type": "text", "text": f"Error executing tool {name}: {type(e).__name__}: {e}"}]
        blocks = blocks or [{"type": "text", "text": "(empty result)"}]
        raw = "\n".join(b.get("text", "[image]") for b in blocks)
        if not is_error:
            ids_in(structured if structured is not None else {}, self.data_ids)
            try:
                ids_in(json.loads(raw), self.data_ids)
            except Exception:
                pass
        rec = {"record": "tool_call", "seq": self.seq, "who": who, "user_turn": turn, "api_turn": api_turn,
               "tool": name, "arguments": targs, "started_utc": t0, "finished_utc": now(),
               "seconds": round(time.time() - s0, 3), "is_error": is_error, "result": structured,
               "result_text": raw, "n_images": sum(b["type"] == "image" for b in blocks),
               "server_messages": self.server_messages}
        jdump(self.clog, rec)
        jdump(self.tlog, {"event": "tool_result", **{k: rec[k] for k in rec if k != "server_messages"}})
        print(f"[{self.seq}] {who} t{turn} {name} {'ERROR' if is_error else 'ok'} {rec['seconds']:.1f}s", flush=True)
        return blocks, is_error, raw

    async def run(self) -> dict:
        requests = json.loads(Path(self.args.requests).read_text())
        turns = requests["user_turns"]
        env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}
        if os.environ.get("CASELLM_SERVER_PYTHONPATH") is not None:
            env["PYTHONPATH"] = os.environ["CASELLM_SERVER_PYTHONPATH"]
        server = StdioServerParameters(command=sys.executable,
                                       args=["-m", "chatspatial", "server", "--transport", "stdio"], env=env)
        client = anthropic.Anthropic(api_key=api_key(), max_retries=6, timeout=600)
        stderr = open(self.out / "server_stderr.log", "w")
        result = {"stop_reason": None, "n_api_calls": 0, "hit_limit": None}
        async with stdio_client(server, errlog=stderr) as streams:
            read, write = streams[0], streams[1]
            async with ClientSession(read, write, logging_callback=self.on_log) as session:
                init = await session.initialize()
                tools_mcp = (await session.list_tools()).tools
                tools = []
                for t in tools_mcp:
                    schema = getattr(t, "input_schema", None) or getattr(t, "inputSchema", None)
                    d = {"name": t.name, "input_schema": schema}
                    if t.description:
                        d["description"] = t.description
                    tools.append(d)
                tools[-1]["cache_control"] = {"type": "ephemeral"}
                instructions = getattr(init, "instructions", None) or ""
                system_text = SYSTEM_PREFIX + ("\n\nServer instructions:\n" + instructions if instructions else "")
                system = [{"type": "text", "text": system_text, "cache_control": {"type": "ephemeral"}}]
                jdump(self.tlog, {
                    "event": "setup", "utc": now(), "host": socket.gethostname(),
                    "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "versions": versions(),
                    "server_command": [server.command, *server.args],
                    "server_info": init.server_info.model_dump() if hasattr(init, "server_info") else str(init),
                    "model": MODEL, "n_tools": len(tools), "tool_names": [t["name"] for t in tools], "tools": tools,
                    "system": system_text, "requests_file": str(self.args.requests), "requests": requests,
                    "api_settings": {"model": MODEL, "max_tokens": MAX_TOKENS, "temperature": "not sent (provider default)",
                                     "thinking": "not sent (provider default, adaptive)", "effort": "not sent (default)",
                                     "tool_choice": "not sent (auto)", "max_retries": 6, "timeout_s": 600,
                                     "prompt_caching": "breakpoints on last tool, system, newest message",
                                     "price_usd_per_mtok": PRICE},
                    "client_rules": {"done_mark": DONE_MARK, "nudge": NUDGE, "max_nudges_per_user_turn": MAX_NUDGES,
                                     "max_model_responses_per_user_turn": MAX_CALLS_PER_TURN,
                                     "max_wall_seconds": MAX_WALL, "spend_stop_usd_all_runs": SPEND_STOP,
                                     "spend_margin_usd": SPEND_MARGIN, "ledger": str(self.ledger)}})
                api_turn = 0
                for ti, utext in enumerate(turns):
                    self.messages.append({"role": "user", "content": [{"type": "text", "text": utext}]})
                    jdump(self.tlog, {"event": "user_turn", "user_turn": ti, "utc": now(), "text": utext})
                    tstat = {"user_turn": ti, "n_responses": 0, "n_tool_calls": 0, "n_tool_errors": 0, "nudges": 0,
                             "done_mark": False, "t_start": time.time() - self.t0, "cost_usd": 0.0}
                    while True:
                        if time.time() - self.t0 > MAX_WALL:
                            result["hit_limit"] = "wall"
                            break
                        if tstat["n_responses"] >= MAX_CALLS_PER_TURN:
                            result["hit_limit"] = f"responses_turn_{ti}"
                            break
                        spent = ledger_total(self.ledger)
                        if spent >= SPEND_STOP - SPEND_MARGIN:
                            result["hit_limit"] = f"spend_stop (ledger total {spent:.2f} USD)"
                            jdump(self.tlog, {"event": "spend_stop", "utc": now(), "ledger_total_usd": spent})
                            break
                        api_turn += 1
                        tstat["n_responses"] += 1
                        # rolling cache breakpoint on the newest message (tools, system and this one: 3 of 4)
                        for m in self.messages:
                            if isinstance(m["content"], list):
                                for b in m["content"]:
                                    if isinstance(b, dict):
                                        b.pop("cache_control", None)
                        last = self.messages[-1]["content"][-1]
                        if isinstance(last, dict) and last.get("type") in ("text", "tool_result"):
                            last["cache_control"] = {"type": "ephemeral"}
                        ts = time.time()
                        try:
                            resp = client.messages.create(model=MODEL, max_tokens=MAX_TOKENS, system=system,
                                                          tools=tools, messages=self.messages)
                        except anthropic.APIError as e:
                            jdump(self.tlog, {"event": "api_error", "api_turn": api_turn, "utc": now(),
                                              "error": f"{type(e).__name__}: {getattr(e, 'message', str(e))}"[:3000]})
                            result["stop_reason"] = "api_error"
                            break
                        rd = resp.model_dump()
                        u = rd.get("usage") or {}
                        c = usage_cost(u)
                        self.cost += c
                        tstat["cost_usd"] += c
                        for k in self.usage:
                            self.usage[k] += u.get(k) or 0
                        ledger_add(self.ledger, {"run": str(self.out), "api_turn": api_turn, "utc": now(),
                                                 "cost_usd": c, "usage": {k: u.get(k) for k in self.usage}})
                        result["stop_reason"] = resp.stop_reason
                        jdump(self.tlog, {"event": "api_response", "user_turn": ti, "api_turn": api_turn,
                                          "t": round(time.time() - self.t0, 2), "seconds": round(time.time() - ts, 2),
                                          "utc": now(), "id": rd.get("id"), "model": rd.get("model"),
                                          "stop_reason": resp.stop_reason, "stop_details": rd.get("stop_details"),
                                          "usage": u, "cost_usd": c, "run_cost_usd": self.cost,
                                          "content": rd.get("content")})
                        print(f"  api {api_turn} t{ti} {resp.stop_reason} in={u.get('input_tokens')} "
                              f"cr={u.get('cache_read_input_tokens')} cw={u.get('cache_creation_input_tokens')} "
                              f"out={u.get('output_tokens')} ${self.cost:.3f}", flush=True)
                        self.messages.append({"role": "assistant", "content": resp.content})
                        uses = [b for b in rd["content"] if b.get("type") == "tool_use"]
                        if resp.stop_reason != "tool_use" or not uses:
                            text = "\n".join(b.get("text") or "" for b in rd["content"] if b.get("type") == "text")
                            if DONE_MARK in text:
                                tstat["done_mark"] = True
                                break
                            if resp.stop_reason == "refusal" or tstat["nudges"] >= MAX_NUDGES:
                                break
                            tstat["nudges"] += 1
                            self.messages.append({"role": "user", "content": [{"type": "text", "text": NUDGE}]})
                            jdump(self.tlog, {"event": "nudge", "user_turn": ti, "n": tstat["nudges"], "utc": now()})
                            continue
                        results = []
                        for b in uses:
                            targs = b.get("input") or {}
                            blocks, is_err, raw = await self.call_tool(session, b["name"], targs, "model", ti, api_turn)
                            tstat["n_tool_calls"] += 1
                            tstat["n_tool_errors"] += int(is_err)
                            if b["name"] == "analyze_cell_communication" and not is_err and targs.get("data_id"):
                                seq = self.seq
                                (self.out / "harness_export").mkdir(exist_ok=True)
                                await self.call_tool(session, "export_data", {
                                    "data_id": targs["data_id"],
                                    "path": str(self.out / "harness_export" / f"ccc_seq{seq}_{targs['data_id']}.h5ad")},
                                    who="harness")
                            results.append({"type": "tool_result", "tool_use_id": b["id"], "content": blocks,
                                            "is_error": is_err})
                        self.messages.append({"role": "user", "content": results})
                    tstat["t_end"] = time.time() - self.t0
                    self.per_turn.append(tstat)
                    result["n_api_calls"] = api_turn
                    if result["stop_reason"] in ("api_error", "refusal") or result["hit_limit"]:
                        break
                exp = self.out / "harness_export"
                exp.mkdir(exist_ok=True)
                for did in sorted(self.data_ids):
                    await self.call_tool(session, "export_data", {"data_id": did, "path": str(exp / f"{did}.h5ad")},
                                         who="harness")
        stderr.close()
        calls = [json.loads(x) for x in open(self.clog)] if self.clog.exists() else []
        mc = [c for c in calls if c.get("who") == "model"]
        texts = []
        for m in self.messages:
            if m["role"] == "assistant":
                texts.append("\n".join(b.text for b in m["content"] if getattr(b, "type", None) == "text"))
        result.update({
            "model": MODEL, "n_user_turns_sent": len(self.per_turn), "n_user_turns": len(turns),
            "per_user_turn": self.per_turn, "n_tool_calls": len(mc), "n_tool_errors": sum(c["is_error"] for c in mc),
            "tool_sequence": [c["tool"] for c in mc], "final_text": texts[-1] if texts else "",
            "usage": self.usage, "cost_usd": self.cost, "wall_time": time.time() - self.t0,
            "data_ids": sorted(self.data_ids),
            "all_done_marks": all(t["done_mark"] for t in self.per_turn) and len(self.per_turn) == len(turns)})
        return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--ledger", required=True)
    args = ap.parse_args()
    run = Run(args)
    try:
        result = asyncio.run(run.run())
        result["harness_error"] = None
    except BaseException as e:
        result = {"harness_error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-5000:],
                  "per_user_turn": run.per_turn, "wall_time": time.time() - run.t0, "cost_usd": run.cost,
                  "usage": run.usage}
    (run.out / "result.json").write_text(json.dumps(result, indent=1, default=str))
    print("CASELLM_DONE", result.get("stop_reason"), result.get("harness_error"), f"cost={result.get('cost_usd')}",
          flush=True)


if __name__ == "__main__":
    main()
