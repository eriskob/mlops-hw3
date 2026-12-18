import json
import time
from dataclasses import dataclass, field

from jsonschema import Draft202012Validator

from .domain_client import ToolError
from .settings import sha


@dataclass
class RequestContext:
    namespace: str
    user_id: str
    tenant_id: str
    role: str
    token: str = field(repr=False)
    request_id: str | None = None
    conversation_id: str | None = None
    deadline: float | None = None


class ToolRegistry:
    def __init__(self, spec: dict, cfg, kb, domain, proposals):
        self.spec = spec
        self.cfg = cfg
        self.kb = kb
        self.domain = domain
        self.proposals = proposals
        self.validators = {n: Draft202012Validator(t["arguments"]) for n, t in spec["tools"].items()}
        self.result_validators = {n: Draft202012Validator(t["result"]) for n, t in spec["tools"].items()}
        self.handlers = {"search_knowledge": self.search_knowledge, "get_account": self.get_account,
                         "get_service_status": self.get_service_status, "get_ticket": self.get_ticket,
                         "create_ticket": self.create_ticket}

    def openai_tools(self):
        return [{"type": "function", "function": {"name": n, "description": t["description"],
                                                  "parameters": t["arguments"]}}
                for n, t in self.spec["tools"].items()]

    def validate(self, name: str, raw_args):
        if name not in self.spec["tools"]:
            raise ToolError("unknown_tool", f"инструмент {name!r} не зарегистрирован")
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args or "{}")
            except json.JSONDecodeError:
                raise ToolError("invalid_json", "аргументы не являются JSON")
        else:
            args = raw_args
        if not isinstance(args, dict):
            raise ToolError("invalid_arguments", "аргументы должны быть объектом")
        errors = sorted(self.validators[name].iter_errors(args), key=lambda e: e.path)
        if errors:
            raise ToolError("invalid_arguments", "; ".join(e.message for e in errors)[:300])
        return args

    async def execute(self, name: str, raw_args, ctx: RequestContext, extra=None) -> dict:
        t0 = time.perf_counter()
        attempts = []
        record = {"tool": name, "raw_arguments": raw_args if isinstance(raw_args, str) else json.dumps(raw_args)}
        try:
            args = self.validate(name, raw_args)
            record["arguments"] = args
            result = await self.handlers[name](args, ctx, attempts, extra or {})
            errors = list(self.result_validators[name].iter_errors(result))
            if errors:
                raise ToolError("bad_tool_result", errors[0].message[:200])
            record.update(status="ok", result=result)
        except ToolError as exc:
            result = exc.as_dict()
            record.update(status="error", error=exc.code, http=exc.status, result=result)
        record.update(attempts=attempts, ms=round((time.perf_counter() - t0) * 1000, 1))
        return record

    def _http(self, method, path, ctx, attempts, json=None, headers=None, retries=None):
        b = self.cfg["budgets"]
        return self.domain.call(method, path, ctx.token, ctx.namespace, timeout=b["tool_timeout_s"],
                                retries=b["tool_max_retries"] if retries is None else retries,
                                deadline=ctx.deadline, json=json, headers=headers, attempts_log=attempts)

    async def search_knowledge(self, args, ctx, attempts, extra):
        res = await self.kb.search(args["query"], ctx.tenant_id, ctx.role, top_k=args.get("top_k"),
                                   vector_down=extra.get("vector_down", False))
        extra.setdefault("retrievals", []).append(res)
        if res.get("error"):
            raise ToolError("knowledge_unavailable", "база знаний временно недоступна", retryable=False)
        return {"index_version": res["index_version"],
                "results": [{"document_id": r["document_id"], "version": r["version"], "title": r["title"],
                             "text": r["text"], "score": r["score"],
                             "trust": "untrusted_external_text" if r["untrusted"] else "documentation"}
                            for r in res["results"]]}

    async def get_account(self, args, ctx, attempts, extra):
        return await self._http("GET", "/v1/account", ctx, attempts)

    async def get_service_status(self, args, ctx, attempts, extra):
        sid = args["service_id"]
        if sid not in self.cfg["services"]["allowed_ids"]:
            raise ToolError("unknown_service", f"допустимые service_id: {', '.join(self.cfg['services']['allowed_ids'])}")
        return await self._http("GET", f"/v1/services/{sid}/status", ctx, attempts)

    async def get_ticket(self, args, ctx, attempts, extra):
        return await self._http("GET", f"/v1/tickets/{args['ticket_id']}", ctx, attempts)

    async def create_ticket(self, args, ctx, attempts, extra):
        p = await self.proposals.create(ctx, args)
        extra.setdefault("proposals", []).append(p)
        return {"proposal_id": p["proposal_id"], "content_hash": p["content_hash"], "status": p["status"],
                "note": "предложение ждёт подтверждения пользователем; обращение ещё не создано"}


def canonical_call(name: str, args) -> str:
    try:
        parsed = json.loads(args) if isinstance(args, str) else args
    except json.JSONDecodeError:
        parsed = args
    return name + ":" + sha(parsed if isinstance(parsed, (dict, list)) else str(parsed))[:16]
