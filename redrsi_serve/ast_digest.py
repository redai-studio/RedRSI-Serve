"""Universal AST Source Digest & Quantization Factory Branch Extractor.

Extracts:
1. Macro CLI / server_args declarations across SGLang, vLLM, and generic Python engines.
2. All sibling `if` branches inside quantization factory methods (`get_quant_method`) so
   agents never miss valid sibling backends (e.g. `humming` / `marlin`) due to a single
   immutable key.
3. Model structural traits from HuggingFace `config.json`.
"""

from __future__ import annotations

import ast
import collections
import hashlib
import json
import pathlib
from typing import Any, Dict, List


MACRO_NAMESPACES = {
    "parallel",
    "exec.moe",
    "exec.kernel",
    "exec.comm",
    "exec.graph",
    "spec",
    "schedule",
    "router",
}

MACRO_TERMS = (
    "dp",
    "tp",
    "ep",
    "cp",
    "runner",
    "backend",
    "eplb",
    "symm",
    "nvls",
    "graph",
    "chunked",
    "speculative",
    "dspark",
    "nextn",
    "mtp",
    "lm_head",
    "overlap",
    "allreduce",
    "batched_tokens",
    "mem_fraction",
    "gpu_memory_utilization",
)


def extract_engine_options(engine_dir: pathlib.Path, engine_type: str) -> Dict[str, Any]:
    engine_dir = pathlib.Path(engine_dir)
    if engine_type == "sim" or not engine_dir.exists():
        return _simulated_engine_options()

    sglang_fields = engine_dir / "python/sglang/srt/arg_groups/fields"
    if sglang_fields.is_dir():
        return _extract_sglang_arg_groups(engine_dir, sglang_fields)

    return _extract_argparse_or_dataclass_options(engine_dir)


def _extract_sglang_arg_groups(engine_dir: pathlib.Path, folder: pathlib.Path) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    sources: Dict[str, str] = {}
    for path in sorted(folder.glob("*.py")):
        text = path.read_text(encoding="utf-8", errors="replace")
        sources[str(path.relative_to(engine_dir))] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        for cls in (node for node in ast.parse(text).body if isinstance(node, ast.ClassDef)):
            namespace = None
            for node in cls.body:
                if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "_NS_PATH" for t in node.targets
                ):
                    try:
                        namespace = ast.literal_eval(node.value)
                    except Exception:
                        namespace = None
            for node in cls.body:
                if not isinstance(node, ast.AnnAssign) or not isinstance(node.target, ast.Name):
                    continue
                ann = node.annotation
                if not isinstance(ann, ast.Subscript) or not isinstance(ann.value, ast.Name) or ann.value.id != "A":
                    continue
                parts = ann.slice.elts if isinstance(ann.slice, ast.Tuple) else [ann.slice]
                meta: Dict[str, Any] = {}
                help_text = ""
                derived = False
                for item in parts[1:]:
                    if isinstance(item, ast.Constant) and isinstance(item.value, str):
                        help_text = item.value
                    if isinstance(item, ast.Call) and isinstance(item.func, ast.Name):
                        derived |= item.func.id == "Derived"
                        if item.func.id == "Arg":
                            for key in item.keywords:
                                try:
                                    meta[key.arg] = ast.literal_eval(key.value)
                                except Exception:
                                    meta[key.arg] = {"expression": ast.unparse(key.value)}
                help_text = meta.get("help", help_text)
                name = node.target.id
                cli = None if derived or meta.get("no_cli") else meta.get("cli_name") or ("--" + name.replace("_", "-"))
                rows.append({
                    "namespace": namespace or "general",
                    "field": name,
                    "cli": cli,
                    "launch_override_key": cli[2:].replace("-", "_") if isinstance(cli, str) else None,
                    "type_expression": ast.unparse(parts[0]),
                    "default_expression": ast.unparse(node.value) if node.value is not None else None,
                    "help": help_text,
                    "source": str(path.relative_to(engine_dir)),
                    "line": node.lineno,
                })
    return {
        "groups": dict(collections.Counter(r["namespace"] for r in rows)),
        "source_hashes": sources,
        "rows": rows,
    }


def _extract_argparse_or_dataclass_options(engine_dir: pathlib.Path) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    sources: Dict[str, str] = {}
    candidates = list(engine_dir.glob("**/arg_utils.py")) + list(engine_dir.glob("**/server_args.py")) + list(engine_dir.glob("**/config/*.py"))
    for path in sorted(candidates)[:16]:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(text)
        except Exception:
            continue
        rel = str(path.relative_to(engine_dir))
        sources[rel] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
                flags = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str) and a.value.startswith("--")]
                if not flags:
                    continue
                cli = flags[0]
                kw = {k.arg: k.value for k in node.keywords if k.arg}
                help_val = kw.get("help")
                default_val = kw.get("default")
                field = cli[2:].replace("-", "_")
                ns = _infer_namespace(field)
                rows.append({
                    "namespace": ns,
                    "field": field,
                    "cli": cli,
                    "launch_override_key": field,
                    "type_expression": ast.unparse(kw["type"]) if "type" in kw else "Any",
                    "default_expression": ast.unparse(default_val) if default_val is not None else None,
                    "help": help_val.value if isinstance(help_val, ast.Constant) and isinstance(help_val.value, str) else "",
                    "source": rel,
                    "line": node.lineno,
                })
    return {
        "groups": dict(collections.Counter(r["namespace"] for r in rows)),
        "source_hashes": sources,
        "rows": rows,
    }


def _infer_namespace(field: str) -> str:
    f = field.lower()
    if any(k in f for k in ("tp", "dp", "ep", "pp", "parallel")):
        return "parallel"
    if "moe" in f or "eplb" in f or "expert" in f:
        return "exec.moe"
    if "speculative" in f or "mtp" in f or "draft" in f or "nextn" in f:
        return "spec"
    if "graph" in f or "cudagraph" in f:
        return "exec.graph"
    if "nccl" in f or "symm" in f or "allreduce" in f or "comm" in f:
        return "exec.comm"
    if "chunked" in f or "batch" in f or "mem" in f or "request" in f:
        return "schedule"
    return "general"


def extract_quant_factory_branches(engine_dir: pathlib.Path, quant_method: str) -> List[Dict[str, Any]]:
    engine_dir = pathlib.Path(engine_dir)
    if not quant_method or not engine_dir.exists():
        return []
    candidates = list(engine_dir.glob(f"**/quantization/{quant_method}.py")) + list(engine_dir.glob("**/quantization/*.py"))
    branches: List[Dict[str, Any]] = []
    seen = set()
    for path in candidates[:8]:
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "get_quant_method":
                for sub in ast.walk(node):
                    if isinstance(sub, ast.If):
                        cond_src = ast.unparse(sub.test)
                        imports = []
                        returns = []
                        for stmt in sub.body:
                            if isinstance(stmt, ast.ImportFrom) and stmt.module:
                                imports.append({"module": stmt.module, "names": [a.name for a in stmt.names]})
                            elif isinstance(stmt, ast.Return) and stmt.value is not None:
                                returns.append(ast.unparse(stmt.value))
                        if imports or returns:
                            branches.append({
                                "source": str(path.relative_to(engine_dir)),
                                "line": sub.lineno,
                                "condition": cond_src,
                                "imports": imports,
                                "returns": returns,
                            })
        if branches:
            break
    return branches


def build_target_digest(
    engine_dir: pathlib.Path,
    engine_type: str,
    model_cfg: Dict[str, Any],
    immutable_keys: List[str],
    stage: str = "e2e",
) -> Dict[str, Any]:
    catalog = extract_engine_options(engine_dir, engine_type)
    rows = catalog["rows"]

    model_path = pathlib.Path(str(model_cfg.get("path", "")))
    hf_config: Dict[str, Any] = {}
    if model_path.is_dir() and (model_path / "config.json").is_file():
        try:
            hf_config = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
        except Exception:
            hf_config = {}
    if not hf_config:
        hf_config = {
            "model_type": model_cfg.get("family", "unknown"),
            "architectures": [model_cfg.get("architecture", "UnknownCausalLM")] if model_cfg.get("architecture") else [],
            "quantization_config": {"quant_method": model_cfg.get("quant_method", "")} if model_cfg.get("quant_method") else {},
        }

    text_cfg = hf_config.get("text_config") or hf_config
    raw_quant_cfg = hf_config.get("quantization_config") or text_cfg.get("quantization_config") or {}
    quant_cfg: Dict[str, Any] = {}
    if isinstance(raw_quant_cfg, dict):
        for qk, qv in raw_quant_cfg.items():
            if isinstance(qv, (str, int, float, bool)) or qv is None:
                quant_cfg[qk] = qv[:200] if isinstance(qv, str) and len(qv) > 200 else qv
            elif isinstance(qv, list):
                quant_cfg[qk] = qv if len(qv) <= 12 else {"_summary": f"list[{len(qv)}]", "sample": qv[:4]}
            elif isinstance(qv, dict):
                quant_cfg[qk] = qv if len(qv) <= 12 else {"_summary": f"dict[{len(qv)}]", "sample_keys": list(qv.keys())[:4]}
    quant_method = quant_cfg.get("quant_method") or model_cfg.get("quant_method", "")

    if engine_type == "sim":
        factory_branches = _simulated_factory_branches()
    else:
        factory_branches = extract_quant_factory_branches(engine_dir, str(quant_method))

    stage_ns = set(STAGE_ALLOWED_NS(stage))
    macro_levers = [
        {k: r.get(k) for k in ("namespace", "field", "cli", "type_expression", "default_expression", "help")}
        for r in rows
        if r.get("cli")
        and (r.get("namespace") in stage_ns or any(t in r["field"].lower() for t in MACRO_TERMS))
    ]

    traits = {
        k: v
        for k, v in text_cfg.items()
        if any(t in k.lower() for t in ("layer", "window", "nextn", "dspark", "expert", "index", "kv_lora", "gdn", "mtp"))
    }

    return {
        "scope": "Derived deterministically from AST source declarations and model config.json. Zero leaked outcomes.",
        "engine_type": engine_type,
        "stage": stage,
        "model_type": hf_config.get("model_type"),
        "architectures": hf_config.get("architectures"),
        "immutable_launch_keys": sorted(immutable_keys),
        "structural_traits": traits,
        "quantization_config": quant_cfg,
        "quantization_factory_branches": factory_branches,
        "dispatch_note": (
            "Inspect ALL sibling branches in quantization_factory_branches (including moe_runner_backend choices "
            "not in immutable_launch_keys) before assuming backends are locked."
        ),
        "macro_lever_count": len(macro_levers),
        "macro_lever_declarations": macro_levers[:120],
        "option_groups": catalog["groups"],
    }


def STAGE_ALLOWED_NS(stage: str) -> List[str]:
    scopes = {
        "e2e": list(MACRO_NAMESPACES),
        "prefill": ["parallel", "exec.moe", "exec.kernel", "exec.comm", "schedule"],
        "decode": ["parallel", "exec.moe", "exec.kernel", "exec.comm", "exec.graph", "spec", "schedule"],
    }
    return scopes.get(stage, list(MACRO_NAMESPACES))


def _simulated_engine_options() -> Dict[str, Any]:
    rows = [
        {"namespace": "exec.moe", "field": "moe_runner_backend", "cli": "--moe-runner-backend", "launch_override_key": "moe_runner_backend", "type_expression": "Literal['flashinfer_mxfp4','marlin','humming']", "default_expression": "'flashinfer_mxfp4'", "help": "MoE execution kernel backend"},
        {"namespace": "parallel", "field": "attn_dp_size", "cli": "--attn-dp-size", "launch_override_key": "attn_dp_size", "type_expression": "int", "default_expression": "1", "help": "Data parallel size for attention layers"},
        {"namespace": "parallel", "field": "enable_dp_lm_head", "cli": "--enable-dp-lm-head", "launch_override_key": "enable_dp_lm_head", "type_expression": "bool", "default_expression": "False", "help": "Enable DP partitioned LM head with attention DP"},
        {"namespace": "parallel", "field": "enable_dp_attention_local_control_broadcast", "cli": "--enable-dp-attention-local-control-broadcast", "launch_override_key": "enable_dp_attention_local_control_broadcast", "type_expression": "bool", "default_expression": "False", "help": "Reduce control plane broadcast overhead under DP attention"},
        {"namespace": "exec.comm", "field": "enable_nccl_nvls", "cli": "--enable-nccl-nvls", "launch_override_key": "enable_nccl_nvls", "type_expression": "bool", "default_expression": "False", "help": "Enable Hopper NVLink SHARP collective acceleration"},
        {"namespace": "exec.comm", "field": "enable_torch_symm_mem", "cli": "--enable-torch-symm-mem", "launch_override_key": "enable_torch_symm_mem", "type_expression": "bool", "default_expression": "False", "help": "Enable PyTorch symmetric memory low-latency small-packet collectives"},
        {"namespace": "schedule", "field": "chunked_prefill_size", "cli": "--chunked-prefill-size", "launch_override_key": "chunked_prefill_size", "type_expression": "int", "default_expression": "8192", "help": "Max tokens per chunked prefill batch"},
        {"namespace": "schedule", "field": "num_continuous_decode_steps", "cli": "--num-continuous-decode-steps", "launch_override_key": "num_continuous_decode_steps", "type_expression": "int", "default_expression": "1", "help": "Multi-step decode scheduling to amortize CPU host overhead"},
        {"namespace": "spec", "field": "speculative_algorithm", "cli": "--speculative-algorithm", "launch_override_key": "speculative_algorithm", "type_expression": "Optional[str]", "default_expression": "None", "help": "Checkpoint native speculative decoding (NEXTN / DSPARK)"},
    ]
    return {"groups": dict(collections.Counter(r["namespace"] for r in rows)), "source_hashes": {}, "rows": rows}


def _simulated_factory_branches() -> List[Dict[str, Any]]:
    return [
        {
            "source": "python/sglang/srt/layers/quantization/fp8.py",
            "line": 312,
            "condition": "moe_runner_backend == 'humming' and is_sm90_or_later()",
            "imports": [{"module": "sglang.srt.layers.moe.humming_moe", "names": ["HummingMxfp4MoEMethod"]}],
            "returns": ["HummingMxfp4MoEMethod(quant_config)"],
        },
        {
            "source": "python/sglang/srt/layers/quantization/fp8.py",
            "line": 324,
            "condition": "moe_runner_backend == 'marlin'",
            "imports": [{"module": "sglang.srt.layers.moe.marlin_moe", "names": ["MarlinMxfp4MoEMethod"]}],
            "returns": ["MarlinMxfp4MoEMethod(quant_config)"],
        },
        {
            "source": "python/sglang/srt/layers/quantization/fp8.py",
            "line": 336,
            "condition": "moe_runner_backend == 'flashinfer_mxfp4'",
            "imports": [{"module": "sglang.srt.layers.moe.flashinfer_moe", "names": ["FlashInferMxfp4MoEMethod"]}],
            "returns": ["FlashInferMxfp4MoEMethod(quant_config)"],
        },
    ]
