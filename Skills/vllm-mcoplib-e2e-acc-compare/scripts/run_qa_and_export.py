#!/usr/bin/env python3
"""Deterministic OpenAI-compatible QA runner & Excel A/B accuracy comparator.

Usage examples:
  # Baseline (mcoplib disabled)
  python3 scripts/run_qa_and_export.py \
      --base-url http://127.0.0.1:5001/v1 \
      --model-name Qwen3.5-35B-A3B-W8A8 \
      --enable-mcoplib 否 \
      --extract-from-script /home/yiyu/openai_api/test_openai.py \
      --excel /home/yiyu/mcoplib/acc/vllm_Qwen3.5-35B-A3B-W8A8_mcoplib_acc_compare_20261209_140000.xlsx

  # Candidate (mcoplib enabled, append & compare in the same workbook)
  python3 scripts/run_qa_and_export.py \
      --base-url http://127.0.0.1:5001/v1 \
      --model-name Qwen3.5-35B-A3B-W8A8 \
      --enable-mcoplib 是 \
      --extract-from-script /home/yiyu/openai_api/test_openai.py \
      --excel /home/yiyu/mcoplib/acc/vllm_Qwen3.5-35B-A3B-W8A8_mcoplib_acc_compare_20261209_140000.xlsx
"""

import argparse
import ast
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

try:
    import openpyxl
    from openpyxl.styles import Alignment, Font, PatternFill
except ImportError as exc:
    sys.stderr.write(
        "[ERROR] openpyxl is required. Install with:\n"
        "  pip install openpyxl -i https://repo.metax-tech.com/r/pypi/simple\n"
    )
    raise SystemExit(2) from exc

ILLEGAL_XML_RE = re.compile(r"[\x00-\x08\x0b-\x0c\x0e-\x1f]")

QA_HEADERS = [
    "用例编号",
    "模型名称",
    "是否使能mcoplib",
    "输入内容",
    "输出内容",
    "输出内容是否一致",
    "首个分叉字符位置",
]

DIFF_HEADERS = [
    "用例编号",
    "模型名称",
    "输入内容",
    "Baseline输出(否)",
    "mcoplib输出(是)",
    "输出内容是否一致",
    "首个分叉字符位置",
    "差异片段预览",
]


def sanitize_excel_str(text: str) -> str:
    """Escape illegal XML control characters so openpyxl never crashes on garbled outputs."""
    if not text:
        return ""
    return ILLEGAL_XML_RE.sub(lambda m: f"\\x{ord(m.group(0)):02x}", text)


def normalize_flag(val: str) -> str:
    v = val.strip().lower()
    if v in ("是", "yes", "true", "1", "on"):
        return "是"
    if v in ("否", "no", "false", "0", "off"):
        return "否"
    raise ValueError(f"Unsupported --enable-mcoplib value: {val}")


def http_json(
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    api_key: str = "EMPTY",
    timeout: int = 300,
) -> Dict[str, Any]:
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_and_resolve_model(base_url: str, model_arg: str, api_key: str, wait_sec: int) -> str:
    models_url = base_url.rstrip("/") + "/models"
    deadline = time.time() + max(0, wait_sec)
    last_err = None
    while True:
        try:
            data = http_json(models_url, payload=None, api_key=api_key, timeout=15)
            ids = [m["id"] for m in data.get("data", []) if "id" in m]
            if ids:
                if model_arg and model_arg.lower() != "auto":
                    return model_arg
                return ids[0]
        except Exception as e:
            last_err = e
        if time.time() >= deadline:
            break
        time.sleep(2)
    if model_arg and model_arg.lower() != "auto":
        return model_arg
    raise RuntimeError(f"Failed to query {models_url}: {last_err}")


def extract_prompts_from_script(script_path: str) -> List[Dict[str, Any]]:
    """Safely parse a Python QA script via AST to extract prompt lists without executing it."""
    with open(script_path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=script_path)

    candidates: List[Tuple[int, str, List[Any]]] = []
    priority_names = ("questions", "prompts", "test_cases", "qa_list", "queries", "inputs", "messages")

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            try:
                val = ast.literal_eval(node.value)
            except Exception:
                continue
            if not isinstance(val, list) or not val:
                continue
            if all(isinstance(x, str) and len(x.strip()) > 0 for x in val):
                score = 100 if any(k in name.lower() for k in priority_names) else 10
                score += min(len(val), 50)
                candidates.append((score, name, val))
            elif all(isinstance(x, dict) and ("prompt" in x or "content" in x or "messages" in x or "question" in x) for x in val):
                score = 120 if any(k in name.lower() for k in priority_names) else 20
                candidates.append((score, name, val))

    if not candidates:
        raise RuntimeError(
            f"Could not statically extract prompts from {script_path}. "
            "Please export prompts into a JSON file and pass --prompts-json."
        )

    candidates.sort(key=lambda item: item[0], reverse=True)
    _, chosen_name, items = candidates[0]
    sys.stderr.write(f"[INFO] Extracted {len(items)} QA cases from '{chosen_name}' in {script_path}\n")
    return normalize_cases(items)


def normalize_cases(raw_items: List[Any]) -> List[Dict[str, Any]]:
    cases = []
    for idx, item in enumerate(raw_items, start=1):
        if isinstance(item, str):
            cases.append({
                "id": f"Q{idx:02d}",
                "prompt": item,
                "messages": [{"role": "user", "content": item}],
            })
        elif isinstance(item, dict):
            cid = str(item.get("id", f"Q{idx:02d}"))
            if "messages" in item:
                msgs = item["messages"]
                prompt_text = item.get("prompt") or "\n".join(
                    f"[{m.get('role', 'user')}] {m.get('content', '')}" for m in msgs
                )
            else:
                prompt_text = str(item.get("prompt") or item.get("question") or item.get("content") or "")
                msgs = [{"role": "user", "content": prompt_text}]
            case = {"id": cid, "prompt": prompt_text, "messages": msgs}
            if "max_tokens" in item:
                case["max_tokens"] = int(item["max_tokens"])
            cases.append(case)
    return cases


def load_cases(prompts_json: Optional[str], extract_script: Optional[str]) -> List[Dict[str, Any]]:
    if prompts_json:
        with open(prompts_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError("--prompts-json must contain a JSON list.")
        return normalize_cases(data)
    if extract_script:
        return extract_prompts_from_script(extract_script)
    raise ValueError("Must provide either --prompts-json or --extract-from-script.")


def query_case(
    base_url: str,
    model_id: str,
    case: Dict[str, Any],
    max_tokens: int,
    seed: int,
    api_key: str,
    timeout: int,
    include_reasoning: bool,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model_id,
        "messages": case["messages"],
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": seed,
        "max_tokens": case.get("max_tokens", max_tokens),
    }
    resp = http_json(url, payload=payload, api_key=api_key, timeout=timeout)
    choice = resp["choices"][0]
    msg = choice.get("message", {})
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    if include_reasoning and reasoning:
        return f"<think>\n{reasoning}\n</think>\n{content}"
    return content


def first_diff_info(a: str, b: str, ctx: int = 35) -> Tuple[str, Optional[int], str]:
    if a == b:
        return "一致", None, ""
    min_len = min(len(a), len(b))
    pos = min_len
    for idx in range(min_len):
        if a[idx] != b[idx]:
            pos = idx
            break
    start = max(0, pos - 12)
    seg_a = a[start : pos + ctx].replace("\n", "\\n")
    seg_b = b[start : pos + ctx].replace("\n", "\\n")
    preview = f"@{pos} | 否: ...{seg_a}... || 是: ...{seg_b}..."
    return "不一致", pos, preview


def load_existing_records(excel_path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(excel_path):
        return []
    wb = openpyxl.load_workbook(excel_path)
    if "QA_Records" not in wb.sheetnames:
        return []
    ws = wb["QA_Records"]
    rows = list(ws.iter_rows(values_only=True))
    if not rows:
        return []
    headers = [str(h).strip() if h is not None else "" for h in rows[0]]
    col_map = {h: idx for idx, h in enumerate(headers)}
    records = []
    for row in rows[1:]:
        if not any(row):
            continue
        def get_col(name: str, default: str = "") -> str:
            idx = col_map.get(name)
            if idx is None or idx >= len(row) or row[idx] is None:
                return default
            return str(row[idx])
        records.append({
            "case_id": get_col("用例编号"),
            "model_name": get_col("模型名称"),
            "enable_mcoplib": get_col("是否使能mcoplib"),
            "input": get_col("输入内容"),
            "output": get_col("输出内容"),
        })
    return records


def save_workbook(excel_path: str, records: List[Dict[str, Any]]) -> Dict[str, Any]:
    os.makedirs(os.path.dirname(os.path.abspath(excel_path)), exist_ok=True)

    # Index by (model_name, case_id) -> {"否": rec, "是": rec}
    paired: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = {}
    pair_order: List[Tuple[str, str]] = []
    for rec in records:
        key = (rec["model_name"], rec["case_id"])
        if key not in paired:
            paired[key] = {}
            pair_order.append(key)
        paired[key][rec["enable_mcoplib"]] = rec

    # Compute diff results for paired cases
    diff_lookup: Dict[Tuple[str, str], Tuple[str, Optional[int], str]] = {}
    summary_stats = {
        "total_paired": 0,
        "exact_match": 0,
        "mismatch_count": 0,
        "mismatch_cases": [],
    }
    for key in pair_order:
        pair = paired[key]
        if "否" in pair and "是" in pair:
            status, pos, preview = first_diff_info(pair["否"]["output"], pair["是"]["output"])
            diff_lookup[key] = (status, pos, preview)
            summary_stats["total_paired"] += 1
            if status == "一致":
                summary_stats["exact_match"] += 1
            else:
                summary_stats["mismatch_count"] += 1
                summary_stats["mismatch_cases"].append({
                    "model_name": key[0],
                    "case_id": key[1],
                    "first_diff_pos": pos,
                    "preview": preview,
                })

    wb = openpyxl.Workbook()
    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(bold=True, color="FFFFFF")
    mismatch_fill = PatternFill("solid", fgColor="FCE4D6")
    match_fill = PatternFill("solid", fgColor="E2EFDA")
    wrap_align = Alignment(vertical="top", wrap_text=True)

    # Sheet 1: QA_Records
    ws1 = wb.active
    ws1.title = "QA_Records"
    ws1.append(QA_HEADERS)
    for cell in ws1[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")

    for rec in records:
        key = (rec["model_name"], rec["case_id"])
        status, pos, _ = diff_lookup.get(key, ("待对比", None, ""))
        ws1.append([
            sanitize_excel_str(rec["case_id"]),
            sanitize_excel_str(rec["model_name"]),
            sanitize_excel_str(rec["enable_mcoplib"]),
            sanitize_excel_str(rec["input"]),
            sanitize_excel_str(rec["output"]),
            status,
            "" if pos is None else pos,
        ])
        row_idx = ws1.max_row
        for c in ws1[row_idx]:
            c.alignment = wrap_align
        if status == "不一致":
            ws1.cell(row_idx, 6).fill = mismatch_fill
        elif status == "一致":
            ws1.cell(row_idx, 6).fill = match_fill

    ws1.freeze_panes = "A2"
    for col_letter, width in zip("ABCDEFG", [12, 28, 16, 45, 70, 16, 18]):
        ws1.column_dimensions[col_letter].width = width

    # Sheet 2: Diff_Summary
    ws2 = wb.create_sheet("Diff_Summary")
    ws2.append(DIFF_HEADERS)
    for cell in ws2[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")

    for key in pair_order:
        pair = paired[key]
        rec_no = pair.get("否")
        rec_yes = pair.get("是")
        prompt_text = (rec_no or rec_yes)["input"]
        status, pos, preview = diff_lookup.get(key, ("待对比", None, ""))
        ws2.append([
            sanitize_excel_str(key[1]),
            sanitize_excel_str(key[0]),
            sanitize_excel_str(prompt_text),
            sanitize_excel_str(rec_no["output"] if rec_no else ""),
            sanitize_excel_str(rec_yes["output"] if rec_yes else ""),
            status,
            "" if pos is None else pos,
            sanitize_excel_str(preview),
        ])
        row_idx = ws2.max_row
        for c in ws2[row_idx]:
            c.alignment = wrap_align
        if status == "不一致":
            ws2.cell(row_idx, 6).fill = mismatch_fill
        elif status == "一致":
            ws2.cell(row_idx, 6).fill = match_fill

    ws2.freeze_panes = "A2"
    for col_letter, width in zip("ABCDEFGH", [12, 28, 40, 60, 60, 16, 18, 50]):
        ws2.column_dimensions[col_letter].width = width

    wb.save(excel_path)
    return summary_stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Run deterministic QA and export Excel A/B comparison.")
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible base URL, e.g. http://127.0.0.1:5001/v1")
    parser.add_argument("--model", default="auto", help="Model ID for API request (default: auto-query /v1/models)")
    parser.add_argument("--model-name", default="", help="Short model name for Excel column (default: basename of model)")
    parser.add_argument("--enable-mcoplib", required=True, help="否 / 是 (or false / true)")
    parser.add_argument("--excel", required=True, help="Target .xlsx file path (created or appended)")
    parser.add_argument("--prompts-json", default=None, help="Path to JSON prompt list")
    parser.add_argument("--extract-from-script", default=None, help="Path to test_openai.py for static prompt extraction")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--health-wait", type=int, default=0, help="Seconds to wait for /v1/models readiness")
    parser.add_argument("--no-reasoning", action="store_true", help="Exclude reasoning_content from recorded output")
    args = parser.parse_args()

    flag = normalize_flag(args.enable_mcoplib)
    model_id = wait_and_resolve_model(args.base_url, args.model, args.api_key, args.health_wait)
    model_name = args.model_name or os.path.basename(model_id.rstrip("/"))
    cases = load_cases(args.prompts_json, args.extract_from_script)

    existing = load_existing_records(args.excel)
    existing_index = {
        (r["model_name"], r["case_id"], r["enable_mcoplib"]): idx
        for idx, r in enumerate(existing)
    }

    for i, case in enumerate(cases, start=1):
        t0 = time.time()
        output_text = query_case(
            base_url=args.base_url,
            model_id=model_id,
            case=case,
            max_tokens=args.max_tokens,
            seed=args.seed,
            api_key=args.api_key,
            timeout=args.timeout,
            include_reasoning=not args.no_reasoning,
        )
        elapsed = time.time() - t0
        sys.stderr.write(
            f"[{flag}] ({i}/{len(cases)}) {case['id']} done in {elapsed:.2f}s (len={len(output_text)})\n"
        )
        rec = {
            "case_id": case["id"],
            "model_name": model_name,
            "enable_mcoplib": flag,
            "input": case["prompt"],
            "output": output_text,
        }
        k = (model_name, case["id"], flag)
        if k in existing_index:
            existing[existing_index[k]] = rec
        else:
            existing_index[k] = len(existing)
            existing.append(rec)

    stats = save_workbook(args.excel, existing)
    result = {
        "excel_path": os.path.abspath(args.excel),
        "model_id": model_id,
        "model_name": model_name,
        "enable_mcoplib": flag,
        "cases_run": len(cases),
        **stats,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())