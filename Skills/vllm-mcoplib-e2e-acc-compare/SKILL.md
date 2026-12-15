---
name: vllm-mcoplib-e2e-acc-compare
description: >
  End-to-end (E2E) LLM/VLM inference accuracy A/B verification and CUDA kernel
  root-cause attribution workflow on MetaX MACA GPUs (C500/C550/C600/C600-U).
  Automates idle GPU allocation via mx-smi, building and switching between
  vllm-metax built-in CUDA kernels (USE_PRECOMPILED_KERNEL=0, baseline) and
  mcoplib kernels (USE_PRECOMPILED_KERNEL=1, candidate), running deterministic
  vLLM OpenAI QA evaluation, exporting structured Excel comparison reports, and
  performing source-level CUDA kernel diff analysis between vLLM-metax/csrc and
  mcoplib/op/vllm when output divergence occurs.
---

# vLLM + mcoplib 整网精度 A/B 校验与差异归因 SOP

## 1. 目标与适用场景

本 Skill 用于在 **MetaX MACA GPU** 平台上，对任意 LLM / VLM 模型执行**不使能 `mcoplib`（Baseline）**与**使能 `mcoplib`（Candidate）**的端到端确定性推理精度对照实验，并完成自动化落表与源码级归因：

- **实验 A（Baseline）**：`USE_PRECOMPILED_KERNEL=0`，`vllm-metax` 编译并调用 `vLLM-metax/csrc` 内置 CUDA 算子。
- **实验 B（Candidate）**：`USE_PRECOMPILED_KERNEL=1`，`vllm-metax` 跳过内置算子编译，推理热路径统一调用 `mcoplib` 算子库。
- **确定性评测与落盘**：在完全一致的贪心采样与确定性调度配置下运行 QA 评测集，输出包含逐题明细与并排差异预览的 `.xlsx` 对比报告。
- **双仓源码归因**：若 A/B 组输出存在任意不一致，对照 `vLLM-metax/csrc` 与 `mcoplib/op/vllm` 对应 CUDA Kernel 源码定位根因。

---

## 2. 技能目录结构与配套资产

```text
Skills/vllm-mcoplib-e2e-acc-compare/
├── SKILL.md                              # 本文件：Phase 0 ~ Phase 6 编排与门禁
├── references/
│   └── cuda-kernel-audit-checklist.md    # Phase 6 专用：双仓 CUDA 算子源码审计清单
└── scripts/
    ├── pick_free_gpus.sh                 # Phase 0/2/3/4 调用：解析 mx-smi 自动返回空闲卡号
    └── run_qa_and_export.py              # Phase 2/4/5 调用：执行确定性 QA、生成/追加 Excel 并计算首字分叉
```

设本 Skill 所在目录为 `SKILL_DIR`。若在远程容器执行且容器内尚未挂载该目录，先同步 `scripts/` 与 `references/` 至容器内 `/tmp/vllm-mcoplib-e2e-acc-compare`。

---

## 3. 输入参数规范

执行任务前，从用户指令提取以下参数；缺失必填项时先向用户确认，其余采用默认值：

| 参数名 | 必填 | 默认值与说明 |
| :--- | :---: | :--- |
| `target_env` | 是 | 本地容器，或远程 `ssh_host` + `container_name`（**严禁在 Skill 文件或日志中明文保存密码**；远程默认使用 SSH 免密或运行时环境变量） |
| `model_path` | 是 | 模型权重绝对路径（如 `/external/ai/models/LLM/Qwen/Qwen3.5-35B-A3B-W8A8`）；`MODEL_NAME` 默认取末段目录名 |
| `vllm_serve_args` | 是 | 模型专属启动参数及环境变量（如 `-tp`、`--max-model-len`、`--tool-call-parser`、多模态参数、`MACA_*` 环境变量） |
| `tp_size` | 否 | 所需空闲 GPU 数，默认从 `vllm_serve_args` 中提取 `-tp` / `--tensor-parallel-size`（未指定则为 `1`） |
| `port` | 否 | `vllm serve` 监听端口，默认 `5001`（若已被占用则自动顺延并同步更新测试 URL） |
| `repo_paths` | 否 | `VLLM_DIR=/home/yiyu/vllm/vllm-meta/vllm`<br>`VLLM_METAX_DIR=/home/yiyu/vllm/vllm-metax/vLLM-metax`<br>`MCOPLIB_DIR=/home/yiyu/mcoplib/release/mcoplib`<br>`QA_DIR=/home/yiyu/openai_api`<br>`REPORT_DIR=/home/yiyu/mcoplib/acc` |
| `qa_script` | 否 | `${QA_DIR}/test_openai.py`（或用户直接提供的 `--prompts-json` 路径） |
| `unit_tests` | 否 | 编译 `mcoplib` 后需运行的前置算子单测列表（按模型量化/架构选取；留空则仅执行 `mcoplib._C` 导入校验） |
| `skip_rebuild` | 否 | 跳过无需重编的阶段列表，如 `[vllm]` 或 `[vllm, baseline]` |
| `mode` | 否 | 默认 `audit-only`：<br>- `audit-only`：出现精度差异**严禁修改任何算子源码**（`mcoplib/op/vllm` 与 `vLLM-metax/csrc`），仅如实记录并执行 Phase 6 归因；仅允许最小化修复阻断启动的**非算子框架代码**。<br>- `fix-and-verify`：仅在用户明确授权时启用，允许修复算子 Bug 并重新编译复测。 |
| `pypi_mirror` | 否 | `https://repo.metax-tech.com/r/pypi/simple` |
| `conda_root` | 否 | `/opt/conda`（优先复用容器现有 Conda 环境，非必要不重装 Python/CMake） |

---

## 4. 全局执行红线（Guardrails）

1. **非交互式远程调用**：远程宿主机 + Docker 场景下，统一使用非交互式命令封装，**禁止使用 `docker exec -it`**：
   ```bash
   ssh -o BatchMode=yes <user>@<host> "docker exec <container> bash -lc '<command>'"
   ```
   后台拉起 `vllm serve` 时必须重定向标准输入输出并脱离会话：
   ```bash
   nohup ... > /tmp/vllm_serve.log 2>&1 < /dev/null & echo $! > /tmp/vllm_serve.pid
   ```
2. **强制脚本探测空闲卡**：执行任何单测或启动 `vllm serve` 前，**必须**调用 `scripts/pick_free_gpus.sh` 探测真实空闲物理卡号，设置 `export CUDA_VISIBLE_DEVICES="${FREE_GPUS}"`（英文逗号分隔）。禁止硬编码卡号或在已被占用的 GPU 上跑测试。
3. **A/B 对照严格隔离**：
   - 实验 A 完成后必须彻底杀掉 `vllm serve` 进程，等待显存归零并通过 `mx-smi` 确认。
   - 切换实验 B 前必须先 `pip uninstall -y vllm-metax`，再以 `USE_PRECOMPILED_KERNEL=1` 重装。
   - 每组启动前必须运行 Python 后端探针，确认实际加载的算子库与实验组定义一致。
4. **代码修改边界控制**：
   - `audit-only` 模式下严禁改动 `mcoplib/op/vllm` 与 `vLLM-metax/csrc`。
   - 若因非算子框架兼容问题导致 `vllm serve` 无法启动，仅做最小范围、高可读性修改，不波及其他参数与功能，并保留完整 `git diff`。
   - 严禁直接篡改仓库内 `test_openai.py` 源码后遗留脏改动；优先通过 `run_qa_and_export.py` 静态提取或临时 JSON 副本执行。

5. **`vllm` 单次编译复用红线**：`vllm` 基础框架在 Phase 1 编译安装一次后，在后续实验 A（Baseline）与实验 B（Candidate）对比切换过程中**严禁重新编译或重新安装 `vllm`**（除非排查框架启动异常时确实修改了 `${VLLM_DIR}` 源码）。A/B 切换仅允许卸载重装 `vllm-metax` 与编译 `mcoplib`。
6. **客户端请求确定性参数红线**：无论直接调用 `${QA_SCRIPT}`（如 `/home/yiyu/openai_api/test_openai.py`）还是通过 `scripts/run_qa_and_export.py` 发压，所有 `client.chat.completions.create(...)` 请求**必须严格锁定**以下采样参数，禁止残留 `temperature > 0` 或缺失 `seed` / `top_p`：
   ```python
   client.chat.completions.create(
       model=MODEL_NAME,
       messages=[{"role": "user", "content": q}],
       max_tokens=4096,
       temperature=0.0,
       top_p=1.0,
       seed=42,
   )

---

## 5. 标准执行工作流（Phase 0 – Phase 6，ReAct 闭环）

### Phase 0：环境接入、知识预热与空闲卡锁定

1. **读取项目与硬件参考文档**（文件存在时必读）：
   - `${MCOPLIB_DIR}/CLAUDE.md` 与 `${MCOPLIB_DIR}/README.md`
   - `${MCOPLIB_DIR}/Skills/optimized-cuda-kernels/references/c500-optimization-guide.md`
   - `${MCOPLIB_DIR}/Skills/optimized-cuda-kernels/references/c600-optimization-guide.md`
   - `${QA_SCRIPT}`（检查测试用例数量、Prompt 构造方式与特殊请求字段；若 Prompt 为动态拼接导致无法静态 AST 提取，先将其导出至 `/tmp/qa_prompts.json`）
2. **初始化 MACA 编译环境、锁定空闲卡并生成报告路径**：
   ```bash
   export MACA_PATH="/opt/maca"
   export CUCC_PATH="${MACA_PATH}/tools/cu-bridge"
   export CUDA_PATH="${HOME}/cu-bridge/CUDA_DIR"
   export CUCC_CMAKE_ENTRY=2
   export CONDA_ROOT="${CONDA_ROOT:-/opt/conda}"
   export PATH="${MACA_PATH}/mxgpu_llvm/bin:${MACA_PATH}/bin:${CUCC_PATH}/tools:${CUCC_PATH}/bin:${CONDA_ROOT}/bin:${PATH}"
   export LD_LIBRARY_PATH="${MACA_PATH}/lib:${MACA_PATH}/ompi/lib:${MACA_PATH}/mxgpu_llvm/lib:${LD_LIBRARY_PATH:-}"

   export FREE_GPUS="$(bash "${SKILL_DIR}/scripts/pick_free_gpus.sh" "${TP_SIZE}" 2048 5)"
   export CUDA_VISIBLE_DEVICES="${FREE_GPUS}"

   mkdir -p "${REPORT_DIR}"
   export REPORT_XLSX="${REPORT_DIR}/vllm_${MODEL_NAME}_mcoplib_acc_compare_$(date +%Y%m%d_%H%M%S).xlsx"
   ```
3. **检查 Python 依赖**：
   ```bash
   python3 -c "import openpyxl" 2>/dev/null || pip install openpyxl -i "${PYPI_MIRROR}"
   ```
4. **Phase 0 出口门禁**：
   - `FREE_GPUS` 非空且卡数等于 `TP_SIZE`。
   - `which python` 指向预期 Conda 环境（默认 `/opt/conda/bin/python`）。
   - 记录 `vllm`、`vllm-metax`、`mcoplib` 三个仓库的当前 `git rev-parse --short HEAD` 与 `git status -s`。
   - 运行参数静态门禁，确认 `${QA_SCRIPT}` 中已严格包含 `max_tokens=4096`、`temperature=0.0`、`top_p=1.0`、`seed=42`（且无被覆盖的非零 `temperature`）：
     ```bash
     python3 - "${QA_SCRIPT}" <<'PY'
     import ast, sys

     path = sys.argv[1]
     tree = ast.parse(open(path, encoding="utf-8").read(), filename=path)
     expected = {"max_tokens": 4096, "temperature": 0.0, "top_p": 1.0, "seed": 42}
     found = False
     for node in ast.walk(tree):
         if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "create":
             found = True
             kw = {k.arg: ast.literal_eval(k.value) for k in node.keywords if k.arg in expected}
             missing_or_bad = {k: (kw.get(k), v) for k, v in expected.items() if kw.get(k) != v}
             assert not missing_or_bad, f"{path} 请求参数不合规 (实际, 期望): {missing_or_bad}"
     assert found, f"{path} 中未找到 chat.completions.create 调用"
     print(f"[OK] {path} 确定性请求参数校验通过: {expected}")
     PY
     ```

---

### Phase 1：编译安装 `vllm` 基础框架（若 `vllm` 不在 `skip_rebuild` 中）

1. **执行构建安装**：
   ```bash
   cd "${VLLM_DIR}"
   python use_existing_pytorch.py
   pip install -r requirements/build.txt -i "${PYPI_MIRROR}"
   VLLM_TARGET_DEVICE=empty pip install . --no-build-isolation
   ```
2. **Phase 1 出口门禁**：
   ```bash
   python -c "import vllm; print('vllm:', vllm.__version__, vllm.__file__)"
   ```
   确认无导入异常且路径指向预期安装目录。

---

### Phase 2：实验 A（Baseline：`USE_PRECOMPILED_KERNEL=0`，不使能 `mcoplib`）

1. **编译安装内置算子版 `vllm-metax`**：
   ```bash
   pip uninstall -y vllm-metax 2>/dev/null || true
   cd "${VLLM_METAX_DIR}"
   export USE_PRECOMPILED_KERNEL=0
   python use_existing_metax.py
   pip install -r requirements/build.txt -i "${PYPI_MIRROR}"
   pip install . --no-build-isolation
   ```
   - **后端探针校验**：确认 `vllm_metax` 已编译生成自有 `_C` 扩展，且配置状态为 `USE_PRECOMPILED_KERNEL=0`。
2. **确认端口与空闲卡并后台启动确定性 `vllm serve`**：
   ```bash
   export FREE_GPUS="$(bash "${SKILL_DIR}/scripts/pick_free_gpus.sh" "${TP_SIZE}" 2048 5)"
   # 按需先 export 模型专属环境变量（如 MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE=1 等）
   CUDA_VISIBLE_DEVICES="${FREE_GPUS}" nohup vllm serve "${MODEL_PATH}" \
     --seed 42 \
     --generation-config vllm \
     --override-generation-config '{"temperature": 0.0, "top_p": 1.0, "top_k": -1}' \
     --no-enable-prefix-caching \
     --no-enable-chunked-prefill \
     --port "${PORT}" \
     ${VLLM_SERVE_ARGS} \
     > /tmp/vllm_baseline.log 2>&1 < /dev/null &
   echo $! > /tmp/vllm_serve.pid
   ```
   - **启动异常自愈规则**：等待就绪期间监控 `/tmp/vllm_baseline.log` 与进程存活状态：
     - 若属**非算子框架代码异常**（如参数解析、API 兼容、Python 依赖/路由问题），执行最小化修复、保存 `git diff` 并重新安装重启，直至 `/v1/models` 返回 `200 OK`。
     - 若属**算子内核异常**，`audit-only` 模式下如实记录报错日志，不擅自修改算子源码。
3. **运行确定性 QA 评测并创建 Excel 报告（`是否使能mcoplib = 否`）**：
   ```bash
   python3 "${SKILL_DIR}/scripts/run_qa_and_export.py" \
     --base-url "[http://127.0.0.1](http://127.0.0.1):${PORT}/v1" \
     --model-name "${MODEL_NAME}" \
     --enable-mcoplib 否 \
     --extract-from-script "${QA_SCRIPT}" \
     --health-wait 300 \
     --excel "${REPORT_XLSX}"
   ```
   （若 Phase 0 导出了 `/tmp/qa_prompts.json`，将 `--extract-from-script "${QA_SCRIPT}"` 替换为 `--prompts-json /tmp/qa_prompts.json`。）
4. **停止 Baseline 服务并释放 GPU 显存**：
   ```bash
   kill -TERM "$(cat /tmp/vllm_serve.pid)" 2>/dev/null || true
   sleep 5
   kill -9 "$(cat /tmp/vllm_serve.pid)" 2>/dev/null || true
   rm -f /tmp/vllm_serve.pid
   mx-smi
   ```
5. **Phase 2 出口门禁**：
   - `${REPORT_XLSX}` 已生成，且 `QA_Records` 中包含全部用例的 `否` 记录。
   - `mx-smi` 确认所占 GPU 显存已完全释放。

---

### Phase 3：切换 `mcoplib` 后端并编译校验（`USE_PRECOMPILED_KERNEL=1`）

1. **仅卸载重装 `vllm-metax`（严禁重编/重装 `vllm`）**，**卸载旧版 `vllm-metax` 并以 `mcoplib` 模式重装**：
   ```bash
   pip uninstall -y vllm-metax
   cd "${VLLM_METAX_DIR}"
   export USE_PRECOMPILED_KERNEL=1
   python use_existing_metax.py
   pip install -r requirements/build.txt -i "${PYPI_MIRROR}"
   pip install . --no-build-isolation
   ```
2. **编译构建 `mcoplib`（仅开启 vLLM 子模块）**：
   ```bash
   cd "${MCOPLIB_DIR}"
   source env_local.sh
   export BUILD_VLLM_SUBMODULE=ON
   export BUILD_DEFAULT_OP_SUBMODULE=OFF
   export BUILD_LMDEPLOY_SUBMODULE=OFF
   export BUILD_SGLANG_SUBMODULE=OFF
   python setup.py develop
   ```
   - **编译排错规则**：若编译报错，优先查阅 `${MCOPLIB_DIR}/README.md`。若确实缺失构建依赖包，仅通过 `${PYPI_MIRROR}` 安装（例如 `cmake==3.26.3`、`pybind11`、`build`、`setuptools-scm==8.0`、`setuptools==69.5.1`）；若涉及网络共享盘安装系统级 `cmake`，注意确认文件权限或按需切至 `root`。
3. **后端探针与前置算子单元测试**：
   ```bash
   python -c "import mcoplib, mcoplib._C; print('mcoplib._C:', mcoplib._C.__file__)"
   ```
   - 若用户提供了 `unit_tests`，重新探测空闲卡后逐个运行：
     ```bash
     export FREE_GPUS="$(bash "${SKILL_DIR}/scripts/pick_free_gpus.sh" 1 2048 5)"
     CUDA_VISIBLE_DEVICES="${FREE_GPUS}" python <unit_test_script>
     ```
     - `audit-only` 模式：如实记录单测结果，不修改算子源码。
     - `fix-and-verify` 模式：若单测失败，分析并修复 CUDA 源码，重新执行 `source env_local.sh` + 子模块环境变量 + `python setup.py develop` 并复测至通过。
4. **Phase 3 出口门禁**：`mcoplib._C` 导入成功，且当前 `vllm_metax` 已确认路由至 `mcoplib` 算子库。

---

### Phase 4：实验 B（Candidate：`USE_PRECOMPILED_KERNEL=1`）与结果追加

1. **以与 Phase 2 完全一致的启动配置拉起 `vllm serve`**：
   ```bash
   export FREE_GPUS="$(bash "${SKILL_DIR}/scripts/pick_free_gpus.sh" "${TP_SIZE}" 2048 5)"
   # 保持与 Phase 2 完全一致的模型专属环境变量
   CUDA_VISIBLE_DEVICES="${FREE_GPUS}" nohup vllm serve "${MODEL_PATH}" \
     --seed 42 \
     --generation-config vllm \
     --override-generation-config '{"temperature": 0.0, "top_p": 1.0, "top_k": -1}' \
     --no-enable-prefix-caching \
     --no-enable-chunked-prefill \
     --port "${PORT}" \
     ${VLLM_SERVE_ARGS} \
     > /tmp/vllm_mcoplib.log 2>&1 < /dev/null &
   echo $! > /tmp/vllm_serve.pid
   ```
2. **执行相同 QA 评测并追加写入同一个 Excel（`是否使能mcoplib = 是`）**：
   ```bash
   python3 "${SKILL_DIR}/scripts/run_qa_and_export.py" \
     --base-url "[http://127.0.0.1](http://127.0.0.1):${PORT}/v1" \
     --model-name "${MODEL_NAME}" \
     --enable-mcoplib 是 \
     --extract-from-script "${QA_SCRIPT}" \
     --health-wait 300 \
     --excel "${REPORT_XLSX}"
   ```
3. **停止 Candidate 服务并释放显存**：
   ```bash
   kill -TERM "$(cat /tmp/vllm_serve.pid)" 2>/dev/null || true
   sleep 5
   kill -9 "$(cat /tmp/vllm_serve.pid)" 2>/dev/null || true
   rm -f /tmp/vllm_serve.pid
   mx-smi
   ```
4. **Phase 4 出口门禁**：
   - `${REPORT_XLSX}` 同时包含 `QA_Records` 与 `Diff_Summary` 两个 Sheet。
   - `否` 与 `是` 两组行数相等，`输出内容是否一致` 与 `首个分叉字符位置` 列均已自动计算填完。

---

### Phase 5：自动化比对判定与分支路由

读取 Phase 4 中 `run_qa_and_export.py` 输出的 JSON 摘要：

- **`mismatch_count == 0`**：整网 A/B 对比 100% 逐字一致，跳过 Phase 6，直接输出最终交付报告。
- **`mismatch_count > 0`**：存在精度输出差异，**强制进入 Phase 6** 进行双仓源码级归因（`audit-only` 模式下严禁修改算子代码）。

---

### Phase 6：精度差异源码级归因（仅 `mismatch_count > 0` 触发）

进入本阶段前，**必须先完整阅读** `${SKILL_DIR}/references/cuda-kernel-audit-checklist.md`，按以下步骤输出证据驱动的根因分析：

1. **差异特征分级**：汇总不一致用例的 `case_id`、`first_diff_pos` 与文本差异片段，判定属于“尾部合理浮点抖动分叉”还是“早期异常/乱码/重复/截断”。
2. **模型热路径算子映射**：依据模型架构（Dense / MoE / GQA / MLA / 线性注意力）与量化方案（BF16 / FP8 / W8A8 / GPTQ / AWQ），锁定实际被 `vllm-metax` 转发到 `mcoplib` 的核心算子集合。
3. **双仓 CUDA Kernel 逐项源码对照**：比对 `${VLLM_METAX_DIR}/csrc` 与 `${MCOPLIB_DIR}/op/vllm` 中对应内核实现，按审计清单逐条核验 64-lane Wavefront 掩码、数学近似精度、量化 Scale/Zero-point 语义、边界掩码与 Host 分发路由。
4. **输出优先级归因与复现建议**：按 P0/P1 排序列出嫌疑算子、双仓精确文件路径与行号差异、触发机理分析，以及最小化 PyTorch 单测复现方案。

---

## 6. 最终交付报告格式

任务结束时，必须向用户输出包含以下 4 个章节的完整报告：

1. **实验环境与版本摘要**：GPU 型号与实际使用的 `CUDA_VISIBLE_DEVICES`、`vllm` / `vllm-metax` / `mcoplib` 的 Git Commit ID、双组后端加载校验结果。
2. **工作记录与代码改动清单**：概括全流程执行结果；若有框架级启动修复，列出修改文件、改动原因与精简 `git diff`（未改动则注明“零代码修改”）。
3. **整网精度对比结论**：总 QA 题数、完全一致题数、不一致题号及首个分叉位置、Excel 报告绝对路径（`${REPORT_XLSX}`）。
4. **双仓源码级差异归因**（仅存在差异时必填）：`vLLM-metax/csrc` vs `mcoplib/op/vllm` 对应算子源码差异对比、嫌疑根因评级（P0/P1）与后续验证建议。