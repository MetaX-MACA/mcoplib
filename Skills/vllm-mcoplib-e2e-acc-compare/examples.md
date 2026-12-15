# `vllm-mcoplib-e2e-acc-compare` Skill 调用样例集

本文档提供 6 个可直接复制给 AI Agent（如 Claude Code、OpenClaw 等）执行的标准调用样例，覆盖**全流程首跑、多卡 FP8 MoE、增量回归、复用 Baseline 复测、授权修复闭环**及**容器内极简触发**等典型场景。

> **使用前置提示**
> - 若通过远程 SSH 驱动 Docker 容器，请提前配置好 SSH 免密登录（`ssh-copy-id`），**切勿在 Prompt 或配置文件中硬编码明文密码**。
> - 建议优先将 `SKILL.md`、`references/` 与 `scripts/` 放置在 `/home/yiyu/mcoplib/release/mcoplib/Skills/vllm-mcoplib-e2e-acc-compare/` 下，并在 `.claude/skills/` 中建立软链接以便 Agent 自动发现。

---

## 样例 1：标准全流程整网 A/B 精度验收（Qwen3.5-35B-A3B-W8A8，单卡远程容器）

**适用场景**：首次在远程服务器上从头编译 `vllm`、`vllm-metax`（`USE_PRECOMPILED_KERNEL=0/1`）与 `mcoplib`，执行完整 Phase 0 – Phase 6 闭环校验，出现差异时只做源码归因、不修改算子代码。

```text
请调用 vllm-mcoplib-e2e-acc-compare Skill，严格按 Phase 0 至 Phase 6 执行整网精度 A/B 对比验证：

- target_env: ssh yiyu@10.0.81.163（非交互免密登录），进入 Docker 容器 mcoplib_vllm0330
- model_path: /external/ai/models/LLM/Qwen/Qwen3.5-35B-A3B-W8A8
- tp_size: 1
- port: 5001
- mode: audit-only
- qa_script: /home/yiyu/openai_api/test_openai.py
- repo_paths:
  - vllm: /home/yiyu/vllm/vllm-meta/vllm
  - vllm_metax: /home/yiyu/vllm/vllm-metax/vLLM-metax
  - mcoplib: /home/yiyu/mcoplib/release/mcoplib
  - report_dir: /home/yiyu/mcoplib/acc
- vllm_serve_args:
  环境变量：
    MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE=1
    MACA_VLLM_ENABLE_MCTLASS_PYTHON_API=1
    MACA_DIRECT_DISPATCH=1
    MACA_SMALL_PAGESIZE_ENABLE=1
  启动参数：
    -tp 1 --trust-remote-code --max-model-len 32768 --max_num_batched_tokens 8192
    --no-async-scheduling --mm-encoder-tp-mode data --mm-processor-cache-type shm
    --enable-auto-tool-choice --tool-call-parser qwen3_coder --gpu-memory-utilization 0.9
    --max-num-seqs 128 --limit-mm-per-prompt '{"image": 5, "video": 1}' --skip-mm-profiling
- 额外要求：
  1. 严格通过 scripts/pick_free_gpus.sh 自动探测并绑定真实空闲 GPU；
  2. 分别运行 USE_PRECOMPILED_KERNEL=0（否）和 USE_PRECOMPILED_KERNEL=1（是），结果写入同一个 Excel；
  3. 如遇非算子框架启动异常可最小化修复并附 git diff；如存在精度输出差异，严禁修改算子源码，进入 Phase 6 对照 vLLM-metax/csrc 与 mcoplib/op/vllm 输出详细源码差异归因报告。
```

**预期产出**：
- `/home/yiyu/mcoplib/acc/vllm_Qwen3.5-35B-A3B-W8A8_mcoplib_acc_compare_<timestamp>.xlsx`（含 `QA_Records` 与 `Diff_Summary`）
- 终端完整汇总报告（含环境摘要、框架改动 diff、一致性统计及 Phase 6 源码归因表）

---

## 样例 2：多卡 FP8 MoE + 稀疏 TopK 整网校验（TP=4，含前置单测）

**适用场景**：验证大参数量 FP8 MoE 模型（如 GLM-5 / DeepSeek 系列）在多卡 Tensor Parallel 下使能 `mcoplib` 后的整网精度，并在起服务前先跑核心 FP8 量化与稀疏 TopK 单元测试。

```text
请使用 vllm-mcoplib-e2e-acc-compare Skill 执行 TP=4 多卡整网精度 A/B 对比：

- target_env: 当前已位于容器 mcoplib_vllm0330 内，直接本地执行
- model_path: /external/ai/models/LLM/Zhipu/GLM-5-FP8
- tp_size: 4
- port: 8001
- skip_rebuild: [vllm]
- mode: audit-only
- qa_script: /home/yiyu/openai_api/test_openai.py
- unit_tests:
  - unit_test/test_persistent_topk.py
  - unit_test/test_per_token_group_fp8_quant.py
- vllm_serve_args:
  启动参数：
    -tp 4 --trust-remote-code --max-model-len 65536 --max_num_batched_tokens 8192
    --gpu-memory-utilization 0.9 --max-num-seqs 64 --reasoning-parser glm45
- 额外要求：
  1. 通过 mx-smi 自动选择 4 张完全空闲的物理卡运行；
  2. 若存在输出不一致，Phase 6 重点审计 FP8 block quantization、persistent_topk 64-lane 掩码与 MoE 路由算子在 vLLM-metax/csrc 与 mcoplib/op/vllm 中的实现差异。
```

**预期产出**：
- 两项前置单测的 PASS/FAIL 明细
- 4 卡确定性 A/B 对比 Excel 及 FP8/TopK/MoE 定向源码归因分析

---

## 样例 3：单算子升级后的快速增量回归（GPTQ-Int4，跳过 `vllm` 重编）

**适用场景**：`vllm` 主干未变，仅 `mcoplib` 中更新了 `gptq_gemm` 或回退至 release 版本，需要快速验证 GPTQ 模型整网精度是否与 `vLLM-metax/csrc` 保持一致。

```text
请调用 vllm-mcoplib-e2e-acc-compare Skill 执行 GPTQ 算子增量精度回归：

- target_env: ssh yiyu@10.0.81.163，进入容器 mcoplib_vllm0330
- model_path: /external/ai/models/LLM/Qwen/Qwen3-32B-GPTQ-Int4
- tp_size: 2
- port: 5002
- skip_rebuild: [vllm]
- mode: audit-only
- unit_tests:
  - unit_test/test_op_vllm_gptq_gemm.py
- vllm_serve_args:
  启动参数：
    -tp 2 --quantization gptq --trust-remote-code --max-model-len 16384
    --gpu-memory-utilization 0.85 --max-num-seqs 64
- 额外要求：
  如出现 L2/L3 级输出分叉，Phase 6 重点核对 GPTQv1/v2 zero-point 语义、对称 midpoint zero (8/128) 与 ExLlama packed layout 路由逻辑。
```

**预期产出**：
- `gptq_gemm` 单测结果 + 整网 GPTQ-Int4 A/B 对比 Excel
- 如存在差异，给出 `gptq_gemm` 双仓行级 diff 分析

---

## 样例 4：自定义 Prompt JSON + 仅复跑 Candidate（复用已有 Baseline Excel）

**适用场景**：Baseline（`是否使能mcoplib = 否`）的结果此前已保存在指定 Excel 文件中，本次在 `mcoplib` 新提交后只需重新编译 `mcoplib` 并覆盖更新同一份 Excel 中的 `是` 列结果，大幅节省测试时间。

```text
请使用 vllm-mcoplib-e2e-acc-compare Skill 仅复跑 Candidate（mcoplib）并与已有 Baseline 报告比对：

- target_env: 当前容器 mcoplib_vllm0330 本地执行
- model_path: /external/ai/models/LLM/Qwen/Qwen3.5-35B-A3B-W8A8
- tp_size: 1
- port: 5001
- skip_rebuild: [vllm, baseline]
- mode: audit-only
- prompts_json: /home/yiyu/openai_api/custom_coding_math_prompts.json
- existing_excel: /home/yiyu/mcoplib/acc/vllm_Qwen3.5-35B-A3B-W8A8_mcoplib_acc_compare_20261209_100000.xlsx
- vllm_serve_args:
  环境变量：
    MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE=1
    MACA_VLLM_ENABLE_MCTLASS_PYTHON_API=1
    MACA_DIRECT_DISPATCH=1
    MACA_SMALL_PAGESIZE_ENABLE=1
  启动参数：
    -tp 1 --trust-remote-code --max-model-len 32768 --max_num_batched_tokens 8192
    --no-async-scheduling --gpu-memory-utilization 0.9 --max-num-seqs 128
- 额外要求：
  跳过 Phase 1 和 Phase 2，直接从 Phase 3 编译最新 mcoplib 开始，在 Phase 4 调用 run_qa_and_export.py 将 --prompts-json 与 --excel 指向上述已有文件，自动刷新 “是” 组记录及 Diff_Summary。
```

**预期产出**：
- 复用原有 Baseline 数据，仅耗时单次 `mcoplib` 编译与推理，直接刷新原 Excel 中的 `输出内容是否一致` 与 `首个分叉字符位置`

---

## 样例 5：授权修复算子缺陷并闭环复测（`fix-and-verify` 模式）

**适用场景**：已知或怀疑某个新融合算子（如 `fused_minimax_m3_qknorm_rope_kv_insert`）存在精度问题，明确授权 Agent 在定位根因后修改 `mcoplib` CUDA 源码、重编并通过单测与整网 QA 闭环验证。

```text
请使用 vllm-mcoplib-e2e-acc-compare Skill 执行 MiniMax-M3 融合算子的精度验证与缺陷闭环修复：

- target_env: 容器 mcoplib_vllm0330 本地执行
- model_path: /external/ai/models/LLM/MiniMax/MiniMax-M3-BF16
- tp_size: 2
- port: 5003
- skip_rebuild: [vllm]
- mode: fix-and-verify
- unit_tests:
  - unit_test/test_fused_minimax_m3_qknorm_rope_kv_insert.py
- vllm_serve_args:
  启动参数：
    -tp 2 --trust-remote-code --max-model-len 32768 --gpu-memory-utilization 0.9
- 额外要求：
  1. 本次明确授权 fix-and-verify 模式：若单测或整网 B 组（mcoplib）出现精度异常，请结合 references/cuda-kernel-audit-checklist.md 对比 op/vllm/fused_minimax_m3_qknorm_rope_kv_insert_kernel.cu 与 vLLM-metax/csrc 源码；
  2. 最小化修复 CUDA 缺陷后，重新执行 source env_local.sh、设置子模块开关并 python setup.py develop 重编；
  3. 复跑单测（要求 cosine >= 0.9999 且 assert_close 通过）以及整网 QA 复测，在最终报告中给出修复前后的完整对照结果与 git diff。
```

**预期产出**：
- 修复前后的单测与整网 QA 精度对照
- 最小化 CUDA 修复补丁（`git diff`）及完整归因说明

---

## 样例 6：容器内极简一键触发（全部路径走默认值）

**适用场景**：已在 `mcoplib_vllm0330` 容器中启动 Agent，且所有仓库路径、端口（`5001`）、QA 脚本（`/home/yiyu/openai_api/test_openai.py`）和镜像源均采用 `SKILL.md` 默认配置。

```text
使用 vllm-mcoplib-e2e-acc-compare Skill，在当前容器本地对模型 /external/ai/models/LLM/Qwen/Qwen3-8B-BF16 跑一次整网精度 A/B 对比（skip_rebuild: [vllm]，mode: audit-only）。
启动参数：-tp 1 --trust-remote-code --max-model-len 16384 --gpu-memory-utilization 0.9。
其余路径、端口、选卡和报告输出均按 Skill 默认配置执行。
```

**预期产出**：
- 自动完成选卡、A/B 切换、10 题 QA 评测、Excel 落盘及按需触发 Phase 6 归因

---

## 附：调用参数速查表

| 需求变化 | 需在 Prompt 中调整的参数 |
| :--- | :--- |
| 不重编 `vllm`，只测算子切换 | `skip_rebuild: [vllm]` |
| 已有 Baseline Excel，只复测新版 `mcoplib` | `skip_rebuild: [vllm, baseline]` + 指定 `existing_excel` |
| 多卡模型（TP=2 / 4 / 8） | 同步修改 `tp_size` 与 `vllm_serve_args` 中的 `-tp` |
| 需要改算子代码并闭环验证 | 显式声明 `mode: fix-and-verify`（默认 `audit-only` 禁止改算子） |
| 排除思考过程，仅比对最终正文 | 要求 Agent 在 `run_qa_and_export.py` 中附加 `--no-reasoning` |
| 更换测试集 | 修改 `qa_script` 或提供 `prompts_json`（JSON 字符串数组或 OpenAI messages 列表） |