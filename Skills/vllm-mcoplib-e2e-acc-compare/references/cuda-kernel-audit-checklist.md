# vLLM-metax/csrc vs mcoplib/op/vllm CUDA 算子源码差异审计清单

> 本文档供 `vllm-mcoplib-e2e-acc-compare` Skill 的 **Phase 6** 调用。
> 当整网 A/B 测试出现 `输出内容是否一致 = 不一致` 时，按本清单从现象分级、热路径映射、双仓源码核验到最小复现，逐步定位根因。

---

## 一、 输出差异现象分级（先定性，再查代码）

结合 `Diff_Summary` 表中的 `首个分叉字符位置 (first_diff_pos)` 与差异片段，先对异常定级：

| 现象级别 | 典型文本特征 | 最可能的底层原因 | 优先排查方向 |
| :--- | :--- | :--- | :--- |
| **L1：中后段语义等价分叉** | 前几十到数百字完全一致，后续同义词替换或句式微调，回答逻辑与事实均正确 | 两个内核在 FP32/BF16 归约顺序、近似倒数（`rcpf`/`__fdividef`）、`exp2` 近似或量化舍入上存在 $10^{-5}\sim10^{-4}$ 级别微小数值差，在 Top-1/Top-2 logits 极接近处引发贪心解码分叉 | 重点查第 3.2 节（浮点精度与快速数学）与第 3.5 节（dispatch 路径差异） |
| **L2：前段即偏题/逻辑退化/算数错误** | 前 10~50 个 token 即分叉，回答质量明显下滑但仍为正常语言 | 量化 Scale 粒度/转置错位、Zero-Point 语义偏差（如 GPTQv1/v2 差 1）、RoPE 部分维度配对错位、MoE 路由权重归一化顺序不一致 | 重点查第 3.3 节（量化语义）与第 3.4 节（Attention/MoE/RoPE） |
| **L3：乱码 / 无限复读 / 提前截断 / 空输出** | 出现非法控制字符、死循环重复词、全空输出或直接报非法访存 | MACA 64-lane Wavefront 掩码截断（高 32 lane 漏写）、Shared Memory / `tie_buffer` 越界、非法索引未掩码 `-inf` 导致 `NaN` 传播、未对齐 Stride 访存越界 | 重点查第 3.1 节（64-lane 适配）与第 3.4 / 3.5 节（越界与 Workspace） |

---

## 二、 模型架构到热路径算子映射表

根据待测模型配置（`config.json`）快速圈定需重点比对的算子集合，避免盲目全仓排查：

| 模型特征 / 量化类型 | `vLLM-metax/csrc` vs `mcoplib/op/vllm` 重点比对算子 |
| :--- | :--- |
| **所有 LLM 公共热路径** | `rms_norm`、`fused_add_rms_norm`、`rotary_embedding`、`silu_and_mul`、`gelu_and_mul`、`reshape_and_cache` / `store_kv_cache` |
| **W8A8（INT8 动态/静态量化）** | `scaled_int8_quant`、`dynamic_scaled_int8_quant`、`rms_norm_dynamic_per_token_quant`、`add_rms_norm_dynamic_quant`、INT8 GEMM / Cutlass(mcTLASS) 封装 |
| **FP8（Per-Token / Block-128）** | `scaled_fp8_quant`、`per_token_group_fp8_quant`、`per_token_cast_to_fp8`、`fused_silu_mul_block_quant`、FP8 GEMM / Group GEMM |
| **W4A16 / W8A16（GPTQ / AWQ / Marlin）** | `gptq_gemm`、`gptq_marlin_gemm`、`awq_gemm`、`repack` / `shuffle` 权重预处理算子 |
| **MoE 架构（Qwen3.5-A3B / DeepSeek / GLM / MiniMax）** | `topk_softmax`、`moe_softmax_topk`、`moe_align_block_size`、`moe_sum` / `moe_sum_reduce`、Fused MoE GEMM、Expert Routing / `topk_group` 过滤算子 |
| **MLA / 稀疏 Attention / 线性注意力（KDA / DSA）** | `persistent_topk` / `filtered_topk`、`topk_histogram_4096`、`indexer_k_cache`、`fused_qknorm_rope_kv_insert`、Paged/Flash/KDA Attention |

---

## 三、 双仓 CUDA Kernel 五大核心审计维度

对锁定清单中的每个算子，对比 `${VLLM_METAX_DIR}/csrc` 与 `${MCOPLIB_DIR}/op/vllm` 对应源码（建议先用 `diff -u` 提取核心差异），按以下 5 个维度逐条核验：

### 3.1 MACA 64-Lane Wavefront 硬件适配（最高频致命缺陷）

MetaX C500 / C600 / C600-U 物理 Wavefront 宽度为 **64**（而非 NVIDIA 的 32），移植 CUDA 代码时极易遗留隐蔽 Bug：

- [ ] **Warp 投票与掩码位宽截断**：
  - 检查 `__ballot_sync`、`__any_sync`、`__all_sync` 的掩码是否仍为 32 位 `uint32_t` / `0xffffffffu` 或 `(1u << n) - 1`。在 64-lane 下必须使用 `uint64_t` 与 `0xffffffffffffffffULL`，计数必须用 **`__popcll`** 而非 32 位 `__popc`。
  - 检查是否存在 `if (lane_id >= N) return;` 后紧跟 `__ballot_sync(kFullWarpMask, pred)` 的分支发散未定义行为。
- [ ] **跨 Lane Shuffle 配对与局部编号**：
  - 若 `__shfl_sync` / `__shfl_xor_sync` 指定了 `width = 32`，核对 `lane_id` 是否严格为 `threadIdx.x & 31`（若误用 `threadIdx.x & 63`，高 32 lane 会越界错算）。
  - 检查 NeoX RoPE 等成对洗牌是否错误使用 `__shfl_xor_sync(..., lane_delta, ...)`：当 `lane_delta` 非 2 的幂（如 `rotary_dim = 48 / 96`）时，XOR 会导致配对错乱，必须改为 `first_half ? lane_id + delta : lane_id - delta` 配合 `__shfl_sync`。
- [ ] **Block 内跨 Warp 归约**：
  - 核对 Shared Memory 临时归约数组大小是否按 `kBlockSize / 64`（而非 `/ 32`）或兼容宏定义；检查归约第 2 阶段 `lane_id < kNumWarps` 的边界条件。
- [ ] **宏定义与编译期常量**：
  - 检查 `WARP_SIZE` / `kWarpSize` 在双仓中是否一致（避免一侧写死 `32`，另一侧读取硬件 `warpSize = 64`）。

### 3.2 浮点计算精度与快速数学指令

- [ ] **编译选项差异**：对比 `setup.py` / `CMakeLists.txt` 中是否一方启用了 `-use_fast_math` / `-ffast-math`，而另一方保持严格 IEEE-754 精度。
- [ ] **除法、倒数与指数近似**：
  - 核对 `1.0f / x` vs `__frcp_rn(x)` vs `rcpf` / `__fdividef`；
  - 核对 `rsqrtf(var + eps)` vs `1.0f / sqrtf(var + eps)`；
  - 核对 `expf(x)` vs `exp2f(x * log2e)`（尤其在 Softmax / Online Softmax 场景）。
- [ ] **下限保护（Clamp / Epsilon）**：
  - 核对量化 `scale = max(abs_max, min_val) / quant_max` 中的 `min_val`（如 `1e-4f`、`1e-10f`、`1e-12f` 或 `0.0f`）是否完全一致。
  - 核对 RMSNorm / LayerNorm 中 `eps` 是在均值平方和求平均之前还是之后加入。
- [ ] **中间累加位宽**：
  - 核对点积、GEMM、MoE Combine 及 Norm 归约是否全程使用 `float (FP32)` 累加，是否存在一方中间截断回 `BF16` / `FP16`。

### 3.3 量化语义、Scale 布局与饱和截断

- [ ] **FP8 E4M3FN 边界处理**：
  - E4M3FN 最大有限值为 `448.0f` 且**无 Inf 表示**（溢出直接产生 `NaN`）。核对量化前是否对 `val / scale` 执行 `[-448.0f, 448.0f]` 饱和截断，以及 `scale == 0` 或全零行是否安全处理。
  - 在 `per_token_group_fp8_quant`（如 `group_size=128`）中，核对 Scale 张量是行主序还是列主序 / TMA 4-aligned padded stride（`ld`），并检查 `m % 4 != 0` 与 `G < 8` 等非对齐边界是否写脏尾或漏写。
- [ ] **W8A8（INT8）舍入与对称性**：
  - 核对取整模式是 `rintf` / `__float2int_rn`（banker's rounding）还是 `roundf`（half away from zero），以及截断范围是 `[-127, 127]` 还是 `[-128, 127]`。
- [ ] **GPTQ / AWQ Zero-Point 语义**：
  - 核对 `use_v2_format`：GPTQv1 `qzeros` 存 `z - 1`（反量化必须 `+ 1`），GPTQv2 直接存真实 `z`（不能 `+ 1`）。
  - 核对优化 MMA 路径是否硬编码固定 midpoint zero（INT4 固定减 `8`、INT8 固定减 `128`）而忽略了非对称 `qzeros`。

### 3.4 Attention、Top-K、MoE 与 RoPE 边界条件

- [ ] **Top-K / 稀疏索引选择**：
  - 核对 `tie_buffer` 容量上限（如 `Smem::TIE_CAPACITY` vs `TopK`），防止高碰撞场景下候选被静默截断。
  - 核对短序列/长序列、小 batch/大 batch 的内核分发阈值（如 `num_rows <= 32` vs `> 32`、`seq_len <= 32768` vs `> 32768`）。
  - 核对无效/越界索引在求 `rowmax` 前是否正确填充 `-INFINITY`，且全 `-INFINITY` 行不会因 `(-inf) - (-inf)` 产生 `NaN`。
- [ ] **MoE 路由与聚合**：
  - 核对 Softmax 与 Top-K 的先后顺序、Renormalize 是否在 FP32 下完成、`topk_group` 掩码及偏置（`e_score_correction_bias`）加减时机。
  - 检查 MoE Combine 是否存在跨 Block 无序浮点 `atomicAdd` 导致的非确定性。
- [ ] **Partial RoPE & KV Cache 写入**：
  - 核对 `rotary_dim < head_dim` 时，未旋转区间 `[rotary_dim, head_dim)` 是否完整原样写回（而非清零或跳过）。
  - 核对 `slot_mapping == -1`（padding token）时是否安全早退，避免写穿 `kv_cache`。

### 3.5 Host 分发路由、Stride 与 Workspace 管理

- [ ] **算子注册与路由一致性**：核对 `vLLM-metax` Python 封装层在 `USE_PRECOMPILED_KERNEL=0` 与 `1` 时，传入算子的参数顺序、默认值（如 `eps`、`group_size`、`is_neox`、`use_v2_format`）是否完全等价。
- [ ] **非连续 Tensor / 非对齐 Stride**：检查 `logits.stride(0)`、`q/k/v` 非连续切片下的向量化加载（`float4` / `float2`）是否正确回退到标量路径，避免地址未对齐触发非法访存或错位读取。
- [ ] **Workspace 复用脏数据**：检查需要临时全局内存的算子是否在 kernel 内部清零计数器/原子锁，或依赖调用方预先 `zero_()`，防止多次迭代或 CUDA Graph 复放时读到上一轮残值。

---

## 四、 最小化定位与单测复现协议

仅靠肉眼阅读源码仍无法锁定唯一嫌疑算子时，按以下低成本步骤缩小范围：

1. **首分叉 Token Logprobs 对比（最快定性）**：
   - 仅针对出现 `不一致` 的单个 Prompt，在 A/B 两组服务中请求 `logprobs=True, top_logprobs=5`，定位第一个分叉 token 处 Top-1 与 Top-2 的 logprob 差值：
     - 若差值 $< 10^{-3}$ 且 Top-5 集合高度重合：通常为 L1 级微小浮点舍入/近似差异；
     - 若 Top-5 分布剧烈偏移或出现 `NaN`：确认为 L2/L3 级算子逻辑 Bug。
2. **单算子隔离验证标准**：
   - 提取该模型真实 Shape（如 `M`、`K`、`N`、`num_heads`、`head_dim`、`group_size`），用相同随机种子构造输入，分别调用 `vLLM-metax` 内置实现、`mcoplib` 实现与 PyTorch FP32/FP64 参考实现：
     - 连续数值输出：校验 `cosine_similarity >= 0.9999` 与 `torch.testing.assert_close`（统计 `max_abs_err`、`max_rel_err` 及 NaN/Inf 计数）；
     - 索引类输出（如 Top-K）：校验无重复、无越界、无漏写，且索引对应分数的降序多重集逐比特相等（兼容精确等值 Tie-Breaking）。

---

## 五、 Phase 6 归因结论输出模板

在最终报告的第 4 节中，必须按如下结构输出审计结果（有据可查，禁止无证据猜测）：

```markdown
### 嫌疑算子归因表

| 优先级 | 算子名称 | `vLLM-metax/csrc` 路径与行号 | `mcoplib/op/vllm` 路径与行号 | 关键实现差异 | 判定（Bug / 合理数值差） |
| :---: | :--- | :--- | :--- | :--- | :--- |
| P0 | `<op_name>` | `csrc/...:<line>` | `op/vllm/...:<line>` | `<具体代码差异>` | `<定性说明>` |
| P1 | `<op_name>` | `csrc/...:<line>` | `op/vllm/...:<line>` | `<具体代码差异>` | `<定性说明>` |

### 触发机理分析
- 结合具体代码行解释该差异如何作用于目标模型（如某层量化/归约/路由），并与 Phase 5 观测到的 `first_diff_pos` 与错误模式（L1/L2/L3）相互印证。

### 建议最小复现验证命令
- 给出可直接在容器内复现该算子差异的单测脚本或参数组合（含真实 Shape 与校验阈值）。
```