# Nemotron-3-Embed-1B-BF16 Ascend NPU 精度验收报告

> **对应任务**：[`Ascend/sglang#1469`](https://github.com/Ascend/sglang/issues/1469)（`[SGLang]Nemotron-3-Embed模型适配NPU`）  
> **目标模型**：`nvidia/Nemotron-3-Embed-1B-BF16`（固定 revision：`c0c9fea93ea424587517f2c59e20db9f1d6bf615`，`model.safetensors` SHA-256：`f959c3b04e66b42de280bfb97c140cb7e0bfe25e3ecb0b4464c68a8436b2d04f`）  
> **硬件说明**：本次所有 NPU 真机单元测试、注册 E2E 测试与真实权重前后对比均实测于 **1 × Huawei Ascend 910B2C（Atlas A2，65.5 GB HBM，CANN 9.2.1）**；因当前机器资源限制，尚未在 **Ascend A3 / A5** 机器上跑终验（下文已标注 A3/A5 待补验项与自包含复现脚本）。

---

## 一、验收标准逐项核对（对应 `#1469` 全部 6 项）

| 编号 | `#1469` 官方验收标准 | 当前状态 | 实测结果摘要 |
|---|---|---|---|
| 1 | 精度与 ModelScope / GPU 参考结果一致 | **已通过（910B2C 实测）** | 修复后默认 Native SDPA 与 FIA 相对 CPU FP32 参考最小 cosine 分别为 **0.999955 / 0.999957**（≥ 0.999）；相对 NVIDIA CUDA 参考矩阵最大绝对误差分别为 **0.008661 / 0.008629**（≤ 0.01）；Top-1 检索 **4/4 完全匹配** |
| 2 | 提交包含参考精度、NPU 结果及对比说明的精度测试报告 | **已完成** | 本文档完整提供修复前基线、修复后默认/FIA 指标对比、逐条文本 cosine、4×4 相似度矩阵、反序批处理不变性与误差原因说明 |
| 3 | 参照 GPU 给出 NPU 测试用例 | **已完成并验证通过** | 更新 `test/registered/prefill_only/test_nemotron3_embedding.py` 与 `test/registered/unit/npu/attention/test_npu_ascend_backend.py`，已注册 `extra-b-test-1-npu-a3`；实机通过 **67 passed (180 subtests)** 与 **E2E 3 tests (skipped=1)** |
| 4 | 给出可复现测试脚本 | **已完成** | 随附独立脚本 [`check_nemotron3_npu_accuracy.py`](../eval_scripts/check_nemotron3_npu_accuracy.py) 与基准数据 [`nvidia_example.json`](../eval_scripts/nvidia_example.json)（并在文末及 PR 描述内联完整自包含命令） |
| 5 | 在 A3 / A5 机型测试验证（如遇资源问题可说明情况） | **待 A3/A5 补验（已完成 A2 910B2C 全套验证）** | 当前使用光语启智平台 **Ascend 910B2C（Atlas A2）** 完成完整前后实测，待社区分配或借用 A3/A5 资源后执行同一套复现命令终验 |
| 6 | 使用 `sglang-npu-adapter` 技能并附截图，将 PR 合入 `sgl-project/sglang:main` | **PR 与报名均已提交（待审核/合入）** | 已完成 `sglang-npu-adapter` 技能全流程审计（见 [`skill_audit_notes.md`](skill_audit_notes.md) 及下方截图），已向 `sgl-project/sglang:main` 提交单 Commit + DCO 签名 PR [#54791](https://github.com/sgl-project/sglang/pull/54791)，已在 Issue [`#1469`](https://github.com/Ascend/sglang/issues/1469#issuecomment-7356103317) 认领回链，并在昇腾任务广场提交报名（`niupiyuqi` ↔ GitHub `Michael-YuQ`） |

---

## 二、验证硬件与软件栈环境

| 项目 | 实测环境配置 |
|---|---|
| NPU 设备 | 1 × Huawei **Ascend 910B2C**（Atlas A2，65.5 GB HBM） |
| 宿主机架构 | `x86_64` Linux（容器实例 `sglang-eval-910b`） |
| 驱动工具 | `npu-smi 25.0.rc1.1` |
| CANN Toolkit | `CANN 9.2.1` |
| PyTorch / PTA | `torch 2.10.0+cpu`，`torch_npu 2.10.0.post7` |
| NPU 算子与 Triton 编译器 | `sgl_kernel_npu 2026.11.0.post4`，`triton-ascend 3.6.0+dev20261105160244` |
| 上层依赖 | `transformers 5.19.0`，`xgrammar 0.2.9`，`Python 3.12.13` |
| SGLang 基线与补丁 | 补丁生成于 `sgl-project/sglang:main` (`3a43cd6de18a72a6a46bd8672e817c2983fef52c`)；真机环境在 `783cfca` 检出干净合入（`git apply` exit code 0），共修改 3 个文件（`+208 / -27` 行） |
| 评测模型 Checkpoint | `nvidia/Nemotron-3-Embed-1B-BF16` (`revision: c0c9fea93ea424587517f2c59e20db9f1d6bf615`) |

---

## 三、根因分析与补丁修改说明

### 3.1 问题根因
`nvidia/Nemotron-3-Embed-1B-BF16`（SGLang 内对应 `EmbeddingNemotron3Model`，基于 `Ministral3ForCausalLM`）在全部注意力层声明了 **`AttentionType.ENCODER_ONLY`** 双向自注意力，后接 `_FP32Pooler(PoolingType.MEAN, normalize=True)`。

在未修复的 `sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py` 中，`AscendAttnBackend.forward_extend` 虽然在最末段 native 回退分支判断了 `layer.attn_type == AttentionType.ENCODER_ONLY`，但在前三条主加速路径上硬编码了因果掩码：
1. **FIA TND 路径**（`npu_fused_infer_attention_score`）：强制传入上三角因果掩码 `atten_mask=self.fia_mask` 与 `sparse_mode=3`；
2. **FIA BSND v2 路径**（`npu_fused_infer_attention_score_v2`）：同样强制传入 `atten_mask=self.fia_mask.unsqueeze(0)` 与 `sparse_mode=3`；
3. **FlashAttention 路径**（`flash_attn_with_kvcache`）：硬编码 `causal=True`。

由于前序 token 无法看到同一请求内的后续 token，导致表征完全退化为单向前缀编码：实测在 910B2C（`ASCEND_USE_FIA=1`）下相对 CPU FP32 参考最小余弦相似度跌至 **`0.675963`**，相对 NVIDIA 官方 CUDA 相似度矩阵最大绝对误差高达 **`0.252352`**。

### 3.2 补丁核心改动（3 个文件，`+208 / -27`）
1. **`python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py`（`+8 / -11`）**
   - 在 `AscendAttnBackend.forward_extend` 统一计算 `encoder_only = layer.attn_type == AttentionType.ENCODER_ONLY`；
   - **FIA TND**：当 `encoder_only=True` 时传 `atten_mask=None`、`sparse_mode=0`，同时**完整保留** `actual_seq_lengths`、`actual_seq_lengths_kv` 与 `block_table`，确保打包变长（packed variable-length）请求之间严格隔离、互不越界注意力；
   - **FIA BSND v2**：逐请求切片传 `atten_mask=None if encoder_only else self.fia_mask.unsqueeze(0)` 与 `sparse_mode=0 if encoder_only else 3`；
   - **FA v3**：传 `causal=not encoder_only`；
   - **Native Fallback**：简化为 `causal = not (layer.is_cross_attention or encoder_only)`；
   - 所有 `DECODER` 因果路径的 `atten_mask`、`sparse_mode` 与 `qlens` 选择逻辑保持零变化。
2. **`test/registered/prefill_only/test_nemotron3_embedding.py`（`+57 / -15`）**
   - 注册 NPU CI：`register_npu_ci(est_time=120, suite="extra-b-test-1-npu-a3")`；
   - 将测试模型配置更新为 `num_key_value_heads=1`（覆盖真实模型的 GQA 场景），并将 HF 参考改用 `padding_side="left"` + 显式 `position_ids` + attention-mask 加权 FP32 mean pooling；
   - 对仅 GPU 的 FP32 `torch_native` 检查加 `@unittest.skipIf(is_npu(), ...)`，对 BF16 默认后端与 `ASCEND_USE_FIA=1` 启用 NPU 测试（要求 cosine ≥ 0.999、单位 L2 范数 `atol=1e-5`）；
   - 新增 `test_fp32_pooler_short_request_after_long_request` 验证 `[512, 2]` 极端长短打包下 `_FP32Pooler` 精度。
3. **`test/registered/unit/npu/attention/test_npu_ascend_backend.py`（`+143 / -1`）**
   - 新增 `TestDensePrefillAttention`（4 个测试方法）：覆盖 FIA TND / FIA BSND v2 / FA v3 / native SDPA 与 decoder `qlens`，在非连续页表与变长 `[2, 3]` 打包场景下验证双向可见性与跨请求隔离。

---

## 四、真实 Checkpoint 精度实测对比（Ascend 910B2C）

### 4.1 评测数据与通过门限
- 输入为 NVIDIA Model Card 官方示例中的 **4 条 Query + 4 篇 Document**（拼接为 `query: ...` 与 `passage: ...` 共 8 条文本，单次 packed 批处理推理）；
- 8 条文本的真实有效 token 长度分别为：**`[19, 22, 18, 13, 65, 41, 61, 97]`**，输出 embedding 维度为 **`2048`**；
- **通过标准**：
  1. 每条样本与 CPU FP32（HF left-padded SDPA + mask-weighted FP32 mean pool）余弦相似度 **min cosine ≥ 0.999**；
  2. 4×4 检索得分矩阵相对 NVIDIA 官方 CUDA 公布分数 **max abs error ≤ 0.01**；
  3. L2 单位范数误差 **max |‖e‖₂ − 1| ≤ 1e-5**；
  4. 4 条查询 **Top-1 匹配与 CUDA 完全一致（`[0, 1, 2, 3]`）**；
  5. 正序与完全反序（`texts[::-1]`）两次 packed 批推理还原后的逐分量最大差 **≤ 1e-5**。

### 4.2 修复前 vs 修复后汇总指标

| 测试模式 | 是否通过 | 最小 Cosine vs CPU FP32 | 最大绝对误差 vs CUDA | 平均绝对误差 vs CUDA | 最大单位范数误差 | Top-1 匹配 | 反序批处理最大分量差 |
| --- | :---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **修复前（`ASCEND_USE_FIA=1`）** | **否** | `0.675963` | `0.252352` | `0.126538` | `1.192e-07` | `[0, 1, 2, 3]` | `5.215e-08` |
| **修复后：默认 Native SDPA（`ASCEND_USE_FIA=0`）** | **是** | **`0.999955`** | **`0.008661`** | **`0.001723`** | `1.192e-07` | `[0, 1, 2, 3]` (4/4) | `4.843e-08` |
| **修复后：融合 FIA（`ASCEND_USE_FIA=1`）** | **是** | **`0.999957`** | **`0.008629`** | **`0.001681`** | `1.192e-07` | `[0, 1, 2, 3]` (4/4) | `2.608e-08` |

### 4.3 逐条文本余弦相似度（vs CPU FP32 参考）

| 样本序号 | 类型 | Token 长度 | 修复前 FIA | 修复后默认 Native SDPA | 修复后 FIA (`ASCEND_USE_FIA=1`) |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | Query 0 | 19 | `0.675963` | `0.999988` | `0.999987` |
| 1 | Query 1 | 22 | `0.749910` | `0.999989` | `0.999990` |
| 2 | Query 2 | 18 | `0.838141` | `0.999963` | `0.999965` |
| 3 | Query 3 | 13 | `0.708700` | **`0.999955`** | **`0.999957`** |
| 4 | Document 0 | 65 | `0.775418` | `0.999988` | `0.999991` |
| 5 | Document 1 | 41 | `0.785509` | `0.999992` | `0.999992` |
| 6 | Document 2 | 61 | `0.816269` | `0.999991` | `0.999988` |
| 7 | Document 3 | 97 | `0.821094` | `0.999992` | `0.999991` |

### 4.4 4×4 Query-Document 检索相似度矩阵对照

> 说明：`eval_scripts/nvidia_example.json` 严格保留了 HuggingFace 原始 `README.md` (`64105115...`) 第 4 篇文档（`Document 3`）中的段落换行符 `\n`（对应 97 tokens），因此 `Document 3` 一列与 CUDA README 页面展示值存在约 `0.004–0.0087` 的微差（仍严格低于 `0.01` 门限），而同输入下 NPU 与 CPU FP32 的逐向量余弦达 **`0.999991–0.999992`**，证明 NPU BF16 计算与参考完全一致。

| Query | 来源 / 模式 | Doc 0 | Doc 1 | Doc 2 | Doc 3 |
| --- | --- | ---: | ---: | ---: | ---: |
| **Q0** | NVIDIA CUDA 参考 | `0.8069` | `0.0252` | `0.0001` | `-0.0312` |
| **Q0** | 910B2C 修复前（FIA） | `0.7177` | `0.2776` | `0.0963` | `0.0996` |
| **Q0** | **910B2C 修复后（默认 Native SDPA）** | **`0.8110`** | **`0.0254`** | **`0.0000`** | **`-0.0271`** |
| **Q0** | **910B2C 修复后（FIA）** | **`0.8109`** | **`0.0253`** | **`0.0002`** | **`-0.0271`** |
| **Q1** | NVIDIA CUDA 参考 | `0.0446` | `0.6466` | `-0.0514` | `0.0385` |
| **Q1** | 910B2C 修复前（FIA） | `0.2498` | `0.6420` | `0.0919` | `0.1301` |
| **Q1** | **910B2C 修复后（默认 Native SDPA）** | **`0.0445`** | **`0.6464`** | **`-0.0517`** | **`0.0366`** |
| **Q1** | **910B2C 修复后（FIA）** | **`0.0448`** | **`0.6467`** | **`-0.0513`** | **`0.0365`** |
| **Q2** | NVIDIA CUDA 参考 | `-0.0098` | `-0.0410` | `0.6450` | `0.0998` |
| **Q2** | 910B2C 修复前（FIA） | `0.0836` | `0.0750` | `0.6011` | `0.2280` |
| **Q2** | **910B2C 修复后（默认 Native SDPA）** | **`-0.0100`** | **`-0.0412`** | **`0.6474`** | **`0.1085`** |
| **Q2** | **910B2C 修复后（FIA）** | **`-0.0100`** | **`-0.0412`** | **`0.6470`** | **`0.1084`** |
| **Q3** | NVIDIA CUDA 参考 | `-0.0215` | `0.0212` | `0.1197` | `0.7679` |
| **Q3** | 910B2C 修复前（FIA） | `0.1337` | `0.1223` | `0.2799` | `0.5544` |
| **Q3** | **910B2C 修复后（默认 Native SDPA）** | **`-0.0219`** | **`0.0214`** | **`0.1203`** | **`0.7639`** |
| **Q3** | **910B2C 修复后（FIA）** | **`-0.0219`** | **`0.0213`** | **`0.1202`** | **`0.7637`** |

### 4.5 变长批处理、Padding Mask 与反序不变性验证
- 评测脚本分别以正序 `[19, 22, 18, 13, 65, 41, 61, 97]` 与完全反序 `[97, 61, 41, 65, 13, 18, 22, 19]` 提交同批 8 条变长请求，还原排序后逐分量比较：
  - 默认 Native SDPA 最大逐分量差：**`4.843e-08`**（远小于 `1e-5` 容差）；
  - 融合 FIA 最大逐分量差：**`2.608e-08`**（远小于 `1e-5` 容差）。
- CPU HF 参考显式使用 `padding_side="left"` + `attention_mask` 构造逐请求从零递增的 `position_ids` 并在池化时屏蔽 pad token，与 SGLang packed prefill + `_FP32Pooler` 在 `min_cosine` 上对齐到 `0.999955–0.999957`。

---

## 五、单元测试与端到端注册测试结果

在应用最终补丁后的 **Ascend 910B2C** 环境下完整执行：

1. **Ascend 注意力后端单元测试**：
   ```text
   pytest test/registered/unit/npu/attention/test_npu_ascend_backend.py -v
   -> 67 passed, 17 warnings, 180 subtests passed in 17.55s (exit code 0)
   ```
2. **Nemotron-3-Embed 注册端到端测试**（含默认 SDPA、`ASCEND_USE_FIA=1`、变长多序批 `[0] / [1] / [2] / [0, 1, 2] / [2, 1, 0]` 及 `_FP32Pooler` `[512, 2]` 长短请求防精度淹没测试）：
   ```text
   python3 test/registered/prefill_only/test_nemotron3_embedding.py -v
   -> Ran 3 tests in 40.122s — OK (skipped=1) (exit code 0)
   ```
   *(注：跳过的 1 项为仅 GPU 运行的 `test_fp32_torch_native_matches_hf`)*。

---

## 六、`sglang-npu-adapter` 技能使用记录

本次适配依据 `Ascend/sglang` 仓库 `model_adapter_skills` 分支下的 `.agents/skills/sglang-npu-adapter/SKILL.md` 完成架构差异审计（`audit_model_parity.py`）、KV 缓存与 `disable_radix_cache` / `chunked_prefill_size=-1` hook 核对、图执行路径检查及 CI 套件签名核验，完整审计记录归档于 [`skill_audit_notes.md`](skill_audit_notes.md)。

### `sglang-npu-adapter` 技能执行与审计截图

![sglang-npu-adapter 技能执行与审计记录](screenshots/sglang_npu_adapter_skill_usage.png)

### Ascend 910B2C 真机单测、E2E 与修复前后精度验证截图

![Ascend 910B2C 真机单测、E2E 与修复前后精度验证](screenshots/ascend_910b2c_verification_terminal.png)

---

## 七、完整端到端复现命令

```bash
# 0. 准备模型权重与 NPU 环境（Ascend Linux 主机）
hf download nvidia/Nemotron-3-Embed-1B-BF16 \
  --revision c0c9fea93ea424587517f2c59e20db9f1d6bf615 \
  --local-dir /path/to/Nemotron-3-Embed-1B-BF16
echo 'f959c3b04e66b42de280bfb97c140cb7e0bfe25e3ecb0b4464c68a8436b2d04f  /path/to/Nemotron-3-Embed-1B-BF16/model.safetensors' | sha256sum -c

cd /path/to/sglang
export MODEL_PATH=/path/to/Nemotron-3-Embed-1B-BF16
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"

# 1. 修复前基线对比（在未打补丁的基线代码上运行）
ASCEND_USE_FA=0 ASCEND_USE_FIA=1 \
  python3 /path/to/check_nemotron3_npu_accuracy.py "$MODEL_PATH" ./before_fia.json --allow-fail

# 2. 合入补丁并运行单元测试与注册端到端测试
git apply /path/to/sglang_nemotron3_npu.patch
pytest test/registered/unit/npu/attention/test_npu_ascend_backend.py -v
python3 test/registered/prefill_only/test_nemotron3_embedding.py -v

# 3. 修复后真实权重精度对比（默认 Native SDPA 与融合 FIA）
unset ASCEND_USE_FIA
ASCEND_USE_FA=0 python3 /path/to/check_nemotron3_npu_accuracy.py "$MODEL_PATH" ./after_default.json

ASCEND_USE_FA=0 ASCEND_USE_FIA=1 \
  python3 /path/to/check_nemotron3_npu_accuracy.py "$MODEL_PATH" ./after_fia.json
```
