# Nemotron-3-Embed-1B-BF16 的 Ascend 适配审计

任务为 Ascend/sglang#1469。审计基线是本地 `main`、`origin/main` 和分支 `fix/ascend-nemotron3-embed` 共同指向的 `3a43cd6de18a72a6a46bd8672e817c2983fef52c`。仓库内有三份跟踪文件的工作树差异。**本地已复现并修复稠密 prefill 的三处因果掩码错误。真实权重在 Ascend A3 上的精度和性能待测。** [任务](https://github.com/Ascend/sglang/issues/1469)

## Step 0–1　技能和环境

读取用户指定的 `sglang-npu-adapter/SKILL.md`、`references/shared/{memory_mechanism,security_boundary,npu_basics}.md`、`scripts/README.md` 及 `scripts/audit_model_parity.py`。使用仓库外的 `deliverables/` 作为技能会话目录，`eval_scripts/` 存放独立验证工具。执行 `init-adapter-session.sh`、`check_environment.py`，用四份规划文件记下步骤、决策及失败。编写注册测试时也核对了仓库的 `write-sglang-test`、`test/README.md` 与单元测试准入说明。[技能说明](../ascend_sglang_skills/.agents/skills/sglang-npu-adapter/claude-code/skills/sglang-npu-adapter/SKILL.md) · [计划](task_plan.md) · [发现](findings.md) · [进度](progress.md) · [状态](adapter_state.json)

Windows 的 `py` 启动器报告找不到已注册的解释器。使用已安装的 Python 3.12.8 可执行文件后，环境审计和结构审计均成功。PyTorch 为 2.6.0+cu126，`devices.npu_count=0`，没有 `torch_npu`。本机 Transformers 为 4.57.1，当前仓库声明 5.19.0，保留了本机依赖版本。[环境实测](input/environment.json) · [设备记录](input/device_info.json) · [仓库依赖](../sglang/python/pyproject.toml)

## Step 2–2.5　模型识别、结构差异及人工核对

1. `model_config.py` 的 `is_embedding_nemotron3` 同时核对裸 `Ministral3Model`、显式 `is_causal=False` 和 `pooling="avg"`。命中后将架构设为 `EmbeddingNemotron3Model`，`is_generation_model` 判定为非生成模型。Nemotron 的 capability spec 自动启用 embedding，普通 decoder 使用 `--is-embedding` 时仍可执行因果 pooling。后端必须读取层的 `attn_type`。[模型路由](../sglang/python/sglang/srt/configs/model_config.py) · [EmbeddingModelSpec](../sglang/python/sglang/srt/configs/embedding_model_spec.py)
2. 现有模型复用 Ministral3 的 QKV、RoPE、可选 Llama-4 Q 缩放和输出投影。它在当前 PP stage 将每一层设为 `ENCODER_ONLY`，前向选择 embedding，加载裸权重时补 `model.` 前缀。官方配置为 24 个 Q 头、8 个 KV 头、head dim 128，适用稠密 GQA。小型测试用 2 个 Q 头和 1 个 KV 头覆盖分组查询。[模型实现](../sglang/python/sglang/srt/models/nemotron3_embedding.py) · [Ministral3](../sglang/python/sglang/srt/models/ministral3.py) · [NVIDIA 配置](https://huggingface.co/nvidia/Nemotron-3-Embed-1B-BF16/raw/main/config.json)
3. 实际执行 `audit_model_parity.py --model-file …/nemotron3_embedding.py --models-dir …/models --reference …/ministral3.py`，判定为 `delta`。脚本按类名前缀还选出 `embedding_gemma2.py`。目标和显式 Ministral3 参考都没有被识别出的 device import。汇总差异中的方法为 `device`、`get_input_embeddings`、`pad_input_ids`，导入为 `MultimodalInputs`，另有七个输入、设备或多模态条件。匹配式中的 `npu` 也会命中 `input`。逐项对照本模型的文本路径后，采用 `extend_existing`，复用模型实现，在 Ascend 后端修正注意力语义。[结构审计原始结果](output/reference_audit.json) · [架构分析](output/analysis_report.md)
4. `_FP32Pooler` 把隐藏态转为 FP32。通用 MEAN pooling 按 `extend_seq_lens` 计算 packed 前缀和、在请求边界相减并除以长度。后续 L2 归一化也保留 FP32。短请求排在长请求之后时，低精度累加或过早转回 BF16 都可能破坏输出。[模型池化](../sglang/python/sglang/srt/models/nemotron3_embedding.py) · [通用 pooler](../sglang/python/sglang/srt/layers/pooler.py)

## Step 3–4　Ascend 路径与改动

`init_forward_metadata` 按请求索引生成页表，为普通 EXTEND 建立每条序列的长度和扩展长度的累计终点。BF16 FIA 使用 CPU 长度镜像。以长度 `[2,3]` 的两条完整请求为例，TND 的 Q 终点为 `[2,5]`，页式 KV 的有效长度是 `[2,3]`。一条请求可看见自身的全部 token，其 KV 可见范围仍受该请求的页表行和长度约束。[Ascend 后端](../sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py)

| 稠密 prefill 路径 | ENCODER_ONLY | DECODER 与边界检查 |
| --- | --- | --- |
| FIA TND | 传入 `atten_mask=None`、`sparse_mode=0` | 因果 mask 和 mode 3。保留 `actual_seq_lengths`、`actual_seq_lengths_kv` 和整批页表。官方 head dim 128 可选此路。 |
| FIA BSND v2 | 每请求传 `None` 和 mode 0 | 因果 mask 增加批维、mode 3。每次调用只取一个请求的页表行、Q 段、实际 Q/KV 长度。用 head dim 64 覆盖该布局。 |
| FA v3 | `flash_attn_with_kvcache(causal=False)` | decoder 继续传 `True`。Q 起止偏移含前导 0，KV 长度和页表按请求传递。 |
| qlens / native SDPA | `causal = not (layer.is_cross_attention or encoder_only)`，双向层进入 SDPA | 符合条件的 decoder 仍走带原 mask 的 qlens。强制 native 的 decoder 保留因果性。交叉注意力保留已有判定。 |

实际调用通过 `sgl_kernel_npu.operators.attention` 的包装函数。分支测试在这些调用边界观测参数。native 则执行原实现，每条请求切分自己的 Q，从自己的 `req_to_token` 行收集 K/V，并把结果写回对应的 packed 行。模型走单卡 BF16、无 sinks、无滑窗的普通 EXTEND。MLA、稀疏注意力、ModelSlim 量化、MTP 与上下文并行的专用分支均不在这一启动配置中。此次差异没有新增 kernel、设备同步或逐 token 掩码分配。decoder 的端到端吞吐未测量。[原生 SDPA](../sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_torch_native_backend.py) · [路由测试](../sglang/test/registered/unit/npu/attention/test_npu_ascend_backend.py)

**前缀与 KV 池。** 双向层中，后续 token 可以改变前缀的隐藏态。模型 capability hook 自动设置 `disable_radix_cache=True` 和 `chunked_prefill_size=-1`，整条请求一次 prefill。自动关闭物理 KV 池的优化只用于 `fa3/fa4`。本次的 `ascend` 仍把当前请求的 K/V 写到物理页并读回。独立脚本和 E2E 均依靠该默认配置，无需显式设置 `--is-embedding`。[配置 hook](../sglang/python/sglang/srt/arg_groups/model_hook.py) · [NPU 物理 KV 布局](../sglang/python/sglang/srt/hardware_backend/npu/memory_pool_npu.py)

**图执行。** `default_prefill_backend()` 在 NPU 默认返回 disabled，setup 选择 eager prefill。非生成模型在 decode capture 入口早退，普通 EXTEND 也不在 decode graph replay 的 mode 集合中。核对了 NPU decode 图的长度更新、breakable prefill 图的 eager attention 断点和 ViT 图的适用范围。脚本沿用默认值，显式开启 ACLGraph 的效果待硬件验证。[默认图策略](../sglang/python/sglang/srt/model_executor/cuda_graph_config.py) · [图初始化](../sglang/python/sglang/srt/model_executor/model_runner_components/cuda_graph_setup.py) · [NPU 图后端](../sglang/python/sglang/srt/hardware_backend/npu/graph_runner)

**Engine 与 CI。** `Engine.__init__(**kwargs)` 将参数交给 `ServerArgs`。已在 `arg_groups/fields/{model,device,exec_,serving,schedule}.py` 逐个核对模型路径、device、dtype、attention_backend、批量分词、上下文长度、总 token 数与静态内存比例。`encode(list[str])` 进入 embedding 请求入口，`enable_tokenizer_batch_encode=True` 让列表可作为一批交给调度器。[Engine](../sglang/python/sglang/srt/entrypoints/engine.py) · [参数定义](../sglang/python/sglang/srt/arg_groups/fields) · [批量请求](../sglang/python/sglang/srt/managers/tokenizer_manager.py)

当前签名为 `register_npu_ci(est_time, suite=None, nightly=False, disabled=None, *, stage=None, runner_config=None)`。用真实 AST 注册器解析了两份测试，并与 `run_suite.py` 中 NPU 套件集合交叉检查。设备 E2E 使用 `extra-b-test-1-npu-a3`，既有 CPU 桩测试使用 `extra-a-test-npu`。E2E 注册的 120 秒是沿用已有估值，等待 A3 计时。[注册器](../sglang/python/sglang/test/ci/ci_register.py) · [套件枚举](../sglang/test/run_suite.py) · [NPU CI 分派](../sglang/.github/workflows/pr-test-npu.yml)

## Step 5–6　本地验证与清单

| 状态 | 核验项 | 结果或剩余门槛 |
| --- | --- | --- |
| 通过 | 原因果错误的对照试验 | 直接从 HEAD 和工作树加载实际 `forward_extend` 等方法，运行相同四个测试方法。HEAD 的 encoder TND、BSND、FA v3 共三个子用例失败。工作树全部通过，decoder 的 qlens 选择亦通过。融合 kernel 和 NPU 设备转移在这项检查中使用桩。 |
| 通过 | packed native 数值 | CPU PyTorch 真实 SDPA，分散的 KV 槽、长度 `[2,3]`、3:1 GQA，与逐请求独立计算相比，双向与因果最大绝对误差分别为 `2.3842e-7`、`1.7881e-7`。 |
| 通过 | 长短池化及 padding 参考 | CPU 隔离运行实际 `_FP32Pooler`，`[512,2]` BF16 输入的结果为 FP32，和逐段计算的分量差、范数误差均为 0。向 CLI 的 HF 参考函数注入非零 padding 隐藏态，掩码计算与手算相符。 |
| 通过 | 独立 CLI 的结果处理 | 用合成向量执行通过、精度失败、允许失败、反序失败、非有限值基线五种情形。每次先保存可解析的 JSON，标准输出摘要均为 7 行。允许失败时保留 false 标志。默认失败抛出 AssertionError。 |
| 通过 | 语法、注册、差异 | 对全部四份 Python 运行 `-m py_compile`。编译缓存位于 `deliverables/pycache/`。CI 注册解析、`git diff --check` 和 `git diff --stat` 均已检查。 |
| 待 A3 | 随机权重 BF16 E2E、设备池化、真实权重检索 | 没有 Ascend 设备和 torch_npu。注册单测正常入口还在导入 SGLang 时因缺少 pybase64 中止。本机没有测得 NPU cosine、CUDA 对照误差、速度或容量。 |

技能的诊断流程记录了缺失依赖，`post-error-check.sh` 通过。设备相关状态保留为待测。模型为稠密纯文本 embedding，DeepEP、MTP 与多模态不适用，DP attention 和显式图捕获未测。本次没有新增原生算子替代实现，未执行 Triton 替换。GSM8K 需要生成答案，本任务按用户指定的检索指标验收。128K × 16 容量测试超出本次 512 上下文的精度配置。[诊断与回归对照](output/debug_report.md) · [验证报告](output/test_report.md) · [机器可读状态](output/test_result.json)

另运行全仓 scripts/lint/check_registered_tests.py，Windows 下退出码为 1。输出仅列 10 个既有 AMD 用例。将 glob 产生的反斜杠路径按仓库格式统一后，10 个均在 workflow 文本中逐一命中。本次两份文件的 CI 注册及套件已单独通过校验。[全库 lint 原始日志](logs/registered_test_lint.log)

## Step 7–8　交付与 A3 复现

| 跟踪文件 | 增加 | 删除 | 用途 |
| --- | ---: | ---: | --- |
| `python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py` | 8 | 11 | 稠密 prefill 的双向路由 |
| `test/registered/prefill_only/test_nemotron3_embedding.py` | 57 | 15 | 左填充 FP32 参考、两种 NPU 后端、设备池化 |
| `test/registered/unit/npu/attention/test_npu_ascend_backend.py` | 143 | 1 | TND、BSND、FA、native 和 decoder qlens 回归 |

外部 fixture 保存四个原始 query、四篇原始文档和 NVIDIA Transformers 示例发布的四位小数矩阵。代码文档保留换行及缩进。独立脚本按 `query: `、`passage: ` 前缀提交八条文本，再整体反序提交八条并还原行序。CPU 参考采用左填充、按请求从零计数的位置、FP32 SDPA、mask 加权均值和 L2 归一化。检索分数采用 query × document 点积，top-1 使用零基编号，CUDA 参考为 `[0,1,2,3]`。[样例 JSON](../eval_scripts/nvidia_example.json) · [精度 CLI](../eval_scripts/check_nemotron3_npu_accuracy.py) · [NVIDIA 固定版本模型卡](https://huggingface.co/nvidia/Nemotron-3-Embed-1B-BF16/blob/64105115dc5bd9477f9fde23c906c05cfe04f843/README.md)

四项验收要求为最小 cosine ≥ 0.999、矩阵最大绝对误差 ≤ 0.01、最大单位范数误差 ≤ 1e-5、四个 top-1 完全匹配。另给反序校验选定 **1e-5** 的最大逐分量绝对差容差，允许 FP32 累加次序带来的微小差异。五项标志均计入 `passed`。JSON 还包含逐条有效 token 数、逐条 cosine 和范数、两个分数矩阵、平均误差、两组 top-1 和反序最大差。

在 Ascend A3/Linux 上从 `sglang` 仓库目录执行，将 `MODEL_PATH` 指向真实 checkpoint 目录。

```bash
export MODEL_PATH=/path/to/Nemotron-3-Embed-1B-BF16
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
python test/registered/unit/npu/attention/test_npu_ascend_backend.py TestDensePrefillAttention
python test/registered/prefill_only/test_nemotron3_embedding.py
ASCEND_USE_FA=0 ASCEND_USE_FIA=0 python ../eval_scripts/check_nemotron3_npu_accuracy.py "$MODEL_PATH" ../deliverables/metrics_default.json
ASCEND_USE_FA=0 ASCEND_USE_FIA=1 python ../eval_scripts/check_nemotron3_npu_accuracy.py "$MODEL_PATH" ../deliverables/metrics_fia.json
```

采集修改前的基线时，使用对应版本的 checkout，在相同命令末尾加 `--allow-fail` 并使用不同的输出文件名。两次测量各自启动、关闭 Engine。[评测脚本](../eval_scripts/check_nemotron3_npu_accuracy.py)


技能脚本 `generate_report.py` 已运行，交接报告经人工核对。最终 `check-step-complete.sh` 返回 1。尚缺 A3 的 dummy 和真实权重推理记录。通用门禁还固定检查 Triton 替换和 GSM8K 生成任务。本次本地与硬件状态分别留在验证记录中。[门禁原始日志](logs/skill_gate.log) · [A3 复现说明](output/Nemotron-3-Embed-1B-BF16.md)
