# GitHub PR 写作参考

## 先让维护者看到什么

- **标题**用仓库惯用格式写出受影响的组件和行为。可以参考 `fix(checkpoint): reuse cached task writes on nested resume` 的粒度。仅写 `Fix bug` 会让 reviewer 必须打开 diff 才能定位。
- **首段**交代哪种输入、环境或工作流受影响，基线表现怎样，变更后预期怎样。正式 issue 已说清背景时，用一句话自包含概述，再附链接。
- **变更范围**说明对审查有帮助的实现决策、默认值、边界和依赖。按行为组织，避免照抄文件清单。涉及版本迁移、后端差异、持久状态或兼容模式时，明示受影响的使用路径。
- **验证**写出实际执行的命令、测试名或手动步骤，以及观测的输出。评测表可直接放正文并附原始结果链接。无法运行的 GPU、分布式或端到端场景写明原因和当前验证覆盖。
- **仓库模板**按项目要求保留并填写。仅勾选已满足的项目。修改量小且没有既定模板时，可用一段正文加一条验证说明。

## 不同改动需要的证据

| 改动 | 正文里最容易复核的证据 |
| --- | --- |
| 缺陷修复 | 最小触发条件、修复前的失败、修复后的输出或断言。回归测试点名具体测试。 |
| SFT 和训练特性 | 模型版本、样本或数据集版本、预处理、关键超参、硬件、步数或种子。按同一条件比较 loss、显存或速度，注明是否仅跑了 smoke test。 |
| DPO 和 RL 后训练 | 使用了哪些偏好数据或奖励信号，数据路径与训练路径各变了什么。若影响 chosen/rejected、参考策略、rollout 或权重同步，给出相应测试。声称改进训练质量时提供同条件基线与可查结果。 |
| 推理优化 | 基线提交或配置、模型、GPU/后端、精度、并行度、输入输出长度和负载，连同延迟、吞吐或显存的前后值。只有部分负载改善时标出条件。 |
| Agent、工具与记忆 | 用短输入复现一次调用或状态转换，标明发生的工具调用、存储读写或恢复路径。涉及空记忆、重复恢复、SQLite 与 PostgreSQL 时分别覆盖相关行为。 |
| 自进化与 RSI | 明确候选生成、评分、晋升和停止中的改动位置。写清目标、基线、评估器或固定样例，以及失败时如何保留或拒绝候选。 |
| 文档或示例 | 给出修订页面或运行入口。影响可执行示例时，最好验证最小命令，并注明依赖和实际输出。 |

## 从选题证据写出开头

用标题点明受影响的入口和恢复的行为。第一句话写触发条件和后果，下一句写这个补丁怎么改变结果，并让 reviewer 能找到一条直接证据。已有模板时把这些内容写进它的摘要和验证栏。

以下是按真实记录重写的示例。TRL 的修改只涉及 quickstart，作者贴出的输出止于训练开始。 [TRL #4020](https://github.com/huggingface/trl/pull/4020)

> **Fix the reward function argument in the GRPO quickstart**
>
> Copying the quickstart raises a `TypeError` when it constructs `GRPOTrainer`. Use the trainer’s documented `reward_funcs` argument so the example reaches training. The before-and-after output below shows the constructor error and the start of the training loop.

放到自己的 PR 时，用自己核对过的输出替换最后一句。若只检查了签名，可以写 `Checked against the trainer signature. I haven’t run the training example.` 维护者由此能判断还需验证哪一步。

评审改过实现时，提交前再对一次最终 diff。autoresearch 的 NaN 修复最初讨论用反向比较提前退出。评审者建议显式判断，作者最终采用 `math.isnan` 加原有阈值判断。沿用早期正文会把最后提交的代码写错。 [评审讨论](https://github.com/karpathy/autoresearch/pull/84#pullrequestreview-3925910810) · [最终改动](https://github.com/karpathy/autoresearch/pull/84/files)

遇到已合并但信息很少的先例，先读补丁再借鉴。TorchRL #3180 的原题只有 `Fix`，一行差异实际恢复了分类分布的类名。若为同样的改动起草标题，`Restore the MaskedCategorical class declaration` 已足以让维护者定位问题。 [TorchRL #3180 差异](https://github.com/pytorch/rl/pull/3180/files)

## 已合并 PR 的实例

- **推理基准对照**。vLLM 的自定义 all-reduce PR 先给出基准命令，再把模型、GPU、并行度、批大小、延迟与显存放到同一张前后对照表，便于 reviewer 判断提升适用的负载。 [vLLM #2192](https://github.com/vllm-project/vllm/pull/2192)
- **训练资源变化**。torchtune 的 loss parallel PR 说明主要改动，并用指定 batch size、序列长度和并行度展示峰值显存变化，同时交代吞吐结果和没有跑通的编译路径。 [torchtune #2782](https://github.com/meta-pytorch/torchtune/pull/2782)
- **DPO 新模式**。TRL 的 Online DPO PR 对照外部 vLLM server 和原进程内模式，分开说明配置、生成、权重同步和原模式覆盖。测试清单有层次。自己的 PR 可再附实际执行命令与输出。 [TRL #3783](https://github.com/huggingface/trl/pull/3783)
- **文档修正也能给运行证据**。TRL 的 GRPO quickstart 修复点名错误参数，链接正确接口，并给出运行前后现象。正文保留关键报错和一小段成功输出就足够复核。 [TRL #4020](https://github.com/huggingface/trl/pull/4020)
- **状态恢复回归**。LangGraph 的嵌套恢复 PR 用几段说明 checkpoint 触发条件、重复执行原因和回归测试名。 [LangGraph #6161](https://github.com/langchain-ai/langgraph/pull/6161)
- **记忆后端兼容**。Letta 的对话搜索 PR 将失败定位到 PostgreSQL 专用语法，说明 SQLite 分支，并给出可单独运行的测试入口。 [Letta #2559](https://github.com/letta-ai/letta/pull/2559)
- **强化学习边界输入**。TorchRL 的 Binary reshape 修复展示旧 shape 与目标 shape 的差别，附触发 shape 不一致的短代码。 [TorchRL #3084](https://github.com/pytorch/rl/pull/3084)
- **RSI 的默认与自定义行为**。Gear 的 SeedGate PR 先写默认晋升规则如何变化，再交代自定义目标的既有行为和缺少评估证据时的处理。 [Gear #111](https://github.com/rsi-gear/gear/pull/111)

案例来自 2026-11-27 的公开仓库调研。另一个仓库的提交应以该仓库当前模板和真实执行证据为准。
