# 学习指南（中文）

按这个顺序读代码，每一步都有「要看懂什么」和「可以自己动手验证什么」。

## 0. 全局：一个训练 step 做了什么

```
GSM8K 题目 ──► [rollout] vLLM 多轮生成 + 代码沙箱执行工具 ──► 轨迹(token ids + loss_mask)
           ──► [reward] 提取 \boxed{} 与标准答案比对 ──► 0/1 奖励
           ──► [GRPO] 组内归一化优势 → old logprob → 裁剪策略梯度更新
           ──► [weight sync] 训练卡 fp32 权重 → bf16 → 直接拷进 vLLM → 清空前缀缓存
```

放置：`cuda:0` 是 vLLM（推理），`cuda:1` 是训练器，在**同一个进程**里。
好处：权重同步就是 GPU→GPU 张量拷贝（约 0.15s），不需要 NCCL / 序列化。
代价：推理卡在训练时空闲、训练卡在采样时空闲（见 step 时间拆解图）。这是「分离式放置」与
「共置 + sleep mode」两种方案的取舍，面试常问。

## 1. 奖励与数据 — `agentrl/reward.py`, `agentrl/data.py`

- 为什么用规则奖励而不是奖励模型（可验证任务，无 reward hacking 的模型漏洞）。
- strict（必须 `\boxed{}`）vs lenient：格式本身就是任务的一部分。
- 动手：`python -m unittest discover tests`。

## 2. 多轮 rollout — `agentrl/agent_rollout.py`（最重要）

- **为什么全程保存 token ids，而不是每轮重新套 chat template？**
  1) 训练器要算的是「模型当时真正生成的 token」的 logprob；重新分词可能得到不同 token。
  2) 只追加 token → 第 k+1 轮与第 k 轮共享完全相同的前缀 → 前缀缓存（APC）能命中。
- **loss_mask**：工具返回的 `<output>` 是环境给的，不是策略生成的，不能对它求梯度（mask=0）。
- **`<output>` 作为停止符**：防止模型自己编造工具结果（我们在日志里真的看到了这种情况）。
- **同步 vs 异步**：
  - `_rollout_sync`：每一轮所有轨迹一起生成 → 一起执行工具 → 下一轮。每轮都要等最慢的那条。
  - `_rollout_async`：基于 vLLM 的 `add_request()/step()`，一条轨迹的工具结果一回来，就把它的
    下一轮请求插进正在运行的 batch（continuous batching）。没有轮次屏障。
- 动手：`scripts/bench_rollout.py --dump 20` 看解码后的轨迹。

## 3. 沙箱 — `agentrl/sandbox.py`

- 子进程 + 超时 + rlimit。**不是**安全边界（生产要用容器 / gVisor）。
- 线程池并行：每个调用是独立子进程，所以线程就能真并行。
- notebook 式自动打印最后一个表达式：减少「没 print 所以没输出」的无效调用。

## 4. GRPO — `agentrl/grpo.py`

- 优势：`(r - mean_group) / std_group`。整组奖励相同 → 优势全 0 → 这道题没有梯度
  （`zero_signal_group_frac` 指标）。
- 损失：PPO 式裁剪，`clip_low=0.2, clip_high=0.28`（DAPO 的非对称裁剪）；按 token 归一化。
- `num_minibatches=2`：一次 rollout 做 2 次优化器更新，所以需要 old logprob 和裁剪。
- **fp32 主权重**：lr=1e-6 时 bf16 的精度（约 3 位有效数字）会把更新直接舍入掉。
- `logprob_mismatch_abs`：同一 token 在 vLLM（bf16 推理内核）和训练器里 logprob 的差。
  这是训推不一致，off-policy 程度的来源之一。
- 按长度排序后切 micro-batch，减少 padding。

## 5. 工程化 — `agentrl/utils.py`, `scripts/train.py`

- `run_meta.json`：配置 + git commit + 环境版本 + Slurm job id，和结果放一起 → 可追溯。
- `PromptSampler`：第 s 步用哪些题只由 (seed, s) 决定 → 断点续训看到完全相同的数据。
- `AsyncCheckpointer`：先把状态拷到 CPU（阻塞几秒），再后台线程写盘（NFS 上约 3 分钟）。
  写 `.tmp` 再 `os.replace` → 原子替换，崩溃时不会留下半个检查点。
- `PhaseTimer`：每个阶段前后 `cuda.synchronize()`，否则异步 kernel 的时间会算错阶段。

## 6. 面试时怎么讲（按岗位 JD 的问法）

1. 训练什么模型、什么任务：Qwen2.5-1.5B-Instruct，带 Python 工具的多轮数学推理，GRPO。
2. 你负责的部分：整个系统（rollout / 沙箱 / 训练器 / 权重同步 / 检查点 / 评测）。
3. 怎么验证：GSM8K test 贪心准确率随训练变化；rollout 基准 3 次重复取均值。
4. 一次失败带来的改进：
   - 看轨迹发现模型伪造 `<output>` → 加停止符；
   - 同步检查点每次阻塞 170s → 异步检查点；
   - Prometheus 前缀缓存计数器在离线模式下不可靠 → 改用每个请求的 `num_cached_tokens`；
   - 同步 rollout 每轮被最慢的工具调用卡住 → 异步 agent loop。
