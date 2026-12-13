# FedOPD "梯度手术"笔记


## fed_opd + 梯度投影

### 方案一：原始 PCGrad 方案

#### 同一学生轨迹上的逐教师梯度

第 k 轮，server 使用公共数据集采样问题进行rollout。三个冻结教师评估完全相同的学生前缀，分别返回 top-k token IDs。

```math
g_i=\left.\nabla_{\theta}L_i(\theta;B_k)\right|_{\theta=\theta_k},\qquad i\in\{1,2,3\}.
```

这里的梯度是**各教师蒸馏损失对同一个 student 参数的梯度**，教师只返回预测分布，梯度计算和投影在 server 完成。

#### 梯度投影过程

以修正 $g_1$ 为例，假设本轮随机参考顺序为先 $g_2$、后 $g_3$。用上标 $(0)$、$(1)$、$(2)$ 表示初始化和两次检查后的状态；它们不是训练轮次。参考梯度 $g_2$、$g_3$ 始终保持原始值。

![方案一，PCGrad 先用原始 g₂ 修正 g₁，再用原始 g₃ 检查第一次修正的结果。三个梯度分别修正后求和。](figures/fedopd_pcgrad.svg)

**第一步：初始化。**

```math
\widetilde g_1^{(0)}=g_1.
```

**第二步：检查与原始梯度 $g_2$ 的冲突。** 先计算内积：

```math
d_{12}=\langle\widetilde g_1^{(0)},g_2\rangle.
```

当 $g_2$ 非零时，可用下面一条公式同时表示“有冲突则投影、无冲突则保留”：

```math
\widetilde g_1^{(1)}=\widetilde g_1^{(0)}-\frac{\min(d_{12},0)}{\|g_2\|_2^2}\,g_2.
```

若 $d_{12}\lt0$，减去沿 $g_2$ 的负向分量，修正后与 $g_2$ 正交；若 $d_{12}\ge0$，分子为零，梯度不变。若 $g_2=0$，直接跳过该参考，令 $\widetilde g_1^{(1)}=\widetilde g_1^{(0)}$，避免除以零。

**第三步：用第二步的结果检查原始梯度 $g_3$。** 重新计算内积：

```math
d_{13}=\langle\widetilde g_1^{(1)},g_3\rangle.
```

当 $g_3$ 非零时：

```math
\widetilde g_1^{(2)}=\widetilde g_1^{(1)}-\frac{\min(d_{13},0)}{\|g_3\|_2^2}\,g_3.
```

若 $g_3=0$，令 $\widetilde g_1^{(2)}=\widetilde g_1^{(1)}$。教师 1 对应的最终修正梯度为：

```math
\widetilde g_1=\widetilde g_1^{(2)}.
```


**第四步：分别处理其他梯度，再求和更新。** 对 $g_2$、$g_3$ 各自从原始值初始化，随机遍历另外两个原始梯度，执行同样的过程，得到 $\widetilde g_2$、$\widetilde g_3$。按照 [PCGrad 论文提到的方案](https://arxiv.org/abs/2001.06782)，将三个修正后的梯度直接求和。

```math
g_{\mathrm{update}}=\sum_{i=1}^{3}\widetilde g_i
=\widetilde g_1+\widetilde g_2+\widetilde g_3.
```

一轮共进行六次有序成对检查，最多六次投影。将聚合梯度写入 student 的 `.grad`，做全局范数裁剪，再执行一次 AdamW 更新。


### 方案二：先聚合再投影

PCGrad 的冲突判定条件为

```math
g_i^\top g_j<0
```

但是两个教师的梯度存在冲突，不一定最终聚合梯度会损害其中一个教师的蒸馏目标。

假设三个梯度为

```math
g_1=(1,0)\qquad g_2=(-0.5,1)\qquad g_3=(1,1)
```

显然

```math
g_1^\top g_2=-0.5<0
```

根据 PCGrad，两个梯度发生冲突。

但是，如果直接采用我们最初的 FedOPD 等权平均方法，

```math
g_{\mathrm{avg}} = \frac{g_1+g_2+g_3}{3} = (0.5,0.667)
```

分别计算聚合梯度与三个教师梯度的内积，结果为

```math
\begin{aligned}
g_{\mathrm{avg}}^\top g_1&=0.5 \\
g_{\mathrm{avg}}^\top g_2&\approx0.417 \\
g_{\mathrm{avg}}^\top g_3&\approx1.167
\end{aligned}
```

全部为正。

虽然 Teacher 1 和 Teacher 2 存在局部冲突，但第三个教师的加入已经让最终聚合梯度成为三个蒸馏损失共同的一阶下降方向。

此时继续执行 PCGrad，可能产生不必要的梯度修正。

![方案二，左图中聚合梯度与三个教师梯度的内积均为正，保留原方向。右图中聚合梯度与 g₁ 冲突，投影后内积为零。](figures/fedopd_aggregate_projection.svg)

#### 直接从聚合梯度来判断是否需要修正：

假设三个教师的原始梯度为

```math
g_1,\quad g_2,\quad g_3
```

**第一步，计算聚合梯度。**

```math
g_{\mathrm{avg}}=\sum_{i=1}^{3}\alpha_i g_i
```

初始化待修正梯度。

```math
\widetilde g_{\mathrm{avg}}=g_{\mathrm{avg}}
```

**第二步，随机选取一个教师梯度。**

假设首先选取 $g_1$，计算内积。

```math
s_1=\langle\widetilde g_{\mathrm{avg}},g_1\rangle
```

如果 $s_1\geq0$，则不进行修正。

如果 $s_1<0$，则将聚合梯度投影到以 $g_1$ 为法向量的超平面上。

```math
\boxed{
\widetilde g_{\mathrm{avg}} \leftarrow \widetilde g_{\mathrm{avg}}
- \frac{\langle\widetilde g_{\mathrm{avg}},g_1\rangle}{\|g_1\|^2}g_1
}
```

此时满足

```math
\langle\widetilde g_{\mathrm{avg}},g_1\rangle=0
```

**第三步，随机选取剩余教师梯度。**

假设选取 $g_3$，使用第二步修正后的聚合梯度计算内积。

```math
s_3=\langle\widetilde g_{\mathrm{avg}},g_3\rangle
```

若 $s_3<0$，继续执行正交投影。

```math
\widetilde g_{\mathrm{avg}} \leftarrow \widetilde g_{\mathrm{avg}}
- \frac{\langle\widetilde g_{\mathrm{avg}},g_3\rangle}{\|g_3\|^2}g_3
```

最后对剩余的 $g_2$ 执行相同操作。

**第四步，更新 student。**

遍历完全部教师梯度后，直接使用最终修正的聚合梯度。

```math
g_{\mathrm{update}}=\widetilde g_{\mathrm{avg}}
```

执行梯度裁剪和一次 AdamW 更新，进入下一轮。

### 方案三：根据教师能力决定投影强度

方案二中，只要聚合梯度与某个教师的梯度发生冲突，就会将聚合梯度投影到以该教师梯度的法平面上。

但是，如果三个教师的数学解题能力不同，发生冲突时，是否都需要完全消除冲突分量？

假设三个教师的梯度为

```math
g_1=(1,0)\qquad g_2=(-2,1)\qquad g_3=(-2,2)
```

按照等权平均的方法，得到聚合梯度

```math
g_{\mathrm{avg}}=\frac{g_1+g_2+g_3}{3}=(-1,1)
```

分别计算聚合梯度与三个教师梯度的内积，结果为

```math
\begin{aligned}
g_{\mathrm{avg}}^\top g_1&=-1\\
g_{\mathrm{avg}}^\top g_2&=3\\
g_{\mathrm{avg}}^\top g_3&=4
\end{aligned}
```

此时只有 Teacher 1 的梯度与聚合梯度发生冲突。按照方案二，进行正交投影后得到

```math
\widetilde g_{\mathrm{avg}}
=(-1,1)-\frac{-1}{1}(1,0)
=(0,1)
```

无论 Teacher 1 的数学解题能力如何，沿 $g_1$ 的冲突分量都会被完全消除。

假设 Teacher 1 在公共校准集上的准确率为 40%，我们尝试只消除 40% 的冲突分量。

```math
\widetilde g_{\mathrm{avg}}
=(-1,1)-0.4\cdot\frac{-1}{1}(1,0)
=(-0.6,1)
```

此时聚合梯度与 $g_1$ 的内积由 $-1$ 变为 $-0.6$，保留了原来 60% 的冲突分量。

![方案三，教师 1 的校准集准确率为 40% 时，聚合梯度从 (−1, 1) 移至 (−0.6, 1)，保留 60% 的冲突分量。](figures/fedopd_teacher_ability.svg)

#### 根据教师能力对聚合梯度进行部分投影

**第一步，评估三个教师的数学解题能力。**

从 server 预留的 1,000 道验证题中划分一部分作为公共校准集。蒸馏开始前，让三个训练好的教师在相同的生成和判分设置下分别回答同一批题，每题生成一次回答。

假设公共校准集共有 $N$ 道题，Teacher $i$ 答对了 $N_i$ 道题，则用准确率衡量该教师的数学解题能力。

```math
a_i=\frac{N_i}{N},\qquad i\in\{1,2,3\}
```

本方案先直接用 $a_i$ 作为投影强度。教师冻结后，三个教师的投影强度在各轮蒸馏中保持不变。

**第二步，计算聚合梯度。**

仍然沿用方案二的等权平均方法，初始化待修正梯度。

```math
\widetilde g_{\mathrm{avg}}=g_{\mathrm{avg}}=\frac{g_1+g_2+g_3}{3}
```

**第三步，随机选取一个教师梯度，根据教师能力进行投影。**

假设首先选取 $g_1$，计算内积。

```math
s_1=\langle\widetilde g_{\mathrm{avg}},g_1\rangle
```

如果 $s_1\geq0$，则不进行修正。

如果 $s_1<0$，则根据 Teacher 1 的数学解题能力 $a_1$ 决定消除多少冲突分量。

```math
\boxed{
\widetilde g_{\mathrm{avg}}\leftarrow\widetilde g_{\mathrm{avg}}
-a_1\frac{s_1}{\|g_1\|^2}g_1
}
```

这次修正后满足

```math
\langle\widetilde g_{\mathrm{avg}},g_1\rangle=(1-a_1)s_1
```

当 $a_1=0$ 时，不进行修正。当 $a_1=1$ 时，与方案二一样进行完全正交投影。教师能力越强，发生冲突时消除的冲突分量比例越大。

**第四步，随机选取剩余教师梯度，再更新 student。**

假设接下来选取 $g_3$，使用第三步修正后的聚合梯度计算内积。

```math
s_3=\langle\widetilde g_{\mathrm{avg}},g_3\rangle
```

若 $s_3<0$，则根据 Teacher 3 的数学解题能力 $a_3$ 进行部分投影。

```math
\widetilde g_{\mathrm{avg}}\leftarrow\widetilde g_{\mathrm{avg}}
-a_3\frac{s_3}{\|g_3\|^2}g_3
```

最后对剩余的 $g_2$ 执行相同操作，得到最终修正的聚合梯度。

```math
g_{\mathrm{update}}=\widetilde g_{\mathrm{avg}}
```

执行梯度裁剪和一次 AdamW 更新，进入下一轮。


---------------------------------------------------------------

## 已有结果

### 实验进度

| Notebook | 实验内容 | 进度 |
|---|---|---|
| `1.pre_data.ipynb` | 数据预处理与 IID 划分 | 已完成 |
| `2.eval_base_model.ipynb` | 评测基础模型 Qwen3-1.7B | 已完成 |
| `3.client_sft.ipynb` | 三个 client 分别进行 LoRA SFT，按本地验证集准确率选择最佳教师 | SFT 已完成，四个测试集待评测 |
| `4.server_opd_rKL_avg.ipynb` | server 对三个教师的逆 KL 损失取等权平均，更新 student | 进行中 |
| `6.fed_opd_PCGrad.ipynb` | 对三个教师对应的梯度进行 PCGrad 修正，求和后更新 student | 待完成 |

三个 client 均已完成 2 个 epoch 的 SFT。每个 epoch 结束后，分别在各自的 100 道本地验证题上评测，每题生成 1 次回答，保留准确率最高的一轮作为该 client 的教师。

**三个教师在 AIME24、AIME25、AIME26 和 MATH500 上的评测暂缓。** 四个测试集共 590 道题，按 Avg@8 评测，每个教师需要生成 4,720 条回答，三个教师共需生成 14,160 条。由于评测耗时较长，且蒸馏只需加载三个已保存的最佳教师，当前先运行 `4.server_opd_rKL_avg.ipynb`。后续将单独运行 `3.client_sft.ipynb` 的最后一个评测单元，补充三个教师的测试结果。

### Qwen3-1.7B 在四个测试集上的历史得分

| 测试集 | 题数 | 回答数 | 正确回答数 | Avg@8 (%) | Pass@8 (%) | 截断率 (%) | 解析失败率 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| AIME24 | 30 | 240 | 32 | 13.33 | 33.33 | 5.00 | 4.17 |
| AIME25 | 30 | 240 | 24 | 10.00 | 23.33 | 1.67 | 1.67 |
| AIME26 | 30 | 240 | 25 | 10.42 | 23.33 | 2.50 | 2.50 |
| MATH500 | 500 | 4,000 | 2,921 | 73.03 | 89.80 | 0.30 | 0.33 |


![历史 base-model(Qwen3-1.7B) 模型四个测试集得分](figures/base_model_scores.png)


### 结果汇总

| 模型 / 方法 | AIME24 | AIME25 | AIME26 | MATH500 | 状态 |
|---|---:|---:|---:|---:|---|
| base，历史 | 13.33 | 10.00 | 10.42 | 73.03 | 已有结果 |
| base，vLLM | — | — | — | — | 得分待补充 |
| teacher 1，vLLM | — | — | — | — | SFT 已完成，待评测 |
| teacher 2，vLLM | — | — | — | — | SFT 已完成，待评测 |
| teacher 3，vLLM | — | — | — | — | SFT 已完成，待评测 |
| student，等权逆 KL，vLLM | — | — | — | — | 蒸馏进行中 |
| student，PCGrad，vLLM | — | — | — | — | 待完成 |


---------------------------------------------------------------

# 过往分析：

## 1. PCGrad：在聚合前移除冲突梯度分量

Yu 等人的 **Gradient Surgery for Multi-Task Learning**（NeurIPS 2020），不是综述。[论文链接](https://arxiv.org/abs/2001.06782)。

设共享模型参数为 $\theta$，任务 $i$ 的损失及梯度为

$$
L_i(\theta),\qquad g_i=\nabla_\theta L_i(\theta).
$$

通常直接累加或平均各任务梯度。PCGrad 定义两个梯度的**负内积**为局部产生了冲突：

$$
\langle g_i,g_j\rangle<0
\quad\Longleftrightarrow\quad
\cos(g_i,g_j)<0.
$$

这里夹角超过 $90^\circ$。沿 $-g_i$ 做一个小的 SGD 更新时，任务 $j$ 的一阶损失变化为

$$
L_j(\theta-\eta g_i)-L_j(\theta)
\approx-\eta\langle g_j,g_i\rangle.
$$

因此，负内积意味着该方向可能使另一个任务的损失上升。原文同时强调：负内积本身不一定有害，梯度范数失衡和高曲率共同出现时，干扰尤其值得关注。

### 1.1 算法与几何含义

先保存全部原始梯度，令 $\widetilde g_i\leftarrow g_i$。对每个任务 $i$，将其他任务 $j\ne i$ 随机排序，依次执行

$$
\widetilde g_i\leftarrow
\begin{cases}
\widetilde g_i-
\dfrac{\langle\widetilde g_i,g_j\rangle}{\|g_j\|_2^2}g_j,
&\langle\widetilde g_i,g_j\rangle<0,\\
\widetilde g_i,&\text{其他情况}.
\end{cases}
$$

其中 $g_j$ 是保存的原始参考梯度，$\widetilde g_i$ 是逐次修改的梯度；零范数梯度跳过。最后聚合修改后的梯度，送入优化器：

$$
g_{\mathrm{update}}=\sum_i w_i\widetilde g_i,
\qquad w_i\ge0,\quad\sum_iw_i=1.
$$


一次投影后，$\widetilde g_i$ 与当前参考 $g_j$ 正交：移除沿 $g_j$ 的负向分量。**原始 PCGrad 不是每轮只选一个领域作为唯一参照**，而是对每个任务遍历随机排序的其他任务。

![PCGrad 的两种情况：无冲突时保留梯度 B，有冲突时将 B 投影到梯度 A 的正交超平面](figures/pcgrad_projection.svg)

图中固定 $g_A=\nabla_\theta L_A$ 为参照，考察用 B 的梯度更新对 A 的影响：

- **情况一：** $\langle g_A,g_B\rangle>0$，夹角小于 $90^\circ$，保持 $g_B$ 不变。沿 $-g_B$ 更新时，$\Delta L_A\approx-\eta\langle g_A,g_B\rangle<0$，即一阶近似下 A 的损失下降。
- **情况二：** $\langle g_A,g_B\rangle<0$，夹角大于 $90^\circ$，将 B 投影到**以 A 为法向量的超平面**，得到 $\widetilde g_B=g_B-\frac{\langle g_B,g_A\rangle}{\|g_A\|_2^2}g_A$。此时 $\langle g_A,\widetilde g_B\rangle=0$，沿 $-\widetilde g_B$ 更新时 A 的损失一阶变化为零。投影目标不是 A 所在直线。

这里的“不退化”仅指上述局部一阶损失变化，不是有限步长、AdamW 或测试集上的结果不退化。若内积恰好为零，PCGrad 无需修改梯度。图示仅展示 **B 相对于 A 的一次修正**，完整算法还会处理其他有序任务对。

### 1.2 局限

- 当两个梯度几乎完全相反时，正交投影可能将有效梯度大幅削弱；完全相反时甚至投影为零。
- 三个及以上任务的连续投影存在顺序影响，后一次投影可能重新引入与先前参考的冲突。
- 局部正交不等于最终 AdamW 更新对所有任务都无害，也不保证泛化性能提升。

## 2. RoadMOPD：同轨迹辅助监督与保留范数的部分投影

参考 [RoadMOPD.pdf](../references/RoadMOPD.pdf)：Tian 等，**Beyond Domain-Routed Supervision: Cross-Teacher Guarding for Multi-Teacher On-Policy Distillation**，[arXiv:2610.13521v2](https://arxiv.org/abs/2610.13521v2)。

### 2.1 从领域路由到同一轨迹上的教师约束

普通 MOPD 将领域 $d$ 的 prompt 路由到对应教师 $T_d$，学生产生轨迹，各领域损失最后共同更新共享参数。RoadMOPD 采用的是非路由教师，让其也评估**当前目标领域的同一条学生轨迹**。

由此需要区分：

| 梯度来源 | 含义 |
|---|---|
| 各领域各自轨迹上的梯度 | PCGrad 常规比较对象：不同任务的更新方向 |
| 目标教师与辅助教师在同一轨迹上的梯度 | RoadMOPD 的约束对象：对当前行为的不同教师反馈 |

辅助梯度只用来约束目标梯度，不加入最终聚合。论文也比较了 PCGrad。

### 2.2 两个组成部分

**第一部分：token 级信用分配。** 对学生采样 token，记目标教师、辅助教师和冻结参考模型的 log-probability 为 $\ell_t^r,\ell_t^a,\ell_t^{\mathrm{ref}}$。论文定义

```math
s_t=\tanh\!\left(\frac{\ell_t^r-\ell_t^{\mathrm{ref}}}{\tau}\right)
\tanh\!\left(\frac{\ell_t^a-\ell_t^{\mathrm{ref}}}{\tau}\right),
\qquad
\lambda_t=\mathrm{clip}(1+\rho_gs_t,\lambda_{\min},\lambda_{\max}).
```

两位教师支持同方向修正时增强信号，方向相反时减弱。$\lambda_t$ 调节的是教师的相对奖励项，**不是简单乘在整个 KL 损失上**。

**第二部分：范数约束的梯度投影。** 对一个可训练参数张量，令目标梯度为 $g$、同轨迹辅助梯度为 $g'$。当 $\langle g,g'\rangle<0$，只在原梯度与完全投影梯度之间选取更新：

$$
v(\beta)=g-\beta\frac{\langle g,g'\rangle}{\|g'\|_2^2}g',
\qquad 0\le\beta\le1.
$$

在保留目标梯度最小范数的约束下，尽可能消除冲突：

$$
\min_{\beta\in[0,1]}-\langle v(\beta),g'\rangle
\quad\text{s.t.}\quad
\|v(\beta)\|_2\ge m\|g\|_2,\qquad m\in(0,1].
$$

令 $c=\cos(g,g')$，则

$$
\frac{\|v(\beta)\|_2^2}{\|g\|_2^2}=1-(2\beta-\beta^2)c^2,
$$

最优投影系数按以下三种情况取值：

无冲突时：

```math
c\ge 0\quad\Longrightarrow\quad\beta^{\ast}=0.
```

存在冲突且完全投影满足范数下限时：

```math
c\lt 0,\quad\sqrt{1-c^2}\ge m\quad\Longrightarrow\quad\beta^{\ast}=1.
```

存在冲突且完全投影不满足范数下限时：

```math
c\lt 0,\quad\sqrt{1-c^2}\lt m\quad\Longrightarrow\quad\beta^{\ast}=1-\sqrt{1-\frac{1-m^2}{c^2}}.
```

完全投影满足范数下限时仍然完全投影；否则只移除允许移除的部分。部分投影后的内积为

```math
\langle v(\beta^{\ast}),g'\rangle=(1-\beta^{\ast})\langle g,g'\rangle.
```

因此允许残余负内积，以保留目标学习信号。多辅助教师情形按最负余弦优先顺序处理，并始终相对**原始目标梯度**维持共享范数下限，而非每次都对当前梯度重新乘一个保留比例。

![RoadMOPD 的范数约束部分投影：完全投影导致范数过小时，在范数下限边界停止并保留部分冲突](figures/roadmopd_partial_projection.svg)

上图与 PCGrad 图对应：将辅助梯度 $g'$ 视为参照 A，将目标梯度 $g$ 视为待修正的 B。虚线圆表示范数下限 $m\|g\|_2$，允许的校正结果必须位于圆上或圆外，且端点只能沿原始梯度端点到完全投影端点的线段移动。图中完全投影端点落入圆内，因此选择线段与圆的交点作为部分投影结果；正交分量不变，只消除部分沿辅助梯度的负向分量。

几何示例取 $g=(-240,100)$、$g'=(230,0)$、$m=0.5$，因此 $\|g\|_2=260$，下限为 130；完全投影为 $(0,100)$，范数不足。部分投影为 $\widetilde g=(-\sqrt{6900},100)$，恰好满足 $\|\widetilde g\|_2=130$，对应 $\beta^*\approx0.654$。这些数值只用于画图，不是论文或本实验的超参数。

**与完全正交投影的区别：部分投影有意保留残余冲突，不能再说“对辅助领域的一阶损失没有影响”。** 在减少冲突和保留目标学习信号之间取舍；完全投影满足范数下限时则仍采用完全投影。

### 2.3 结论

论文的 Math × Medical 消融中，完整方法领域平均分为 **47.92**，去掉自适应保留为 **47.09**，去掉梯度保护为 **47.65**。完整 RoadMOPD 同时改变 token 信号和梯度处理，不能全部增益归因于范数约束。

## 3. 当前 FedOPD 基础实验

目标：先建立 **1 个 server、3 个 client、数学任务、IID 私有划分、等权逆 KL 蒸馏**的基础流程，后续创新结合梯度手术来做。

### 3.1 数据集与来源

| 用途 | 数据集及来源 | 当前设置 |
|---|---|---|
| client 私有 SFT、server 公共 prompt 池 | [DeepMath-103K](https://huggingface.co/datasets/zwhe99/DeepMath-103K) | 从清洗后的同一数据池随机划分，使用不相交子集 |
| 测试 | [AIME24](https://huggingface.co/datasets/HuggingFaceH4/aime_2024) | 30 题，仓库 `train` split 用作测试 |
| 测试 | [AIME25](https://huggingface.co/datasets/math-ai/aime25) | 30 题，`test` split |
| 测试 | [AIME26](https://huggingface.co/datasets/MathArena/aime_2026) | 30 题，仓库 `train` split 用作测试 |
| 测试 | [MATH500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) | 500 题，`test` split |

DeepMath 的处理顺序：去除空题和近重复题；过滤过长 prompt；依次检查 `r1_solution_1/2/3`，选取首个最终答案通过判分且完整长度合格的解答；再排除与四个测试集重合的题。判分通过不等于中间推理步骤已经逐步验证。


| 划分 | 数量 | 用法 |
|---|---:|---|
| client 1 | 1,800 训练 + 200 验证 | 私有 SFT |
| client 2 | 1,800 训练 + 200 验证 | 私有 SFT |
| client 3 | 1,800 训练 + 200 验证 | 私有 SFT |
| server public | 2,000 | OPD 只使用 prompt，不使用解答标签 |
| server validation | 1,000 | 预留 |

三个 client 来自同一数据集清洗分布的随机划分，属于 IID，但是有限样本分布可能不完全相同。

### 3.2 基础方案与公式

**阶段 A：分发初始化并训练教师。** server 和三个 client 使用相同的基础模型 $\theta_0$。client $i$ 仅在自身训练集 $D_i$ 上执行 LoRA SFT，最小化答案 token 的交叉熵：

```math
L_i^{\mathrm{SFT}}(\phi_i)=-\frac{1}{N_i}\sum_{(x,a)\in B_i}\sum_{t=1}^{|a|}\log q_{\theta_0,\phi_i}(a_t\mid x,a_1,\ldots,a_{t-1}).
```

其中 $N_i$ 为该批次答案 token 总数，$\theta_0$ 冻结，$\phi_i$ 为 LoRA 参数。训练后冻结各教师，server student 仍从 $\theta_0$ 初始化。

**阶段 B：公共 prompt 上的 on-policy 蒸馏。** 第 $k$ 轮从公共池抽取 prompt，用当前 student 生成 $y\sim p_{\theta_k}(\cdot\mid x)$，令 $h_t=(x,y_{<t})$。三个教师对完全相同的前缀做 teacher forcing，返回全词表 log-probability

$$
\log q_i(v\mid h_t),\qquad i=1,2,3.
$$

返回是“给定学生前缀的预测分布”。固定该轮轨迹，对每个教师定义

$$
L_i(\theta;B_k)=\frac{1}{N_k}\sum_{(x,y)\in B_k}\sum_{t\in\mathrm{response}}
\sum_{v\in\mathcal V}p_\theta(v\mid h_t)
\left[\log p_\theta(v\mid h_t)-\log q_i(v\mid h_t)\right].
$$

基本 FedOPD 损失及更新梯度为

$$
L_{\mathrm{avg}}=\sum_{i=1}^3\alpha_iL_i,
\qquad \alpha_1=\alpha_2=\alpha_3=\frac13,
\qquad
g_{\mathrm{avg}}=\sum_{i=1}^3\alpha_i\nabla_\theta L_i.
$$

将 $g_{\mathrm{avg}}$ 裁剪后送入 AdamW，完成一次更新，再用新 student 生成下一轮轨迹。

**当前代码的等价计算：** 先聚合教师 log-probability

$$
\bar\ell(v\mid h)=\sum_i\alpha_i\log q_i(v\mid h),
$$

再计算 $\sum_vp_\theta(v\mid h)[\log p_\theta(v\mid h)-\bar\ell(v\mid h)]$。本质上就是加权 KL。

### 3.3 模型、超参数与运行设置

基础模型：[Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)。教师为同一 base 加各自 LoRA，student 全参数训练。

以下为当前 notebook 默认值，并非已经全部跑完的实验配置记录。

| 参数 | Client 1 | Client 2 | Client 3 |
|---|---:|---:|---:|
| 学习率 | 2e-5 | 2e-5 | 2e-5 |
| epochs | 2 | 2 | 2 |
| micro-batch / 梯度累积 | 1 / 4 | 1 / 4 | 1 / 4 |
| LoRA rank / alpha | 32 / 64 | 32 / 64 | 32 / 64 |
| 随机种子 | 43 | 44 | 45 |
| 最大 SFT 序列长度 | 8,192 | 8,192 | 8,192 |
| 实际用于 epoch 验证的题数 | 100 | 100 | 100 |

LoRA 覆盖 `q_proj/k_proj/v_proj/o_proj/gate_proj/up_proj/down_proj`，dropout 为 0。SFT 用 AdamW，固定学习率，梯度范数裁剪为 1.0。用 gradient checkpointing；prompt 上限为 2,048 tokens。

SFT 前先评测 base 在固定本地验证子集上的得分，SFT训练中，选择验证正确率最高的 epoch。

| Server OPD 参数 | 默认值 |
|---|---|
| student 更新方式 | 全参数 AdamW，FP32 可训练参数，前向 autocast |
| 学习率 / weight decay | 1e-5 / 0 |
| 更新步数 | 300 |
| 每步公共 prompt 数 | 4 |
| 训练生成上限 | 1,024 tokens |
| 训练采样 temperature / top-p | 1.0 / 1.0 |
| 教师权重 | 各 1/3 |
| 随机种子 | 42 |
| KL token 分块 / 梯度裁剪 | 32 / 1.0 |
| checkpoint | 保存最后一步，未用测试集选模型 |

顺序执行 client 的 SFT训练

| 正式评测参数 | 设置 |
|---|---|
| 测试集 | AIME24、AIME25、AIME26、MATH500 |
| 每题采样数 | 8 |
| temperature / top-p | 0.6 / 0.95 |
| max_new_tokens / vLLM context | 38,912 / 40,960 |
| seed / thinking | 2026 / False |
| 主指标 | Avg@8：每题 8 次回答正确率，再对题目平均 |
| 辅助指标 | Pass@8、截断率、答案解析失败率 |
| vLLM dtype | bfloat16 |
| max_num_seqs / max_num_batched_tokens | 2 / 2,048 |
| 请求批大小 | 8 |






