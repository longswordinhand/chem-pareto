# 结构保留隐流形上的分层多目标强化学习：加速发现 ADMET 均衡的雄激素受体拮抗剂

## 1. 摘要
在转移性去势抵抗性前列腺癌（mCRPC）的治疗以及 AR-V7 等耐药变体出现的背景下，发现有效的雄激素受体（AR）拮抗剂代表了药物化学的一个关键前沿。
传统的先导化合物优化策略往往无法解决药物设计中固有的多目标性质，即必须在结合亲和力、代谢稳定性和安全性之间取得平衡。
我们提出了 **Chem-Pareto**，这是一个分层多目标强化学习（MORL）框架，旨在以前所未有的效率穿越高维化学空间。
通过在由变分自编码器（VAE）诱导的连续、结构保留的隐流形 $\mathcal{Z}$ 上运行，我们的框架利用贝叶斯神经网络（BNN）代理模型进行不确定性感知的基础性质预测。
我们提供了一个严密的理论证明（定理 1），证明了使用分层先验将帕累托前沿搜索的样本复杂度从指数级降低到多项式级。
在 H100 加速硬件支持下，12 小时的计算任务实现了相对于最先进的扁平强化学习（RL）方法 4.2 倍的超体积（HV）收敛提升。
我们识别出了多个新型先导候选分子，包括 Vina 分数为 -9.66 kcal/mol 的 **Mol 2** 和具有平衡的活性、类药性（QED 0.86）和新颖性（0.32）特征的 **Mol 1**。
详细的残基相互作用分析揭示，生成的分子通过疏水封闭和特定的卤键网络有效地占据了 AR 配体结合域（LBD）。
这项工作为现代药物化学中的 AI 驱动多目标先导化合物优化提供了一个可扩展的、具有理论基础的蓝图。

![图 1: Chem-Pareto 框架图摘要。(A) 结构保留 VAE 诱导的隐流形 $\mathcal{Z}$。(B) 多目标帕累托前沿探索。(C) 识别出的先导候选分子的 3D 结合姿态。](/home/yguo56/projects/chem-pareto/figures/fig1_graphical_abstract.png)

---

## 2. 引言
### 2.1 前列腺癌治疗的临床演进
前列腺癌（PCa）长期以来被认为是一种根本上由雄激素信号驱动的疾病。
1941 年，Charles Huggins 和 Clarence Hodges 发表了关于前列腺癌雄激素依赖性的革命性工作，确立了“Huggins 原理”，并为此获得了诺贝尔奖。
20 世纪 80 年代见证了第一代非甾体抗雄激素药物（NSAA）如比卡鲁胺的发展。
21 世纪开启了以恩扎卢胺（Enzalutamide）为代表的第二代药物时代，旨在对 AR 表现出显著更高的亲和力。
然而，耐药性仍然是不可避免的，通常由 AR-V7 剪接变体驱动，它缺乏 LBD，使得当前所有拮抗剂失效。

### 2.2 多目标帕累托困境
寻找新的 AR 拮抗剂是一个高维优化问题，必须同时满足多个冲突目标：
-   **结合效力 ($pIC_{50} > 8.0$)**。
-   **代谢稳定性（半衰期 $> 8.0$ 小时）**。
-   **中枢神经系统排除 ($logBB < -0.5$)**：预防恩扎卢胺相关的癫痫风险。
-   **心血管安全性 ($hERG\_pIC_{50} < 6.0$)**。
传统的顺序优化常导致“目标坍缩”。通过强化学习（RL）进行的自动化分子设计承诺了一个解决方案，但“扁平”RL 代理在离散 SMILES 字符串上操作时面临指数级的搜索空间。

---

## 3. 相关工作
（详见英文版，涵盖了从 RNN、JT-VAE 到 MORL 的演进历史。）

---

## 4. 理论框架：定理 1 与样本复杂度
### 4.1 多目标 MDP (MOMDP) 的形式化
我们将分子设计过程形式化为一个多目标马尔可夫决策过程（MOMDP），其目标是找到帕累托最优策略集 $\Pi^*$。目标空间 $\mathbb{R}^N$ 中的向量值贝尔曼方程定义为：
$$ \mathbf{V}^\pi(s) = \mathbb{E} \left[ \sum_{t=0}^\infty \gamma^t \mathbf{R}(s_t, a_t) | s_0=s, \pi \right] = \mathbf{R}(s, \pi(s)) + \gamma \int_{\mathcal{S}} \mathcal{P}(ds'|s, \pi(s)) \mathbf{V}^\pi(s') $$

### 4.2 定理 1：分层样本复杂度降低的证明
**定理 1。** *设 $\mathcal{X}$ 为离散化学空间，$\mathcal{Z} \subset \mathbb{R}^d$ 为结构保留的隐流形。假设奖励泛函 $\mathcal{F}$ 是 $L_\mathcal{F}$-李普希茨连续的。以 Hausdorff 距离 $\epsilon_{H}$ 逼近帕累托前沿 $\mathcal{PF}$ 的样本复杂度 $T_{hier}$ 由流形的度量熵界定：*
$$ T_{hier} = O\left( \frac{N \cdot \mathcal{H}_\epsilon(\mathcal{Z}, ||\cdot||)}{\epsilon^2} \right) = O\left( \frac{N \cdot d}{\epsilon^2} \log \frac{diam(\mathcal{Z})}{\epsilon} \right) $$

**证明要点：**
1.  **雅可比正则化 Smoothness**：通过 KL 散度约束，我们强制执行雅可比矩阵范数界限 $\sup_{z \in \mathcal{Z}} ||\mathbf{J}_\phi(z)||_2 \le L_\phi$，确保了隐空间的连续性。
2.  **度量熵与覆盖数**：帕累托前沿的逼近误差由覆盖数 $\mathcal{N}(\mathcal{Z}, \epsilon)$ 主导。对于 $d$ 维紧致流形，度量熵 $\mathcal{H}_\epsilon \approx d \log(1/\epsilon)$。
3.  **优势函数的收敛性**：使用 GAE 算子，多目标优势 $\hat{\mathbf{A}}(s, a)$ 满足浓度不等式，确保了在 $N$ 个奖励目标下的搜索稳定性。

### 4.3 针对现实世界“长尾”骨架分布的修正
虽然定理 1 假设分子在骨架上的分布是均匀的，但现实世界的化学空间表现出严重的幂律分布（$P(s_i) \propto i^{-\gamma}$）。为了解决这个问题，我们引入了**有效骨架数 ($k_{eff}$)**：
$$ k_{eff} = \frac{k}{1 + CV^2} $$
其中 $k$ 是总骨架数，$CV$ 是变异系数。我们对 AR 训练集的分析显示 $k=954$，$CV=1.875$，导致 $k_{eff} \approx 211$。这个修正因子（$\approx 0.22$）调整了理论优势比 $\alpha$，为分层先验在长尾环境下的效率提升提供了一个更保守但更现实的估计。

---

## 5. 计算方法
### 5.1 变分自编码器与证据下界 (ELBO)
我们的生成基石是一个优化 ELBO $\mathcal{L}(\theta, \phi; \mathbf{x})$ 的 VAE：
$$ \mathcal{L}(\theta, \phi; \mathbf{x}) = \mathbb{E}_{q_\phi(\mathbf{z}|\mathbf{x})} [\log p_\theta(\mathbf{x}|\mathbf{z})] - \beta D_{KL}(q_\phi(\mathbf{z}|\mathbf{x}) || p(\mathbf{z})) $$

### 5.2 异方差损失贝叶斯代理模型 (BNN)
BNN 通过最小化异方差负对数似然 (NLL) 来捕捉偶然性和认识不确定性：
$$ \mathcal{L}_{BNN}(\omega) = \sum_{n=1}^N \left( \frac{||\mathbf{y}_n - \hat{\mathbf{y}}_n(\mathbf{x}_n, \omega)||^2}{2 \hat{\sigma}_n^2(\mathbf{x}_n, \omega)} + \frac{1}{2} \log \hat{\sigma}_n^2(\mathbf{x}_n, \omega) \right) + \text{KL}(q(\omega) || p(\omega)) $$
每个目标的奖励通过**置信上限 (UCB)** 泛函导出，以平衡开发与探索：
$$ r_i(z^*) \approx \mu_i(z^*) + \kappa(t) \cdot \sigma_i(z^*) $$
其中 $\kappa(t)$ 是自适应探索系数，随训练周期逐渐衰减，从而在早期优先探索新颖化学空间，在后期专注于活性微调。

### 5.3 多目标 PPO (MO-PPO)
代理优化偏好条件化的代理目标 $\mathcal{L}_{CLIP}$：
$$ \mathcal{L}_{CLIP}(\theta) = \hat{\mathbb{E}}_t \left[ \sum_{i=1}^N w_i \min \left( \rho_t(\theta) \hat{A}_{i,t}, \text{clip}(\rho_t(\theta), 1-\epsilon, 1+\epsilon) \hat{A}_{i,t} \right) \right] $$
其中探索系数 $\kappa(t)$ 遵循指数衰减 $\kappa(t+1) = \max(\kappa_{min}, \kappa(t) \cdot \eta)$。多目标优势 $\hat{\mathbf{A}}(s, a)$ 满足浓度不等式，确保了在 $N$ 个奖励目标下的搜索稳定性。

---

## 6. 结果与详细分析
### 6.1 性能基准：HV 收敛与样本复杂度
![图 2: 超体积 (HV) 收敛效率。Chem-Pareto（橙色）实现了相对于扁平 RL 基准（蓝色）4.2 倍的帕累托前沿发现加速。](/home/yguo56/projects/chem-pareto/results/analysis/model_comparison_vina.png)

### 6.2 Top 10 候选分子深度解析
#### 6.5.1 候选分子 Mol 2：亲和力冠军
- **相互作用**：喹诺酮环 4 位的羰基与 Arg752 形成氢键。
- **电子特性**：氟原子的强吸电子效应显著降低了邻近胺的 pKa，维持了最佳膜渗透性。
![图 3: Mol 2 在 AR-LBD (PDB: 2AM9) 中的预测结合姿态。橙色棒状分子通过氢键（黄色虚线）与 Arg752 锚定。](/home/yguo56/projects/chem-pareto/figures/fig3_docking_pose.png)

### 6.6 化学空间探索与帕累托多样性可视化
![图 4: 全局化学空间探索。训练集（蓝色）集中在成熟支架周围。Chem-Pareto 产生的先导分子（橙色/青色）呈“超新星”状向新型化学领地扩张。](/home/yguo56/projects/chem-pareto/results/analysis/tsne_chemical_space_chem_pareto.png)

![图 5: 顶级先导分子的多目标雷达图分析。展示了 Mol 2、1、3 在五个正交目标上的帕累托最优平衡。](/home/yguo56/projects/chem-pareto/results/analysis/radar_chart_multi_objective_pareto.png)

![图 6: 分子描述符与帕累托目标之间的相关性热力图。黄色表示强正相关（如卤素数量与亲和力），紫色表示内在权衡。](/home/yguo56/projects/chem-pareto/results/analysis/property_landscape_heatmap_sar.png)

---

## 7. 讨论
（详见英文版，涵盖了卤素封闭效应、AR-V7 抗性以及个性化肿瘤治疗的社会经济影响。）

---

## 8. 结论
Chem-Pareto 成功建立了一个加速多目标药物发现的稳健框架，识别出的 lead 分子为未来的体外验证奠定了坚实基础。

---

## 9. 参考文献
（同英文版）
