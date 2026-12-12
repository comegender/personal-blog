---
title: "CS231n学习笔记 chapter3 正则化与优化"
categories: deeplearning
tags:
  - DeepLearning
  - CS231n
  - 学习笔记
id: "CS231n_c3"
date: 2026-12-12 20:10:00
cover: "/assets/images/cs231n.png"
---

:::note
CS231n 学习笔记第 3 章，整理正则化、梯度计算、SGD 的缺陷与常用进阶优化器。
:::

## chapter3 正则化与优化

### 正则化 (Regularization)
在损失函数中加入一个**正则化项**，目的是“阻止模型在训练数据上表现得太好”。
*   **数据损失 (Data Loss)**：促使模型预测与训练数据匹配。
*   **正则化损失 (Regularization Loss)**：表达对模型复杂度的偏好，防止模型过度拟合训练数据中的噪声。
*   **奥卡姆剃刀原则**：在多个竞争的假设中，最简单的假设是最好的。

**总损失函数通常表示为**：
$$
L(W) = \underbrace{\frac{1}{N} \sum_{i=1}^N L_i(f(x_i, W), y_i)}_{\text{数据损失}} + \lambda \underbrace{R(W)}_{\text{正则化项}}
$$
其中，$\lambda$ 是一个超参数，称为**正则化强度**。

1.  **L2正则化 (岭回归)**：$R(W) = \sum_k \sum_l W_{k,l}^2$
    *   倾向于让权重向量“分散开”，偏好更小的权重值。
2.  **L1正则化 (Lasso)**：$R(W) = \sum_k \sum_l |W_{k,l}|$
    *   倾向于产生稀疏的权重矩阵（许多权重为0）。
3.  **弹性网络 (Elastic Net)**：$R(W) = \sum_k \sum_l $beta W_{k,l}^2 + |W_{k,l}|)$
    *   L1和L2正则化的结合。
4.  **更复杂的方法**：Dropout, Batch Normalization 等。

**正则化的作用**：
*   表达对权重 $W$ 的偏好。
*   简化模型，使其在测试数据上表现更好。
*   通过增加曲率来改善优化过程。

### 优化
优化的核心逻辑是：沿损失函数的负梯度方向更新参数（负梯度是高维空间中函数值下降最快的方向），梯度是损失函数对权重各维度的偏导数组成的向量。

#### 策略1:随机搜索
既然确认参数集W的好坏蛮简单的，就是可以随机尝试很多不同的权重，然后看其中哪个最好。过程如下：
```python
# 假设X_train的每一列都是一个数据样本（比如3073 x 50000）
# 假设Y_train是数据样本的类别标签（比如一个长50000的一维数组）
# 假设函数L对损失函数进行评价

bestloss = float("inf") # Python assigns the highest possible float value
for num in xrange(1000):
  W = np.random.randn(10, 3073) * 0.0001 # generate random parameters
  loss = L(X_train, Y_train, W) # get the loss over the entire training set
  if loss < bestloss: # keep track of the best solution
    bestloss = loss
    bestW = W
  print 'in attempt %d the loss was %f, best %f' % (num, loss, bestloss)
```

#### 策略2:随机本地搜索
从一个随机$W$开始，然后生成一个随机的扰动$δW$，只有当$W+δW$
的损失值变低，我们才会更新。这个过程的具体代码如下:
```python
W = np.random.randn(10, 3073) * 0.001 # 生成随机初始W
bestloss = float("inf")
for i in xrange(1000):
  step_size = 0.0001
  Wtry = W + np.random.randn(10, 3073) * step_size
  loss = L(Xtr_cols, Ytr, Wtry)
  if loss < bestloss:
    W = Wtry
    bestloss = loss
  print 'iter %d loss is %f' % (i, bestloss)
```

#### 策略3:跟随梯度
前两个策略中，我们是尝试在权重空间中找到一个方向，沿着该方向能降低损失函数的损失值。其实不需要随机寻找方向，因为可以直接计算出最好的方向，这就是从数学上计算出最陡峭的方向。这个方向就是损失函数的梯度（gradient）。在蒙眼徒步者的比喻中，这个方法就好比是感受我们脚下山体的倾斜程度，然后向着最陡峭的下降方向下山。

在一维函数中，斜率是函数在某一点的瞬时变化率。梯度是函数的斜率的一般化表达，它不是一个值，而是一个向量。在输入空间中，梯度是各个维度的斜率组成的向量（或者称为导数derivatives）。对一维函数的求导公式如下：

$$
\frac{d f(x)}{dx} = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}
$$

### 梯度计算
| 类型 | 计算原理 | 核心特点 |
| :--- | :--- | :--- |
| 数值梯度 | 基于导数极限定义近似计算：$\frac{df(x)}{dx}=lim_{h \to 0} \frac{f(x+h)-f(x)}{h}$，需遍历权重的每个维度逐一计算 | 近似解、计算速度慢、代码实现简单 |
| 解析梯度 | 通过微积分直接推导损失函数的导数闭式解，一次性计算全量梯度 | 精确解、计算速度快、代码实现易出错 |

### 基础梯度下降算法
1.  **批量梯度下降（Vanilla Gradient Descent）**
    使用全量训练数据计算梯度，核心更新逻辑：
    ```python
    while True:
        weights_grad = evaluate_gradient(loss_fun, data, weights)
        weights += - step_size * weights_grad
    ```
    缺点：当训练数据量极大时，单次梯度计算成本极高，无法适配深度学习场景。

2.  **随机梯度下降（SGD, Stochastic Gradient Descent）**
    深度学习的基础优化框架，核心是用**小批量（Minibatch）数据**近似全量数据的梯度，常见batch size为32/64/128/256，核心更新逻辑：
    ```python
    while True:
        data_batch = sample_training_data(data, 256)
        weights_grad = evaluate_gradient(loss_fun, data_batch, weights)
        weights += - step_size * weights_grad
    ```
    解决了全量梯度下降的计算开销问题，是所有进阶优化器的基础。

### 原生SGD的三大核心缺陷
1.  **病态条件（Poor Conditioning）**
    损失函数在不同权重维度的曲率差异极大（Hessian矩阵的条件数大），导致SGD在平缓维度进展极慢，在陡峭维度剧烈震荡，整体收敛速度大幅下降。
2.  **局部最优与鞍点陷阱**
    损失函数的局部最小值和鞍点处梯度为0，SGD会陷入停滞无法更新；高维深度学习场景中，**鞍点远比局部最小值更常见**，是SGD收敛的核心障碍。
3.  **梯度噪声**
    梯度由小批量数据计算得到，本身存在统计噪声，导致参数更新方向不稳定，收敛过程波动大，难以收敛到最优解。

### 进阶优化器
#### SGD+Momentum（动量法）
- 核心思想：引入**速度（velocity）** 变量，累积历史梯度的滑动平均，模拟物理中的动量效应，克服梯度噪声、鞍点和病态曲率问题。
- 核心公式与代码：
  $$v_{t+1}=\rho v_{t}+\nabla f(x_{t})$$
  $$x_{t+1}=x_{t}-\alpha v_{t+1}$$
  ```python
  vx=0
  while True:
      dx = compute_gradient(x)
      vx = rho * vx + dx
      x -= learning_rate * vx
  ```
- 超参数：$\rho$（动量/摩擦系数）通常取0.9或0.99，$\alpha$为学习率。
- 补充：Nesterov Momentum（前瞻动量），先按历史速度前进一步，再在该位置计算梯度更新，收敛速度更快，适配凸优化场景。

#### AdaGrad（自适应梯度）
- 核心：首个自适应学习率算法，按每个参数的历史梯度平方和，逐维度缩放梯度，陡峭方向步长被抑制，平缓方向步长被加速。
- 缺陷：梯度平方持续累积，长期训练后步长会衰减到0，导致模型提前停止学习。

#### RMSProp
- 核心：对AdaGrad的改进，引入衰减系数，用**梯度平方的滑动平均**替代累积和，解决步长过早衰减的问题，也叫“Leaky AdaGrad”。
- 核心代码：
  ```python
  grad_squared =0
  while True:
      dx = compute_gradient(x)
      grad_squared = decay_rate * grad_squared + (1 - decay_rate) * dx * dx
      x -= learning_rate * dx / (np.sqrt(grad_squared) + 1e-7)
  ```
- 效果：保留自适应学习率优势，同时适配深度学习非凸优化场景，避免步长过早消失。

#### Adam（Adaptive Moment Estimation）
- 核心：融合Momentum的一阶矩（梯度滑动平均）与RMSProp的二阶矩（梯度平方滑动平均），同时加入**偏差修正**，解决训练初期矩估计从零开始的偏差问题，是深度学习最常用的默认优化器。
- 完整更新流程：
  ```python
  first_moment=0
  second_moment=0
  for t in range(1, num_iterations):
      dx = compute_gradient(x)
      # 一阶矩/二阶矩估计
      first_moment = beta1 * first_moment + (1 - beta1) * dx
      second_moment = beta2 * second_moment + (1 - beta2) * dx * dx
      # 偏差修正
      first_unbias = first_moment / (1 - beta1 ** t)
      second_unbias = second_moment / (1 - beta2 ** t)
      # 参数更新
      x -= learning_rate * first_unbias / (np.sqrt(second_unbias) + 1e-7)
  ```
- 标准超参数：`beta1=0.9`，`beta2=0.999`，学习率`1e-3`或`5e-4`。
- 优化器选择：AdamW/Adam 是绝大多数场景的优秀默认选择，即使固定学习率也能取得不错效果；SGD+Momentum 调优后精度可能超过 Adam，但需要更精细的学习率与调度策略调参

#### AdamW
- 核心：解决Adam中L2正则化与自适应学习率的耦合问题，将**权重衰减（Weight Decay）** 从梯度计算中剥离，在矩计算完成后的参数更新步骤直接施加，而非融入梯度的矩估计。
- 效果：正则化效果更稳定，模型泛化能力显著优于标准Adam，是当前工业界更推荐的Adam变体。


### 核心调度策略
学习率是所有优化器的核心超参数，固定学习率难以适配训练全程的收敛需求，动态调度可显著提升收敛效果与最终精度。
1.  **阶梯式衰减（Step Decay）**：在固定epoch节点降低学习率，如ResNet训练中，在30、60、90epoch分别将学习率乘以0.1。
2.  **余弦衰减（Cosine Decay）**：学习率随训练步数平滑余弦式下降，公式：$\alpha_{t}=\frac{1}{2} \alpha_{0}(1+cos (t \pi / T))$，广泛用于CV和NLP模型。
3.  **线性衰减（Linear Decay）**：学习率随训练步数线性下降，公式：$\alpha_{t}=\alpha_{0}(1-t / T)$，常用于BERT等Transformer模型。
4.  **逆平方根衰减（Inverse Sqrt Decay）**：公式：$\alpha_{t}=\alpha_{0} / \sqrt{t}$，常用于Transformer类模型训练。
