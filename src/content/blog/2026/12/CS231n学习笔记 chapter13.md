---
title: "CS231n学习笔记 chapter13 生成模型"
categories: deeplearning
tags:
  - DeepLearning
  - CS231n
  - 学习笔记
id: "CS231n_c13"
date: 2026-12-12 21:40:00
cover: "/assets/images/cs231n.png"
---

:::note
CS231n 学习笔记第 13 章，整理自回归模型、变分自编码器与 GAN 等生成模型。
:::

## chapter13 生成模型

### 判别式模型和生成式模型

判别模型的建模对象是条件概率分布$ P (Y | X)$，给定输入观测数据 X, 预测其对应标签 Y 的概率分布，其目标是学习特征与标签之间的映射关系，以寻找不同类别的数据在特征空间中的决策边界。

![判别式模型 vs 生成式模型](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2F638ca9cc606e1b2493618db3c4abdeb65efe9f7f-2400x1162.png&w=3840&q=75)

判别模型的竞争更多是标签之间的竞争，在判别模型 P (Y|X) 中，概率归一化是针对标签 Y 的，即对于每个固定的输入 X，所有可能标签的概率之和为 1：

$$
\sum_{y \in Labels}P(Y=y | X)=1
$$

模型只需要分辨当前图片更像是猫还是更像是狗，图片 A 的分类结果与图片 B 毫无关系，模型不需要比较图片 A 和图片 B 谁更像是一张真实的图片，因此即便不是猫也不是狗，模型也会输出相应的概率，即便实际上二者都不是，不符合真实世界的分布结构：

![判别模型无法分辨是否为真实图片，只能分出二分类结果](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2F1de0f724d895fe7dae656b7a647603295f6084b1-2560x1170.png&w=3840&q=75)

生成模型的建模对象是联合概率分布 P (X,Y) 或边缘概率分布 P (X)，在无标签的情况下学习 P (X)，即数据本身的分布密度；而在有标签的情况下学习 P (X|Y) P (Y)，即先学习每个类别的数据分布，再结合先验概率。其目标是学习数据在特征空间中的真实分布结构，模型需要理解什么样子的 X 是合理的，而不仅仅是这个 X 属于哪一类。

![生成模型能够拒绝不合理的结果](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2F727abf0a3a1a110e03313c4d1b11ba71298ec367-2560x1146.png&w=3840&q=75)

在生成模型 P (X) 中，概率归一化是针对输入空间 X 的，在整个高维数据空间中，所有可能输入样本 X 的概率密度积分（或求和）为 1：

$$
∫_{x \in DataSpace} P(x)dx = 1
$$

模型必须给真实的、自然的图像分配较高的概率密度，同时必须压低那些不自然的、噪声的图像的概率密度。难点就在于数据空间极其巨大，模型必须精确地将概率密度集中在极小部分的真实数据流形上，如果模型给噪声图片分配了概率，那么真实图片的概率就必然会下降。

而条件生成模型 P (X|Y) 用于连接判别模型与生成模型，其不是在预测 Y, 而是在给定 Y 的条件下对 X 的分布进行建模。其将高维的数据空间划分为了多个子空间，模型要在 Y 指定的子空间中让符合条件的 X 竞争概率密度，这也是实践中最常用的方法。

![条件生成模型在条件制定的子空间中输出符合条件的概率密度](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2F4e9ae4b2bec05fa5f4198f987341d6f38fa2bc6b-2550x1120.png&w=3840&q=75)

虽然三者的功能不同，但是在数学上是完全耦合的：

![贝叶斯公式是联系三者的关键](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2F0631790c05ab61c0c5dfcfb635454742336df031-2460x1066.png&w=3840&q=75)

根据贝叶斯公式，如果想要得到左边的条件生成模型，可以使用判别模型、无条件生成模型以及类别先验来计算出来。判别模型代表了有监督学习的能力（利用标签），生成模型代表了无监督学习的能力（理解数据分布），条件生成模型则是两者的结合体。

### Taxonomy of Generative Models

![Taxonomy of Generative Models](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2F8f94bd610f19035256080b29fe2c274b9a5dcd0c-2518x1006.png&w=3840&q=75)

根据能不能显式建模 $P(X)$，可以将生成模型分为显式密度模型和隐式密度模型。

- 显式密度模型：模型可以明确地定义并优化密度函数 $P(X)$的值。
  - 如果可以直接计算$P(X)$的值，则这一类模型可被划分到可解密度类别，代表模型是自回归模型。
  - 如果$P(X)$难以直接计算，需要使用变分推断或者马尔科夫链蒙特卡洛近似，则这一类模型被划分到近似密度模型，代表模型是变分自编码器。
- 隐式密度模型：模型不直接定义密度函数$P(X)$，而是学习一个生成过程，能够从分布中采样。
  - 如果能够通过单次前向传播生成样本，则划分到直接采样模型，代表模型是生成对抗网络。
  - 如果通过多步迭代过程生成样本，则比划分到迭代采样模型，代表模型为扩散模型。

### 自回归模型

在生成建模中，假设存在一个真实的、未知的概率分布 $P_{data} (x)$，它生成了在现实世界中看到的图像，我们的目标是构建一个由参数 θ 控制的模型分布 $P_{model}(x, θ)$，使得这个模型分布尽可能逼近真实的 $P_{data} (x)$。而最大似然估计的思想就是，寻找一组参数 θ，使得在该组参数下，观察到的训练数据出现的概率最大。

![自回归模型](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2F858a66b5d3c7dce4342d4cce19291b4f66931f93-2502x1286.png&w=3840&q=75)

RNN 的结构刚好满足这一特点，很容易实现这种只看前缀的依赖关系，而 Transformer 也可以通过 masked attention 将注意力矩阵遮住，从而强制每个位置只能够依赖更早的 token，同样可以用于做自回归建模。自回归在语言处理中更加自然，因为语言本身就是 1D 序列，并且 token 本来就是离散的，而图像不是天然 1D，并且常常将图像当作连续值信号。为了简化问题，模型不将像素视为连续数值，而是将其视为离散分类问题：每个像素中有 RGB 三个通道，每个通道为 0-255，模型输出的是一个 256 维的 Softmax 概率分布，表示当前位置取值为 0-255 的值的概率。

有两种比较典型的自回归模型：PixelRNN 和 PixelCNN。

+ PixelRNN：图像是二维的，RNN 是一维的，通常采用光栅扫描顺序，从左上角开始一行一行扫描到右下角。模型的输入是当前像素 $x_i$，隐藏状态 $h_i$ 编码了之前所有像素的信息，输出是预测下一个像素 $x_{i+1}$ 的 Softmax 分布。在扫描顺序上的不同，又有两种不同的变体：利用 LSTM 层进行逐行处理的 Row LSTM，这种方式的上下文呈三角形，即某个像素只能够看到它正上方三家形区域内的像素，无法有效利用其左侧或右侧的完整上下文信息；按照图像的对角线方向进行扫描和计算的 Diagonal BiLSTM，优点是其能够捕获全图的依赖关系，但是计算极其昂贵，难以并行。

+ PixelCNN：为了解决 RNN 计算速度慢的问题，引入了 PixelCNN。其使用标准的卷积神经网络来对 $P (x_i| x_<i)$ 进行建模，对于图像中的某个位置 $(h,w)$，使用一个卷积核在该位置提取特征，并将特征映射为一个 256 维的向量。标准的卷积核会同时覆盖中心像素，违反了自回归的定义，因此需要通过掩码强行将卷积核中未来位置的权重变为 0，例如对于一个 3×3 的卷积核，中心点极其右下方所有的权重在计算前通过一个二进制掩码乘法强制变为 0，这样在预测当前像素时，只能利用到其左上方的信息。

可是实际上如果真的把图像当作子像素序列，那么当分辨率变大时，序列长度会爆炸，一张 1024×10241024×1024 的图像是 3M 个像素的序列，生成时需要一步一步预测 300 万次，在推理延迟上是无法接受的。

### 变分自编码器

自回归模型属于显示密度并且能够给出真实的 p (x)：将序列逐步分解为条件概率并连乘，就能得到一个样本的精确密度值，但是其代价是采样需要逐步生成，速度受限于序列长度与自回归依赖结构。VAE 也会围绕 p (x) 进行建模，但是其得到的是对数似然的下界（近似）。

普通自编码器将图像 x 映射为低维特征向量 z，解码器将 z 还原为重建图像 x̂。对应的损失函数是重建损失，通常是 L2 范数 ||x − x̂||^2。

![非变分自编码器](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2Fd0fc34f6f4b198c7e994b16ba4dda86d53b75d29-2502x1304.png&w=3840&q=75)

但是普通的 Autoencoders 的隐空间 z 是不规则的、不连续的。如果在训练好的隐空间中随机采样一个点，解码器通常会输出无意义的噪声，因此普通 Autoencoders 只能做特征压缩，不能做生成模型（因为不知道 z 的分布 P (z)，无法从中采样）。

VAE 对隐变量 z 做了一个强假设：所有图像 x 都是由一个潜在的随机变量 z 生成的，且 z 服从某个先验分布 P (z)（通常假设为标准正态分布 N (0,I)）。

目标是最大化观测数据 x 的对数似然 $logP_θ(x)$，根据全概率公式：

$$
P_{\theta}(x)=∫P_{\theta}(x|z)P_{\theta}(z)dz
$$

但是这个积分是不可解的，因为 z 是高维向量，遍历所有可能的 z 进行积分在计算量上是不可能的，并且如果试图求真实的后验分布 $P (z|x)=P (x|z) P (z)/P (x)$，由于分母 $P_θ(x)$ 不可解，导致后验分布也不可解。既然不可解，那就使用神经网络去拟合，可以定义近似后验分布 $Q_φ(z|x)$，由参数为 φ 的编码器网络输出。这样就能够得到一对网络：解码器 $P_θ(x|z)$ 负责从隐变量生成数据，编码器 $Q_φ(z|x)$ 负责从数据反推隐变量的分布，并且两者共同训练。

![变分自编码器](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2F1f065ac7fc98ba4fc1e088b92463fa33a79e89c5-2262x1102.png&w=3840&q=75)

**Loss function:**

$$
Loss = - \text{Reconstruction} + \text{KL Divergence}
$$
这两项对于潜空间的参数几乎是相反的，重建项希望编码器输出的分布尽可能退化为确定值$∑*{z|x} → 0$，并且每个样本 $μ*{z|x}$ 都是独一无二的编码，这样解码器可以根据特征来近乎无损地从 z 确定性重建回 x；而正则化项目希望无论输出是什么，编码器输出的 $Q_φ(z|x)$ 都尽量接近规定的先验 $p (z)=N (0,I)$，将均值推向 0，方差推向 1，这会强行让潜空间更加规整、连续、可采样。VAE 训练实际上是在这两种偏好之中寻找一个平衡，既要能够重建，又要让潜空间整体贴近一个简单先验，从而支持生成。

![变分自编码器Loss Function](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2F1261d07a2af587c0bfe1102528bb43827da506d7-2508x1282.png&w=3840&q=75)

![变分自编码器训练过程](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2F227fdd34bc76d7670f9b4ae87aac6ccd1ce04193-2562x1306.png&w=3840&q=75)

### GAN  生成对抗网络

舍弃显式地对密度函数建模，转而只追求采样并生成图片的能力

#### 生成器网络VS判别器网络

1. **生成器网络**：它的目标是通过生成看起来像真实图片的虚假图片来欺骗判别器。
2. **判别器网络**：它的目标是区分输入的图片是“真实”还是“虚假”。

![img](https://i-blog.csdnimg.cn/img_convert/7cb06fb733d4c41728c7cf5eb377f2fb.png)

- 生成器网络接受随机噪声作为输入（代表潜在空间），并生成虚假的图像。
- 判别器网络接收来自训练集的真实图像以及生成器生成的虚假图像，并判断这些图像是否为“真实”还是“虚假”。

整个过程是一个不断竞争的循环，生成器通过不断改进生成的图像来迷惑判别器，而判别器则通过不断提高其区分真假图像的能力来提高自己。

公式的形式是 **min-max**，即最小化-最大化问题。在数学上，**min** 和 **max** 表示两个对手（生成器和判别器）之间的博弈过程。

![img](https://i-blog.csdnimg.cn/img_convert/e05ccb7543caa47c83b761aa976e01cd.png)

1. **第一个部分**（对应真实数据 $x$（real data））：
   最大化"输入 $x$ 是真实数据"的概率，使得判别器能够准确判断真实数据。
2. **第二个部分**（对应生成的数据 $G(z)$（fake data））：
   最小化输入生成数据 $G(z)$ 为真实数据的概率，意味着生成器希望判别器认为其生成的虚假数据是“真实”的。

判别器的目标是：

$\max_{\theta_d} \mathbb{E}_{x \sim p_{\text{data}}} [\log D_{\theta_d}(x)] + \mathbb{E}_{z \sim p(z)} [\log(1 - D_{\theta_d}(G_{\theta_g}(z)))]$

最大化其区分真假图像的能力。

生成器的目标是：

$\min_{\theta_g} \mathbb{E}_{z \sim p(z)} [\log(1 - D_{\theta_d}(G_{\theta_g}(z)))]$

生成器通过不断调整其生成过程，使得$D_{\theta_d}(G_{\theta_g}(z))$越接近 1（即生成器希望判别器认为它的假图像是真实的）。

一个对抗的博弈：判别器试图正确区分真假图像，而生成器试图欺骗判别器，使其无法区分真假图像。

#### 训练过程

训练过程的两个阶段：

1. 判别器的梯度上升（Gradient ascent on discriminator）：

$\max_{\theta_d} \left[\mathbb{E}_{x \sim p_{\text{data}}} \left[\log D_{\theta_d}(x)\right] + \mathbb{E}_{z \sim p(z)} \left[\log(1 - D_{\theta_d}(G_{\theta_g}(z)))\right]\right]$

2. 生成器的梯度下降（Gradient descent on generator）：

$\min_{\theta_g} \mathbb{E}_{z \sim p(z)} \left[\log(1 - D_{\theta_d}(G_{\theta_g}(z)))\right]$

在实际中，优化生成器的目标函数并不十分有效：这主要是因为生成器在某些区域的梯度信号较弱。例如，当生成器的样本已经接近真实图像时，生成器获得的梯度信号就会变得非常小，导致更新不充分，训练效果变差。

![img](https://i-blog.csdnimg.cn/img_convert/e4c1b3641182ffa3a8809a3b231c0b3f.png)

**改进**

生成器：转变为 最大化判别器判断错误的概率，即：

$max_{\theta_g} \mathbb{E}_{z \sim p(z)} \left[\log D_{\theta_d}(G_{\theta_g}(z))\right]$

通过最大化判别器判断错误的概率，在生成的样本质量较差时生成器获得了更强的梯度信号。

![img](https://i-blog.csdnimg.cn/img_convert/d160a51581bf8a526867e5f0fe6a20d7.png)

#### 优化 GAN：添加卷积层
生成器是一个使用分数步长卷积的上采样网络，判别器是一个卷积网络。

**稳定的深度卷积 GANs 的架构指导原则**：

+ 用步长卷积（判别器）和分数步长卷积（生成器）替换任何池化层。

+ 在生成器和判别器中都使用批归一化（batchnorm）。
+ 移除全连接的隐藏层以获得更深的架构。
+ 在生成器中对除输出层外的所有层使用 ReLU 激活函数，输出层使用 Tanh 激活函数。
+ 在判别器的所有层使用 LeakyReLU 激活函数。

![img](https://i-blog.csdnimg.cn/img_convert/d792af687229d1e493d7e25df04b1a0a.png)
