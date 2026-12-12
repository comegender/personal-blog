---
title: "CS231n学习笔记 chapter15 视觉与语言"
categories: deeplearning
tags:
  - DeepLearning
  - CS231n
  - 学习笔记
id: "CS231n_c15"
date: 2026-12-12 22:00:00
cover: "/assets/images/cs231n.png"
---

:::note
CS231n 学习笔记第 15 章，整理视觉与语言任务，包括 CLIP、SAM 与模型串联。
:::

## chapter15 视觉与语言

目前为止，前面所学习的内容的解决思路都是先将问题拆分成一个个独立的任务，然后为每个任务各自收集数据、训练一个高度专门化的模型、最后在该任务的测试集上做评测。这个流程在工程上是可控的，但是也天然将模型的能力锁死在任务边界中，只要换了一个数据域、换了一种问题表述、换了一套标签体系，一切都要重新来过。

过去两三年的一个明显变化就是开始训练基础模型，先使用大规模、强多样性的预训练把通用表征/通用技能压缩进同一个模型中，再使用 fine-tuning/few-shot/zero-shot 等轻量适配将其迁移到下游任务上，与其为每个任务从零训练，不如将训练成本集中在一次大预训练上，然后让下游任务都去复用这份能力底座。

![基座模型](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2Fc7af10600fd7a4eecbf95f69419906bf543baa98-2380x1074.png&w=3840&q=75)

一个基础模型的特征大体如下：

- 几乎总是泛化与鲁棒：同一个模型能够覆盖许多不同任务/用例，而不是只能在单一 benchmark 上刷分。
- 经常会规模很大：参数量大、训练数据大、很多能力依靠规模。
- 自监督目标：训练信号来自数据内部结构或跨模态对齐，而不是依赖昂贵的人工标签。

目前基础模型可划分如下：

![基础模型划分](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2F619ae22f5c576bde44f19886ead168e9ed18d1f7-2624x800.png&w=3840&q=75)

而我们主要关注的是与视觉相关的。

- 视觉分类底座：例如 CLIP/CoCa 这一类将图像表征做成可检索、可开放词表的模型范式。
- 视觉+语言：将视觉 token 接到语言模型上，形成可对话、能推理、能上下文的多模态语言模型。
- 不同输出形态：不仅能够输出文本，还能够输出 segmentation masks，甚至生成图像。
- Chaining：将多个模型像工具一样串联起来，组合出单一模型做不到的能力。

### 分类

#### 从SimCLR到CLIP

在 SimCLR 的视角中，对一个 batch 中的样本 $x_{i}$，做两次随机增强 $t(\cdot)$得到两张视图$v_{i}^1=t_{1}(x_{i})$，$v_{i}^2=t_{2}(x_{i})$，编码器 $f(\cdot)$ 后面通常接上一个投影头 $g(\cdot)$ 输出向量，并且进行归一化：
$$
z_i^1 = \frac{g(f(v_i^1))}{\|g(f(v_i^1))\|},\quad z_i^2 = \frac{g(f(v_i^2))}{\|g(f(v_i^2))\|}
$$

然后把 $(z_i^1, z_i^2)$当作 positive pair，batch 里其他样本的视图当作 **negatives**，用 InfoNCE 这类对比目标去实现 “拉近 / 推远” 的几何约束。例如 batch 中含有猫狗等动物，那么两种猫的增强应该彼此更近，而与狗、猴子之类的表示保持距离。

![SimCLR将相同的拉近，将不同的推远](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2F9bb790103eab5feba81cd909a9d99aeeb24624f0-2332x940.png&w=3840&q=75)

如果这个空间真的学习到了语义，而不是学习某种脆弱的像素统计，那么当输入变成猫的素描或者狗的素描时，其仍然应该落到猫/狗各自的簇附近，从而让下游线性分类或最近邻检索变得容易。

这种对比学习实际上是在对齐同一语义的不同视角，那么除了图像增强，文本也应该能够作为同一语义的另一种视角。例如如果能把短语 “a cute fluffy cat”的文本向量嵌到同一个空间里，并且它靠近猫图像的表示，那么就可以用文本去查询图像；如果能把 “my favorite dog is a golden retriever”嵌进去，并且它靠近金毛图像的表示、远离其他狗，那么语义检索/开放词表分类就自然出现了。

![语言嵌入图像空间，也应该表现出相似的情况](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2F477b0171bf9bf95c2307c6608ba95eeda325ee08-2496x936.png&w=3840&q=75)

SimCLR 左右两边都是 image encoder，而图文对齐的版本只需要保留左侧 image encoder，将右侧换位 text encoder，然后在同一个 batch 内进行对比学习即可，这样就得到了 CLIP：

![SimCLR → CLIP](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2F4485a625c11e348eb3b6793aaea6d51fba0276f3-2386x1386.png&w=3840&q=75)

#### Zero-shot CLIP 分类

传统的分类中，最后一层的 softmax 分类器本质上是一组固定的权重向量 $\{w_{k}\}$，每个类别一个向量；预测时对图像特征 z 做 $w_{k}^Tz$ 得到 logit，然后 softmax。而 CLIP 训练结束后会得到一个图像编码器和一个文本编码器，它们已经被对比学习对齐到同一语义空间当中，类别向量不需要通过监督学习再训练，而是直接由文本编码器从自然语言生成，分类变成了一个图像与类别描述文本的匹配问题。

假设下游任务（比如 ImageNet 分类）有 K 个类别 $\{label_1, label_2, ..., label_K\}$。不再随机初始化一个 $W \in \mathbb{R}^{d \times K}$ 并通过梯度下降来训练它，而是利用预训练好的文本编码器 $f_{\mathrm{text}}$ 来生成这些权重。对于每一个类别标签 $label_i$，将其填入一个提示模板，例如 `"a photo of a {label}"`。这样做的目的是为了解决多义词问题（比如 “boxer” 既可以是拳击手也可以是狗，加上 “a photo of a” 限定了这是视觉描述），并弥补预训练数据分布（通常是句子）与单独单词之间的差异。

生成的文本描述 $T_i = \text{"a photo of a " + label}_i$被送入文本编码器：$w_i = \mathrm{norm}(f_{\mathrm{text}}(T_i)) \in \mathbb{R}^d$将所有 K个类别的向量堆叠起来，就得到了临时的分类器权重矩阵 $W_{zs} = [w_1, w_2, ..., w_K]$。

对于一张测试图像 $I_{test}$，通过图像编码器提取特征：

$z_{test} = \mathrm{norm}(f_{\mathrm{img}}(I_{test})) \in \mathbb{R}^d$

然后计算图像特征与所有类别文本特征的余弦相似度（即点积，因为已归一化），并缩放温度系数 $\tau$：

$\mathrm{logits} = \frac{1}{\tau} \cdot z_{test}^T \cdot W_{zs}$

最后通过 Softmax 得到属于每个类别的概率：

$p(y=i|I_{test}) = \frac{\exp(\langle z_{test}, w_i \rangle / \tau)}{\sum_{j=1}^K \exp(\langle z_{test}, w_j \rangle / \tau)}$

![图像编码器与文本编码器输出结果进行相似度计算](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2Fc702960a28c4f5c0bfe6b4bdfe7d6caaf2373f05-1612x924.png&w=3840&q=75)

零样本能够在下游任务中，模型不需要针对该任务的训练集进行任何微调，也不需要见过该任务特定的类别标签，就能够直接进行分类。传统监督学习模型在 ImageNet 上训练后，如果测试集变成了素描图或渲染图，性能会大幅下降，因为模型过拟合了特定的像素统计特征，而 CLIP 学习的是语义，因此其准确率能够与传统监督学习模型相当且在分布外的数据也能表现良好，通过自然语言作为监督信号，模型学习到了更本质的视觉概念。此外，由于 CLIP 对文本输入敏感，因此使用单一的提示词可能效果不好，使用 `"a photo of a {label}"` 比单独使用 `{label}` 准确率提升显著。如果同时使用多个模板（如 `"a photo of a big {label}"`, `"a drawing of a {label}"`）并对生成的文本向量取平均，还能进一步提升分类性能。这是在不改变模型权重的情况下，仅通过调整输入来提升效果的早期形式。

#### CoCa

CLIP 的本质上是判别式的对齐，给定一批图像和文本，学会把正确匹配的相似度拉高，而 CoCa 的关键改动是保留 CLIP 的图文对比损失，再引入一条生成式路径，引入一个 decoder，将图像编码器的特征通过 cross-attention 给到 decoder，让模型生成/补全图像描述，这样对比损失仍然存在，并且图像描述的过程能够让模型学习到更多丰富的信息。

![CoCa](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2F99d7060b98fd62895d5b4ab76f265e5432ae9c54-2554x1202.png&w=3840&q=75)

CoCa 的架构在 CLIP 的基础上进行了不对称的改造：

- Image Encoder：标准的 ViT，输出视觉特征。
- Text Encoder：被拆分为两部分
  - Unimodal Text Decoder：仅处理文本输入，不看图像，这部分的输出用于和图像特征做对比损失，类似与 CLIP。
  - Multimodal Text Decoder：在文本特征的基础上，通过 Cross-Attention 引入图像特征，这部分的输出用于预测下一个 Token，即生成损失。

CoCa 的训练目标是两个 Loss 的加权和：

$\mathcal{L}_{\text{CoCa}} = \lambda_{\text{con}} \mathcal{L}_{\text{contrastive}} + \lambda_{\text{cap}} \mathcal{L}_{\text{captioning}}$

其中 $\mathcal{L}_{\text{contrastive}}$：确保图像向量和文本向量在全局空间对齐（CLIP 目标），而 $\mathcal{L}_{\text{captioning}}$：标准的自回归语言建模目标（Next Token Prediction），$p(y_t | y_{<t}, I)$。

CLIP 风格的模型的主要优势是训练目标简单，推理很快；尤其是当整个数据集都被嵌入到向量空间后，分类可以退化成“最近邻检索”，所以不仅能做分类，也天然适合 search / retrieval。更重要的是 open-vocabulary：任何文本描述都可以作为查询，因而能横跨很多不同的域。

但是也有其缺点：对比损失函数的有效性高度依赖于极大的 Batch Size，因为只有足够多的负样本才能提供充分的判别信号，这导致了高昂的计算成本与显存门槛。其次，CLIP 的文本编码器表现出明显的“词袋”特性，虽然能敏锐捕捉物体是否存在，却极度缺乏组合性与句法理解能力，例如它难以区分“mug in grass”与“grass in mug”这类包含相同名词但逻辑关系相反的场景；此外，由于对比目标仅追求全局语义对齐，图像特征在经过编码与池化后丢失了大量像素级的空间结构信息，导致模型在处理方位关系或精细计数任务时表现拙劣；最后，对比损失本质上是一种弱监督信号，仅要求模型区分正负样本而无需重构细节，限制了模型的输出形式，使其无法进行开放式的对话或描述，这直接推动了领域向结合了 LLM 推理与生成能力的 VLM 演进。

#### LM+Vision

传统的语言模型通过注意力机制回顾历史文本上下文来预测下一个词，例如输入"Cats are so"，模型预测 “cute” 。而LLaVA 则是将图像翻译为 LLM 能够理解的 Token 序列，并将其作为额外的上下文输入给模型。

![LLaVA Key Idea](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2F9ef00256cbd1ebbf1381b20aff6cc1b6050d09bf-2552x1220.png&w=3840&q=75)

#### flamingo

Flamingo 的设计历年不再简单地将图像 Token 拼接在输入端，而是通过一种复杂的交叉注意力机制将视觉信息注入到大语言模型的每一层中。

![Flamingo整体架构](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2F912a6792ec5660ba0dc3eee0e6a9407d25be024c-2556x1290.png&w=3840&q=75)

为了保留预训练模型中蕴含的丰富知识并降低训练成本，Flamingo 采取了严格的冻结策略，使用预训练的视觉编码器（冻结）提取特征以及预训练的大语言模型（冻结），仅训练新插入的连接模块。

- Perceiver Resampler：不同的图像可能有不同的分辨率，且特征图的大小可能很大，直接输入 LLM 会导致计算量激增，于是引入 Perceiver Resampler，其是一个小型的 Transformer 模块，能够将任意大小的视觉特征图转换为固定数量的视觉 token，这不仅统一了输入维度，还显著降低了计算复杂度。
- GATED XATTN-DENSE：在 LLM 的每一层 Self-Attention 之前，插入一个 Cross-Attention 层。该层使用文本 Token 作为 Query，视觉 Token 作为 Key 和 Value，从而让语言模型查询视觉信息。为了防止初始训练时视觉噪音破坏 LLM 原有的语言能力，该模块的输出经过一个 tanh 门控机制，门控参数初始化为 0，这意味着在训练初期，模型只依赖纯语言能力（即跳过视觉信息），随着训练进行，门控逐渐打开，引入视觉特征。

![门限跨注意力机制](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2Fc6e7a62f2cfe2d9b9f78dee14bdb30a730c224a7-2560x1294.png&w=3840&q=75)

Flamingo 使用的训练数据主要有交织数据格式与因果掩码机制。

- Interleaved Image-Text Data：训练数据不是简单的单图-单文对，而是图像-文本-图像-文本的长序列，这种格式模拟了网页的结构，其中图像和文本交替出现：

![Interleaved Image-Text Data](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2Fc064b6ba662b4483dc841a75ad4742d33e6fb6e3-2546x924.png&w=3840&q=75)

![Interleaved Image-Text Data](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2Fc064b6ba662b4483dc841a75ad4742d33e6fb6e3-2546x924.png&w=3840&q=75)

- Causal Masking：为了确保生成的逻辑性，Flamingo 设计了特殊的掩码方案。当模型生成 Image 1 的描述时，其只能够通过 Cross-Attention 看到 Image 1 的视觉特征，而被禁止看到 Image 2 及之后的图像。而 LLM 的 Self-Attention 允许模型看到之前所有的文本历史，这种设计使得模型能够基于之前的对话历史进行推理，同时精确地将描述对应到特定的图像上。

![Causal Masking](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2F46e00810fe7463802e7b28a61461ee1f87a634cb-2556x1060.png&w=3840&q=75)

得益于上述的架构和数据策略，Flamingo 得到了多模态领域下的类似 GPT-3 的上下文学习能力。用户可以通过在提示词中提供几个示例来教模型执行新任务，而无需更新模型权重。

![in-context learning](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2F54d46b8486b9a5123898b97c7fbbc82a40d17d92-2556x1246.png&w=3840&q=75)

### Segment Anything Model（SAM）

传统模型通常受限于封闭的类别集合，例如只分割“人”、“车”等预定义类别。SAM 视图实现两个层面的泛化：

- 类别泛化：能够分割从未见过的物体。
- 交互泛化：能够响应用户的任意意图提示，包括指出、框选或文本描述。
  这两个泛化目标面临着两个问题：歧义性，即分割意图往往是模糊的；数据稀缺，互联网上缺乏大规模的高质量掩码数据。

为了解决歧义性，SAM 设计了统一的 Prompt 接口：文本/点/框都可以作为 prompt 输入：

![SAM架构](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2Fea14efefd2e2144d5ab7eb91fec6c076a56e61cb-2556x1294.png&w=3840&q=75)



SAM 可以抽象成 Image Encoder、Prompt Encoder 以及 Lightweight Mask Decoder。其中 Image Encoder 将图像编码成稠密特征图 F*F*，可以是 MAE 或 CLIP 变体，这部分的计算量较大，但是对每张图只计算一次。Prompt Encoder 将用户提供的 Prompt 编码为 Token P*P*，prompt 的形态可以文本、点、框等。Lightweight Mask Decoder 用一个相对轻量的编码器，将 (F,P)(*F*,*P*) 映射为 mask。

在交互式分割中，歧义性、是无法通过 Prompt 本身完全消除的物理属性。例如，当用户在一个像素点上点击时，数学上无法确定用户是指该点所属的子部件 (Sub-part)（如剪刀的手柄）、物体本身 (Part)（如整把剪刀），还是包含该物体的整体 (Whole)（如桌子）。如果强制模型只输出一个“正确”答案，模型往往会陷入混乱，输出一个模糊的平均结果。SAM 通过以下机制解决这一问题：

- 一图三掩码： SAM 放弃了单输出假设，而是让 Mask Decoder 默认同时输出 3 个掩码。这三个输出头在设计上是相同的，但在训练过程中会自动分化，通常对应三个不同的语义粒度：Whole、Part、Sub-part。这种设计涵盖了绝大多数情况下的潜在意图。
- 赢家通吃训练策略： 为了让这三个头真正学会输出不同粒度的掩码，而不是坍缩成三个一样的结果，SAM 采用了一种特殊的训练策略：对于每个训练样本（包含图片、提示点、Ground Truth），模型生成 3 个预测掩码。计算这 3 个掩码与 Ground Truth 的损失。仅选择损失最小（即与 GT 最接近）的那个掩码来进行反向传播，忽略另外两个掩码的误差。这种“只奖励最优解”的机制鼓励了多样性，使得模型不仅不惧怕歧义，反而能够枚举出所有合理的解释。
- 置信度排序：为了在推理时帮助用户选择，SAM 还会并行预测每个掩码的 IoU 分数。这代表了模型对该掩码质量的置信度，用于对这三个输出进行排序，或在自动模式下自动选择最高分的那个掩码 。

而为了解决数据稀缺的问题，SAM 团队构建了一个数据引擎，通过“人机回环”的方式制造数据。该引擎分为三个阶段：首先是利用现有模型辅助人工标注，点击生成掩码后人工修正。而后是模型自动分割高置信度物体，人工专注于标注困难物体。最终模型足够强大，对 1100 万张图像进行全自动分割，生成了 11 亿 个掩码，构成了 SA-1B 数据集。

### Chaining

随着基础模型数量的增加，单一模型往往难以解决复杂的、多步骤的推理任务。Chaining 的核心思想就是将不同的基础模型（如 LLM、CLIP、SAM、Object Detectors）像积木一样串联起来，利用大语言模型作为控制器或者大脑来调度这些工具，从而涌现出单一模型所不具备的复杂能力。

**Knowledge Chaining**

这是一种利用 LLM 的世界知识来增强视觉分类器（如 CLIP）的方法。CLIP 是基于互联网图文对训练的，对于极其生僻或细粒度的类别（例如一种名为 “Morima” 的花），CLIP 可能因从未在训练数据中见过该标签而无法分类。虽然 CLIP 没见过 “Morima” 的图片，但 LLM（如 GPT）在文本语料中读过它的描述。于是可以让 GPT 生成该类别的视觉描述（例如：“一种有紫色花瓣和黄色花蕊的花”）。将生成的描述作为 Prompt 输入给 CLIP 的文本编码器，与图像特征进行匹配。这样通过组合 LLM 的知识库与 CLIP 的视觉匹配能力，就能够实现对未见类别的零样本分类。

**Visual Programming & Agents**

对于涉及逻辑运算、计数或多步推理的复杂问题（例如：“这两艘船上总共有多少人？”），直接让 VLM 回答容易产生幻觉。

![VisProg](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2F3cc60a6afd74c9833450ee224f1ce4c106470aa2-2556x1292.png&w=3840&q=75)

不再让 LLM 直接输出答案，而是让 LLM 生成一段可执行的程序，LLM 接收自然语言指令（如“统计两张图的人数之和”），LLM 生成调用特定视觉 API 的代码。例如：

```python
n1 = detect_objects(image1, category='person').count()
n2 = detect_objects(image2, category='person').count()
return n1 + n2
```

系统执行这段代码，调用专门的物体检测模型（Object Detector）来获取精确的 `n1` 和 `n2`。最终返回计算结果。这种方法将 LLM 视为一个智能代理。它不需要自己看图，而是负责任务分解和工具调度 (Tool Dispatching)，将感知任务外包给最擅长的专用模型（如检测器、OCR、SAM 等）。
