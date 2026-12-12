---
title: "CS231n学习笔记 chapter14 3D视觉"
categories: deeplearning
tags:
  - DeepLearning
  - CS231n
  - 学习笔记
id: "CS231n_c14"
date: 2026-12-12 21:50:00
cover: "/assets/images/cs231n.png"
---

:::note
CS231n 学习笔记第 14 章，整理 3D 几何表示、3D 视觉任务与代表性深度学习方法。
:::

## chapter14 3D视觉

### 几何表示

3D 几何表示是 3D 视觉的基础，与 2D 图像仅由规则的像素矩阵构成不同，3D 对象的表示方式非常多样。主要分为显式表示和隐式表示。

![3D集合表示](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2F52f320022f6ccbce2d22ffc607ecadbfaa26f5fd-2336x994.png&w=3840&q=75)

具体的表示主要有以下考量：

- 存储：同样精度下，体素、网格、电云、隐式网络的存储与带宽成本差异较大。
- 创造新形状：不同的表示支持的交互方式不同，例如 CAD 可以通过拖拽参数 / 曲线生成，而生成模型则从分布中采样。
- 操作：编辑、简化、平滑、修补、滤波 —— 这些在网格上可能是经典几何处理流程，在点云上可能更依赖局部邻域与重采样，在隐式函数上可能变成对f(x)的正则化或重建。
- 渲染：无论是什么渲染管线，最终要将表示映射到可渲染的信号。
- 动画：如果形状要动，表示要么要支持形变 / 骨骼 / 拓扑变化，要么要支持时间维度的连续建模。

#### 显式表示

点云可以写成一组在三维欧氏空间中的离散采样点：

$\mathcal{P}=\{P_{i}\}^N_{i=1},P_{i}=(x_{i},y_{i},z_{i})\in\mathbb{R}^3$

在实际的系统中，一个点往往不止有坐标，还会携带属性通道，因此更完整的写法常见是

$P_{i}=(x_{i},y_{i},z_{i};a_{i})$

其中$a_i$可能包含：颜色$(r,g,b)$、强度 / 反射率（LiDAR intensity/reflectance）、法向量$\mathbf{n}_i=(n_x,n_y,n_z)$、语义标签、时间戳等。即用一些样本点去近似一个连续的 3D 表面 / 场景”，但其不直接表示表面如何连起来。

点云最典型的来源是距离测量到三维坐标反投影的流程，通常来自于 LiDAR、RGB-D 深度相机以及多视角重建 / SLAM 融合：

- LiDAR（激光雷达）：本质是发射激光并测距（飞行时间 ToF 等），在不同扫描角度上得到一系列射线的命中距离；每条射线给出一个 3D 点（通常还带反射强度）。它的典型特点是视角依赖强、遮挡严重、密度随距离变化（远处更稀疏）。

- RGB-D 深度相机（Kinect/RealSense 等）：先得到每个像素的深度

  $Z(u,v)$，再用相机内参把深度图转成点云：

  $X=\frac{(u-c_{x})Z}{f_{x}},Y=\frac{(v-c_{y})Z}{f_{y}},Z=Z$

  这也表明了点云经常来自于一个 2D 网格上的深度信号，只是将其展开为了无序的 3D 点集。

- 多视角重建 / SLAM 融合：把不同视角下的点云通过位姿估计对齐，再融合成更完整的场景点云；这类点云往往包含更复杂的噪声模式（漂移、重复、错配点）。

![点云](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2Fed63e7d80f80ec8698c67d2412bb582f4a177c31-2424x1408.png&w=3840&q=75)

点云主要具有以下关键性质：

- 非结构化：点云没有图像那样的规则网络邻接关系，也没有接下来的 mesh 那样的显式的边 / 面连接，因此局部邻域不是数据结构的目的，需要经过临时构造：例如 kNN 邻域、半径邻域、或者通过体素哈希建立近邻索引。

- 无序：点云作为集合满足以下公式:

  

  $\{ P_1 , P_2 , … , P_N \} = \{ P_{\pi ( 1)} , P_{\pi ( 2)} , … , P_{\pi (N)} \},$

  

  即存储顺序不应影响几何含义，直接将

  $N \times 3$

  作为序列输入到网络中会引入伪顺序，因此点云网络必须实现置换不变性。

- 采样不均匀：点云密度取决于传感器、距离、入射角、材质与遮挡；这会导致同一物体表面上，有的地方点很密、有的地方几乎空洞。很多几何量（曲率、法向）都高度依赖局部点分布，因此 “同一个形状” 在不同采样下会看起来像不同的数据。

- 视角与遮挡：点云通常只覆盖可见表面：背面、凹槽、被遮挡区域直接缺失，所以点云经常代表的是 “一个视角下的可见壳层”，而不是 “封闭实体”。

尽管点云是 3D 传感器获取数据的直接形式，但其非结构化特性带来了诸多显著局限：由于缺乏面片定义与显式的顶点连接关系，直接渲染点云往往会导致视觉上的 “孔洞” 与锯齿效应，工程上常通过 Splatting 或 Surfel 技术将离散点近似为微小平面元以模拟连续表面，但这本质上属于后处理假设而非数据本身提供的几何连续性；同时，点云在拓扑与语义表达上极为匮乏，无法直接编码表面的边界、封闭性或连通关系，导致体积计算、连通分量分析以及内外测试等几何属性定义模糊，通常需要借助泊松重建或隐式场拟合等高成本手段将问题转化为几何推断过程；此外，点云对采集过程中的测距误差、多路径反射等噪声及离群点高度敏感，这些偏差会显著干扰法向量与曲率等局部几何特征的鲁棒估计，进而误导下游学习任务；最后，点云还面临着分辨率与计算效率的内生矛盾，单纯增加点密度不仅会呈几何级数增加存储与近邻搜索的算力负担，且受限于非均匀采样与噪声干扰，高分辨率往往仅意味着 “高冗余度与高不稳定性”，并不等同于更高质量的表面表征。

![点云表示的优势与劣势](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2Fbd51db736969c0ec37226a34f4f3ac5bf17f6b6b-2440x1328.png&w=3840&q=75)

**Polygonal Mesh** 

明确定位成一种边界表示，其不试图表示物体内部的体素 / 密度，而是用一张 “皮肤” 去近似物体表面。最常见也最标准的是三角网格，可以形式化为：

$\mathcal{M}=(V,F),V\in \mathbb{R}^{N×3}, F \in \{1,\dots,N\}^{M×3}.$

其中$V=\{\mathbf{v_{i}}\}^N_{i=1}$是顶点坐标，$F=\{(i,j,k)\}^M_{i=1}$是面片的顶点索引，每个三角形由 3 个顶点构成。实际上还可以显式存储边的集合E，或者使用更加工程化的数据结构去编码一个面的旁边是谁，一个边的对面是哪条边，这些邻接关系会决定后续能否进行高效编辑与几何处理。

网格表示的本质是分片线性近似 —— 每个三角形都是一个平面片，曲面是由大量平面片拼出来的，因此如果想要更加精细表示曲率的细节，就需要增加三角形的数量，表面几何（法向、曲率、边界）都可以从三角形的局部结构直接计算或近似得到。

网格相对于点云而言，几何处理更加友好，因为有F（连通性），因此可以用明确的拓扑操作去改变分辨率与质量，而不是多采点 / 少采点，由此可以定义网格上的三种操作：

+ 上采样：细分的典型做法是将每个三角形拆得更小（例如每条边取中点，将一个三角形分成 4 个），然后用插值 / 平滑规则更新顶点的位置，使得新网格在视觉上更加接近光滑曲面。上采样不仅是加面数，其通常还会隐藏一个低通平滑，因此会让表面更圆润，更连续。

![网格上采样](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2Ff0a37c8468e0f676314e8bfde7a92ae943a4f601-2056x1244.png&w=3840&q=75)

- 下采样：简化的目标不是随便删除三角形，而是让删掉很多面之后的形状仍然保持原来的，实践中经典的策略包括 edge collapse（将一条边的端点合并为一个点，从而消除若干三角形），或者用某种误差度量来决定先删除哪条边最不影响形状。可以将其简化为一个优化问题：在面数下降的情况下，最小化形状偏差与外观偏差。

![网格下采样](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2Ff4de6489cf13c498a0a040b12a3c1944be9517dc-2098x1250.png&w=3840&q=75)

- 网格正则化：正则化的目的是改善三角形的分布，例如需要避免极“瘦长”的三角形（这会让数值不稳定、法向噪声大、仿真/学习容易出问题），让三角形的大小更加均匀，或者让高曲率区域更密、平坦区域更稀。通常是通过局部重连、顶点平滑、重网格化等手段，使网格更加适合渲染和计算。

![网格正则化](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2Ff6f0ce261d0786441bb288f55a9c3ef31c694f70-2004x1248.png&w=3840&q=75)

Mesh 的优势来自连通性，但是代价必须是其必须维护拓扑一致性与几何合法性，否则就会出现一条边被多个面共享、局部邻域不像是一个盘，导致算法失效的非流形问题，与三角片相互穿插、使得内外的定义混淆的自交问题，以及不封闭问题。

**Parametric Representation**

点云和 Mesh 都是在 3D 中直接离散表面，而参数化表面则是一个更加规整的参数空间中定义曲面，再将其映射到 3D，这天然带来光滑性与可微结构。

假设有一个映射：

$f:X \rightarrow Y$

当要表示 3D 空间中的一张曲面时，最常见的设定是：

$X\subset\mathbb{R}^2,Y=\mathbb{R}^3,$

即用二维的参数去生成三维的点：

$\mathbf{x}(u,v)=f(u,v)=(x(u,v),y(u,v),z(u,v))$

曲面是一个 2D 流形嵌入到 3D 中，所以用两个自由度的参数去铺开它是合理的，而且一旦有了

$f(u,v)$，曲面中的很多几何量都可以通过微分得到，例如切向量、法向量、面积元素等等。

![参数表示](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2F1e8474d8250b592336f43ce152014d39799e04d8-2404x1338.png&w=3840&q=75)

只要f足够光滑（至少一阶可微），就能够在每个参数点计算两条切向量：

$\mathbf{t}_{u}=\frac{\partial f}{\partial u}, \ \ \mathbf{t}_{v}=\frac{\partial f}{\partial v}$

法向量可以写成:

$\mathbf{n}(u,v)=\mathbf{t}_{u} \times \mathbf{t}_{v}$

这件事情在 Mesh 中也能够实现，但是在参数化曲面是连续函数直接给出的结构，而不是 Mesh 中离散近似的副产物。

工业界常用的曲线族主要有 Bézier 曲线、B-spline / NURBS 曲线与 Subdivision 曲线：

- 二维参数化 Bézier 曲面可以写成控制点网格$\mathbf{P}_{ij}$的加权和：

  $\mathbf{x}(u,v)=\sum_{i=0}^{n}\sum_{j=0}^{m} B_i^{n}(u)\,B_j^{m}(v)\,\mathbf{P}_{ij}$

  其中

  $B_i^{n}(u)$是 Bernstein 多项式。可以把它理解成 “一个二维的控制点棋盘”，

  $(u,v)$像是在棋盘上平滑地插值出一张曲面，因此天然光滑、也方便做局部编辑（改动某些控制点会在空间里产生可预测的形变）。

  ![Bézier 曲面](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2Ff1a621fc43b9ad0814a43655b6a242fc18ebb6c4-1996x1196.png&w=3840&q=75)

- Bézier 的一个弱点是控制点影响范围偏全局，而 B-spline / NURBS 通过分段基函数与结点向量（knot vector）增强了局部控制能力；NURBS 进一步用 “有理形式” 把圆、椭圆等二次曲线精确表示出来，所以它是 CAD 系统里非常主流的曲面表示。

- 细分曲面从一个粗的控制网格出发，反复执行细分规则（例如 Loop、Catmull–Clark 等），得到越来越密的网格；在迭代极限下，这个过程对应一张连续曲面。它将网格的可编辑性与曲面的光滑性结合在一起，使得依然可以像编辑网格那样动控制顶点，但最终得到的是一张更光顺的曲面，而不是满是折线感的多面体。

![细分曲线/面](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2F48f408708d0778e742d7d982183d813095cf4e76-2208x1374.png&w=3840&q=75)

- 以上几种都是 3D 图像的显式表示，这些方法都直接定义了物体表面的几何元素，其优势在于易于获取和采样，但是对拓扑结构和内部状态的描述能力较弱，例如难以直接回答某点是在内还是在外：

![显式表示的难点在于难以区分内外](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2F57227ae9f2e31f7c67d9900f72120592a5852116-2456x1420.png&w=3840&q=75)

#### 隐式表示

最基本的隐式表示的定义是

$\mathcal{S}=\{x \in \mathbb{R}^3 | f(x)=0\}$

其中

$f:\mathbb{R}^3 \rightarrow \mathbb{R}$

是一个标量场，整个空间都被$f(x)$赋予了一个值，而表面只是其中的一条 “等高线 / 等值面”。为了让这个表示在实体层面有意义，通常会规定符号：

- $f(\mathbf{x})<0$：在物体内部。
- $f(\mathbf{x})>0$：在物体外部。

这样网络就变成了一个常数时间的符号判断，不需要 Mesh 的封闭性，也不需要复杂的射线交点计数，只需要看$f(\mathbf{x})$的正负即可。

**CSG:用布尔运算拼形状**

CSG 的核心是如果有两个实体A和B，其各自对应的隐式函数为$f_{A}$，$f_{B}$，那么可以通过函数级的组合得到并集 / 交集 / 差集。

一个常见且直观的构造是基于符号场的 min/max：并集$f_{A\cup B}(\mathbf{x}) = \min(f_A(\mathbf{x}),\,f_B(\mathbf{x}))$，交集$f_{A\cap B}(\mathbf{x}) = \max(f_A(\mathbf{x}),\,f_B(\mathbf{x}))$，以及差集（将B从A中挖掉）：$f_{A\setminus B}(\mathbf{x}) = \max(f_A(\mathbf{x}),\,-f_B(\mathbf{x}))$。在隐式表示中，布尔运算就只是一行公式，而在 Mesh 中做布尔运算则往往需要处理复杂的面片相交与拓扑修补。

![CSG](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2Fa8eb140db82c98a221f7d9d52a61d0f2f2dfbc53-2456x1364.png&w=3840&q=75)

**距离函数**

隐式函数中最常用的并且最几何友好的是距离函数，尤其是带符号距离函数 SDF。设$\partial \Omega$是物体表面，SDF 的定义为：

$f(\mathbf{x})= \begin{cases} -\mathrm{dist}(\mathbf{x},\partial\Omega), & \mathbf{x}\in \Omega \\ +\mathrm{dist}(\mathbf{x},\partial\Omega), & \mathbf{x}\notin \Omega \end{cases}$

$f(\mathbf{x})$不再只是一个 “任意的零集合函数”，而是一个有度量意义的场，数值大小直接表明离表面有多远，符号表明在内还是在外。

![距离函数](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2F87e8981f2693c09c99009bad2cd1093133a5ee42-2156x1400.png&w=3840&q=75)

**Level Set Methods**

当把形状表示为

$f(\mathbf{x},t)=0$的水平集时，形状随时间的变化就等价于场的演化；一个经典写法是：

$\frac{\partial f}{\partial t} + \mathbf{v}\cdot \nabla f = 0$

其中$\mathbf{v}$是某种速度场（可以依赖曲率、外力或数据项）。当两个部分靠近并 “融合” 时，零水平集会自然地合并；当形状被切割时，零水平集也会自然分裂。

![水平集](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2F3d20fed48e4eb19ef79ed92d58993472add7f031-2456x1276.png&w=3840&q=75)

想象一张 2D 地形图，地图上的每一条“等高线”就是一个 2D 水平集。在 3D 视觉中，将这一概念升维，物体表面就是 3D 空间中某个物理量（如距离、密度）相等的那些点组成的面。

**Voxels**

令一个 bounding box 被划分为$R \times R \times R$的规则网络，每个格子对应一个体素单元$\mathcal{C}_{ijk}$，体素表示通常存储两类信息之一：

- 占据网格$o_{ijk} \in\{0,1\}$，其中$o_{ijk}=1$表示该体素被物体占据，0表示空，这样能够将一个实体的体积离散成三维二值图像。
- 标量场采样$s_{ijk}=f(\mathbf{x}_{ijk})\in \mathbb{R}$，其中$\mathbf{x}_{ijk}$是体素中心点或格点位置，f可以是隐式函数，例如 SDF，这类体素更像是体数据，在之后的等值面提取中也更加自然。

在深度学习中，体素数据通常会被打包成张量：$\mathbf{S}\in\mathbb{R}^{R\times R\times R\times C}$其中C是通道数。

![体素](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2F052d049f5fab9cfee678e6e8ef749750b95b2a00-2368x1158.png&w=3840&q=75)

体素完美契合了卷积神经网络的平移不变性和局部性，但是其存储和计算需求的时间和空间复杂度都来到了$O(N^3)$，并且在一个$N^3$的实心网格中，占据物体表面的体素数量仅仅约为$O(N^2)$，绝大多数体素是空的，即其具有空间稀疏性。

至此，3D 几何表示的方法就主要有以上几类：

![3D形状表示方法](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2Ff4797ef7013272b4f4e984a45ff61e0cc18480c7-2370x1370.png&w=3840&q=75)

### 3D视觉任务

主要包括判别式任务与生成式任务。



- 判别式任务主要是从 3D 表示中读出语义，输入是某种 3D 表示$\mathcal{G}$（点云 / 网格 / 体素 / 多视角图像），输出是理解层面的变量。这类任务主要包括分类、检索 / 度量学习、3D 语义分割、姿态对齐、场景理解等。
- 生成式任务主要是往 3D 空间中写入几何。输入通常是某种条件（类别、文本、图像、部分观测），输出是一个 3D 对象或场景。这类任务主要包括无条件生成、条件生成、补全 / 重建以及新视角合成。

![3D视觉任务](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2F84fa32aecf79f7feee73e35d750b75b50498b5a1-1880x986.png&w=3840&q=75)

### 3D深度学习方法

#### Multi-View CNN

3D 原生表示（点云 / 体素 / 网格）要么不规则，要么计算爆炸，而 2D CNN 已经非常强并且工程成熟，Multi-View CNN 的思路就是将 3D 物体从多个角度渲染成一组 2D 图像，将问题转换成对一组图片进行分类 / 检索。

给定一个 3D 图像$\mathcal{G}$，先选取K个相机视角$\{\pi_{k}\}^K_{k=1}$，通过渲染算子$R(\cdot)$得到多视图图像集合：

$I_{k}=R(\mathcal{G};\pi_{k}),k=1,\dots,K$

于是一个 3D 样本就被转写为一个 2D 图像集合：

$\mathcal{I}=\{I_1,\dots,I_{K}\}$

对于每张视图图像$I_{k}$，使用共享权重的 2D CNN 提取特征：

$\mathbf{h}_{k}=\phi(I_{k}),\phi:\mathbb{R}^{H\times W\times 3}\rightarrow\mathbb{R}^{d}$

而后将其聚合为一个全局向量$\mathbf{z}$，最经典的做法是对称聚合，以保证置换不变性：

$\mathbf{z}=\max_{k=1\dots K} \mathbf{h}_{k}(逐维取最大)$

$\mathbf{z}=\frac{1}{K}\sum^{K}_{k=1}\mathbf{h}_{k}$

最后接上输出头，完成对应的分类或检索任务。

![Multi-View CNN](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2Fe2b502d061232fdd959611379f13c1769feea7d0-2280x834.png&w=3840&q=75)

这种方式直接复用了 ImageNet 预训练，使得 2D CNN 的特征迁移非常成熟，而 3D 数据集往往较小，MVCNN 可以使用 2D 的预训练初始化，降低了 3D 学习的样本复杂度。但是仍然存在几何信息丢失、依赖于视角采样、以及难以端到端对齐真实数据分布的问题。

#### 3D-GANs

将 GAN 架构迁移至 3D 体素，借助 3D 卷积与反卷积构建生成判别网络，从真实形状分布中学习合理 3D 体素结构。

![3D-GANs](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2F48bfb03aa96a06b52beead3e962b8b53b565a70b-2364x1362.png&w=3840&q=75)

#### Visual Object Networks（VON）

把生成拆解为形状、纹理、视角三个潜变量，将 3D 结果渲染投影为 2D 图像做判别约束，间接学习合规 3D 几何与外观。

![VON](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2F9e9f8b2b8fc638d696f23b26bd3b1abbe5cc9fd9-2590x1086.png&w=3840&q=75)

#### Octave Tree Representations

八叉树递归划分 3D 空间，仅在物体表面附近细分，大幅降低空空间存储与计算；天然具备多尺度特性，适配编解码网络，难点是稀疏结构下的卷积邻域定义。

![Octave Tree Representations](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2F99e45ff4a1c060dbf4968967ea477ca14c41c365-1888x984.png&w=3840&q=75)

![Octree](https://asyncdontbeblue.top/_next/image?url=https%3A%2F%2Fcdn.sanity.io%2Fimages%2Farld2ftq%2Fproduction%2F9f10eff6373a66043be65fa74abb6137d92781ec-2428x1270.png&w=3840&q=75)

#### PointNet

专为无序点云设计，核心为逐点共享 MLP + 对称池化，满足置换不变性；仅建模全局特征，缺乏局部结构关联。

改进方案采用 FPS 采样、邻域分组、局部 PointNet 搭建多尺度特征；点云生成常用 Chamfer 距离、EMD 距离做损失约束。

#### AtlasNet

将 3D 表面拆解为多块 2D 参数 Patch 映射拼接，自带几何连续性，生成曲面平滑；存在 Patch 裂缝、重叠、参数化畸变等问题，训练常用 Chamfer 距离监督。

#### Deep Implicit Functions

用神经网络参数化隐式场，支持 Occupancy 占用概率、SDF 符号距离场两种建模方式；通过空间点采样做损失训练，附加 Eikonal 正则约束梯度；推理用等值面提取网格，兼容表面渲染与体渲染。

#### NeRF

以连续 MLP 函数建模空间位置、视线方向与体密度、颜色的映射关系；依托相机射线采样与可微体渲染，仅用多视角 2D 图像即可训练 3D 场，成像精度高，但推理速度缓慢。

#### 3DGS

摒弃 NeRF 的 MLP 隐式场，以可学习 3D 高斯基元表征场景，包含位置、协方差、不透明度、球谐颜色等参数；投影至图像生成 2D 椭圆斑点，按深度叠加合成画面，稀疏计算、推理速度远超 NeRF。
