# Neural Network

## DataSet
[MNIST](https://www.kaggle.com/datasets/hojjatk/mnist-dataset)

## 草稿
### 原始数据的读取

图片数据是一个二进制文件：
- magic number: 前面4个字节表示文件类型；
- num: 第5-8个字节是数据集的个数
- rows: 第9-12个字节是行数
- cols: 第13-16个字节是列数。
接下来就是每rows*cols=784个字节表示一张图片，一共num张图片。

标签数据是一个二进制文件：
- 前面4个字节是magic number，表示文件类型；
- 第5-8个字节是数据集的个数。
接下来就是num个字节表示每张图片的标签。

使用numpy库读取后转化为numpy数据，并且归一化到`[0,1]`，得到每一张手写数字图片灰度值的一个一维向量。

### 神经网络的搭建

#### （1）结构设计：

- 输入层：一层，用于输入手写数字图片的灰度值，每一个值均落在`[0,1]`之间；
- 隐藏层：两层，每层128个神经元，使用ReLU作为激活函数；
- 输出层：一层，10个神经元。

#### （2）初始化：

**权重矩阵**

$W$ 是一个784行，128列的矩阵，使用He Initialization，即
    $$
        W_{ij} \sim \mathcal{N}\left(0, \sqrt{\frac{2}{n_{\text{in}}(1+\alpha^2)}}\right)
        \\\alpha = 0.01
    $$

**偏置**

$b$ 是一个1行，128列的矩阵，初始化为全0。

#### （3）前向传播：
    
每两层之间都进行以下操作：
1. 进行一次矩阵乘法计算
    $$
        y_i = W_i x_i + b_i
    $$
2. 使用leaky ReLu进行激活: 
    $$
        y = f (x)\\
        f(x) =
        \begin{cases}
        x, & x > 0 \\\\
        0.01x, & x \le 0
        \end{cases}
    $$
因此一次前向传播，会进行三次矩阵乘法，两次Leaky ReLu激活，一次Softmax激活。

#### （4）损失函数
交叉熵
$$
    L=-\sum_{i=1}^{K} y_i\log \hat{y}_i
$$

#### （5）反向传播


#### （6）更新参数









