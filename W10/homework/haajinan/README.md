# W10 向量与矩阵作业

- **组号**：第三组

## 研讨课一：向量运算工作坊

### 一个易错点

最容易翻车的一处：`cosine_similarity` 只写了内积、忘掉分母 `‖u‖·‖v‖`，相似度就会大于 1（Alice 与 Dave 会算出 46 而不是 1）；同一类错误是把欧氏距离写成 `abs(u-v).sum()`，那算的是曼哈顿距离。

### 报错记录

本机排查时真实踩到过一次，traceback 最后一行：

```text
ModuleNotFoundError: No module named 'numpy'
```

原因：机器上有不止一个 Python，终端里默认的 `python`（3.13.14）没装 numpy，而装了 numpy/matplotlib 的是另一个解释器（3.14.7）——`pip` 和 `python` 不是一家，装在哪都白装。

对齐办法：

1. 先看清是谁在跑：`python -c "import sys; print(sys.executable)"` 与 `python -m pip -V` 打印的解释器路径必须是同一套；
2. 装包一律写 `python -m pip install numpy matplotlib`（用「当前这个 python」自己的 pip），不写裸 `pip install`；
3. IDE 里 `Ctrl+Shift+P` → Python: Select Interpreter，选到装包的那个环境；命令行则直接指定该解释器运行；
4. 复核：`python -c "import numpy, matplotlib; print(numpy.__version__, matplotlib.__version__)"` 能打印版本即可。

对齐后两个脚本均退出码 0，无其他报错。

---

## 研讨课二：矩阵变换项目


### 项目选择说明

选 **A**：把「矩阵是作用在点集上的变换算子」这条几何直觉补上——转置、左乘、复合顺序都能用 4 个顶点手算核对，错了立刻看得见。

### 矩阵思维反思

四个点若逐个手写 `x' = 2x - 0y`、`y' = 0x + 2y` 是八行赋值，抄错一个符号图形就变形；而 `(S @ R) @ points.T` 一行就把复合变换作用于全部点，且「先旋转后缩放」这个顺序直接体现在 `S @ R` 从右往左的写法里，不用额外注释。更好用的是拓展那一步：把「平移回原点 → 旋转 → 平移回去」三个几何动作原样连乘成 `T(c) @ R₃ @ T(-c)`，几何动作和矩阵乘法一一对应，这比背公式更能让我看懂矩阵到底在做什么——矩阵思维不是把循环写短，而是换一种能直接写出「动作序列」的语言。

