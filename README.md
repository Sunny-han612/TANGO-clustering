# TANGO 聚类复现与未知簇数估计

独立实现 [Ma、Long 和 Meng 的 TANGO 算法（ICML 2025）](https://proceedings.mlr.press/v267/ma25n.html)，并比较三种估计簇数的规则。Gap 在子簇图上选取归一化拉普拉斯矩阵的最大候选谱间隙。Gap4 仅在估计时对相似度逐元素取四次幂。Connected 在添加微小扰动前检查图的连通性，图断开时直接按连通分量分组，连通时使用 Gap。候选范围假定至少有两个类别，单中心时例外。

## 运行方法

使用 Python 3.10 或 3.11。在仓库根目录执行以下命令。首次安装依赖与下载数据需要联网。数据来自[作者仓库的固定版本](https://github.com/SWJTU-ML/TANGO_code/tree/8ce4d380293b29853f4e4cbb13679e8e1f6722aa/Datasets)，下载脚本仅把八份输入保存到本地 data 目录并检查 SHA-256。已有相同文件会跳过，内容不符会停止。请遵守上游的使用条件。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python fetch_data.py
python run.py --quick --out demo
python run.py --out rerun
python code/verify.py --out rerun
```

快速示例仅运行 DS1。完整实验包括八组数据的主对照、近邻参数扫描、坐标扰动、heartEW 排查和正多边形点群实验。请给每次运行指定新的输出目录。完整流程把逐次指标、预测、汇总和插图写入该目录。原作者代码对照为可选项，按[指定版本](https://github.com/SWJTU-ML/TANGO_code/tree/8ce4d380293b29853f4e4cbb13679e8e1f6722aa)另行准备含 TANGO.py 的目录，运行 python run.py --out comparison --author /path/to/TANGO_code。

## 代码与实验边界

- code/tango.py 实现共享近邻、典型性传播、最大瓶颈路径、谱聚类及簇数选择。
- code/experiment.py 负责数据读取和评分，code/control.py 生成可控点群。code/heart_check.py 检验样本顺序和精度的影响。
- code/analysis_tables.py、code/figures.py 和 code/verify.py 汇总、绘图和核验结果。code/check_author.py 负责可选对照。
- k 表示近邻数，K 表示类别数。Known 与 KMeans 使用真实类别数。自动方法选取 K 时不读标签，主实验沿用论文给出的近邻参数。DS3 的噪声点参与聚类，评分时剔除。
- 主实验的八张子簇图均连通，Connected 的独立作用通过受控模拟点群检验。对分离清楚的点群有效的规则，不能直接推及高度重叠的数据。谱间隙的背景可参阅 [von Luxburg (2007), §8.3](https://doi.org/10.1007/s11222-007-9033-z)。

本仓库仅包含课程实验代码、依赖和使用说明。未包含上游数据或作者实现。不同版本和并列近邻的处理可能影响复现结果。
