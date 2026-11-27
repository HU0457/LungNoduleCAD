# 察微于影，分层于实——LungNoduleCAD 胸部 CT 肺结节检测与良恶性分类系统

<p align="center">
  <strong>简体中文</strong> | <a href="./README_EN.md">English</a>
</p>

<p align="center">
  <a href="#-初学者快速上手版"><img src="https://img.shields.io/badge/阅读路径-初学者快速上手版-146C2E?style=flat-square" alt="初学者版"></a>
  <a href="#-专业技术与复现版"><img src="https://img.shields.io/badge/阅读路径-专业技术与复现版-0B57D0?style=flat-square" alt="专业版"></a>
  <a href="#2-公开数据集获取与目录组织规范"><img src="https://img.shields.io/badge/Datasets-Kaggle_%2B_LIDC--IDRI-6E56CF?style=flat-square" alt="Datasets"></a>
  <img src="https://img.shields.io/badge/PyTorch-2.1+-EE4C2C?style=flat-square" alt="PyTorch">
  <img src="https://img.shields.io/badge/Web_Inference-Pure_Local_JS-00639B?style=flat-square" alt="Web Inference">
  <img src="https://img.shields.io/badge/License-MIT-444746?style=flat-square" alt="MIT License">
</p>

> **阅读导航**
> - **初学者 / 快速体验**：希望先弄清系统做什么，并在 **1 分钟内零代码跑通可视化推理**，请直接阅读 [初学者快速上手版](#-初学者快速上手版)。
> - **科研与工程复现**：关注**两阶段解耦架构、公开数据集下载链接、pHash 防数据泄漏审计、三维消融实验、温度缩放概率校准与跨平台核验**，请直接跳转 [专业技术与复现版](#-专业技术与复现版)。
> - **English Documentation**: Please read **[README_EN.md](./README_EN.md)**.

![LungNoduleCAD 系统总体架构](outputs/figures/fig1_system_architecture.png)

---

## 🌱 初学者快速上手版

### 1. 这个系统解决什么问题？

在胸部 CT 肺结节筛查中，人工逐层阅片不仅耗时，而且容易受到视觉疲劳与主观经验的影响。为了把这一过程拆解得更清晰、可控，本系统采用“**先定位病灶，再评估风险**”的两阶段思路，构建了一条从原始 CT 图像到风险分级建议的完整链路：

1. **阶段一：找结节（CADe，计算机辅助检测）**——输入一张 2D 胸部 CT 切片，模型先判断切片中是否存在疑似肺结节，再通过分割网络勾勒结节轮廓，并叠加类激活热力图（CAM），直观标出模型重点关注的解剖区域。
2. **阶段二：判风险（CADx，计算机辅助诊断）**——针对提取出的 3D 结节体素区域，融合三维影像表征与形态学特征，输出经概率校准后的良恶性风险指数，并映射为对应的 [ACR Lung-RADS](https://www.acr.org/Clinical-Resources/Clinical-Tools-and-Reference/Reporting-and-Data-Systems/Lung-RADS) 临床随访参考建议。

仓库中已经附带**全部训练完成的模型权重**以及一个**单文件网页版推理应用**，无需从零配置复杂环境，下载后即可直接体验。

### 2. 零代码快速体验：1 分钟浏览器本地推理

如果你只想先看实际效果，不需要安装 Python，也不需要独立显卡：

1. 下载或克隆本仓库到本地。
2. 用 Chrome / Edge / Safari 直接双击打开 `web/lungnodulecad_ct_v2.0.html`（或根目录 `index.html`）。
3. 页面已内嵌由 PyTorch 权重折叠导出的 2D 卷积网络参数与 3 例示范胸部 CT 切片：
   - **示范病例浏览**：点击顶部病例按钮，即可实时查看结节存在概率、CAM 热力图、峰值定位框及 Lung-RADS 风险建议；
   - **本地 CT 图像推理**：点击 **“上传本地 CT 图像推理”**，选择任意本地 PNG/JPG 胸部 CT 切片，浏览器将在本地直接完成前向计算（耗时约 50–120 ms，图像不会上传至任何外部服务器）；
   - **交互与报告导出**：支持中英文界面切换、浅色/暗色模式切换、临床评估看板动态阈值调优，以及一键导出 `.TXT`、`.MD` 与可视化 `.PNG` 报告。

> 提示：仓库根目录已配置自动跳转页 `index.html`。将本仓库推送至 GitHub 后，在 `Settings -> Pages` 中开启 GitHub Pages（选择 `main` 分支根目录），即可直接通过站点首页在线访问浏览器推理应用。

### 3. 本地 Python 环境校验与单张切片推理

如果你希望在本地调用完整的 PyTorch `.pt` 权重，同时输出**结节存在概率、ResUNet2D 分割轮廓与 Grad-CAM 热力图**：

**第一步：安装运行依赖并一键自检**（推荐 Python 3.9–3.12，无需提前下载数据集）
```bash
pip install -r requirements.txt
python3 scripts/check_env.py
```
`check_env.py` 会自动核查所有依赖库、GPU/CPU 运行状态以及 4 份预训练权重的完整性，并执行一次快速前向推理烟雾测试。

**第二步：执行单张 CT 切片推理**
```bash
python3 scripts/infer_ct_slice.py --image path/to/your_ct_slice.png --out outputs/my_infer_vis.png
```
也可以通过命令行统一入口执行：
```bash
python3 main.py --mode infer --image path/to/your_ct_slice.png --out outputs/my_infer_vis.png
```

运行完成后，终端会输出包含结节概率、分割像素面积、等效直径与 Lung-RADS 分级的 JSON 结果，并在 `outputs/my_infer_vis.png` 保存叠加了热力图与分割边界的可视化对比图。

### 4. 核心概念速查（面向初学者）

| 核心术语 | 通俗解释 |
| :--- | :--- |
| **CADe / CADx** | CADe 侧重“找得到”（病灶检测与定位），CADx 侧重“判得准”（良恶性风险分层）。两阶段解耦后，各自专注最擅长的任务，也便于独立排查误差。 |
| **pHash 防数据泄漏** | 同一位患者的胸部 CT 包含数十张高度相似的相邻切片。如果直接随机切分训练集和测试集，模型相当于“提前见过相似考题”，指标会虚高。通过感知哈希（pHash）先把相似切片聚为同一近似患者簇，再按簇切分，评估结果才更接近真实泛化水平。 |
| **ROC-AUC / Dice** | ROC-AUC 衡量分类模型的整体区分能力（越接近 1 越好）；Dice 系数衡量分割掩码与真实标注的空间重叠度（范围 0–1，越高越贴合）。 |
| **Grad-CAM 热力图** | 用来打破深度学习“黑盒”的可视化方法，将对模型决策贡献最大的区域以暖色高亮呈现，便于核查模型是否真正聚焦于病灶本身而非背景伪影。 |
| **温度缩放（Temperature Scaling）** | 深度网络输出的原始概率往往偏极端，引入单一标量温度参数 $T$ 对 Logit 进行缩放校准，可在不改变分类排序的前提下，使预测概率更贴合真实风险分布。 |
| **ACR Lung-RADS** | [美国放射学会（ACR）](https://www.acr.org/Clinical-Resources/Clinical-Tools-and-Reference/Reporting-and-Data-Systems/Lung-RADS) 发布的肺结节影像报告与数据系统，用于将检出结果转化为标准化的风险分级与随访周期建议。 |

---

## 🔬 专业技术与复现版

### 1. 系统总体架构与设计思路

在肺结节智能辅助诊断领域，单一公开数据集往往难以同时满足“高分辨率二维分割标注”与“患者级三维良恶性病理标签”两项要求；同时，缺乏患者标识（Patient ID）的 2D 切片集若直接采用随机划分，极易引入严重的跨集数据泄漏。

针对上述问题，本系统遵循“**低耦合、高内聚、可复现**”的工程设计原则，构建了**“两阶段解耦 + 双公开数据集协同”**的全链路框架，核心逻辑分为三个层次：

1. **阶段一（CADe — 2D 结节检测、分割与防泄漏审计）**：面向 Kaggle 公开肺结节数据集（[`ucimachinelearning/lung-nodule-dataset`](https://www.kaggle.com/datasets/ucimachinelearning/lung-nodule-dataset)，共 30,572 张 256×256 PNG，包含 20,432 张分类切片与 5,070 组分割图像/掩码）。针对该数据集缺失显式 Patient ID 的固有局限，设计了基于 **64-bit DCT 感知哈希（pHash）与汉明距离并查集聚类（阈值 $\le 8$）** 的防泄漏审计流程；在 2,000 张抽样审计中检出 **713 对完全重复**与 **8,791 对近重复**切片，并据此在近似患者簇级别执行分层划分。检测分支采用 `CompactSliceCNN`，分割分支采用基于 Dice + BCE 联合损失的 `ResUNet2D`。
2. **阶段二（CADx — 3D 良恶性风险分层与概率校准）**：面向源自 [TCIA LIDC-IDRI](https://www.cancerimagingarchive.net/collection/lidc-idri/) 影像队列的 [MedMNIST v2 `NoduleMNIST3D`](https://medmnist.com/) 数据集（$N=1,633$，严格遵循官方患者级互斥划分：训练集 1,158 / 验证集 165 / 测试集 310）。系统横向对比了 2D 中心切片基线（Model A）、纯 3D ResNet（Model B）与 3D ResNet + 6 维形态学特征 MLP 融合网络（Model C），并引入验证集拟合的**温度缩放校准（$T = 0.7527$）**，结合期望校准误差（ECE）、Brier Score 与临床决策曲线分析（DCA）综合验证模型的临床净获益。
3. **端侧零后端推理部署（WebApp）**：为打通算法研发到轻量化演示的“最后一公里”，通过数学等价变换将 `CompactSliceCNN` 中 `BatchNorm2d` 的均值、方差及仿射参数精确折叠至 `Conv2d` 权重，并以 IEEE-754 FP16 Base64 形式内嵌至单文件 HTML 中。浏览器端基于纯 `Float32Array` 执行 4 层卷积前向传播与 CAM 热力图计算，经校验与原始 PyTorch 输出 Logit 的最大绝对误差仅为 `0.0037`，实现了零服务端依赖、高隐私保护的本地实时推理。

### 2. 公开数据集获取与目录组织规范

受文件体积与数据分发协议限制，原始公开数据集未随仓库打包。若需从零复现数据审计与双阶段训练，请通过以下官方渠道获取对应数据集：

| 数据集名称 | 使用阶段 | 样本规模与标注形式 | 官方获取与参考链接 | 本地目标路径 |
| :--- | :--- | :--- | :--- | :--- |
| **Kaggle Lung Nodule Dataset** | 阶段一（CADe） | 30,572 张 256×256 PNG（20,432 分类 + 5,070 组分割） | [Kaggle 官方页面](https://www.kaggle.com/datasets/ucimachinelearning/lung-nodule-dataset) | `data/kaggle_lung_nodule/` |
| **MedMNIST v2 (`NoduleMNIST3D`)** | 阶段二（CADx） | 1,633 例 28×28×28 3D 结节体素（患者级划分 1,158 / 165 / 310） | [MedMNIST 官网](https://medmnist.com/) · [Zenodo 官方下载](https://zenodo.org/records/10519652) · [GitHub 仓库](https://github.com/MedMNIST/MedMNIST) | `data/lidc_idri/nodulemnist3d.npz` |
| **TCIA LIDC-IDRI（原始队列）** | 阶段二溯源 / 扩展 | 1,018 例胸部 CT 原始 DICOM 与四位放射科医师 XML 标注 | [TCIA LIDC-IDRI 官方集合](https://www.cancerimagingarchive.net/collection/lidc-idri/) | 可选（用于原始 DICOM 重采样扩展） |
| **LUNA16 Challenge（延伸基准）** | 文献基准对照 | 888 例 LIDC-IDRI 精选薄层 CT 与 FROC 检出基准 | [LUNA16 官方挑战赛](https://luna16.grand-challenge.org/) · [Zenodo 数据页](https://luna16.grand-challenge.org/Download/) | 参考基准（无需强制下载） |

> **快捷下载 `NoduleMNIST3D`**：除直接在 [Zenodo](https://zenodo.org/records/10519652) 下载 `nodulemnist3d.npz` 外，也可通过官方 Python 包自动拉取：
> ```bash
> pip install medmnist
> python3 -c "from medmnist import NoduleMNIST3D; NoduleMNIST3D(split='train', download=True, root='./data/lidc_idri')"
> ```

推荐的本地 `data/` 目录组织结构（已配置在 `.gitignore` 中，不会被误提交至 Git）：
```text
data/
├── kaggle_lung_nodule/
│   ├── Lung_CT_Class_Dataset/    # 阶段一 2D 分类切片（Healthy / Lung_Nodule）
│   └── Lung_Nodule_Dataset/      # 阶段一 2D 分割图像与掩码
└── lidc_idri/
    └── nodulemnist3d.npz         # 阶段二 3D 结节体素与良恶性标签
```

### 3. 预训练模型权重清单（`outputs/checkpoints/`）

仓库内已完整附带经实验训练与校验的预训练权重，支持开箱即用与二次微调：

| 权重文件名 | 网络架构 | 精确参数量 / 张量数 | 文件体积 | 核心测试指标 |
| :--- | :--- | :--- | :--- | :--- |
| `stage1_cls2d_kaggle.pt` | CompactSliceCNN (`1→16→32→64→128`) | 98,005 / 26 张量 | 391.8 KB | 防泄漏 Acc 93.88%，AUC 0.9987 |
| `stage1_cls2d_web_weights.json` | BN 折叠纯 Conv2d×4（FP16 Base64） | 97,281 折叠参数 / 4 层 | 295.3 KB | 与 PyTorch 输出最大绝对误差 0.0037 |
| `stage1_resunet2d_kaggle.pt` | ResUNet2D (`base_ch=16`, Dice+BCE) | 506,806 / 134 张量 | 2,024.5 KB | 中位 Dice 0.5493，最高 0.879（$N=120$） |
| `stage2_cadx3d_lidc.pt` | 3D ResNet + 6D 形态 MLP + $T=0.7527$ | 319,799 / 68 张量 | 1,271.5 KB | AUC 0.8618（纯 3D 0.8880），Spec +13.0% |

### 4. 核心实验结果与消融分析

#### 4.1 阶段一：Kaggle 2D 分类（随机切片划分 vs. pHash 防泄漏簇划分）

| 划分策略 | Accuracy | Balanced Acc | Sensitivity | Specificity | F1-Score | FNR（漏检率） | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 随机切片划分（存在泄漏） | 96.00% | 96.15% | 93.71% | 98.58% | 96.13% | 6.29% | 0.9956 |
| **pHash 近似患者簇划分** | **93.88%** | **94.92%** | **89.83%** | **100.00%** | **94.64%** | **10.17%** | **0.9987** |

> **结果归因**：剔除跨集近重复切片后，模型准确率由 96.00% 回归至 93.88%，而假阴性率（FNR）由 6.29% 升至 10.17%。这一对比证实，未做患者级隔离的随机划分会掩盖真实漏检风险，防泄漏审计是保证医学影像评估客观性的必要前提。

#### 4.2 阶段二：TCIA LIDC-IDRI 独立测试集（$N=310$，阈值 0.30）多模型消融与校准

| 模型配置 | ROC-AUC | Balanced Acc | Sensitivity | Specificity | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Model A：2D 中心切片基线 | 0.8877 | 76.38% | 92.19% | 60.57% | 0.1406 |
| Model B：纯 3D ResNet | **0.8880** | **78.65%** | 90.62% | **66.67%** | **0.1309** |
| Model C：3D 融合（校准前） | 0.8618 | 68.56% | **96.88%** | 40.24% | 0.1754 |
| Model C：3D 融合（温度缩放 $T=0.7527$） | 0.8618 | 72.72% | 92.19% | 53.25%（+13.0%） | 0.1707 |

> **分析要点**：一方面，纯 3D ResNet 相比 2D 中心切片基线在特异度（+6.1%）与 Brier Score 上均取得优势，体现了三维空间上下文对结节良恶性鉴别的增益；另一方面，对 3D 融合分支引入温度缩放后，在保持高灵敏度（92.19%）的同时将特异度提升了 13.0%，有效压缩了临床筛查中的假阳性负担。

<details>
<summary>展开查看关键 300 DPI 实验可视化结果与插图清单（<code>outputs/figures/</code>）</summary>

| 双阶段 Grad-CAM 可解释性验证 | 阶段二 ROC 曲线与临床决策曲线（DCA） |
| :---: | :---: |
| ![双阶段 Grad-CAM](outputs/figures/fig3_dual_stage_gradcam.png) | ![ROC 与 DCA](outputs/figures/fig5_roc_dca.png) |

| 64-bit pHash 防数据泄漏审计 | ResUNet2D 胸部 CT 肺结节分割定性对比 |
| :---: | :---: |
| ![pHash 防泄漏审计](outputs/figures/fig6_phash_anti_leakage.png) | ![ResUNet2D 分割对比](outputs/figures/fig7_stage1_segmentation_vis.png) |

其余附带高清插图：
- `fig1_system_architecture.png`：系统两阶段解耦与双数据集协同总体架构图
- `fig2_stage1_classification_benchmark.png`：阶段一随机划分、防泄漏划分与文献基准横向对比
- `fig4_calibration_brier.png`：阶段二温度缩放前后概率校准曲线与 Brier Score 对比

</details>

### 5. 目录结构与模块划分

项目采用 `snake_case` 分层模块化组织方式，实现数据审计、模型定义、临床指标评估、可解释性与端侧交互的清晰解耦：

```text
LungNoduleCAD/
├── README.md                                # 中文说明文档（主文档，含初学者版与专业版）
├── README_EN.md                             # English Documentation (Beginner + Technical Editions)
├── index.html                               # GitHub Pages 根目录自动跳转至端侧推理网页
├── LICENSE                                  # MIT 开源协议
├── .gitignore                               # Git 忽略规则（忽略本地原始数据集与临时缓存）
├── requirements.txt                         # Python 运行依赖清单
├── main.py                                  # 命令行统一调度入口
├── config/
│   └── default_config.yaml                  # 全局超参数、路径、CT 窗宽窗位、随机种子与阈值配置
├── web/
│   └── lungnodulecad_ct_v2.0.html           # 单文件双语本地推理 Web 应用（内嵌 FP16 权重）
├── src/
│   ├── utils/
│   │   ├── seed.py                          # 全局随机种子锁定（Python / NumPy / PyTorch / CUDA）
│   │   └── logger.py                        # 统一结构化日志输出
│   ├── data/
│   │   ├── audit_kaggle.py                  # Kaggle 数据审计与 64-bit pHash 防泄漏聚类
│   │   └── preprocess_ct.py                 # CT 肺窗/纵隔窗 HU 归一化、CLAHE 与 3D ROI 提取
│   ├── models/
│   │   ├── stage1_cade.py                   # 阶段一 ResUNet2D 分割 + 2D 分类器定义
│   │   └── stage2_cadx.py                   # 阶段二 3D ResNet 融合 + 温度缩放 + Lung-RADS 映射
│   ├── eval/
│   │   └── clinical_metrics.py              # ROC / Calibration / Brier / DCA 计算与高清绘图
│   └── explain/
│       └── gradcam.py                       # 2D / 3D Grad-CAM 梯度加权类激活映射模块
├── scripts/
│   ├── check_env.py                         # 环境依赖、预训练权重与推理链路一键自检脚本
│   ├── train_stage1_kaggle.py               # 阶段一 Kaggle 审计、分类与分割训练脚本
│   ├── train_stage2_lidc.py                 # 阶段二 TCIA LIDC-IDRI 消融训练与温度校准脚本
│   ├── infer_ct_slice.py                    # 加载 .pt 权重的本地单张 CT 切片推理脚本
│   └── verify_metrics.m                     # MATLAB 独立临床指标（AUC / Brier / DCA）交叉核验
└── outputs/
    ├── checkpoints/                         # 预训练模型权重（.pt 与 .json）
    ├── figures/                             # 300 DPI 高清实验插图
    ├── stage1_kaggle_metrics.json           # 阶段一实测结果汇总
    ├── stage2_lidc_metrics.json             # 阶段二消融与校准实测结果汇总
    └── stage2_test_predictions.csv          # 阶段二测试集逐例概率（供 MATLAB 独立核验）
```

### 6. 实验复现与跨平台交叉核验

1. **配置环境并自检**（实测环境：Python 3.11 + PyTorch 2.1+；若配备 NVIDIA GPU，建议安装对应 CUDA 版本 PyTorch，脚本将自动检测并启用加速）：
   ```bash
   pip install -r requirements.txt
   python3 scripts/check_env.py
   ```
2. **准备公开数据集**：按第 2 节链接下载 Kaggle 2D 与 MedMNIST v2 `NoduleMNIST3D` 数据集，放置于 `data/` 对应子目录。
3. **执行数据审计与双阶段训练**（全局随机种子默认固定为 `seed: 42`，由 `src/utils/seed.py` 统一锁定）：
   ```bash
   # 1. Kaggle pHash 防患者级泄漏审计
   python3 main.py --mode audit --config config/default_config.yaml

   # 2. 阶段一：2D 分类（随机 vs 防泄漏）与 ResUNet2D 分割训练
   python3 scripts/train_stage1_kaggle.py

   # 3. 阶段二：TCIA LIDC-IDRI 三模型消融与温度缩放校准
   python3 scripts/train_stage2_lidc.py
   ```
4. **MATLAB 独立临床指标交叉核验（可选，MATLAB R2021b+，无需额外工具箱）**：
   ```matlab
   cd scripts
   verify_metrics('../outputs/stage2_test_predictions.csv')
   ```

### 7. 关键配置参数说明（`config/default_config.yaml`）

| 配置路径 | 默认值 | 作用说明 |
| :--- | :--- | :--- |
| `project.seed` | `42` | 全局确定性随机种子（同步锁定 Python / NumPy / PyTorch） |
| `data.kaggle_root` | `./data/kaggle_lung_nodule` | Kaggle 公开数据集本地根目录 |
| `data.phash_hamming_threshold` | `8` | 64-bit pHash 近似患者簇聚类的汉明距离阈值 |
| `preprocess.lung_window_min_hu / max_hu` | `-1000 / 400` | 胸部 CT 肺窗截断区间（HU） |
| `stage1_cade.dice_weight / bce_weight` | `0.6 / 0.4` | 阶段一分割网络 Dice + BCE 联合损失权重 |
| `evaluation.risk_threshold` | `0.35` | 高敏感度临床风险决策阈值（可结合 DCA 净获益曲线调优） |

### 8. 局限性与后续优化方向

尽管本系统已完整打通“数据防泄漏审计—两阶段模型训练—可解释性验证—端侧本地推理”的全流程闭环，但仍存在以下可进一步完善的边界：
1. **端到端三维体数据直连**：当前浏览器端侧推理聚焦于阶段一 2D 切片快速初筛，后续可引入 WebAssembly / ONNX Runtime Web 支持 3D DICOM 序列的完整在端推理；
2. **全量高分辨率训练扩展**：可在本地多卡 GPU 环境下将 `scripts/train_stage1_kaggle.py` 中的输入分辨率由 128 扩展至 256 并启用全量 20,432 张切片训练（建议 30–50 epochs），以进一步提升小结节与磨玻璃结节（GGN）的分割精度；
3. **跨中心外部队列验证**：当前指标基于公开基准队列测得，若面向实际临床转化，仍需在多中心、不同 CT 机型重建核的外部前瞻性队列上进行域自适应与阈值再校准。

### 9. 常见问题排查（FAQ）

- **Matplotlib 绘图中文显示方框**：`src/eval/clinical_metrics.py` 会自动检索 `Noto Sans CJK` / `SimHei` / `Microsoft YaHei`。若在 Linux 环境下缺失中文字体，执行 `sudo apt-get install fonts-noto-cjk` 即可解决。
- **网页端如何实现无后端卷积推理**：系统在导出阶段将 `BatchNorm2d` 参数数学等价折叠入 `Conv2d` 卷积核，并在前端通过纯 `Float32Array` 逐层计算卷积、ReLU、全局平均池化与 CAM 激活图，无需 Python 服务进程即可运行。
- **没有独立 GPU 能否复现代码**：可以。`check_env.py`、单张切片推理（`infer_ct_slice.py`）、Kaggle pHash 审计以及阶段二 3D 模型训练均可在纯 CPU 环境下运行；仅阶段一全量 2D 分割训练建议在 GPU 上运行以缩短耗时。

### 10. 核心参考文献与引用

1. National Lung Screening Trial Research Team. *Reduced lung-cancer mortality with low-dose computed tomographic screening*. New England Journal of Medicine, 2011, 365(5): 395-409.
2. Armato S G, McLennan G, Bidaut L, et al. *The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI): a completed reference database of lung nodules on CT scans*. Medical Physics, 2011, 38(2): 915-931. ([TCIA LIDC-IDRI](https://www.cancerimagingarchive.net/collection/lidc-idri/))
3. Setio A A A, Traverso A, de Bel T, et al. *Validation, comparison, and combination of algorithms for automatic detection of pulmonary nodules in CT images: the LUNA16 challenge*. Medical Image Analysis, 2017, 42: 1-13. ([LUNA16 Challenge](https://luna16.grand-challenge.org/))
4. Yang J, Shi R, Wei D, et al. *MedMNIST v2: a large-scale lightweight benchmark for 2D and 3D biomedical image classification*. Scientific Data, 2023, 10(1): 41. ([MedMNIST](https://medmnist.com/))
5. Selvaraju R R, Cogswell M, Das A, et al. *Grad-CAM: visual explanations from deep networks via gradient-based localization*. IEEE ICCV, 2017: 618-626.
6. Christensen J, Prosper A E, Wu C C, et al. *ACR Lung-RADS v2022: assessment categories and management recommendations*. Journal of the American College of Radiology, 2024, 21(3): 473-488. ([ACR Lung-RADS](https://www.acr.org/Clinical-Resources/Clinical-Tools-and-Reference/Reporting-and-Data-Systems/Lung-RADS))

如果本项目对你的研究或工程实践有所帮助，可参考如下格式引用：

```bibtex
@misc{lungnodulecad2026,
  title  = {LungNoduleCAD: Two-Stage Decoupled Chest CT Pulmonary Nodule Detection and Malignancy Stratification},
  author = {LungNoduleCAD Contributors},
  year   = {2026},
  note   = {Open-source two-stage CADe/CADx pipeline with pHash anti-leakage auditing and in-browser edge inference}
}
```

---

> **开源协议与免责声明**：本项目基于 [MIT License](./LICENSE) 开源。仓库提供的所有代码、预训练模型权重及端侧网页推理工具仅用于医学影像算法研究与教学演示，**不可直接用于临床诊断或医疗决策**。
