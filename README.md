# StegoLab

本科毕业设计：基于 LSB 与 DCT 的图像信息隐藏及轻量级深度学习检测研究与实现。

项目包含 LSB、DCT 嵌入与提取、图像质量评价、Chi-square / RS 统计分析和轻量 CNN 检测。两阶段检测先区分载体与含密图像，再区分 LSB 与 DCT。

## 目录

`src/` 是核心实现，`scripts/` 包含实验与桌面 GUI 入口，`webapp/`、`cloud_backend/` 和 `miniprogram/` 分别提供 Web、后端及微信小程序相关实现。

`outputs/models/` 保存选取的模型产物，`outputs/tables/` 保存实验表格，`outputs/figures/deep_learning/` 保存相关图件。`论文终稿和答辩ppt留档/` 包含终稿、答辩 PPT 和系统程序归档说明。原始数据集、缓存及其他生成文件未纳入此副本。

部分论文处理脚本引用较早的格式终稿，本次未运行；归档说明中的绝对路径记录的是原环境。

## 环境与运行

需要 Python 3.10 或更高版本。建议创建并激活虚拟环境，然后在仓库根目录执行 `python -m pip install -e .` 安装项目及依赖。

桌面界面入口：`python scripts/stegolab_gui.py`。不同平台还需有可用的 Tk 环境；模型与数据路径请按本机实际位置检查配置。

后端和小程序的配置与运行说明分别见 [cloud_backend/README.md](cloud_backend/README.md) 和 [miniprogram/README.md](miniprogram/README.md)。小程序 AppID 使用占位值，需在本地配置；不要提交真实密钥或私有配置。

## 实验说明

训练或复现实验前需自行准备数据并检查脚本中的路径与参数。模型、依赖与各端运行环境的完整复现尚需在目标环境中验证；实验结果和适用范围以原始实验记录为准。
