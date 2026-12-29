# Scripts

这个目录用于放置“可直接运行”的实验脚本，而不是底层业务模块。

## 当前脚本分类

### 环境与数据

- `check_runtime.py`
  - 检查 Python 环境与关键依赖
- `prepare_color_dataset.py`
  - 生成当前主线使用的彩色公开图像子集

### 隐写实验

- `run_lsb_demo.py`
  - 单图 `LSB` 演示
- `run_lsb_batch.py`
  - 批量 `LSB` 实验
- `run_dct_demo.py`
  - 单图 `DCT` 演示
- `run_dct_batch.py`
  - 批量 `DCT` 实验

### 传统检测

- `run_chi_square_batch.py`
  - 批量 `Chi-square` 检测
- `run_rs_batch.py`
  - 批量 `RS` 检测

### 深度学习单任务检测

- `train_cnn_detector.py`
  - 训练二分类轻量 `CNN`
- `run_cnn_inference.py`
  - 用二分类模型做单图或目录推理
- `aggregate_cnn_runs.py`
  - 汇总多次训练结果

### 深度学习自动识别扩展

- `train_stego_presence_detector.py`
  - 训练阶段一 `cover / stego` 检测器
- `train_algorithm_classifier.py`
  - 训练直接三分类探索模型
- `evaluate_two_stage_auto_pipeline.py`
  - 评估“两阶段自动识别”组合流程
- `run_two_stage_auto_inference.py`
  - 对单图或目录执行两阶段自动识别与自动提取

### 图板、截图与 GUI

- `generate_deep_learning_figures.py`
  - 生成论文使用的数据图板、结果图板和自动提取示例图
- `capture_ai_gui_screenshot.py`
  - 自动抓取 AI 页 GUI 截图
- `stegolab_gui.py`
  - 图形化演示程序

### 论文导出

- `generate_paper_docx.py`
  - 根据章节 markdown、中英文摘要和元数据生成论文 `docx`

## 配套说明文档

- GUI 说明书：`../docs/notes/gui_manual.md`
- 深度学习手册：`../docs/notes/deep_learning_manual.md`
- 论文元数据：`../docs/paper/paper_metadata.json`
- 中英文摘要：`../docs/paper/abstract_zh.md`、`../docs/paper/abstract_en.md`

## 最常用的三条命令

### 1. 启动 GUI

```powershell
D:\Miniconda3\envs\pytorch_gpu\python.exe scripts\stegolab_gui.py
```

### 2. 运行两阶段自动识别

```powershell
D:\Miniconda3\envs\pytorch_gpu\python.exe scripts\run_two_stage_auto_inference.py `
  --presence-checkpoint outputs\models\cnn_cover_vs_stego_picsum_residual_lsb\best_model.pt `
  --family-checkpoint outputs\models\cnn_lsb_vs_dct_picsum\best_model.pt `
  --input outputs\figures\lsb_demo_picsum.png `
  --device cuda `
  --presence-threshold 0.90 `
  --family-threshold 0.46 `
  --min-joint-confidence 0.40
```

### 3. 重新生成论文定稿版

```powershell
D:\Miniconda3\envs\pytorch_gpu\python.exe scripts\generate_paper_docx.py
```
