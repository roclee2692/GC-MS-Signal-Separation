# GC-MS 混合物识别本地演示

[项目主页](../README.md) · [English](../README_EN.md) · [Deutsch](../README_DE.md)

Flask 研究原型，不适合实际定性或定量检测。其输出解读和实测结果的限制见项目主页。

## 启动前

- 准备与 [推理代码](inference.py) 的 `OverlayCNN` 和输出类数兼容的可信 PyTorch checkpoint；Transformer 权重不能直接加载。
- 保持训练时的类索引顺序。建议把训练生成的 `A_names.npy` 和 checkpoint 放同一目录；仅当 `SAMPLE_DIR` 中按文件名排序的工作簿与训练时的标签完全一致时，才使用文件名回退。
- [启动代码](app.py) 默认读取 `outputs/cnn_B87_baseline/best_model.pth`，而 [B 组训练脚本](../CNN_B.py) 默认写到 `outputs/cnn_B_baseline/`。使用实际权重路径，不要把二者当作同一路径。仓库未附演示用权重。

在项目根目录，用已激活的 Python 环境安装依赖并运行：

```bash
python -m pip install -r requirements.txt flask
MODEL_PATH="/absolute/path/best_model.pth" SAMPLE_DIR="/absolute/path/reference-samples" python webapp/app.py
```

PowerShell 用户可先设置 `$env:MODEL_PATH` 和 `$env:SAMPLE_DIR`，再执行 `python webapp/app.py`。本地打开 <http://127.0.0.1:5000>。Flask 在调试模式运行，不应直接对公网开放。

## 输入与输出

- 使用有权使用的工作簿（`.xlsx` 或 `.xls`，上传请求上限 16 MiB），建议第一张表用数值列 `RT`（分钟，不重复）和 `Intensity`，同训练数据保持一致的强度口径。`.xlsx` 使用 openpyxl，旧版 `.xls` 需要 xlrd。
- 线性插值到 4–50 分钟间的 1,000 个均匀采样点；测量范围外补零。
- 页面展示两个分类头各自的候选和 softmax 分数。两头独立取第一名，可能重复；这些分数不是整个成分对的联合置信度，也没有验证为真实样本的可靠性指标。
- 比例是合成色谱叠加权重的估计，不是经过实测标定的质量分数或体积分数。演示会把处理后的色谱图写入 `webapp/static/`；共享环境中请避免使用敏感样本。
