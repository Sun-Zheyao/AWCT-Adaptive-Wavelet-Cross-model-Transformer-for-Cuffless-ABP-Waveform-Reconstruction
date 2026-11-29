# AWCT: Adaptive Wavelet Cross-model Transformer for Cuffless Arterial Blood Pressure Waveform Reconstruction

**基于自适应小波与跨模态 Transformer，从同步 PPG、ECG 重建连续动脉血压波形。**

[English](README.md) · [完整复现说明](docs/reproduction.md) · [方法说明](docs/method.md)

仓库包含主模型实验，以及输入噪声/连续缺失下的鲁棒性分析、小波权重、子带路由、跨模态注意力和输入梯度灵敏性分析。两份 notebook 的源代码单元与整理前逐一一致；原始运行输出已清空。额外脚本只负责路径适配、数据校验、运行入口和实验输出管理。

## 环境与数据

```bash
conda env create -f environment.yml
conda activate awct-abp
python -m ipykernel install --sys-prefix --name python3 --display-name "Python 3 (AWCT)"
python scripts/fetch_assets.py
python scripts/verify_data.py --full
```

环境依据原 notebook 内核固定为 Python 3.10.20、PyTorch 2.4.1，CUDA 构建为 12.1。数据与权重通过 [Release](https://github.com/Sun-Zheyao/AWCT-Adaptive-Wavelet-Cross-model-Transformer-for-Cuffless-ABP-Waveform-Reconstruction/releases/tag/v1.0.0) 提供，避免把 180,000 个小文件加入 Git 历史。

已有数据时无需再次下载：运行时传入 `--data-root "你的DATA目录"`，目录下应直接包含 `ppg`、`ecg`、`abp`。只下载权重可运行 `python scripts/fetch_assets.py --asset checkpoint`。

## 复现顺序

使用已发布的主模型权重进行评估：

```bash
python scripts/run_experiment.py evaluate --output-root runs/checkpoint
python scripts/run_experiment.py robustness --output-root runs/checkpoint
```

从头训练：

```bash
python scripts/run_experiment.py main --output-root runs/training
python scripts/run_experiment.py robustness --output-root runs/training
```

两步应使用同一个输出目录和数据目录。第一步生成病人划分、训练集归一化信息及主模型评估；第二步读取这些产物，进行鲁棒性和可解释性分析。CPU 和短流程检查见[复现指南](docs/reproduction.md)。

## 实验约定

- 数据为 60,000 组三模态信号，覆盖 1,102 位去标识化患者；每段 250 点、125 Hz、2 秒。
- 按患者分割，实际训练/验证/测试段数为 42,017 / 9,011 / 8,972，对应患者数 772 / 159 / 171。
- 随机种子为 2026；PPG/ECG 分段标准化；ABP 归一化只使用训练集。
- 保留代码实际执行的 70/15/15 比例和早停耐心 15，不根据旧注释改动实验。
- 数据准备好的快照是复现起点，本仓库不声称能从 MIMIC 原始记录重新生成全部筛选和去噪步骤。

代码采用 MIT，数据单独遵守 MIMIC-BP 的 ODbL 1.0，详见[数据说明](data/README.md)。
