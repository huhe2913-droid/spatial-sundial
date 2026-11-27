# spatial-sundial 复现代码与运行说明

本包由指定分支整理，独立于原仓库。主模型为冻结 Sundial 编码器、历史 GCN–GRU、可学习混合图、时间与空间特征各 0.5 的融合；不含旧门控、残差或部分解冻实验入口。Sundial 使用冻结编码器的隐藏特征并训练预测头，并非直接使用生成器输出。模型定义见 `models/spatial_sundial.py`，实验适配见 `advanced_training.py`。

## 安装与输入

建议 Python 3.12、CPU，按 `requirements.txt` 安装：

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

包内包含 103 站日数据与坐标。提交或再分发前须自行确认数据来源和再分发权限；本次未能核实。未包含大型 Sundial 权重。首次提取特征时，`features.py` 会从官方固定版本下载 `model.safetensors` 并核对 SHA-256 `414435b508391f92afadd2aaeec418c806776aeccbce12e638d73a139ca5ca78`。可先将匹配权重放到配置中的 `model_dir`，离线运行；缓存和结果位于 `results/`。编辑 `config.yaml`、`spatial_comparison/config.yaml`、`ablation/config.yaml` 可更改路径。相对路径以包根目录为准；所有训练入口均从包根目录执行。

## 五组实验

```bash
# 真实数据总表：11 模型；每个模型可单独通过 --model 指定
python prepare_data.py
python train.py --model all
python evaluate.py

# 模拟：三种空间结构、五模型；任务数可改为 1
python simulation/run_queue.py --jobs 1
python simulation/run.py --summarize

# 空间比较：Sundial、IDW、Kriging、固定图、完整模型
python spatial_comparison/run.py --model all
python spatial_comparison/run.py --summarize

# 消融：A0 完整、A1 去 GCN-GRU、A2 固定图、A3 去 Sundial、A4 时间平均代替 GRU
python ablation/run.py --model all
python ablation/run.py --summarize
python ablation/verify.py

# 稳定性：四模型 × 五种子，重新训练；单独汇总已有结果使用 --summarize
python stability/run.py
python stability/run.py --summarize
```

总表的 11 个命令名：`arima kriging autoformer gcn_lstm stgcn gman diffstg step gpt_st sundial spatial_sundial`。`lstm` 和 `sundial_idw` 也可单独运行，分别服务稳定性和空间比较；不纳入 `--model all` 总表。STEP 包含其必需的 Graph WaveNet 组件，但不提供独立 Graph WaveNet 实验入口。

`python plot.py results/current14_ungated_run/summary.csv --output results/real.png` 可绘制总表；也可传入模拟的 `all_metrics.csv`、空间及消融的 `summary.csv`、稳定性的 `all_runs.csv`。多行同模型时图为均值和样本标准差。`reference/` 保存分支中的现有汇总表，用于查看或绘图，不是本次重训的结果；它们没有附带完整预测和每轮检查点，不足以独立重算全部论文指标。空间、消融与模拟原有结果部分复用，且均为单种子，不能当作本次独立重训或显著性证据。

真实数据按日期 70%/15%/15% 划分、输入 100 天预测 3 天，删除目标跨边界的窗口，标准化仅拟合训练期。模拟三场景使用原生成函数，按日期 70%/10%/20% 划分；场景随机生成过程不同，并非严格仅改变拓扑。所有指标采用 `evaluate.py` 中的 RMSE、MAE、MAPE（排除真实值为零的项，百分数）和 R²。各模型适配、训练损失与计算预算并不完全相同；预训练模型另外进行预训练。新输出目录可避免误复用旧预测或检查点；不同硬件或软件版本不保证逐位一致。

## 重要限制和匿名

检查范围与未验证内容见 `VALIDATION.md`。`models/vendor/` 保留上游署名、来源和许可，`sundial/` 保留上游模型卡与 Apache 2.0 许可。ICML 2027 作者说明要求匿名补充代码并写明移除作者姓名和许可证，而本包按要求保留第三方署名和许可证；**本包不是已确认可直接投稿的匿名补充材料**。请在上传前向会务确认如何同时满足其要求与第三方许可证，并复核文件内容、数据权限和投稿链接。ICML 2027 要求披露实质性生成式 AI 使用，包括代码生成；请据实准备 AI Disclosure Statement。

## 从旧版复现包迁移结果

新训练命令使用 `--model spatial_sundial`，新输出目录名也为 `spatial_sundial`。若要复用旧包的已完成主模型结果，先备份输出目录，再将其中的 `sundial_gcn` 子目录改名为 `spatial_sundial`；模拟实验需在每个场景下分别改名。原无门控架构标识和 state_dict 权重仍可读取，名称变更不改变模型参数。请保持原数据、配置和输出目录，并核实后再恢复训练；未标识架构的旧结果仍会被拒绝。旧版命令名和旧模块导入路径不再作为公开入口。
