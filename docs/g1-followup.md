# G1 后续实验

按顺序运行缓存消融、同题格式对照和路径几何试验。原 G1 和 G1 扩展入口继续可用。

## 1. 缓存消融（CPU）

输入是逐题 rows 文件，标准化及融合权重仅使用原 GSM8K/MATH 的拟合集。尾部模型用两域校准集中答对的轨迹拟合，默认设上尾阈值为第 95 百分位，4 token 是最大簇内超阈间距。校准阶段固定的簇发生率进入 GPD 的长度暴露修正。这一聚合是参数化对照，当前没有把其尾部得分当成校准后的真实概率。分数方向沿用 G1 冻结设置，独立几何特征的符号只看拟合集。径向分解只针对当前无偏置的 Qwen2.5 输出头。ProcessBench 输入若不完整，会在 summary.json 标为 provisional。

```bash
cd ~/projects/OODmethod
conda activate ood-repro
export DATA_ROOT=/mnt/data/wxh/wdl
export RESULTS="$DATA_ROOT/results/OODmethod"
export NEXT="$RESULTS/geom-next-v1"
export LOG="$DATA_ROOT/logs/OODmethod/geom-next-v1"
mkdir -p "$LOG"

# 本地已完成的消融可以直接使用；服务器需要复算时执行。
python -u -m geom_diagnostics.ablation \
  --g1 "$RESULTS/geom-diagnostics-v1-fixed" \
  --extension "$RESULTS/geom-extension-v1" \
  --output "$NEXT/ablation"
```

输出 feature_ablation.csv、aggregation_ablation.csv、paired.csv 和 summary.json。含长度分桶与 SuperGPQA 已解析且未截断子组。ProcessBench 用过程错误作标签。ProcessBench 首错与步级报警遵循既有扩展分析协议，路径实验另报告离线首错覆盖。

## 2. 同题格式对照（两张 GPU）

同步前先在本地推送本次提交，然后在服务器更新分支。

```bash
cd ~/projects/OODmethod
git fetch origin
git switch codex/ood-reproduction
git pull --ff-only origin codex/ood-reproduction
conda activate ood-repro

export DATA_ROOT=/mnt/data/wxh/wdl
export RESULTS="$DATA_ROOT/results/OODmethod"
export NEXT="$RESULTS/geom-next-v1"
export LOG="$DATA_ROOT/logs/OODmethod/geom-next-v1"
export SOURCE="$RESULTS/qwen25-paper-v4-matched/main/qwen_gsm8k"
export MODEL="$DATA_ROOT/models/Qwen2.5-7B-Instruct/a09a35458c702b33eeacc393d103063234e8bc28"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
mkdir -p "$LOG"
nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv
```

free/step 在哈希排序后的同一批题上用 greedy 生成，提示词只更改推理格式要求，最后答案格式一致。先使用 FORMAT_N=30 和独立 smoke 输出检查答案解析、格式遵循及显存，再使用 FORMAT_N=500 和正式目录。两个 GPU 编号换成实际可用的物理编号。同一个输出目录只启动一次。

```bash
GPU_FREE=2
GPU_STEP=6
FORMAT_N=30
FORMAT_OUT="$NEXT/format-smoke"
TAG=$(date +%Y%m%d-%H%M%S)

nohup env CUDA_VISIBLE_DEVICES="$GPU_FREE" python -u -m geom_diagnostics.format_study generate \
  --variant free --source "$SOURCE" --model "$MODEL" --limit "$FORMAT_N" --output "$FORMAT_OUT" \
  > "$LOG/format-free-$TAG.log" 2>&1 < /dev/null &
echo "free PID=$!"

nohup env CUDA_VISIBLE_DEVICES="$GPU_STEP" python -u -m geom_diagnostics.format_study generate \
  --variant step --source "$SOURCE" --model "$MODEL" --limit "$FORMAT_N" --output "$FORMAT_OUT" \
  > "$LOG/format-step-$TAG.log" 2>&1 < /dev/null &
echo "step PID=$!"
```

两个变体都结束后执行。

```bash
python -m geom_diagnostics.format_study analyze --output "$FORMAT_OUT"
```

检查 format-metrics.csv 和 paired-questions-all.csv。正式运行把 FORMAT_N 改为 500，FORMAT_OUT 改为 "$NEXT/format"，再执行相同的两条后台命令。新样本只依赖原 GSM8K 题目与答案，原轨迹的提示词用于既有 G1，不作为本实验的某一个变体。结果中径向 Fisher 的原始方向固定为“越大风险越高”，两种格式都使用同一读法。

## 3. Fisher 路径回放（两类试验可并行）

本阶段复用第二阶段保存的 token ID 与 ProcessBench 原解答，各自另做一次回放。只缓存上一位置的 logits 和隐状态。每对相邻状态写欧氏位移、Fisher 局部长度和 Fisher–Rao 精确分布距离三个标量。局部长度采用左端点度量，路径信号记录它实际变得可用的 token 位置。首错覆盖只用于离线定位。

以下例子让第三张 GPU 处理 ProcessBench，并用已空闲的第一张 GPU 处理两种格式的配对轨迹。ProcessBench 建议使用已完成的缓存。若用未完成缓存先试验，先做一份固定快照，以免续跑时采样名单改变。正式格式目录尚未完成时可以先用已完成的 format-smoke，将每组上限改为 20。

```bash
GPU_PATH_FORMAT=2
GPU_PATH_PROCESS=7
PB="$RESULTS/geom-extension-v1/processbench/scored"
PB_DATA="$DATA_ROOT/datasets/g1-extension-v1/processbench/data.json"
POLICY="$RESULTS/geom-extension-v1/frozen-policy.json"
TAG=$(date +%Y%m%d-%H%M%S)

nohup env CUDA_VISIBLE_DEVICES="$GPU_PATH_FORMAT" python -u -m geom_diagnostics.path_study score \
  --kind format --source "$NEXT/format" --model "$MODEL" --limit 40 \
  --output "$NEXT/path-format" > "$LOG/path-format-$TAG.log" 2>&1 < /dev/null &
echo "format path PID=$!"

nohup env CUDA_VISIBLE_DEVICES="$GPU_PATH_PROCESS" python -u -m geom_diagnostics.path_study score \
  --kind processbench --source "$PB" --dataset "$PB_DATA" --model "$MODEL" --limit 40 \
  --output "$NEXT/path-processbench" > "$LOG/path-processbench-$TAG.log" 2>&1 < /dev/null &
echo "ProcessBench path PID=$!"
```

两个阶段各自完成后执行。

```bash
python -m geom_diagnostics.path_study analyze --policy "$POLICY" --output "$NEXT/path-format"
python -m geom_diagnostics.path_study analyze --policy "$POLICY" --output "$NEXT/path-processbench"
```

path-metrics.csv 比较平均路径长度、总长度、均方长度、最大值及窗口分数，path-approximation.csv 汇报局部与精确距离的差距，path-localization.csv 比较首错覆盖与同宽随机窗口。路径评估是小样本试验，先核对长度近似、时间对齐和误报模式，再另设输出目录扩大样本。
