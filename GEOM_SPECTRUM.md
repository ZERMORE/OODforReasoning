# Top-K Fisher 谱回放

从现有 Qwen2.5-7B-Instruct 轨迹恢复输出头输入，计算重归一化 Top-K Fisher 的最大特征值、谱有效秩和位移对齐度。默认只计算 K=20，位移对齐采用最多前三个非零主方向。方向敏感度以平方根形式与径向和法向 Fisher 比较。逐 token 保存原始 Top-K 概率质量、候选内 Shannon 熵、谱迹，以及左端点位移长度和 Fisher 路径长度等对照。

## 环境与输入

在服务器更新包含本实现的 OODmethod 分支，进入仓库并激活现有环境。复用 G1 所用 checkpoint、dtype 及 attention 设置。

~~~bash
cd ~/projects/OODmethod
conda activate ood-repro
export DATA_ROOT=/mnt/data/wxh/wdl
nvidia-smi --query-gpu=index,name,memory.free --format=csv
~~~

脚本从已有生成 manifest 读取模型路径。路径迁移时设置 MODEL_PATH 为同一 checkpoint 的本地目录。默认 G1 根目录为 $DATA_ROOT/results/OODmethod/geom-diagnostics-v1-fixed。旧服务端目录名有差异时，设置 SPECTRUM_G1_ROOT 为实际位置。每组要求既有 G1 manifest 已完成，并会逐题核验原生成记录的哈希与回放 token 对齐。生成目录迁移时可为该次调用单独设置 SPECTRUM_SOURCE。

## Smoke

~~~bash
GPU=2  # 替换为 nvidia-smi 中空闲的物理 GPU 编号
CUDA_VISIBLE_DEVICES="$GPU" SMOKE_LIMIT=4 bash scripts/run_geom_spectrum.sh smoke math
~~~

Smoke 最多取每个 fit/test 划分 4 条轨迹，只做回放。它可能只含一类标签，适合核对输入、输出及吞吐。看 smoke/math/manifest.json 的 complete 和 timing。timing 的 spectral_us_per_token 是Top-20 的批量谱计算及传回 CPU 时间，包含内存分配与同步，回放阶段另计。它与在线解码每 token 的增量延迟口径不同。GPU 显存不足时降低 SPECTRUM_BATCH，例如 16。更换设置或版本后使用新的 SPECTRUM_ROOT。

## 正式运行

~~~bash
LOG_DIR="$DATA_ROOT/logs/OODmethod"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/geom-spectrum-math-$(date +%Y%m%d-%H%M%S).log"
nohup env CUDA_VISIBLE_DEVICES="$GPU" \
  bash scripts/run_geom_spectrum.sh all math \
  > "$LOG" 2>&1 < /dev/null &
echo "PID=$! LOG=$LOG"
tail -n 30 -f "$LOG"
~~~

按 Ctrl+C 退出日志查看。正式运行先回放、再做 CPU 分析。断线或中止后，使用相同设置重跑同一命令会跳过已经写完的轨迹。只需要重算统计时运行 bash scripts/run_geom_spectrum.sh analyze math。将 math 换为 gsm8k 可用同样流程。step 适用于既有 StepCluster G1 源；ProcessBench 的独立外部解答回放留待加入。

结果位于 $DATA_ROOT/results/OODmethod/geom-spectrum-v1/math，或自定义 SPECTRUM_ROOT 下。manifest.json 保存进度、签名与计时，rows/ 保存逐 token 标量，analysis/metrics.csv、paired.csv、scores.csv、protocol.json 分别保存指标、配对差值、逐题聚合分数和分数方向。谱信号与轨迹信号的风险方向分别根据对应数据集的 G1 fit 均值确定，再在 test 上评估均值及 32／64／128 窗。paired.csv 中包含同聚合的谱与已有 Fisher／熵对照，以及路径 Fisher／对齐度与欧氏位移对照。分析不需要 GPU，也可以将完整输出目录同步回本地后再运行。

