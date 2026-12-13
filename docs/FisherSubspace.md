# FisherSubspace 实验手册

从 full-math-fisher-v1 原始生成结果读取 prompt、生成 token、题目划分和最终答案标签。固定前缀做 teacher-forced 回放，模型不重新采样，答案不重新判分。只研究输出头弱响应空间是否提供额外检错信息。小奇异值方向的功能仍需验证。

当前覆盖 FS01–FS03 和 FS04 的初步对照。FS05 跨层、GSM8K 格式组和 ProcessBench 首错定位需要另一套输入，本入口只读全量 MATH 和 Omni-MATH。全部输出独立于原实验。无需修改依赖或原实验入口。

## 当前方案 · 全量评估与原划分复核

入口 `full` 自动覆盖全部可评分轨迹。先做 smoke 验证环境，需要探索参数时可单独做 pilot。已有同配置 pilot 或 test 会逐题校验并跳过，不要删除旧目录。固定超参与方向后再解释复核结果。训练过的模型、做过选择的数据和全量交叉验证不能视为从未使用的独立测试集。

| 组合 | Pilot | 其余可评分 fit | 原可评分 test | 全量／错误 | 排除 Pilot 同题后／错误 |
|---|---:|---:|---:|---:|---:|
| qwen25 math | 600 | 1,427 | 2,967 | 4,994／1,266 | 4,394／1,122 |
| qwen3 math | 600 | 1,422 | 2,963 | 4,985／832 | 4,385／736 |
| qwen3 omni | 600 | 1,056 | 2,395 | 4,051／2,720 | 3,444／2,300 |

以上按默认种子和现有判分记录统计。Omni-MATH 含同题多条轨迹，按 question_hash 分组。Pilot 的 600 条涉及 599 组，另有 7 条同组轨迹只参加全量与适用的原划分分析，排除 Pilot 的复核不使用它们。每组只进一个测试折，指标按轨迹计。缺少判分或 token 分数的记录不参与。原 grade_status 为 no_boxed_answer 且已有错误标签的记录照常纳入，另有可解析未截断子集。

- **全量**　免训练方法逐题直算。Probe 与监督二项、三项融合做五折预测，每次四折训练，一折评估。标准化、逻辑回归均仅拟合训练折。五折分配由题目哈希决定，允许折大小略有不同，主表将所有折外预测合并计算 AUROC、AP。用于阈值报警的等权融合单独使用三折对齐尺度、一折校准、一折测试。
- **排除 Pilot**　先按题移除 Pilot 及其同题记录。只有 Pilot 用于学习和阈值校准，报告未参与此次开发的样本表现。
- **原留出集**　仅对原 test 评分。子空间分析中沿用原 Pilot 的训练与校准，原生成缓存则提供全 fit 训练的对照。不要把全量折外分数直接筛出 test 当作独立留出评估。
- **复用与恢复**　full 按 pilot、remaining、test 依次执行。三部分共享同一份基底，剩余 fit 仅回放 Pilot 未保存的轨迹。已有旧版 FS01–03 回放的实现摘要可兼容，模型、源数据、随机种子、分块、保存选项等需一致。smoke 目录独立，不加入统计。若上轮 pilot 仍在运行，先等它完成。

## 1. 同步

本地 PowerShell 在 OODmethod 下执行，先确认暂存内容仅含本次八个文件。

```powershell
Set-Location E:\Research\LLMCoT\methods\OODmethod
git status --short --branch
git add -- geom_diagnostics/subspace_cached.py geom_diagnostics/subspace_plan.py geom_diagnostics/subspace_geometry.py geom_diagnostics/subspace_replay.py geom_diagnostics/subspace_analysis.py scripts/run_fisher_subspace.sh tests/test_fisher_subspace.py docs/FisherSubspace.md
git diff --cached --stat
git commit -m "Add FisherSubspace replay and matched MATH controls"
git push origin codex/ood-reproduction
```

服务器 Bash 执行以下命令。命令默认从原 manifest 找到本地模型，无需联网下载或重新准备数据。Qwen3 选 ood-qwen3，Qwen2.5 选 ood-repro。

```bash
cd ~/projects/OODmethod
git switch codex/ood-reproduction
git pull --ff-only origin codex/ood-reproduction
conda activate ood-qwen3
export DATA_ROOT=/mnt/data/wxh/wdl
export SUBSPACE_ROOT="$DATA_ROOT/results/OODmethod/fisher-subspace-v1"
mkdir -p "$DATA_ROOT/logs/OODmethod"
nvidia-smi --query-gpu=index,name,memory.free --format=csv
export GPU=2   # 改为空闲卡编号
bash scripts/run_fisher_subspace.sh plan qwen3 math
CUDA_VISIBLE_DEVICES="$GPU" bash scripts/run_fisher_subspace.sh smoke qwen3 math
```

plan 仅在 CPU 上扫描原始 rows，冻结 pilot/selection.json。若已存在且一致则复用。smoke 另取 12 条 fit 轨迹并独立保存，只检查流程、回放差异和资源使用。原 Qwen3-MATH 本地副本默认 pilot 含 600 题、561453 个计分位置。若原路径已移动，以 FULL_FISHER_ROOT 指定包含 qwen3-math 的父目录；以 QWEN3_MODEL_PATH 或 QWEN25_MODEL_PATH 指定同一模型的原 snapshot 目录。旧会话若有过期变量可先 unset。

## 2. 后台启动全量实验

先看 smoke 的 analysis/report.json 和显存占用。以下命令在项目根目录和对应 conda 环境执行。每次新建日志，断开 SSH 后 nohup 进程可继续，关闭日志查看用 Ctrl+C。

```bash
export DATA_ROOT=/mnt/data/wxh/wdl
export SUBSPACE_ROOT="$DATA_ROOT/results/OODmethod/fisher-subspace-v1"
mkdir -p "$DATA_ROOT/logs/OODmethod"
LOG="$DATA_ROOT/logs/OODmethod/subspace-qwen3-math-full-$(date +%Y%m%d-%H%M%S).log"
nohup env CUDA_VISIBLE_DEVICES="${GPU:?先选择空闲卡}" PYTHONUNBUFFERED=1 \
  bash scripts/run_fisher_subspace.sh full qwen3 math > "$LOG" 2>&1 < /dev/null &
echo "PID=$! LOG=$LOG"
tail -n 20 -f "$LOG"
```

使用 flock 防止同一输出重复启动。每题先写临时 NPZ 再原子替换，最后写有摘要校验的 JSON。意外中断后重跑原命令，只重做尚未完整写入的题。检查模型、源码、数据、分块、GPU 型号与环境，物理 GPU 编号可换。源文件或结果校验失败会停止。需要更换配置时另设 SUBSPACE_ROOT，保留原目录。

- 默认 CHUNK=64 控制模型回放显存，和分析的连续 64 窗独立。若 smoke 显存不足可先用 CHUNK=32 和新的 SUBSPACE_ROOT，pilot、test 保持相同。
- 默认 PILOT_SIZE=600、SMOKE_LIMIT=12、SEED=42、RANDOM_SEEDS=5。随机基和随机 SVD 基各 5 组。BOOTSTRAP=2000，可仅在重新分析时修改，设 0 跳过。
- SAVE_HIDDEN=1 额外保存原头输入的 BF16 位模式。600 题 Qwen3 的这个附加项约 4.28 GiB。默认只保存尾部低维坐标、各空间轨迹均值和逐位置分数。可直接离线修改这些信号的聚合，新增其他投影方向通常要再次回放。
- 数据与模型加载都在离线模式。若只分析已完成的结果，不需 GPU 或原模型，但本机 Python 需有 torch、NumPy、SciPy、scikit-learn、tqdm。

## 3. 分析与留出测试

full 在回放全部完成后自动汇总。以下命令各自独立，第一行仅重跑全量 CPU 分析，第二行仅评估原始生成缓存。后几行保留开发和旧版原留出集单独运行方式，单独运行 test 需要先完成 pilot。无需逐行执行。

```bash
bash scripts/run_fisher_subspace.sh analyze qwen3 math full
bash scripts/run_fisher_subspace.sh cached qwen3 math
CUDA_VISIBLE_DEVICES="$GPU" bash scripts/run_fisher_subspace.sh pilot qwen3 math
bash scripts/run_fisher_subspace.sh analyze qwen3 math pilot
CUDA_VISIBLE_DEVICES="$GPU" bash scripts/run_fisher_subspace.sh test qwen3 math
```

换模型或数据集时，分别在正确环境下把参数对改成 qwen25 math 或 qwen3 omni。每个组合直接执行 full，沿用同组合 pilot 的 SVD 基底和校准集。不同组合独立校准，结果不代表跨域冻结阈值迁移。

Windows 本地若已复制结果至 OODResults，在项目根目录执行

```powershell
python -m geom_diagnostics.subspace_analysis --root ..\OODResults\fisher-subspace-v1\qwen3-math\pilot --bootstrap 2000
```

## 4. 结果文件

每个组合位于 SUBSPACE_ROOT/模型-任务/ 下。查看全量结果复制 `full/analysis/` 即可。重跑全量 CPU 分析需带上 pilot、remaining、test 三个子目录的 selection、manifest、basis 和 rows。full 不重复保存大数组。

| 全量补充文件 | 含义 |
|---|---|
| full/analysis/fold_metrics.csv | 每折指标及有效样本数 |
| full/analysis/heldout_metrics.csv | nonpilot、original_test 两个评估范围的逐方法评分 |
| full/analysis/heldout_questions.csv | 两套复核共用的逐题分数及是否为原 test 的标记 |
| full/analysis/questions.csv | 全量折外预测、来源、题目哈希和折号 |
| cached/ | 本地 CPU 原生成分数对照，不含新 SVD 指标 |

cached 下的 metrics.csv、fold_metrics.csv、questions.csv、report.json 分别保存总表、分折指标、逐题分数和系数等元数据。full_oof 为全量，nonpilot 用 600 条训练，original_test 用全体原 fit 拟合，Qwen3-MATH 另有 selective_test 对应此前独立校准版的 1,002 题拟合。mixed64 为边界角度均值、法向均值、径向最差 64 窗，fixed 在标准化后取 (+1,−1,+1)，learned 为逻辑回归。joint16/64/128 在轨迹均值上拟合后，对每个共同窗口做线性评分并取最大值，不等同于直接优化窗口选择器。NCI 取负值以风险为正方向。原始缓存没有 fDBD-All，不能通过标量缓存补出。

| 文件 | 内容 |
|---|---|
| selection.json | 固定的题目 ID、题目哈希、等级和分割，按难度比例分层，哈希排序抽样 |
| basis.npz | 右奇异向量 v 及升序 sigma、数值校验 |
| manifest.json | 完成标记、源码、环境、谱尾能量和参数 |
| rows/*.json | 每题聚合分数、删除诊断、截断与判分状态、耗时、显存、校验值 |
| rows/*.npz | token_ids、positions、cuts、kinds、bottom_coords、probe_* 与逐 token 信号。路径、转向首个无效位置为 NaN |
| analysis/report.json | 汇总、配对置信区间、共同漏报和新增检出。smoke 只给运行诊断 |
| analysis/summary.md | 三张主表，AUROC、AP、召回率与误报率按百分制展示 |
| analysis/metrics.csv | 0–1 原始值，按全体、可解析未截断、长度、难度和高置信组分别列出，附长度秩相关 |
| analysis/controls.csv | 两类随机对照每个指标跨随机种子的均值、标准差和 Bottom 对应值 |
| analysis/deletion.csv | 按 token 类型统计删除后的 Top-1 一致率、KL、原 Top-2 分差绝对变化、隐状态与 logit 能量占比 |
| analysis/questions.csv | 各题分数、真实标签、报警标记和长度，可追踪两种基线共同漏报的具体题目 |

## 5. 怎么读这次实验

1. **FS01** 对输出头 W 按词表分块累积 FP64 Gram 矩阵，在 CPU 上分解。取最小、中间、最大各 5% 的右奇异向量和等维随机对照。删除前后用相同 FP32 头重建 logits，避免混入低精度舍入。probe/ 为均值向量经标准化和逻辑回归的监督诊断，区别于 HARP 原文的逐 token 检测器。
2. **FS02** 对原始分布 p 计算方向响应的加权标准差。radial、orthogonal、sqrt_varentropy、full.path 为同次回放参照。bottom.radial 使用单位投影径向，bottom.path 用实际投影位移，bottom.unit_path 再除以位移模长。remove_top1/5/10 为去掉主方向后的单位径向，bottom1/10/256.radial 为尾部 1%、10%、256 维。不同空间的数值尺度不能直接互比。
3. **FS03** step、angle、turn、share 分别表示位移模长、相邻状态余弦偏离、连续位移转向和位移能量占比。tort = 1 − 净位移 / 总路程，至少 3 个位置，零路程视为缺失。shuffled_seg_mean 保持每段首尾，打乱中间位置。分段以含换行的 token 结尾。窗口内只使用完整落在其中的边和转向，w64 取最大连续窗均值，短序列取全段，迂曲度在每窗重算。比较 Full、Bottom 与随机空间，并检查长度相关和同长度子组。
4. **FS04 初筛** motion_conf 为从 t 到 t+1 的角度变化乘以 t 的 Top-20 归一化置信度，记在右端点。motion_shift 将置信度循环平移半条序列。fusion2 是 Shannon Drop 和最高风险非重叠径向 16 块的标准化等权均值，fusion3 加入 bottom.angle/w64。高置信组用训练部分轨迹平均置信度第 90 百分位。未实现全部百分位交互，原始信号保存在 NPZ。
5. 错答为正类，各项固定按数值越大风险越高打分，不用测试标签翻转。shannon 是负熵，confidence、margin、max_p 是置信度对照，方向与风险相反。Shannon Drop 用负熵 EMA span=5，平均最大 5 次跌落。无有效分数的题记录缺失，每项看 n，配对对照仅用共同有效题。
6. 单独运行 pilot 用题目哈希做五折交叉预测，每轮一折评估、一折校准、其余三折拟合。test 仅用 pilot 中一折校准、四折拟合。正确校准题的第 90 百分位确定报警阈值，报告实际误报率。共同漏报数会随回放和校准改变，不能直接套用旧实验的 155 和 293。置信区间按题组配对重抽，不重新拟合，开发阶段多指标仅供探索。
