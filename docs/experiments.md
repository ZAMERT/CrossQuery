# CrossQuery 实验入口

在仓库根目录激活 `si650`。正式的 v3 实验从 [统一配置表](../configs/experiments/v3.json) 读取数据、索引、查询字段、模型和各系统参数。

```bash
conda activate si650
export PYTHONPATH="$PWD/src"

python -m si650_retrieval experiment list
python -m si650_retrieval experiment status --split test
python -m si650_retrieval experiment plan --split test --variant full mixed
```

`list` 查系统名和参数。`plan` 显示会跑什么、输出在哪、依赖哪个检索结果。`status` 显示已有指标、待跑项和可继续的旧缓存。加 `--write-report` 可以刷新 Markdown 总表。总表的 `Result files` 只列已完成的文件，待跑项的预定目录在 `plan` 里查。

## 常用命令

| 任务 | 命令参数 |
|---|---|
| Full 和 mixed 的全部 test 实验 | `experiment run --split test --variant full mixed --allow-test` |
| 单跑 mixed 的 Quality | `experiment run --split test --variant mixed --system crossquery-quality --allow-test` |
| Natural 和英文 RR100 对照 | `experiment run --split test --variant natural english --system rerank-chinese rerank-english --allow-test` |
| 先跑 full/mixed 的检索和 Hybrid | `experiment run --split test --variant full mixed --system translate-bm25 dense-direct dense-translated hybrid-rrf hybrid-rrf-tuned --allow-test` |
| 用 512-token 文档索引跑 dev | `experiment run --split dev --variant natural --system dense-translated --index bge-m3-512` |

表里的命令都接在 `python -m si650_retrieval` 后面。

```bash
python -m si650_retrieval experiment run --split test --variant full mixed --allow-test
```

默认使用 `bge-m3-2048`。先查 `indexes/cqadupstack_dense_2048/`，再查原目录 `indexes/cqadupstack_dense/`。索引的 manifest 必须与 profile 指定的文档长度相符。512 版用 `--index bge-m3-512`，先查 `indexes/cqadupstack_dense_512/`，也支持原目录中的 manifest 确认是 512 的索引。已安装模型权重的机器可以设置 `HF_HUB_OFFLINE=1`。

队友拉取这版代码后，实验入口、参数表和 v3 test 回译都来自仓库。在各自机器上放好 `data/cqadupstack/` 下的 prepared corpus、queries 和 qrels，以及 `indexes/cqadupstack_pyserini/` 和选定的 dense 索引。拿到共享的 2048-token 索引时，解压到仓库根目录下的 `indexes/cqadupstack_dense_2048/`。在已有 CUDA PyTorch 和 Java 21 的环境中，检索依赖可用 `python -m pip install -e '.[dense,lucene]'` 补齐。

重排会自动准备对应的 dense 候选。同一查询组的多个重排系统共享 CE 分数；分块缓存支持重复原命令续跑。程序能读取历史结果，也能把旧 natural RR100 的已完成分块复制到新的缓存后接着算。若旧命令还在终端里跑，让它完成后再调用统一入口查看结果。

## 汇总队友的结果

队友只需回传每项结果目录里的 `metrics.json`、`per_query.jsonl` 和 `manifest.json`，保留 `full/<system>/`、`mixed/<system>/` 这两层目录。旧的 full/mixed 启动脚本也可导入，用它跑时一并回传这组的检索 manifest，供 RRF 和重排核对候选来源。

如果队友用统一入口跑完了两组，可以从仓库根目录打包这三种文件：

```bash
base=runs/experiments/v3/bge-m3-2048/test
find "$base/full" "$base/mixed" -mindepth 2 -maxdepth 2 -type f \
  \( -name metrics.json -o -name per_query.jsonl -o -name manifest.json \) -print0 |
  tar -czf full-mixed-results.tar.gz --null -T -
```

只跑一组时，`find` 只保留对应目录。在自己的仓库里解包并导入：

```bash
mkdir -p outputs/team-results
tar -xzf /path/to/full-mixed-results.tar.gz -C outputs/team-results
PYTHONPATH=src python -m si650_retrieval experiment import \
  --source outputs/team-results --split test --variant full mixed
```

导入时核对数据、查询覆盖、索引版本和参数，并刷新统一总表。主表里的 `imported` 项可点开看指标。队友用 512-token 索引时，加 `--index bge-m3-512`，结果进入 512 的总表。已经有不同结果的同名实验可加 `--tag <名称>` 单独汇总。

## 新探索和结果目录

正式系统名用小写和连字符，按数据版本、索引、split、查询类型、系统名定位。用 `--tag` 给某次重跑单独命名。若要试新的系统参数，可从正式配置表复制一个实验配置，以 `--catalog <配置表>` 选用并加独立 tag。也可以把自己的单 run JSON 放在 `configs/experiments/` 下，走相同入口：

```bash
python -m si650_retrieval experiment run --split dev --variant mixed \
  --system crossquery-quality --tag quality-replay
```

自定义单 run 的命令是 `python -m si650_retrieval experiment run --config <你的配置.json>`。单 run JSON 自带输出目录，重复试验时给它新的 `run_id` 和 `output`。旧入口 `python -m si650_retrieval run --config …` 也继续可用。

```text
configs/experiments/v3.json
runs/experiments/v3/<index>/
  summary.md
  <split>/<variant>/
    configs/<system>.json
    score-cache/
    <system>/
      metrics.json
      per_query.jsonl
      manifest.json
```

同一配置在新目录里的结果显示为 `complete`，已有的可复用结果显示为 `saved`，识别到旧的重排分块则显示为 `resumable`。已有结果仍可在原目录定位，统一总表会列出路径。旧版入口及 P0、P1、P2 分析命令保留在原目录，便于复现当时的运行方式。移交给队友时优先同步本页和代码，然后共享对应索引及缺少的数据。

已迁入统一目录的旧结果保留 `saved` 状态与原始 manifest，原目录的兼容软链接指向同一份结果。

| 查什么 | 从哪里找 |
|---|---|
| 当前实验参数和新系统 | `configs/experiments/v3.json` |
| 当前结果和运行状态 | `experiment status` 或 `runs/experiments/v3/<index>/summary.md` |
| 早期 dev、P2 和旧交接所用的配置 | `configs/dev/`、`configs/p2/`、`configs/test/`、`runs/repro-v3/configs/` |
| 历史结果、模型分数和翻译分析 | 统一总表中的历史链接。原始实验主要放在 `runs/repro-v3/` |
