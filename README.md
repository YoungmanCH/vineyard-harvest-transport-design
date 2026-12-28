# vineyard-harvest-transport-design

Simulator and mathematical model for the integrated design of harvest and transport work systems, and of levels of mechanisation and automation, in hand-harvested vineyards.

手収穫の葡萄園を対象に、収穫と運搬の作業体系と、機械化・自動化の段階を合わせて設計するためのシミュレーターと数理モデルです。

> The accompanying paper is in preparation. This repository is a pre-release: contents may change and no licence has been granted yet.
> 論文は準備中です。公開前の版で、内容は変わることがあり、ライセンスはまだ定めていません。

## What it does / できること

Pickers harvest along the rows, fill crates, and the crates are carried to a collection point. The simulator compares who carries them: the pickers themselves, handcarts, a driven carrier, a remotely operated carrier, a following robot, or an autonomous robot with or without a crate-handling mechanism. The *Human–Machine Load-Ratio Transport Design Model* estimates completion time, waiting, the required number of machines and the allowable rental fee without running the simulator.

作業者が畝に沿って収穫し、箱に入れ、集荷拠点まで運ぶ作業を扱います。自分で運ぶ、手押しの運搬車、人が運転する運搬車、遠隔操作、追従ロボット、自律走行ロボット（荷役機構の有無）を比べられます。数理モデル「人・機械負荷比に基づく運搬設計モデル」は、シミュレーションを実行せずに、完了時間、待ち、必要台数、許容利用料金を見積もります。

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.14.

```bash
uv sync
uv run python quickstart.py     # one small field: simulator and model side by side
uv run python -m app            # control screen in your browser (http://127.0.0.1:8765/, this computer only)
uv run pytest tests/test_cea02_milkrun.py -k golden   # same results as the conference-paper version (under a minute)
uv run pytest                   # all tests (more than an hour; run files side by side to shorten it)
```

### Control screen / 操作画面

`python -m app` opens a page where the field, crew, transport means, fees and limits are set on screen or read from a YAML file. The mathematical model answers at once; the simulator runs on request, and designs can be compared and saved as CSV. The page is available in English and Japanese (switch at the top right) and sends nothing outside your computer. To add a language, add a column to `app/static/text.json`.

画面で圃場、作業者、運搬手段、料金、守る線を決めると、数理モデルの値がすぐに出ます。同じ条件でシミュレーションを動かし、設計を並べて比べ、csv に保存できます。条件は yaml で読み書きできます。計算は手元の PC の中だけで行います。画面の右上で日本語と英語を切り替えられ、`app/static/text.json` に列を足せばほかの言葉も加えられます。

## Layout

| Path | Contents |
|---|---|
| `src/sim_rt/` | The simulator: 0.5 s time steps, movement of people and machines, dispatching, congestion |
| `src/domain/`, `src/config/`, `params/` | Field geometry, conditions and their YAML settings |
| `src/sim/`, `src/dispatchers/` | Earlier event-based engine; parts of it are still used by the main simulator |
| `app/` | Control screen (standard-library web server, no extra packages) |
| `model/model.py` | The mathematical model and its four coefficients |
| `model/score*.py`, `model/fixed*.json`, `model/picks*.json` | Validation procedure, with checksums recorded before the validation data were opened |
| `run_final_a.py`, `run_final_extra.py` | Experiments 1–5 |
| `run_final_b.py`, `pick6.py`, `choose_k.py` | Experiments 6–7: selection and evaluation of designs with congestion. The main cost form rents the machines for the harvest season and treats the hand cart as already owned (0 yen); the purchase prices in `pick6.py` belong to the earlier purchase form, kept for reproducibility |
| `run_cea*.py` | Settings shared by the experiments above |
| `figures_data/` | Data behind the figures |
| `tests/` | Tests of the simulator and the control screen. Tests of parts that are not in this repository are skipped (`tests/conftest.py`) |

## Scope / 使える範囲

The work flow is not specific to grapes: where people pick by hand along rows, fill crates and carry them to a collection point, the picking rate, crate, yield and field dimensions can be replaced by those of the crop. The results in the paper were obtained for vineyards and must be recomputed for other crops. Not every work practice can be represented. Weather, machine breakdown, charging, breaks and fatigue are not modelled.

作業の流れは葡萄に固有ではなく、値を置き換えれば、畝に沿って手で収穫し箱で運ぶ作物に使えます。すべての現場の作業を表せるわけではありません。

## Relation to earlier work

The simulator extends the one developed for the authors' earlier conference paper.
