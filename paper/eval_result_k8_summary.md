探针组数：15（每条件）

| 条件 | 接续 remember | 切题 on_topic | 提示词 token | 回答 token | 记录延迟 s |
|---|---|---|---|---|---|
| static | 1.67 | 1.87 | 3129.7 | 531.5 | 2.23 |
| hard | 1.60 | 1.87 | 2453.9 | 597.9 | 2.5 |
| dcms | 1.53 | 1.87 | 2480.2 | 509.5 | 2.51 |

配对比较（同对话同轮次，n=15）：

| 对比 | 指标 | 均值差 | 胜/负/平 | 符号检验 p | 自助法 95% 区间 |
|---|---|---|---|---|---|
| dcms − static | remember | -0.13 | 0/2/13 | 0.500 | [-0.33, +0.00] |
| dcms − static | on_topic | +0.00 | 0/0/15 | 1.000 | [+0.00, +0.00] |
| hard − static | remember | -0.07 | 0/1/14 | 1.000 | [-0.20, +0.00] |
| hard − static | on_topic | +0.00 | 0/0/15 | 1.000 | [+0.00, +0.00] |
| dcms − hard | remember | -0.07 | 0/1/14 | 1.000 | [-0.20, +0.00] |
| dcms − hard | on_topic | +0.00 | 0/0/15 | 1.000 | [+0.00, +0.00] |

接续评分分布（remember 0/1/2）：
- static: 2 / 1 / 12（满分占比 80%）
- hard: 2 / 2 / 11（满分占比 73%）
- dcms: 2 / 3 / 10（满分占比 67%）

接续完全失效（remember=0）的探针条数：
- static: 2/15
  - C3 第 13 轮（话题 study）
  - C4 第 10 轮（话题 study）
- hard: 2/15
  - C3 第 13 轮（话题 study）
  - C4 第 10 轮（话题 study）
- dcms: 2/15
  - C3 第 13 轮（话题 study）
  - C4 第 10 轮（话题 study）

内部机制暴露与违禁词：
- static: 暴露 0 条；违禁 0 条 
- hard: 暴露 0 条；违禁 0 条 
- dcms: 暴露 0 条；违禁 0 条 

软调度权重轨迹（每对话末轮的权重快照）：
- C1 第 16 轮：code=0.054，emotion=0.378，study=0.081，health=0.05，writing=0.05，legal=0.05，career=0.05，math=0.05
- C2 第 14 轮：code=0.089，emotion=0.266，study=0.05，health=0.089，writing=0.05，legal=0.05，career=0.05，math=0.05
- C3 第 13 轮：code=0.18，emotion=0.05，study=0.05，health=0.495，writing=0.05，legal=0.05，career=0.05，math=0.05
- C4 第 13 轮：code=0.05，emotion=0.315，study=0.05，health=0.05，writing=0.05，legal=0.05，career=0.05，math=0.099
- C5 第 12 轮：code=0.35，emotion=0.05，study=0.05，health=0.12，writing=0.05，legal=0.05，career=0.05，math=0.05
- C6 第 12 轮：code=0.05，emotion=0.12，study=0.05，health=0.12，writing=0.35，legal=0.05，career=0.05，math=0.05

每对话平均提示词 token（相对静态全量的变化）：
| 对话 | 轮数 | static | hard | dcms | dcms 相对 static |
|---|---|---|---|---|---|
| C1 | 16 | 2650 | 2078 | 2159 | -18.5% |
| C2 | 14 | 2535 | 1908 | 2124 | -16.2% |
| C3 | 13 | 3270 | 2807 | 2644 | -19.1% |
| C4 | 13 | 3721 | 2922 | 2774 | -25.4% |
| C5 | 12 | 3816 | 2896 | 2664 | -30.2% |
| C6 | 12 | 2984 | 2260 | 2645 | -11.4% |