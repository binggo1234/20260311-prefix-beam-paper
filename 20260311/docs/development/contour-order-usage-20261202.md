# 实验性轮廓完整订单驱动

新增 `inrp.contour_order.solve`，将独立单板轮廓接口串联为逐板订单候选。默认生产入口未切换。当前不包含自动前缀策略或上一轮建议的无支撑坐标优化。

```python
from inrp.budget import TotalBudget
from inrp.independent_constructor import ConstructiveInstance, Item, verify
from inrp.contour_order import solve

instance = ConstructiveInstance(
    244000, 122000, (Item('A', 'source-A', 50000, 30000),),
    trim=500, tool=600,
)
budget = TotalBudget(60, 6)
result = solve(instance, budget, request_scope='unique-order-version')
verify(instance, result)
```

输入整数单位0.01mm，维持独立构造器的名义尺寸和source身份契约。每单采用相同的短边、面积、长边三种初解排序规则，对相同序列去重后执行完整构造，保留最少板初解。随后先构造一整趟闭合基础轮廓候选，再用剩余时间尝试独立的可选宽搜索趟。收益仍为包络面积1.1次幂，guide5及并列规则不变；板间按原输入顺序删除已排身份，没有前缀选择、收益修正或列生成。

基础趟在父搜索截止内，用现有q1的guide/并列规则反复扩展，直到当前输入已无合法追加动作；它返回扩展路径的终态，不把搜索曾见过的最高收益中间节点当作封板证书。每板尝试X/Y方向，按原收益比较已闭合结果。

基础趟齐套后，可选宽搜索趟为每板先建立闭合构造基准，再尝试原q1→128搜索；搜索返回的子集须从固定状态继续补全，只有闭合结果可以参与封板选择。`board_seconds`默认3秒，只限制可选树搜索窗口，X先取窗口剩余一半、Y取其后剩余；**不限制基础构造及其后补全总耗时**。所有工作仍服从同一父搜索截止和总时限，不再按剩余面积板数下界硬切基础构造。宽搜索趟中断时保留此前完整基础候选。

最终只返回齐套且核验通过的 `ConstructiveResult`。仅在完整轮廓候选严格少板时替换初解；基础/宽搜索两趟之间也按完整板数比较，平局保留较早候选。若轮廓两趟没有优于初解，仍返回完整初解。输入错误和连第一份完整初解都无法建立时抛错，不能将部分搜索伪装成完整结果。

关键元数据：

- `initial_boards`、`initial_completed`、`initial_layout_sha256`：完整初解及对照指纹。
- `contour_complete`、`contour_candidate_boards`：轮廓逐板候选是否齐套及其板数；未齐套板数为None。
- `contour_items_packed`、`contour_boards_completed`：搜索已完成部分，不是最终完整方案的需求数量或板数。
- `best_source`：`initial`或`contour`，区分最终结果来源。
- `basic_complete`、`wide_attempted`、`wide_complete`、`wide_interrupted`：分别报告完整基础趟和可选宽搜索趟；宽搜索中断可以与完整轮廓候选同时存在。
- `selected_candidate_phase`：最佳完整轮廓候选来自`basic`或`wide`。
- `passes`：保存所有已尝试整单趟的工作、时长、封板记录及失败板。实际工作量须累计全部趟和`failed_board`，不能只数选中趟。
- `board_search`：所选完整候选趟（尚无完整候选时为基础趟）的封板记录，含`closed`、各角色调用、时长及选中几何。它不是所有工作量的全集。
- `initial_seconds`及每趟`elapsed_seconds`：阶段计时，不包括驱动调用前的JSON读取与返回后的序列化。
- `board_seconds_cap`：为兼容保留的字段，含义改为可选树搜索窗口上限。
- `contour_failed_board`：未能取得合法非空状态的终止板尝试，不计入完成板数。
- `contour_candidate_placements`：齐套轮廓候选的完整证书，保留平局或较差的候选，供单独审计；未齐套为None。实际订单字段只应保存在私有产物，不直接公开。

全局 `request_scope` 必须显式指定，驱动为每张板创建包含板号的单板作用域。最终名义坐标从内板刀具包络加回修边和半刀径，验证按源尺寸、允许旋转和刀具包络进行。

原比例切片版本的[27单历史验证](contour-full-cohort-20261202.md)保留；新版本采用上述两阶段与显式补全契约。同总时间上限不代表相同实际评价次数；这是端到端组合验证，不是前缀消融或单一guide机制的因果检验。

新增单板接口`finish_board(data,budget,request_scope=...,state=...)`返回BoardCompletion。`meta.closed`明确区分已穷尽合法追加与补全中断；`all_items_placed`仍只表示本次单板输入全部放下，不能代替闭合或整单齐套标志。输入绑定和派生字段仍在恢复前核验，原种子位置保持。
